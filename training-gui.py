#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["pyside6-essentials>=6.7"]
# ///
"""Live training watcher for the event logs written by ``triforce.train``, ``scripts/train_round.py`` and the
evaluations (``triforce eval-batch``: one group per batch, a row per evaluation; ``evaluate``, ``eval-chain``).

    uv run training-gui.py                          # [currently running]: every live training (nothing while none is)
    uv run training-gui.py logs/261102_001_round3   # one log folder
    uv run training-gui.py /data/triforce-logs      # another logs root
    uv run training-gui.py --web-only               # no window: only the web view (no display needed)

Beside the window it serves a read-only web view of the runs going on now at http://<host>:22222/ (``--web-port``,
``--web-host``: default every interface; ``--no-web`` to go without): one card per run, the running ones on top (the
one that started last first), below them the ended ones (the one that ended last first; each for 60 s).  A second
training-gui on the same port does not start: it says so and exits 1.

Picking a folder in the dropdown stops the automatic switching; picking [currently running] turns it back on.
[currently running] covers every job of the machine's job queue (``triforce.jobqueue``: the SQLite ``queue.db`` that
``triforce job`` schedules every training, evaluation, script, build and test suite through, whatever checkout it
runs; ``$TRIFORCE_QUEUE_DIR``, else ``$XDG_STATE_HOME/triforce``, else ``$HOME/.local/state/triforce``).  Each job is
listed by its card (``job_view``), drawn with widgets and never as text bars (the ASCII bar is ``triforce job
list``'s): who asked for it (agent, task, sub-task), its description, its state (RUNNING in its place with the time
run against its estimate, OVERRUN past twice the estimate, its place in line and wait while queued, or how it
ended), a progress bar a counter it reports (done of total, its rate and time left; a counter without a total its
number and rate), its steps (a build's and a test's, each with its state), what a waiting job waits for ("waits for
a place in regular (2 of 2 running); spare is closed: load 22.4 above 15"), then its verb, kind, branch and
command.  Over the list (window and web view) a line names the queues of the queues' file in force with their
places taken ("QUEUES express 1/1 · regular 2/2 · spare 0/1 closed: ... · tools 1/2"), and, while that file is
ignored, why, in the warning colour (``read_queue``, ``jobqueue.survey``).  A running job's card shows at the right
of its first line what it costs the machine, cut before anything else on a narrow card (``job_load``, sampled every
3 s by this process from the job's cgroup: ``triforce.jobload``): ``CPU 13.4 cores (67%) · load 21.8 · waiting
38%`` (the cores it uses now, its runnable threads smoothed as the load average, the share of time it waited for a
CPU); an ended one its CPU time and mean cores.  Under the queues' line: those summed beside the machine's, and
what is outside the queue (``loads_line``; the warning colour while over 3 cores for a minute).  Every rate is a
number of one or more (``fmt_rate``: ``4.5 tests/s`` or ``4.0 s/test``).
A job whose log folder holds its plan (``training.json``) shows that plan's full view under its card (its header,
its runs' rows, its eval-chain card: the runs by how they ended, the triforces taken, the furthest step); one
without is drawn from its row alone.  The running jobs are on top, the one that began to run last first (a job that
starts is added at the top and pushes the others down), then the queued ones in the order they will start, each
lane's line
(``jobqueue.line``) with its place.  A live log folder under the logs root that no job owns (a run the owner started
at a terminal) is listed among the running ones.  The GUI reads the queue (it marks the jobs whose wrapper is gone
dead first, as ``triforce job list`` does) and controls one thing: a right click on a waiting job's box moves it to
the top of its own line or back (``job_moves``, ``jobqueue.move_to_top``, as ``triforce job top``; the owner, Nov
23); the web view stays read-only.  Below the live ones, under a 'finished'
heading: the jobs that ended in the last 60 minutes (``RECENT_SECONDS``) and the folders whose training ended while
shown, the one that ended last first: a job that ends joins that list at its top, so nothing below the running ones
ever changes places.  A finished one leaves the list by itself 60 minutes after it ended, so the list never piles
up; 'Clear finished' hides them at once, leaving the live ones, and jobs that start later still appear.

The window has two top-level tabs: Jobs (all of the above) and Run plan (``docs/run-plan.md`` §6: the retrain's plan
of ``triforce.runplan``, read-only, read from ``plan.db`` beside ``queue.db`` on the scan only while it is shown):
the plan line (every item by state as one segmented bar), "Before [phase]" (the items ahead of it, its earliest time,
its long pole's head and last leg), the NOW strip (running with each job's bars, ready, blocked and why, results
in), and the phase board (``triforce.runplan_board.board_layout``: a column a phase, done ones folded, the long pole
starred and drawn thick, a selected card's prerequisites and dependents, the chain to a blocked item dashed), the
selected card's details at its right.  No green anywhere; every state has its own icon.  The web view has the same
two tabs (``#runplan``; ``/api/runplan``, asked for only while that tab is shown).

A training run's Rooms tab (and its web card's Rooms) splits its family's success per start room and door, from
its progress events' ``room/...`` metrics: over the last 50 iterations, episode-weighted, with each start's split
(seed or harvested state, route or other layout), hits an episode and its share of the episodes; below, each room's
success over training, smoothed the same way.  The Success chart draws the family's success smoothed beside the raw
one: a family trains all its rooms at once, and an iteration's few finished episodes say mostly which rooms they
came from (``SUCCESS_NOTE``).

Reads ``training.json`` (the plan, rewritten atomically) and tails ``round.jsonl`` plus every ``<specialist>.jsonl``
twice a second; see ``triforce/events.py`` for the format.  Self-contained (PEP 723 inline dependencies) but for
``triforce.jobqueue``, ``triforce.jobspeed`` and ``triforce.jobload`` (standard library only), imported from the
checkout it sits in: it needs no project virtualenv.
"""

import argparse
import html
import json
import math
import os
import re
import socket
import subprocess
import sqlite3
import sys
import textwrap
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from PySide6.QtCore import QObject, QPointF, QProcess, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QFontDatabase, QFontMetrics, QLinearGradient, QPainter, QPainterPath,
                           QPalette, QPen, QPolygonF)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
                               QMainWindow, QMenu, QPlainTextEdit, QPushButton, QScrollArea, QSplitter,
                               QStackedWidget, QTabBar, QTabWidget, QVBoxLayout, QWidget)

from triforce import jobload, jobqueue, jobspeed, runplan, runplan_board

PLAN_FILE = 'training.json'
LOGS_DIR_ENV = 'TRIFORCE_LOGS_DIR'
POLL_MS = 500
FRAME_MS = 33
# Charts skip each run's first STARTUP_ITERATIONS PPO iterations ('skip startup').  Across the logs those are the
# unstable ones: few finished episodes per iteration (e.g. 1-7 vs 30-100 later), so success/reward swing wildly
# (r18: 0% and -44 reward at iterations 4-5, then 80%+) and blow up the y-axis.  Past ~10 it's the real learning
# ramp.  Counted from the run's own start, so resumed runs skip their first 10 too.
STARTUP_ITERATIONS = 10
LIVE_LABEL = '[currently running]'     # first dropdown entry: every folder with a live training
LIVE_KEY = ''                          # its item data (folder items hold their path)
ANSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')


# --------------------------------------------------------------------------------------------------------- theme

class C:
    """Palette (dark).  Colorblind-safe: never red vs green.  Good is blue, bad is red, in between is purple
    (``rate_color`` fades blue -> purple -> red); activity is gold, evaluation lavender."""
    bg = QColor('#0e1116')
    card = QColor('#161a22')
    card_hi = QColor('#1d222d')
    border = QColor('#262c38')
    track = QColor('#232937')
    text = QColor('#e7e9ee')
    muted = QColor('#8a93a6')
    faint = QColor('#5b6475')
    accent = QColor('#f2c14e')
    eval = QColor('#d9b8ff')
    ok = QColor('#3d8bff')
    warn = QColor('#a95cf0')
    bad = QColor('#ff4d5e')
    idle = QColor('#3a4252')


# status -> (color, label)
STATUS = {
    'pending': (C.idle, 'pending'),
    'queued': (C.warn, 'queued'),           # a job waiting its turn in the job queue (purple: in between)
    'starting': (C.accent, 'starting'),
    'training': (C.accent, 'training'),
    'evaluating': (C.eval, 'evaluating'),
    'running': (C.accent, 'running'),
    'ok': (C.ok, 'done'),
    'early': (C.ok, 'early stop'),
    'completed': (C.ok, 'completed'),
    'failed': (C.bad, 'failed'),
    'interrupted': (C.warn, 'interrupted'),
    'lost': (C.warn, 'process gone'),
    'dead': (C.warn, 'process gone'),       # a job whose wrapper is gone (``jobqueue.sweep``)
    'timeout': (C.bad, 'timed out'),        # a job killed at its ``--timeout``
    'skipped': (C.idle, 'skipped'),
}
ACTIVE = ('starting', 'training', 'evaluating', 'running')
FINISHED = ('ok', 'early', 'completed', 'failed', 'interrupted', 'skipped')

EVENT_COLORS = {
    'start': C.accent, 'progress': C.faint, 'checkpoint': C.muted, 'early_stop': C.ok, 'error': C.bad,
    'train_end': C.accent, 'skipped': C.muted, 'eval_start': C.eval, 'eval_progress': C.eval, 'eval': C.eval,
    'end': C.ok,
    'specialist_start': C.accent, 'specialist_end': C.ok, 'chain_start': C.eval, 'chain': C.eval,
    'entry_start': C.accent, 'entry_end': C.ok,
}

QSS = """
QWidget { color: #e7e9ee; }
QMainWindow, QWidget#root { background: #0e1116; }
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QTabWidget::pane { border: 1px solid #262c38; border-radius: 8px; top: -1px; background: #161a22; }
QTabBar::tab { background: transparent; color: #8a93a6; padding: 7px 16px; border: none; font-weight: 600; }
QTabBar::tab:selected { color: #e7e9ee; border-bottom: 2px solid #4c8dff; }
QTabBar::tab:hover { color: #e7e9ee; }
QPlainTextEdit { background: #11141a; border: none; border-radius: 8px; color: #c9cfdb; padding: 6px;
                 selection-background-color: #2b4a80; }
QComboBox { background: #161a22; border: 1px solid #262c38; border-radius: 6px; padding: 5px 10px; min-width: 300px;
            combobox-popup: 0; }
QComboBox QAbstractItemView { background: #161a22; border: 1px solid #262c38; selection-background-color: #2b4a80; }
QPushButton { background: #1d222d; border: 1px solid #262c38; border-radius: 6px; padding: 5px 14px; }
QPushButton:hover { background: #232937; }
QCheckBox { color: #8a93a6; spacing: 6px; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #2a3140; border-radius: 3px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:horizontal { background: #2a3140; border-radius: 3px; min-width: 30px; }
QSplitter::handle { background: #0e1116; }
"""


def apply_theme(app: QApplication):
    """Fusion + dark palette + stylesheet."""
    app.setStyle('Fusion')
    palette = QPalette()
    for role, color in ((QPalette.ColorRole.Window, C.bg), (QPalette.ColorRole.WindowText, C.text),
                        (QPalette.ColorRole.Base, C.card), (QPalette.ColorRole.AlternateBase, C.card_hi),
                        (QPalette.ColorRole.Text, C.text), (QPalette.ColorRole.Button, C.card_hi),
                        (QPalette.ColorRole.ButtonText, C.text), (QPalette.ColorRole.Highlight, C.accent),
                        (QPalette.ColorRole.HighlightedText, QColor('white')),
                        (QPalette.ColorRole.ToolTipBase, C.card), (QPalette.ColorRole.ToolTipText, C.text),
                        (QPalette.ColorRole.PlaceholderText, C.muted)):
        palette.setColor(role, color)
    app.setPalette(palette)
    app.setStyleSheet(QSS)


# ------------------------------------------------------------------------------------------------------ formatting

def fmt_steps(value) -> str:
    """40960 -> 41.0k."""
    if value is None:
        return '–'
    value = float(value)
    for unit, scale in (('M', 1e6), ('k', 1e3)):
        if abs(value) >= scale:
            return f'{value / scale:.1f}{unit}'
    return f'{value:.0f}'


def fmt_duration(seconds) -> str:
    """Seconds -> 1h 02m / 3m 05s / 42s."""
    if seconds is None:
        return '–'
    seconds = max(0, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f'{hours}h {minutes:02d}m'
    if minutes:
        return f'{minutes}m {secs:02d}s'
    return f'{secs}s'


def fmt_pct(value) -> str:
    """0.23 -> 23%."""
    return '–' if value is None else f'{value:.0%}'


def fmt_count_share(count: int, total) -> str:
    """An outcome's count and its share of the evaluation, '108× (10.8%)': of the chain's runs, or of the family
    evaluation's episodes."""
    return f"{count}× ({count / total:.1%})" if total else f"{count}×"


def failure_rows(failures: dict, total) -> list[tuple]:
    """BarList rows of outcome counts, most first: (key, share, '108× (10.8%)', red)."""
    return [(key, count / total if total else None, fmt_count_share(count, total), C.bad)
            for key, count in sorted(failures.items(), key=lambda item: (-item[1], item[0]))]


def eval_failures(ev: dict) -> dict:
    """A family evaluation's unsuccessful episodes by start room and ending, '3:0x59 death' -> count (from the
    ``eval`` event's ``by_room_failures``)."""
    return {f"{room} {ending}": count for room, stats in (ev.get('by_room_failures') or {}).items()
            for ending, count in (stats.get('failures') or {}).items() if count}


CLIP_SWITCHES = ('on', 'off')
CLIPS_SPLIT_MIN_OFF = 0.1   # the clips-off share of episodes below which the on/off split is not shown


def clips_split_matters(on_episodes, off_episodes) -> bool:
    """Whether a clips on/off split says anything: only when the run plays clips off in a real share of its episodes.
    The fresh generation plays clips on always (the owner, Nov 24: "We always do clips/screen scrolls now"), and a
    split whose off side is a stray episode or two only repeats the success line.  Without episode counts (runs
    before they were logged) the split is shown as before."""
    if on_episodes is None and off_episodes is None:
        return True
    on, off = on_episodes or 0, off_episodes or 0
    return on + off > 0 and off / (on + off) >= CLIPS_SPLIT_MIN_OFF


def fmt_clips(metrics: dict) -> str:
    """A clip family's training success per run-time clips switch state, 'clips on 75% / off 25%' ('' without, or
    when the run hardly plays clips off: [`clips_split_matters`])."""
    if not clips_split_matters(metrics.get('clips/on/episodes'), metrics.get('clips/off/episodes')):
        return ''
    clips = [f"{state} {fmt_pct(metrics[f'clips/{state}/success_rate'])}" for state in CLIP_SWITCHES
             if f'clips/{state}/success_rate' in metrics]
    return f"clips {' / '.join(clips)}" if clips else ''


LAB_KIND = 'lab-train'      # a lab run's plan (``triforce.lab.train``): every family a run, all trained at once


def lab_facts(metrics: dict) -> list[str]:
    """A lab run's numbers of a family beside its success and hearts (``triforce.lab.train``'s progress): its share
    of the rows, the hits Link took an episode, the teacher term's weight, the auxiliary losses (none of them for
    any other run)."""
    parts = []
    if metrics.get('rows_share') is not None:
        parts.append(f"rows {fmt_pct(metrics['rows_share'])}")
    if metrics.get('hits_taken_per_episode') is not None:
        parts.append(f"hits {metrics['hits_taken_per_episode']:.2f}/ep")
    if metrics.get('teacher_coeff') is not None:
        parts.append(f"teacher {metrics['teacher_coeff']:.2f}")
    parts += [f"aux {name[len('losses/aux_'):]} {value:.3f}" for name, value in sorted(metrics.items())
              if name.startswith('losses/aux_') and isinstance(value, (int, float))]
    return parts


def clips_sections(ev: dict) -> list:
    """A clip family's evaluation per run-time clips switch state (round 22; the ``eval`` event's ``by_clips``):
    success and heart change of the episodes played with clips on and with clips off, then each start room's
    success per state.  The ``Evaluation`` rows are both states together (``eval.json``'s headline figure).  None
    for an evaluation without the split."""
    switches = ev.get('by_clips') or {}
    if not switches:
        return []
    names = [name for name in CLIP_SWITCHES if name in switches]
    rows = []
    for name in names:
        stats = switches[name]
        rate = stats.get('success_rate')
        rows.append((f"clips {name}", rate, f"{fmt_pct(rate)} of {stats.get('episodes')} · net "
                     f"{fmt_hearts_change(stats.get('health_change'))}", rate_color(rate)))
    mode = ev.get('clips') or ('both' if len(names) > 1 else names[0])
    sections = [('bars', f"Clips switch (evaluated: {mode})", rows)]
    rooms = sorted({room for name in names for room in switches[name].get('by_room') or {}})
    if len(names) > 1 and rooms:
        sections.append(('bars', 'By start room · clips on / off',
                         [(f"{room} {name}", switches[name]['by_room'][room],
                           fmt_pct(switches[name]['by_room'][room]), rate_color(switches[name]['by_room'][room]))
                          for room in rooms for name in names if room in (switches[name].get('by_room') or {})]))
    return sections


def decisions_section(ev: dict) -> list:
    """The act mode and decision statistics of an evaluation (round 23; the ``eval`` event's ``act`` and ``risk``,
    ``variety.risk`` per episode): moves the policy gave under 1% / 5% per episode, the share of them followed by a
    hit or a death within 4 decisions beside the same share of every decision, and the acting entropy per
    decision.  None for an evaluation without decision records."""
    risk = ev.get('risk') or {}
    if not risk.get('decisions'):
        return []
    entropy = risk.get('act_entropy_per_decision')
    lines = [(f"moves <1% {risk.get('low1_per_episode', 0):.2f}/episode · followed by a hit "
              f"{fmt_pct(risk.get('low1_hit_rate'))}, a death {fmt_pct(risk.get('low1_death_rate'))}", C.text),
             (f"moves <5% {risk.get('low5_per_episode', 0):.2f}/episode · followed by a hit "
              f"{fmt_pct(risk.get('low5_hit_rate'))} (every move {fmt_pct(risk.get('hit_rate'))})", C.text),
             (f"acting entropy {0.0 if entropy is None else entropy:.2f} per decision · "
              f"{risk.get('decisions_per_episode', 0):.0f} decisions/episode", C.muted)]
    return [('text', f"Decisions · act {ev.get('act') or '?'}", lines)]


def fmt_hearts_change(value) -> str:
    """-1.5 -> '-1.5 ♥' (hearts at exit minus hearts at entry)."""
    return '–' if value is None else f'{value:+.1f} ♥'


def fmt_hearts_pair(real, total) -> str:
    """Real and total heart change, '-0.4 ♥ / total -0.2 ♥'.  Total adds the dropped hearts Link picked up at (or
    near) full health, which healed nothing; logs from before heart tracking have no total."""
    text = fmt_hearts_change(real)
    return text if total is None or real is None else f"{text} / total {fmt_hearts_change(total)}"


def fmt_room(rate, failures) -> str:
    """A start room's eval line: '93% · 4 deaths of 60', or just the rate for logs without failure counts."""
    if not failures:
        return fmt_pct(rate)
    kinds = failures.get('failures') or {}
    if not kinds:
        return f"{fmt_pct(rate)} of {failures['episodes']}"
    what = ', '.join(f"{count} {ending}{'s' if count != 1 and not ending.endswith('s') else ''}"
                     for ending, count in sorted(kinds.items(), key=lambda item: -item[1]))
    return f"{fmt_pct(rate)} · {what} of {failures['episodes']}"


def fmt_drops(dropped, taken, left) -> str:
    """Dropped-heart counts per episode, 'dropped 0.40 · taken 0.10 · left 0.30 /ep'."""
    return f"dropped {dropped:.2f} · taken {taken:.2f} · left {left:.2f} /ep"


def fmt_linger(summary: dict) -> str:
    """Evaluation no-progress streaks in action steps; older events have no measurements."""
    values = []
    for label, key in (('mean longest', 'linger_max_steps'), ('mean tail', 'linger_tail_steps'),
                       ('worst longest', 'linger_worst_steps')):
        value = summary.get(key)
        text = f'{value:.1f}' if isinstance(value, (int, float)) and math.isfinite(value) else 'unavailable'
        values.append(f'{label} {text}')
    return ' · '.join(values) + ' steps'


def fmt_clock(ts) -> str:
    """Unix seconds -> local HH:MM:SS."""
    return '' if ts is None else datetime.fromtimestamp(ts).strftime('%H:%M:%S')


def parse_time(text):
    """ISO 8601 -> Unix seconds (None passes through)."""
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def mix(a: QColor, b: QColor, t: float) -> QColor:
    """Linear blend of two colors."""
    t = min(1.0, max(0.0, t))
    return QColor(round(a.red() + (b.red() - a.red()) * t), round(a.green() + (b.green() - a.green()) * t),
                  round(a.blue() + (b.blue() - a.blue()) * t))


def rate_color(value) -> QColor:
    """Success rate -> red / purple / blue."""
    if value is None:
        return C.muted
    return mix(C.bad, C.warn, value * 2) if value < 0.5 else mix(C.warn, C.ok, (value - 0.5) * 2)


def heart_drop_row(label: str, dropped: float, taken: float, left: float) -> tuple:
    """BarList row for dropped hearts per episode: the bar is the share Link picked up (blue = all taken)."""
    share = min(1.0, taken / dropped) if dropped > 0 else None
    return label, share, fmt_drops(dropped, taken, left) if dropped > 0 else 'no drops', rate_color(share)


def bomb_row(label: str, ev: dict) -> tuple:
    """BarList row for evaluation bombs per episode: the bar is the share of placed bombs that hit something
    (blue = every bomb hit)."""
    placed = ev.get('mean_bomb_placed') or 0.0
    share = max(0.0, min(1.0, 1.0 - ev.get('mean_bomb_misses', 0.0) / placed)) if placed > 0 else None
    text = ' · '.join(f"{name} {ev.get(f'mean_bomb_{stat}', 0.0):.2f}" for name, stat in (
        ('placed', 'placed'), ('hits', 'hits'), ('misses', 'misses'), ('damage', 'damage'), ('armed', 'armed'),
        ('picked up', 'picked_up'))) + ' / episode'
    return label, share, text, rate_color(share)


# The bomb reward terms (crates/env/src/critic.rs critique_item_usage, EQUIPMENT): per hit, per forced bomb drop
# armed, per pickup, per bomb placed.
BOMB_REWARDS = {'bombs/hits': 0.5, 'bombs/armed': 0.75, 'bombs/picked_up': 0.5}
BOMB_COST = -0.25


def bomb_reward_series(run, skip: int = 0) -> tuple[list, list, list]:
    """(earned, cost, net) bomb reward per episode at each iteration with all the counts, from `bombs/*`
    (`BOMB_REWARDS`, `BOMB_COST`)."""
    series = {key: dict(run.series(key, skip)) for key in (*BOMB_REWARDS, 'bombs/placed')}
    iterations = sorted(set.intersection(*(set(s) for s in series.values())))
    earned = [(i, sum(series[k][i] * v for k, v in BOMB_REWARDS.items())) for i in iterations]
    cost = [(i, series['bombs/placed'][i] * BOMB_COST) for i in iterations]
    return earned, cost, [(i, e + c) for (i, e), (_, c) in zip(earned, cost)]


def ease(shown: float, target: float) -> float:
    """One animation frame of a bar's displayed fraction moving toward its real one."""
    return shown + (target - shown) * 0.2 if abs(target - shown) > 0.0005 else target


def with_alpha(color: QColor, alpha: int) -> QColor:
    """Copy of color with alpha (0-255)."""
    color = QColor(color)
    color.setAlpha(alpha)
    return color


# ----------------------------------------------------------------------------------------------------------- model

class JsonlTail:
    """Incrementally reads complete lines appended to a JSONL file.  A progress event's metrics repeat the same keys
    every iteration (a lab family's ~130); they share one string each (``sys.intern``), which keeps a lab run's four
    2,500-iteration families in 55 MB instead of 218 MB."""

    def __init__(self, path: Path):
        self.path = path
        self._offset = 0
        self._partial = b''
        self._inode = None

    def poll(self) -> tuple[bool, list[dict]]:
        """(reset, new events).  reset: the file was replaced or truncated, so earlier events are void."""
        try:
            stat = self.path.stat()
        except OSError:
            return False, []
        reset = False
        if self._inode is not None and (stat.st_ino != self._inode or stat.st_size < self._offset):
            self._offset, self._partial, reset = 0, b'', True
        self._inode = stat.st_ino
        if stat.st_size == self._offset:
            return reset, []
        with open(self.path, 'rb') as file:
            file.seek(self._offset)
            data = file.read()
        self._offset += len(data)
        lines = (self._partial + data).split(b'\n')
        self._partial = lines.pop()             # an unfinished last line waits for its newline
        events = []
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                metrics = record.get('metrics')
                if isinstance(metrics, dict):
                    record['metrics'] = {sys.intern(key): value for key, value in metrics.items()}
                events.append(record)
        return reset, events


# Plan entries of an evaluation batch (triforce eval-batch): no training, one evaluation each.
EVAL_KINDS = ('chain', 'eval', 'report')


def entry_name(entry: dict, index: int) -> str:
    """A plan entry's display name: a batch entry's ``name``, else its specialist."""
    return entry.get('name') or entry.get('specialist') or f'run {index}'


class Run:
    """One specialist run, or one evaluation of a batch: its training.json entry plus everything its event stream
    said so far."""

    def __init__(self, log_dir: Path, index: int, entry: dict):
        self.log_dir = log_dir
        self.index = index
        self.entry = entry
        self.tail = JsonlTail(log_dir / self.events_file)
        self.clear()

    def clear(self):
        """Forgets the stream (it was replaced)."""
        self.events: list[dict] = []
        self.start = self.early_stop = self.train_end = self.skipped = None
        self.eval_start = self.eval_progress = self.eval = self.end = self.checkpoint = None
        self.chain_start = self.chain_progress = self.chain = None
        self.progress: list[dict] = []
        self.errors: list[dict] = []
        self._series: dict[tuple[str, int, bool], tuple[int, int, list]] = {}
        self._rooms: dict[str, list[tuple]] = {}
        self._rooms_read = 0
        self.web_drawn: tuple | None = None     # the web view's charts and rooms, and what they were drawn for

    @property
    def name(self) -> str:
        return entry_name(self.entry, self.index)

    @property
    def kind(self) -> str:
        """``chain`` / ``eval`` / ``report`` for an evaluation batch's entry, else '' (a training run)."""
        kind = self.entry.get('kind')
        return kind if kind in EVAL_KINDS else ''

    @property
    def events_file(self) -> str:
        return self.entry.get('events') or f'{self.name}.jsonl'

    @property
    def log_path(self) -> Path:
        return self.log_dir / (self.entry.get('log') or f'{self.name}.log')

    def poll(self) -> bool:
        """Reads new events; True if anything changed."""
        reset, events = self.tail.poll()
        if reset:
            self.clear()
        for event in events:
            self.apply(event)
        return reset or bool(events)

    def apply(self, event: dict):
        """Folds one event into the run state."""
        self.events.append(event)
        kind = event.get('event')
        if kind == 'progress':
            self.progress.append(event)
        elif kind == 'error':
            self.errors.append(event)
        elif kind in ('start', 'early_stop', 'train_end', 'skipped', 'eval_start', 'eval_progress', 'eval', 'end',
                      'checkpoint', 'chain_start', 'chain_progress', 'chain'):
            setattr(self, kind, event)

    # -- derived state

    def status(self, live, plan_status: str = 'running') -> str:
        """pending | starting | training | evaluating | ok | early | failed | interrupted | lost.  ``live`` is the
        plan's process (False: gone); an unfinished run of a finished plan is never active: 'interrupted' when the
        plan was interrupted, else 'lost'."""
        if plan_status != 'running':
            live = False
        final = (self.end or {}).get('status')
        entry_status = self.entry.get('status')
        if final is None and entry_status not in (None, 'pending', 'running', 'evaluating'):
            final = entry_status
        if final is not None:
            if final == 'interrupted':
                return 'interrupted'
            if final in ('ok', 'completed', 'early_stop'):
                stopped = (final == 'early_stop' or self.early_stop is not None or self.entry.get('stopped_early')
                           or (self.end or {}).get('stopped_early'))
                return 'early' if stopped else 'ok'
            return 'failed'
        if (self.start is None and entry_status not in ('running', 'evaluating') and self.skipped is None
                and not self.events):
            return 'pending'
        if live is False:
            return 'interrupted' if plan_status == 'interrupted' else 'lost'
        if self.eval_start is not None or self.chain_start is not None or entry_status == 'evaluating':
            return 'evaluating'
        if not self.progress and self.train_end is None and self.skipped is None:
            return 'starting'
        return 'training'

    @property
    def target_steps(self) -> int:
        return (self.start or {}).get('target_steps') or self.entry.get('target_steps') or 0

    @property
    def target_iterations(self) -> int:
        return (self.start or {}).get('target_iterations') or self.entry.get('target_iterations') or 0

    @property
    def steps_per_update(self) -> int:
        spu = (self.start or {}).get('steps_per_update')
        if spu:
            return spu
        return self.target_steps // self.target_iterations if self.target_iterations else 0

    @property
    def steps(self) -> int:
        if self.progress:
            return self.progress[-1].get('steps') or 0
        for source in (self.end, self.train_end, self.entry):
            if source and source.get('steps') is not None:
                return source['steps']
        return (self.start or {}).get('start_steps') or 0

    @property
    def iteration(self) -> int:
        if self.progress:
            return self.progress[-1].get('iteration') or 0
        for source in (self.end, self.train_end, self.entry):
            if source and source.get('iterations') is not None:
                return source['iterations']
        return (self.start or {}).get('start_iteration') or 0

    @property
    def first_iteration(self) -> int:
        """Iteration count the run started from (0 fresh, N when resumed); its first progress event is this + 1."""
        if self.start is not None:
            return self.start.get('start_iteration') or 0
        return (self.progress[0].get('iteration') or 1) - 1 if self.progress else 0

    @property
    def iterations_run(self) -> int:
        """PPO iterations completed by this run (not counting what it resumed from)."""
        return max(0, self.iteration - self.first_iteration)

    @property
    def started_ts(self):
        return parse_time(self.entry.get('started')) or (self.events[0]['ts'] if self.events else None)

    @property
    def finished_ts(self):
        return (self.end or {}).get('ts') or parse_time(self.entry.get('finished'))

    def rate(self):
        """Steps/second of the latest iteration (falls back to the run average)."""
        if len(self.progress) >= 2:
            a, b = self.progress[-2], self.progress[-1]
            dt = b['ts'] - a['ts']
            if dt > 0 and b['steps'] > a['steps']:
                return (b['steps'] - a['steps']) / dt
        if self.progress:
            return self.progress[-1].get('sps') or None
        return None

    def sps(self):
        """Average steps/second to show."""
        for source in (self.end, self.entry):
            if source and source.get('steps_per_second'):
                return source['steps_per_second']
        if self.train_end and self.train_end.get('sps'):
            return self.train_end['sps']
        return self.progress[-1].get('sps') if self.progress else None

    def eta(self, now: float):
        """Seconds of training left (from the trainer's own estimate)."""
        if not self.progress:
            return None
        last = self.progress[-1]
        if last.get('eta') is None:
            return None
        return max(0.0, last['eta'] - (now - last['ts']))

    def live_steps(self, now: float, status: str) -> float:
        """Steps extrapolated between progress events so bars move smoothly (never past the next update)."""
        steps = self.steps
        if status != 'training' or not self.progress or self.train_end is not None:
            return steps
        rate = self.rate()
        if not rate:
            return steps
        last = self.progress[-1]
        guess = last['steps'] + rate * max(0.0, now - last['ts'])
        cap = last['steps'] + (self.steps_per_update or 0)
        return min(guess, cap, self.target_steps or guess)

    def fraction(self, now: float, status: str) -> float:
        """Training progress 0..1; an evaluation without training (a batch entry, a standalone evaluation): its
        episodes or runs done."""
        if status == 'evaluating' and not self.target_steps:
            done, total = self.eval_done()
            return min(1.0, done / total) if total else 0.0
        if status == 'evaluating' or (status in ('ok',) and not self.early_stop):
            return 1.0
        target = self.target_steps
        if not target:
            return 1.0 if status in FINISHED else 0.0
        start = (self.start or {}).get('start_steps') or 0
        span = target - start
        if span <= 0:
            return 1.0
        return min(1.0, max(0.0, (self.live_steps(now, status) - start) / span))

    def message(self) -> str:
        """Why it ended (failure text)."""
        if self.errors:
            return self.errors[0].get('message', '')
        if self.end and self.end.get('message'):
            return self.end['message']
        return self.entry.get('error', '') or ''

    def eval_rate(self):
        """The evaluation's success rate; a chain's arrival rate when it has an arrival room, else its success."""
        if self.kind == 'chain':
            for source in (self.end, self.entry):
                for key in ('chain_arrival_rate', 'chain_success_rate'):
                    if source and source.get(key) is not None:
                        return source[key]
            return (self.chain or {}).get('success_rate')
        for source in (self.eval, self.end, self.entry):
            if source:
                value = source.get('success_rate') if source is self.eval else source.get('eval_success_rate')
                if value is not None:
                    return value
        return None

    def eval_rate_label(self) -> str:
        """What ``eval_rate`` measures: 'arrive' (a chain with an arrival room), 'success' (a chain) or 'eval'."""
        if self.kind != 'chain':
            return 'eval'
        arrived = any(source and source.get('chain_arrival_rate') is not None for source in (self.end, self.entry))
        return 'arrive' if arrived else 'success'

    def eval_episodes(self):
        """Episodes of the evaluation (a chain's runs)."""
        if self.kind == 'chain':
            for source in (self.end, self.entry):
                if source and source.get('chain_runs') is not None:
                    return source['chain_runs']
            return (self.chain or {}).get('runs')
        for source in (self.eval, self.end, self.entry):
            if source:
                value = source.get('episodes') if source is self.eval else source.get('eval_episodes')
                if value is not None:
                    return value
        return None

    def _eval_events(self) -> tuple:
        """(start, progress, total key) of the evaluation's events: a chain's or a family evaluation's."""
        if self.chain_start is not None or self.kind == 'chain':
            return self.chain_start, self.chain_progress, 'runs'
        return self.eval_start, self.eval_progress, 'episodes'

    @property
    def unit(self) -> str:
        """What an evaluation's done / total count: 'runs' (a chain), else its stream's ``unit`` (a job's one-line
        progress, ``events.progress_job``: decisions, ...), else 'episodes'."""
        if self.chain_start is not None or self.kind == 'chain':
            return 'runs'
        return (self.eval_start or {}).get('unit') or self.entry.get('unit') or 'episodes'

    def eval_done(self) -> tuple[int, int]:
        """(episodes finished, episodes total) of the evaluation so far (a chain's runs)."""
        start, progress, key = self._eval_events()
        total = (progress or start or {}).get(key) or self.entry.get('total') or 0
        return (progress or {}).get('done') or 0, total

    def eval_eta(self, now: float):
        """Seconds of evaluation left at the pace so far (None before the first episode finishes)."""
        start, progress, _ = self._eval_events()
        done, total = self.eval_done()
        if not done or start is None or progress is None:
            return None
        per_episode = (progress['ts'] - start['ts']) / done
        return max(0.0, per_episode * (total - done) - (now - progress['ts']))

    def chain_result(self):
        """A chain entry's summary: its ``chain`` event (failures, errors...), with the plan's headline fields."""
        if self.chain is None:
            return None
        return {**self.chain, **{key: value for key, value in {**self.entry, **(self.end or {})}.items()
                                 if key.startswith('chain_')}}

    def train_success(self):
        """Last balanced success rate during training (raw rate when balanced isn't logged)."""
        for key in ('balanced_success_rate', 'success_rate'):
            values = self.series(key)
            if values:
                return values[-1][1]
        return self.entry.get('train_balanced_last')

    def series(self, key: str, skip: int = 0, field: bool = False) -> list[tuple[float, float]]:
        """(iteration, metric) points from progress events, leaving out the run's first ``skip`` iterations;
        ``field``: the event's own field ``key`` (``sps``) rather than a metric.  Cached per (key, skip, field) and
        extended with new progress events only (rows repaint 30 times a second); the returned list is never changed
        afterwards."""
        cutoff = self.first_iteration + skip
        cached = self._series.get((key, skip, field))
        if cached is not None and cached[0] == cutoff and cached[1] == len(self.progress):
            return cached[2]
        points, done = (cached[2], cached[1]) if cached is not None and cached[0] == cutoff else ([], 0)
        new = []
        for event in self.progress[done:]:
            iteration = event.get('iteration', len(points) + len(new) + 1)
            value = event.get(key) if field else (event.get('metrics') or {}).get(key)
            if iteration > cutoff and isinstance(value, (int, float)) and math.isfinite(value):
                new.append((iteration, float(value)))
        points = points + new if new else points
        self._series[(key, skip, field)] = (cutoff, len(self.progress), points)
        return points

    def last(self, key: str):
        """The metric's latest value, or None (e.g. a log from before the metric existed)."""
        values = self.series(key)
        return values[-1][1] if values else None

    def recent_mean(self, key: str, iterations: int = 10):
        """Mean of the metric over the last ``iterations`` progress events that have it, or None."""
        values = self.series(key)[-iterations:]
        return sum(value for _, value in values) / len(values) if values else None

    def rooms(self) -> dict[str, list[tuple]]:
        """The family's training per start room and door: '7:0x0d/W' -> [(iteration, episodes, successes, hits, then
        each start's episodes and successes)] for each iteration that finished episodes there (``room_counts``), in
        order.  Read once and extended with new progress events only; the caller must not change it."""
        for event in self.progress[self._rooms_read:]:
            iteration = event.get('iteration')
            if isinstance(iteration, int):
                for room, counts in room_counts(event.get('metrics') or {}).items():
                    self._rooms.setdefault(room, []).append((iteration, *counts))
        self._rooms_read = len(self.progress)
        return self._rooms


def process_started(pid: int, proc: Path = Path('/proc')) -> float | None:
    """When the process started (Unix seconds), from ``/proc/<pid>/stat`` field 22 and ``/proc/stat`` btime; None
    without /proc or when the process is gone."""
    try:
        fields = (proc / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        ticks = int(fields[19])         # field 22 overall; fields[0] is field 3 (state)
        btime = next(int(line.split()[1]) for line in (proc / 'stat').read_text().splitlines()
                     if line.startswith('btime '))
        return btime + ticks / os.sysconf('SC_CLK_TCK')
    except (OSError, ValueError, IndexError, StopIteration):
        return None


PID_START_SLACK = 2.0   # seconds; the plan is written by its process after it started, never before


def plan_alive(plan: dict) -> bool | None:
    """Is a 'running' plan's process still there?  None when unknown (finished, other host).  A process that started
    after the plan was created has reused the pid: the plan's process is gone."""
    if plan.get('status') != 'running':
        return None
    pid = plan.get('pid')
    if not pid or plan.get('host') != socket.gethostname():
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return None
    created, started = parse_time(plan.get('created')), process_started(pid)
    if created is not None and started is not None and started > created + PID_START_SLACK:
        return False
    return True


def process_nice(pid: int, proc: Path = Path('/proc')) -> int | None:
    """The process's niceness, from ``/proc/<pid>/stat`` field 19; None without /proc or when it is gone."""
    try:
        return int((proc / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[16])
    except (OSError, ValueError, IndexError):
        return None


def plan_nice(plan: dict) -> int | None:
    """The niceness a plan's job runs at: what the plan recorded, else (a plan written without it, e.g. by an older
    checkout's script) what its live process has now; None when neither is known."""
    if plan.get('nice') is not None:
        return plan['nice']
    return process_nice(plan['pid']) if plan_alive(plan) else None


def plan_is_live(plan: dict) -> bool:
    """A training is going on: the plan says running and its process isn't known to be dead (another host's plan
    can't be checked, so it counts)."""
    return plan.get('status') == 'running' and plan_alive(plan) is not False


class Training:
    """A log folder: training.json + round.jsonl + one Run per specialist."""

    def __init__(self, log_dir: Path):
        self.dir = log_dir
        self.plan: dict = {}
        self.runs: list[Run] = []
        self.round_tail = None
        self.round_events: list[dict] = []
        self.live = None
        self.version = 0
        self._plan_signature = None

    @property
    def name(self) -> str:
        return self.plan.get('name') or self.dir.name

    def poll(self) -> bool:
        """Reloads the plan if it changed and reads new events; True if anything changed."""
        changed = self._load_plan()
        for run in self.runs:
            changed |= run.poll()
        if self.round_tail is not None:
            reset, events = self.round_tail.poll()
            if reset:
                self.round_events = []
            self.round_events.extend(events)
            changed |= reset or bool(events)
        live = self._alive()
        changed |= live != self.live
        self.live = live
        if changed:
            self.version += 1
        return changed

    def _load_plan(self) -> bool:
        path = self.dir / PLAN_FILE
        try:
            stat = path.stat()
        except OSError:
            return False
        signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        if signature == self._plan_signature:
            return False
        plan = read_plan(self.dir)
        if plan is None:
            return False
        self._plan_signature = signature
        self.plan = plan
        runs = []
        for index, entry in enumerate(plan.get('runs') or []):
            old = self.runs[index] if index < len(self.runs) else None
            if old is not None and old.name == entry_name(entry, index) and old.events_file == (
                    entry.get('events') or f"{entry_name(entry, index)}.jsonl"):
                old.entry = entry
                runs.append(old)
            else:
                runs.append(Run(self.dir, index, entry))
        self.runs = runs
        if plan.get('events') and self.round_tail is None:
            self.round_tail = JsonlTail(self.dir / plan['events'])
        return True

    def _alive(self):
        """Is the training process still there?  None when unknown (finished, other host)."""
        return plan_alive(self.plan)

    def status(self) -> str:
        status = self.plan.get('status') or 'pending'
        if status == 'running' and self.live is False:
            return 'lost'
        return status

    @property
    def log_path(self):
        log = self.plan.get('log')
        return self.dir / log if log else None

    @property
    def created_ts(self):
        return parse_time(self.plan.get('created'))

    @property
    def finished_ts(self):
        return parse_time(self.plan.get('finished'))

    def run_status(self, run: 'Run') -> str:
        """The run's status under this plan: a finished plan's unfinished runs are not active."""
        return run.status(self.live, self.plan.get('status') or 'running')

    def statuses(self) -> list[str]:
        return [self.run_status(run) for run in self.runs]

    def active_index(self):
        """The run being trained (background evaluations run alongside it), else the first one evaluating."""
        statuses = self.statuses()
        for wanted in (('starting', 'training'), ACTIVE):
            for index, status in enumerate(statuses):
                if status in wanted:
                    return index
        return None

    def fraction(self, now: float) -> float:
        """Whole plan 0..1 by target steps; finished runs count as complete.  A plan without runs (a standalone
        eval-chain): its chain's runs done."""
        if not self.runs:
            chain = self.chain()
            if chain is None:
                return 0.0
            if chain['result'] is not None:
                return 1.0
            return min(1.0, (chain['progress'] or {}).get('done', 0) / chain['runs']) if chain['runs'] else 0.0
        total = done = 0.0
        for run, status in zip(self.runs, self.statuses()):
            weight = run.target_steps or 1
            total += weight
            done += weight * (1.0 if status in FINISHED else run.fraction(now, status))
        return done / total if total else 0.0

    def eta(self, now: float):
        """Rough seconds left: the current run's estimate, then the finished runs' pace for the rest; a lab run's
        families train together, so its time left is theirs (the longest); a plan without runs (an eval-chain): its
        chain's."""
        if self.plan.get('status') != 'running':
            return None
        if not self.runs:
            chain = self.chain()
            return None if chain is None else chain_eta(chain, now)
        if self.is_batch:
            return self.batch_eta(now)
        if self.plan.get('kind') == LAB_KIND:
            etas = [run.eta(now) for run, status in zip(self.runs, self.statuses()) if status == 'training']
            return max(etas) if etas and None not in etas else None
        statuses = self.statuses()
        finished = [run for run, status in zip(self.runs, statuses) if status in ('ok', 'early')
                    and run.started_ts and run.finished_ts and run.steps]
        per_step = (sum(run.finished_ts - run.started_ts for run in finished) / sum(run.steps for run in finished)
                    if finished else None)
        tails = [run.end['ts'] - run.train_end['ts'] for run in finished if run.end and run.train_end]
        after_training = sum(tails) / len(tails) if tails else 0.0
        if not any(status in ('pending', *ACTIVE) for status in statuses):
            return None                         # only the chain (no estimate) is left
        remaining = 0.0
        for run, status in zip(self.runs, statuses):
            if status == 'training':
                rate = run.rate()
                if not rate:
                    return None
                remaining += (run.target_steps - run.live_steps(now, status)) / rate + after_training
            elif status == 'evaluating':
                eta = run.eval_eta(now)
                if eta is None:
                    started = run.eval_start['ts'] if run.eval_start else now
                    eta = max(0.0, after_training - (now - started))
                remaining += eta
            elif status in ('pending', 'starting'):
                if per_step is None:
                    active = self.active_index()
                    rate = self.runs[active].rate() if active is not None else None
                    if not rate:
                        return None
                    remaining += run.target_steps / rate
                else:
                    remaining += run.target_steps * per_step
        return remaining

    @property
    def is_batch(self) -> bool:
        """An evaluation batch (``triforce eval-batch``): one evaluation per plan entry."""
        return self.plan.get('kind') == 'eval-batch'

    def batch_eta(self, now: float):
        """Seconds left in an evaluation batch: the running evaluations' own estimates, then each pending one at the
        pace (seconds per run or episode) of the finished ones of its kind.  None until there is a pace for every
        kind still to come.  Entries running side by side are counted one after another (an upper bound)."""
        pace: dict[str, list[float]] = {}
        for run, status in zip(self.runs, self.statuses()):
            seconds = run.end.get('wall_seconds') if run.end else None
            units = run.entry.get('total') or run.eval_episodes()
            if status == 'ok' and seconds and units and not run.end.get('resumed'):
                pace.setdefault(run.kind, []).append(seconds / units)
        remaining = 0.0
        for run, status in zip(self.runs, self.statuses()):
            if status == 'evaluating':
                eta = run.eval_eta(now)
                if eta is None:
                    return None
                remaining += eta
            elif status == 'pending':
                rates = pace.get(run.kind)
                if not rates or not run.entry.get('total'):
                    return None
                remaining += run.entry['total'] * sum(rates) / len(rates)
        return remaining

    def chain(self):
        """eval-chain state from round.jsonl (None when this plan has no chain)."""
        runs = self.plan.get('chain_runs') or 0
        start = result = error = progress = None
        for event in self.round_events:
            kind = event.get('event')
            if kind == 'chain_start':
                start, result, error, progress = event, None, None, None
            elif kind == 'chain_progress':
                progress = event
            elif kind == 'chain':
                result = event
            elif kind == 'error' and start is not None and str(event.get('message', '')).startswith('eval-chain'):
                error = event
        if not runs and start is None:
            return None
        if result is not None:
            status = 'ok'
        elif error is not None:
            status = 'failed'
        elif start is not None:
            status = {'running': 'running', 'lost': 'lost'}.get(self.status(), 'interrupted')
        else:
            status = 'pending' if self.plan.get('status') == 'running' else 'skipped'
        return {'status': status, 'runs': (start or {}).get('runs') or runs, 'parallel': (start or {}).get('parallel'),
                'start': start, 'result': result, 'error': error, 'progress': progress}

    def round_errors(self) -> list[dict]:
        return [event for event in self.round_events if event.get('event') == 'error']


def fmt_episode_rate(episodes: float, seconds: float) -> str:
    """Throughput in episodes (``fmt_rate``: ``12.5 ep/s``, or ``4.0 s/ep`` below one a second; '' without a
    measurement)."""
    return fmt_rate(episodes / seconds, 'ep') if episodes > 0 and seconds > 0 else ''


def chain_speed(chain: dict) -> str:
    """An eval-chain's throughput in runs a second: finished runs over the time since its start (the last progress
    event while running, the result once done)."""
    start = chain.get('start')
    end = chain.get('result') or chain.get('progress')
    if not start or not end or 'ts' not in start or 'ts' not in end:
        return ''
    done = (end.get('runs') if chain.get('result') else end.get('done')) or 0
    seconds = end['ts'] - start['ts']
    return fmt_rate(done / seconds, 'runs') if done > 0 and seconds > 0 else ''


def describe(event: dict) -> str:
    """One-line summary of an event for the Events tab."""
    kind = event.get('event')
    get = event.get
    if kind == 'progress':
        metrics = get('metrics') or {}
        parts = [f"it {get('iteration')}/{get('iterations')}", f"{fmt_steps(get('steps'))} steps"]
        if 'balanced_success_rate' in metrics:
            parts.append(f"balanced {fmt_pct(metrics['balanced_success_rate'])}")
        if 'success_rate' in metrics:
            parts.append(f"success {fmt_pct(metrics['success_rate'])}")
        clips = fmt_clips(metrics)
        if clips:
            parts.append(clips)
        if 'reward/total' in metrics:
            parts.append(f"reward {metrics['reward/total']:.1f}")
        parts += lab_facts(metrics)
        parts.append(f"{get('sps', 0):.0f} sps")
        return ' · '.join(parts)
    if kind == 'start':
        if 'target_steps' in event:
            return (f"{fmt_steps(get('target_steps'))} steps · {get('target_iterations')} it · "
                    f"parallel {get('parallel')} · {get('device')}")
        return ', '.join(get('specialists') or [])
    if kind == 'checkpoint':
        return f"it {get('iteration')} · {Path(str(get('path', ''))).name}"
    if kind == 'early_stop':
        return f"balanced success {fmt_pct(get('balanced_success_rate'))} at it {get('iteration')}"
    if kind == 'error':
        return str(get('message', ''))
    if kind == 'train_end':
        return f"{get('status')} · {fmt_steps(get('steps'))} steps · {fmt_duration(get('wall_seconds'))}"
    if kind == 'skipped':
        return str(get('reason', ''))
    if kind == 'partial_set_aside':
        return f"unfinished run kept as {get('run_dir')} ({get('train_status') or 'no summary'}); training fresh"
    if kind == 'eval_start':
        return f"{get('episodes')} {get('unit') or 'episodes'}"
    if kind == 'eval_progress':
        text = f"{get('done')}/{get('episodes')} {get('unit') or 'episodes'}"
        return text + (f" · success {fmt_pct(get('success_rate'))}" if get('success_rate') is not None else '')
    if kind == 'eval':
        text = (f"success {fmt_pct(get('success_rate'))} over {get('episodes')} episodes · "
                f"health {fmt_hearts_pair(get('health_change'), get('health_change_total'))}")
        if get('hearts_dropped') is not None:
            text += f" · hearts {fmt_drops(get('hearts_dropped'), get('hearts_taken'), get('hearts_left'))}"
        return text
    if kind in ('end', 'specialist_end'):
        prefix = f"{get('specialist')}: " if kind == 'specialist_end' else ''
        text = f"{prefix}{get('status')}"
        if get('eval_success_rate') is not None:
            text += f" · eval {fmt_pct(get('eval_success_rate'))}"
        if get('message'):
            text += f" · {get('message')}"
        return text
    if kind == 'specialist_start':
        return str(get('specialist'))
    if kind == 'chain_start':
        return f"{get('runs')} runs · {get('parallel')} parallel"
    if kind == 'chain':
        return f"{get('successes')}/{get('runs')} = {fmt_pct(get('success_rate'))}"
    if kind == 'chain_progress':
        return f"{get('done')}/{get('runs')} runs · {get('successes')} reached the end"
    if kind == 'entry_start':
        return f"{get('name')} ({get('kind')})"
    if kind == 'entry_end':
        rate = get('chain_arrival_rate', get('chain_success_rate', get('eval_success_rate')))
        return f"{get('name')}: {get('status')}" + (f" · {fmt_pct(rate)}" if rate is not None else '')
    return ''


def read_tail(path: Path, limit: int = 192 * 1024) -> str:
    """Last ``limit`` bytes of a console log, without ANSI codes and carriage-return overdraws."""
    try:
        with open(path, 'rb') as file:
            file.seek(0, os.SEEK_END)
            size = file.tell()
            file.seek(max(0, size - limit))
            data = file.read()
    except OSError:
        return ''
    text = data.decode('utf-8', errors='replace')
    if size > limit:
        text = text.split('\n', 1)[-1]
    lines = [ANSI.sub('', line).rsplit('\r', 1)[-1] for line in text.split('\n')]
    return '\n'.join(lines).rstrip('\n')


def log_dir_key(path: Path) -> tuple:
    """Sort key of a log folder ``<yymmdd>_<NNN>_<what>``: day, then NNN as a number (``_1000_`` follows
    ``_999_``), then the name; other names sort by name before every numbered folder of the same day."""
    day, _, rest = path.name.partition('_')
    number = rest.partition('_')[0]
    return (day, int(number) if number.isdigit() else -1, path.name)


def find_log_dirs(root: Path) -> list[Path]:
    """Log folders under root, newest first (``log_dir_key``)."""
    try:
        return sorted((path for path in root.iterdir() if (path / PLAN_FILE).is_file()), key=log_dir_key,
                      reverse=True)
    except OSError:
        return []


def read_plan(log_dir: Path) -> dict | None:
    """A folder's plan (``training.json``; {} when it is not an object), None when it can't be read."""
    try:
        data = json.loads((log_dir / PLAN_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else {}


def known(*values):
    """The first value that is not None (None if all are)."""
    return next((value for value in values if value is not None), None)


def plan_ended(plan: dict) -> float | None:
    """When a plan ended (Unix seconds): its ``finished`` stamp, else (its process gone without one) its last
    rewrite, else its creation."""
    return known(parse_time(plan.get('finished')), parse_time(plan.get('updated')), parse_time(plan.get('created')))


def checkout_label(plan: dict) -> str:
    """Where a plan's code runs: 'triforce-clips · clips' (the checkout's directory and branch), '' when the plan
    doesn't say (older logs)."""
    if not plan.get('checkout'):
        return ''
    name = Path(plan['checkout']).name
    return f"{name} · {plan['branch']}" if plan.get('branch') else name


class LiveScanner:
    """Which log folders have a live training; re-reads only the plans that changed."""

    def __init__(self):
        self._plans: dict[Path, tuple[tuple, dict]] = {}

    def live(self, dirs: list[Path]) -> list[Path]:
        """The live ones among ``dirs``, in the same order.  An unreadable plan counts as not live."""
        result = []
        for log_dir in dirs:
            try:
                stat = (log_dir / PLAN_FILE).stat()
            except OSError:
                continue
            signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            cached = self._plans.get(log_dir)
            if cached is None or cached[0] != signature:
                plan = read_plan(log_dir)
                if plan is None:
                    continue
                cached = self._plans[log_dir] = (signature, plan)
            if plan_is_live(cached[1]):
                result.append(log_dir)
        return result

    def plan(self, log_dir: Path) -> dict:
        """The folder's plan (cached as ``live`` reads them; {} when unreadable)."""
        cached = self._plans.get(log_dir)
        if cached is None:
            self.live([log_dir])
            cached = self._plans.get(log_dir)
        return cached[1] if cached else {}


# ---------------------------------------------------------------------------------------------------- the job queue
# [currently running] lists the jobs of the machine's job queue (``triforce.jobqueue``), read from its database: the
# window and the web view list them alike (``queue_listing``) and draw each one's card alike (``job_view``).

RECENT_SECONDS = 3600          # ended jobs stay in [currently running] (under 'finished') this long, then leave


def read_queue(now: float, recent: float = RECENT_SECONDS,
               plan_versions: tuple[str, ...] | None = None) -> tuple[list[dict], dict, dict | None]:
    """The queue's jobs that are running or queued, or ended in the last ``recent`` seconds (rows of
    ``jobqueue.read_jobs``), those whose wrapper is gone marked dead first (``jobqueue.sweep``, as ``triforce job
    list`` does), each waiting one with what it waits for (``'waits'``, ``jobqueue.Survey.annotate``: "waits for a
    place in regular (2 of 2 running); spare is closed: load 22.4 above 15", "waits for a training slot (2 of 2
    trainings running: ...)", "waits for #8401 (running) to end (--after)") and its short form (``'hold'``: training
    slot, after #8401, load, suite slot; None for a place), which its state line ends with (``jobqueue.tags``); the
    queues by name from the configuration in force ({'summary': "express 1/1 · regular 2/2 · ... · trainings 2/2 ·
    full suites 0/1", 'warning': why the queues' file is
    ignored, or ''}, ``jobqueue.survey``); and, given ``plan_versions`` (the closed plans the Run plan tab's picker
    asks for beside the active ones), the run plan's document (``runplan.document``; docs/run-plan.md §3: the
    plans loaded from ``plan.db`` first, their linked jobs' rows read in this same queue transaction and kept apart
    from the jobs listed, so an old linked job never shows under 'finished'.  Never raised: an unreadable
    ``plan.db`` gives ``runplan.error_document``, an unreadable queue a document whose jobs say "queue
    unreadable"), else None.  ([], {}, ...) while the queue can't be read."""
    con = plans = document = None
    if plan_versions is not None:
        try:
            con = runplan.open_readonly()
            plans = runplan.load_shown(con, versions=plan_versions)
        except (runplan.Unavailable, OSError, sqlite3.Error) as error:
            document = runplan.error_document(str(error), now)
    wanted = plan_versions is not None and document is None
    jobs, queues, rows = [], {}, None
    try:
        qcon = jobqueue.connect()
    except (OSError, sqlite3.Error):
        qcon = None
    if qcon is not None:
        try:
            with jobqueue.transaction(qcon):
                jobqueue.sweep(qcon, jobqueue.queue_dir(), now)
                jobs = jobqueue.read_jobs(qcon, "status IN ('queued', 'running') OR finished_ts >= ?", (now - recent,))
                state = jobqueue.survey(qcon, jobqueue.queue_dir(), now, jobs)    # each waiting one's waits, hold
                if wanted:
                    rows = runplan.read_linked_rows(qcon, runplan.linked_job_ids(plans))
            queues = {'summary': state.summary(), 'warning': state.config.warning() or ''}
        except (OSError, sqlite3.Error):
            jobs, queues, rows = [], {}, None
        finally:
            qcon.close()
    if wanted:
        try:
            document = runplan.document(con, plans, rows, now)
        except (OSError, sqlite3.Error) as error:
            document = runplan.error_document(f"plan.db could not be read: {error}", now)
    if con is not None:
        con.close()
    return jobs, queues, document


def queues_html(queues: dict) -> str:
    """The window's queues line (``read_queue``'s): ``QUEUES  express 1/1 · regular 2/2 · spare 0/1 closed: load
    22.4 above 15 · tools 1/2`` in the muted colour and, while the queues' file is ignored, why, in the warning
    colour under it; '' without a queue."""
    if not queues.get('summary'):
        return ''
    text = f"<span style='color:{C.muted.name()}'><b>QUEUES</b>&nbsp;&nbsp;{html.escape(queues['summary'])}</span>"
    if queues.get('warning'):
        text += f"<br><span style='color:{C.warn.name()}; font-weight:700'>{html.escape(queues['warning'])}</span>"
    return text


def queue_listing(jobs: list[dict], now: float) -> tuple[list[tuple[dict, int | None]], list[dict]]:
    """[currently running]'s jobs: (the live ones, each with its place in line: the running ones (no place), the one
    that began to run last first, then the queued ones, each lane's in the order they will start (``jobqueue.line``)
    with their place in it (``jobqueue.numbered``: none for a job held by its ``--after`` jobs or a slot, which those
    behind it may pass); the ended ones, the one that ended last first)."""
    running = sorted((job for job in jobs if job.get('status') == 'running'),
                     key=lambda job: (-(job.get('admitted_ts') or 0.0), -job['id']))
    live = [(job, None) for job in running]
    for lane in (jobqueue.JOBS_LANE, jobqueue.TOOLS_LANE):
        live += jobqueue.numbered(jobqueue.line(jobs, lane, now))
    ended = sorted((job for job in jobs if job.get('status') in jobqueue.ENDED),
                   key=lambda job: (-(job.get('finished_ts') or 0.0), -job['id']))
    return live, ended


def job_key(job: dict) -> str:
    """The key of a queue job's view in [currently running] (a log folder's is its path)."""
    return f"job #{job['id']}"


def job_folder(job: dict) -> Path | None:
    """A job's log folder when it holds its plan (``jobs.record_plan`` put it in the job's row), else None: the job
    is drawn from its row alone."""
    folder = job.get('log_dir')
    return Path(folder) if folder and (Path(folder) / PLAN_FILE).is_file() else None


def job_color(job: dict, now: float) -> QColor:
    """A job's state colour: running, queued (purple), overrun (the warning colour), or how it ended."""
    if jobqueue.overrun(job, now):
        return C.warn
    return STATUS.get(job.get('status'), (C.muted, ''))[0]


COUNTER_STALE = 300.0          # a counter not reported this long is not drawn over its job's plan (its rows show it)


def fmt_amount(value) -> str:
    """A counter's amount: ``133``, ``2.5``, ``41.0k`` (``fmt_steps`` from 10,000 on)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    return fmt_steps(value) if abs(value) >= 10_000 else f"{value:g}"


SINGULAR = {'batches': 'batch', 'series': 'series', 'status': 'status', 'statuses': 'status', 'passes': 'pass',
            'classes': 'class', 'processes': 'process', 'boxes': 'box', 'analyses': 'analysis', 'entries': 'entry',
            'replies': 'reply'}


def singular(unit: str) -> str:
    """A unit's singular, for a time per one (``s/test``): its last word without a final ``s`` (``rust tests`` ->
    ``rust test``), a few by ``SINGULAR``; a unit already singular (``ep``, ``test``, ``process``) as it is."""
    head, _, last = unit.rpartition(' ')
    if last in SINGULAR:
        last = SINGULAR[last]
    elif last.endswith('s') and not last.endswith('ss') and len(last) > 1:
        last = last[:-1]
    return f"{head} {last}" if head else last


def fmt_rate(rate, unit: str) -> str:
    """A rate a second as a number of 1 or more (the owner, Nov 25: "make all ratio above one [...] we might have
    3.2 sec/test or 4.5 tests/sec, but never 0.23 tests/sec"): ``2 runs/s``, ``45.2 steps/s``, ``1,234 steps/s`` at
    one a second or more; below it the time one takes, ``4.0 s/test`` (``singular``), ``2.5 min/chain`` past 90 s,
    ``1.6 h/chain`` past 90 minutes.  '' without a rate (0 or None).  Every rate the GUI prints for a job's counter,
    a chain's runs and an evaluation's episodes is this; a training's steps a second stay ``sps`` (``jobspeed``)."""
    if not rate or rate <= 0:
        return ''
    if rate >= 1:
        return f"{rate:,.0f} {unit}/s" if rate >= 100 else f"{rate:.3g} {unit}/s"
    seconds = 1 / rate
    per = f"/{singular(unit)}" if unit else ' each'
    if seconds < 90:
        return f"{seconds:.1f} s{per}"
    if seconds < 90 * 60:
        return f"{seconds / 60:.1f} min{per}"
    return f"{seconds / 3600:.1f} h{per}"


def job_counters(job: dict, now: float, has_plan: bool = False) -> list[dict]:
    """The counters a job's card draws (``jobs.progress``, one per name), each {'name', 'label' (its name where it
    says more than its unit, else ''), 'done', 'total' (None: no end known), 'unit', 'rate' (a second, None before
    one is measured), 'fraction' (None without a total), 'left' (seconds at its rate, None when unknown), 'numbers'
    ('133 / 250 runs'), 'speed' ('0.78 runs/s'), 'time' ('~2m left'; without a total the time run against the job's
    estimate)}.  A job whose log folder's plan is drawn under it (``has_plan``) leaves out what its plan's rows
    show: the counters done, those of a job that ended and those not reported for ``COUNTER_STALE`` seconds (a
    training that stopped early)."""
    running = job.get('status') == 'running'
    elapsed = now - (job.get('admitted_ts') or now)
    estimate = '' if job.get('estimate') is None else f" of ~{jobqueue.short(job['estimate'])}"
    counters = []
    for name, report in (job.get('progress') or {}).items():
        done, total, unit = report.get('done') or 0, report.get('total') or None, report.get('unit') or ''
        rate = report.get('rate') or None
        complete = total is not None and done >= total
        if has_plan and (complete or not running or now - (report.get('ts') or now) > COUNTER_STALE):
            continue
        left = jobqueue.counter_left(report)
        timing = (f"~{jobqueue.short(left)} left" if left is not None else '') if total is not None else (
            f"{jobqueue.short(elapsed)}{estimate}" if running else '')
        counters.append({'name': name, 'label': name if name != unit else '', 'done': done, 'total': total,
                         'unit': unit, 'rate': rate, 'fraction': None if total is None else min(1.0, done / total),
                         'left': left, 'speed': fmt_rate(rate, unit), 'time': timing,
                         'numbers': (f"{fmt_amount(done)} / {fmt_amount(total)} {unit}" if total is not None
                                     else f"{fmt_amount(done)} {unit}").strip()})
    return counters


def job_speed(job: dict) -> list[tuple[str, QColor]]:
    """A running training's steps a second, one line under its counters (``jobspeed``, round40.md "Steps a second on
    record"): ``jobspeed.speed_line`` (its mean, last iteration, rollout, shape, normal and state), and while its
    mark is SLOW also ``jobspeed.slow_line`` (how far below, since when, what runs beside it) in the warning colour;
    [] for a job that is not running or reports no speed."""
    line = jobspeed.speed_line(job) if job.get('status') == 'running' else None
    if line is None:
        return []
    slow = jobspeed.slow_line(None, job)
    return [(line, C.muted)] + ([(slow, C.warn)] if slow else [])


# Each running job's CPU and load (``triforce.jobload``: sampled by this process alone every ``jobload.INTERVAL``
# seconds from the job's cgroup and /proc; a job is never asked anything).  On its card's first line at the right,
# the first thing cut when the card is narrow (the owner, Nov 25: "if the card shrinks too small I want the cpu and
# load average clipped, not anything else on the card currently").
LOAD_MEANINGS = (
    "CPU: the cores the job's processes use now (its systemd unit's cgroup, cpu.stat usage_usec between two "
    "samples), and that as a share of the machine's threads.",
    "load: what the job adds to the load average: its threads that are runnable (running or waiting for a CPU, "
    "state R), smoothed over a minute as the kernel smooths its own 1-minute load average.",
    "waiting: the share of the last 10 seconds in which some of its threads were ready to run and got no CPU "
    "(its cgroup's cpu.pressure, some avg10): a starved job, which its cores alone do not show.")
LOAD_TIP = '\n'.join(LOAD_MEANINGS) + f"\nSampled every {jobload.INTERVAL:g} s by the GUI alone."
ASIDE_GAP = 16      # the least room between a card's first line and its load text


def job_load(job: dict, loads) -> dict | None:
    """A job's CPU and load as its card shows them at its first line's right (``jobload.JobLoads``' last sample):
    {'variants': the texts longest first, each one part less, cut in that order when the card is narrow (the
    waiting share, then the load, then the CPU's share of the machine, then everything), 'tip'}.  A running job:
    ``CPU 13.4 cores (67%) · load 21.8 · waiting 38%`` (CPU once two samples are in; waiting where its cgroup has
    ``cpu.pressure``); an ended one whose cgroup's last sample came at its end: ``CPU time 2h14m · mean 8.3 cores``;
    None for a queued job or one never sampled."""
    sample = loads.get(job.get('id')) if loads is not None else None
    if sample is None:
        return None
    status = job.get('status')
    if status == 'running':
        cores = '' if sample.cores is None else f"CPU {sample.cores:.1f} cores"
        share = '' if sample.cores is None else f"{cores} ({sample.cores / loads.threads:.0%})"
        load = f"load {sample.load:.1f}"
        waiting = '' if sample.waiting is None else f"waiting {sample.waiting:.0f}%"
        variants = [' · '.join(part for part in parts if part)
                    for parts in ((share, load, waiting), (share, load), (share,), (cores,))]
    elif status in jobqueue.ENDED:
        total = jobload.final(sample, job)
        if total is None:
            return None
        variants = [f"CPU time {jobqueue.short(total[0])} · mean {total[1]:.1f} cores",
                    f"CPU time {jobqueue.short(total[0])}"]
    else:
        return None
    variants = [text for text in dict.fromkeys(variants) if text]
    return {'variants': variants, 'tip': LOAD_TIP} if variants else None


def loads_line(summary) -> dict | None:
    """The line over the list beside the queues' (``jobload.Summary``): {'jobs': ``jobs: 18.7 cores · load 63.7``,
    'machine': ``machine: 20.0 of 20 cores · load 63.8``, 'outside': ``outside the queue: 1.3 cores · load 0.2``
    (and, while more than ``jobload.OUTSIDE_CORES`` cores have been busy outside the queue for
    ``jobload.OUTSIDE_SECONDS``: for how long and the busiest process there), 'warn' (that), 'top' (the busiest
    process outside the queue while it is looked for, else '')}; None before a sample."""
    if summary is None:
        return None
    number = lambda value, fmt: '–' if value is None else format(value, fmt)   # noqa: E731
    jobs = f"jobs: {summary.jobs_cores:.1f} cores · load {summary.jobs_load:.1f}"
    machine = (f"machine: {number(summary.machine_cores, '.1f')} of {summary.threads} cores · "
               f"load {number(summary.machine_load, '.1f')}")
    outside = (f"outside the queue: {number(summary.outside_cores, '.1f')} cores · "
               f"load {number(summary.outside_load, '.1f')}")
    if summary.warn:
        outside += f" for {jobqueue.short(time.time() - summary.outside_since)}"
        if summary.top:
            outside += f" · top {summary.top}"
    return {'jobs': jobs, 'machine': machine, 'outside': outside, 'warn': summary.warn, 'top': summary.top}


def loads_html(line: dict | None) -> str:
    """The window's load line (``loads_line``): ``LOAD  jobs: ... · machine: ... · outside the queue: ...`` in the
    muted colour, what is outside the queue in the warning colour while it warns; '' before a sample."""
    if not line:
        return ''
    outside = html.escape(line['outside'])
    if line['warn']:
        outside = f"<span style='color:{C.warn.name()}; font-weight:700'>{outside}</span>"
    return (f"<span style='color:{C.muted.name()}'><b>LOAD</b>&nbsp;&nbsp;{html.escape(line['jobs'])}"
            f"&nbsp;&nbsp;·&nbsp;&nbsp;{html.escape(line['machine'])}&nbsp;&nbsp;·&nbsp;&nbsp;{outside}</span>")


def loads_tip(line: dict | None) -> str:
    """The load line's tooltip: what the numbers are, and the busiest process outside the queue while known."""
    if not line:
        return ''
    return ('jobs: the running jobs\' CPU and load summed (each job\'s, as its card shows it); machine: its busy '
            'cores (/proc/stat) and its 1-minute load average; outside the queue: what is left.'
            + (f"\nBusiest outside the queue: {line['top']}" if line['top'] else ''))


def job_view(job: dict, now: float, place: int | None = None, has_plan: bool = False, loads=None) -> dict:
    """A job's card, as the window draws it with its widgets (``JobCard``) and the web view with its elements (the
    ASCII bar is ``triforce job list``'s alone): 'headline' (agent, task, sub-task), 'description', 'state'
    (``jobqueue.tags`` without the running step, which the steps' list shows) in 'color' (``job_color``),
    'counters' (``job_counters``), 'speed' (``job_speed``: [(line, colour)] under the counters), 'steps' (a build's
    and a test's: [{'name', 'status'}], status pending, running, completed or failed), 'note' (a running job that
    reports nothing and has no plan: 'no progress reported' and its time against its estimate; a waiting job: what
    it waits for, ``read_queue``'s 'waits'), 'flags' (``jobs.flag``: [{'level', 'code', 'text', 'color'}], red ones
    in the bad colour, notes in the in-between one), 'command' (its verb and kind, where it runs, its command) and
    'load' (``job_load`` from ``loads``, a ``jobload.JobLoads``: its CPU and load at its first line's right)."""
    steps = [{'name': str(step.get('name') or '?'), 'status': str(step.get('status') or 'pending')}
             for step in job.get('steps') or []]
    note = (job.get('waits') or '') if job.get('status') == 'queued' else ''
    if job.get('status') == 'running' and not job.get('progress') and not steps and not has_plan:
        estimate = '' if job.get('estimate') is None else f" of ~{jobqueue.short(job['estimate'])}"
        note = f"no progress reported · {jobqueue.short(now - (job.get('admitted_ts') or now))}{estimate}"
    flags = [{'level': flag.get('level'), 'code': flag.get('code'), 'text': flag.get('text'),
              'color': (C.bad if flag.get('level') == 'red' else C.warn)}
             for flag in job.get('flags') or []]
    return {'headline': jobqueue.headline(job), 'description': job.get('description') or '',
            'state': jobqueue.tags({**job, 'steps': None}, now, place), 'color': job_color(job, now),
            'counters': job_counters(job, now, has_plan), 'speed': job_speed(job), 'steps': steps, 'note': note,
            'flags': flags, 'command': job_command(job), 'load': job_load(job, loads)}


def job_command(job: dict) -> str:
    """What a job is, where it runs, its command: ``run batch  r40-fresh  .venv/bin/triforce eval-batch ...``."""
    where = job.get('branch') or Path(job.get('checkout') or job.get('cwd') or '?').name
    what = ' '.join(dict.fromkeys(part for part in (job.get('verb'), job.get('kind')) if part))
    return f"{what}  {where}  {' '.join(job.get('command') or [])}".strip()


MOVE_UP, MOVE_BACK = 'Move to the top of its line', 'Back to its own place'


def job_moves(job: dict | None) -> list[tuple[str, bool | None]]:
    """What the right click on a job offers (the owner, Nov 23: "a right click in the gui that goosed something to the
    top of the fast or slow queue"): for a waiting job [(MOVE_UP, False)], and once it was moved also (MOVE_BACK,
    True); for any other job nothing (a running or ended job keeps its place)."""
    if job is None or job.get('status') != 'queued':
        return []
    return [(MOVE_UP, False)] + ([(MOVE_BACK, True)] if job.get('top_ts') is not None else [])


def move_job(job_id: int, undo: bool = False) -> dict:
    """The menu's action: ``jobqueue.move_to_top`` on the machine's queue, the same function ``triforce job top``
    calls (``jobqueue.MoveError`` for a job that isn't waiting any more)."""
    con = jobqueue.connect()
    try:
        return jobqueue.move_to_top(con, job_id, undo=undo)
    finally:
        con.close()


def job_sections(view: dict) -> list:
    """The detail pane's sections of a job without a log folder (``job_view``): its counters as bars, its speed (a
    running training's, ``job_speed``), its steps, then who, what and where."""
    sections = []
    if view['counters']:
        sections.append(('bars', 'Progress', [
            (counter['label'] or counter['unit'], counter['fraction'],
             ' · '.join(part for part in (counter['numbers'], counter['speed'], counter['time']) if part),
             view['color']) for counter in view['counters']]))
    if view['speed']:
        sections.append(('text', 'Speed', view['speed']))
    if view['steps']:
        sections.append(('text', 'Steps', [(f"{step['name']}: {STATUS[step['status']][1]}", STATUS[step['status']][0])
                                           for step in view['steps'] if step['status'] in STATUS]))
    if view['flags']:
        sections.append(('text', 'Flags', [(line, flag['color']) for flag in view['flags']
                                           for line in flag_lines(flag)]))
    lines = [(view['headline'], C.text), (view['description'], C.muted), (view['state'], view['color']),
             (view['note'], C.muted), (view['command'], C.faint)]
    sections.append(('text', 'Job', [(text, color) for text, color in lines if text]))
    return sections


def flag_lines(flag: dict) -> list[str]:
    """A flag as a card shows it: its badge (``RED FLAG <code>`` / ``note <code>``), then its sentence."""
    return [f"{'⚑ RED FLAG' if flag['level'] == 'red' else '● note'} {flag['code']}", flag['text']]


# ---------------------------------------------------------------------------------------------------- presentation
# What the window's header, rows, chain card and detail tabs say, without Qt widgets: the web view shows the same.

def plan_meta(model: Training, now: float) -> list[str]:
    """A plan's timing line: start, elapsed, host and pid, budget, evaluations, nice."""
    created, finished = model.created_ts, model.finished_ts
    elapsed = ((finished or now) - created) if created else None
    meta = [f"started {fmt_clock(created)}", f"elapsed {fmt_duration(elapsed)}"]
    if model.plan.get('host'):
        meta.append(f"{model.plan['host']} · pid {model.plan.get('pid')}")
    if model.plan.get('steps_budget'):
        meta.append(f"{fmt_steps(model.plan['steps_budget'])} steps each")
    if model.is_batch:
        meta.append(f"{len(model.runs)} evaluations")
    nice = plan_nice(model.plan)
    if nice is not None:
        meta.append(f"nice {nice}")
    return meta


def plan_counts(model: Training, statuses: list[str]) -> list[str]:
    """A plan's run counts: '3 / 10 done', the unhappy endings, the run going on now."""
    counts = {}
    for status in statuses:
        counts[status] = counts.get(status, 0) + 1
    done = sum(counts.get(s, 0) for s in FINISHED)
    summary = [f"{done} / {len(statuses)} done"] if statuses else []
    for key in ('early', 'failed', 'interrupted', 'lost'):
        if counts.get(key):
            summary.append(f"{counts[key]} {STATUS[key][1]}")
    active = model.active_index()
    if active is not None:
        summary.append(f"now: {model.runs[active].name}")
    return summary


def job_timing(job: dict, now: float) -> str:
    """A job's place and time against its estimate, the rest of its state line (the pill says the state):
    ``regular · 26m of ~18m``, ``~40m · waited 12m`` (queued), ``after 10m of ~10m · exit 1`` (ended)."""
    estimate = job.get('estimate')
    tilde = '' if estimate is None else f" of ~{jobqueue.short(estimate)}"
    status = job.get('status')
    if status == 'running':
        where = (job.get('place') or '').rsplit('-', 1)[0] or job.get('lane') or ''
        return f"{where} · {jobqueue.short(now - (job.get('admitted_ts') or now))}{tilde}"
    if status == 'queued':
        size = '' if estimate is None else f"~{jobqueue.short(estimate)} · "
        hold = f" · waits: {job['hold']}" if job.get('hold') else ''
        moved = f" · {jobqueue.MOVED_MARK}" if job.get('top_ts') is not None else ''
        return f"{size}waited {jobqueue.short(now - (job.get('queued_ts') or now))}{hold}{moved}"
    ran = (None if job.get('admitted_ts') is None or job.get('finished_ts') is None
           else job['finished_ts'] - job['admitted_ts'])
    code = '' if job.get('exit_code') in (None, 0) else f" · exit {job['exit_code']}"
    return f"after {jobqueue.short(ran)}{tilde}{code}" + (f" · {job['result']}" if job.get('result') else '')


def job_box(job: dict, model: Training, now: float, place: int | None = None, loads=None) -> dict:
    """The one box of a job that has a plan (the owner, Nov 23: the job's card and its plan's header were two boxes
    saying the same things "all over the place"), as the window's ``Header`` and the web view draw it:
    'headline' (the job's ``Agent: A   Task: T   Sub-task: S``; the plan's combined name is gone), 'pills' ([(text,
    colour)]: the job's state, QUEUED #n while it waits; the plan's kind; its checkout and branch), 'description',
    'facts' ([(text, colour)], one line, nothing said twice: the place and time against the estimate (``job_timing``),
    OVERRUN in the warning colour, then the plan's start, host and pid, budget, evaluations and nice
    (``plan_meta`` without its elapsed time, which the first fact says), then the time left where known), 'bar'
    (whether the plan's overall bar is drawn: only for a plan of several runs, where it says what no row does, the
    whole plan's share done and its counts; a training's, an evaluation's or a chain's one row or chain card says it
    all) and 'command' (faint, once), 'flags' ([(line, colour)], one a ``jobs.flag``: red ones in the bad colour,
    notes in the in-between one) and 'counters' (``job_counters``: only those with a name of their own that are
    still going, a step of the job that no row of its plan shows: the 250 test's ``bomb metrics`` over its replays
    once its runs are done; the owner, Nov 24: the job read RUNNING for ten minutes under a finished chain with
    nothing saying what it was doing.  A counter named for its unit, ``runs`` or ``steps``, is the plan's rows'
    progress and is not drawn twice), then 'speed' (``job_speed``: [(line, colour)], a running training's steps a
    second under the counters, SLOW in the warning colour), and 'load' (``job_load``: its CPU and load at the right
    of its first line, the first thing cut when the box is narrow)."""
    status = job.get('status')
    color = job_color(job, now)
    state = (f"QUEUED #{place}" if place else 'QUEUED') if status == 'queued' else (
        STATUS.get(status, (C.muted, status or '?'))[1].upper())
    pills = [(state, color), (str(model.plan.get('kind') or ''), C.muted), (checkout_label(model.plan), C.faint)]
    facts = [(job_timing(job, now), C.muted)]
    if jobqueue.overrun(job, now):
        facts.append(('OVERRUN', C.warn))
    facts += [(text, C.muted) for text in plan_meta(model, now) if not text.startswith('elapsed ')]
    eta = model.eta(now)
    if eta is not None:
        facts.append((f"≈ {fmt_duration(eta)} left", C.text))
    flags = [(' — '.join(flag_lines(flag)), C.bad if flag.get('level') == 'red' else C.warn)
             for flag in job.get('flags') or []]
    counters = [counter for counter in job_counters(job, now, has_plan=True) if counter['label']]
    return {'headline': jobqueue.headline(job), 'pills': [(text, pill) for text, pill in pills if text],
            'description': job.get('description') or '', 'facts': facts, 'flags': flags, 'bar': len(model.runs) > 1,
            'counters': counters, 'speed': job_speed(job), 'command': job_command(job), 'load': job_load(job, loads)}


def row_fraction(run: Run, status: str, now: float) -> float:
    """A run row's bar fill: training progress, or episodes evaluated while evaluating."""
    if status == 'evaluating':
        done, total = run.eval_done()
        return done / total if total else 0.0
    return run.fraction(now, status)


def row_bar_label(run: Run, status: str, shown: float) -> str:
    """The text on a run row's bar (``shown``: the fill drawn)."""
    if status == 'evaluating':
        done, total = run.eval_done()
        if run.kind == 'report':
            return 'report'
        noun = {'runs': 'runs', 'episodes': 'eval'}.get(run.unit, '')
        return f'{noun} {done}/{total}'.strip() if total else 'evaluating'
    if status == 'starting':
        return 'starting'
    return f'{shown:.0%}' if status != 'pending' else ''


def row_numbers(run: Run, status: str) -> str:
    """Steps of a training run; runs or episodes of an evaluation (a batch entry, or a standalone evaluation's
    run without a step target; done / total while it runs)."""
    if not run.kind and (run.target_steps or (run.eval_start is None and run.eval is None)):
        return f"{fmt_steps(run.steps)} / {fmt_steps(run.target_steps)}"
    if run.kind == 'report':
        return 'report'
    unit = run.unit
    done, total = run.eval_done()
    if status == 'evaluating':
        return f"{done} / {total} {unit}"
    total = run.eval_episodes() or total
    return f"{total} {unit}" if total else unit


def row_phase(run: Run, status: str, now: float) -> str:
    """A run row's second line: what it is doing (or how it ended)."""
    iters = f"it {run.iteration}/{run.target_iterations}" if run.target_iterations else f"it {run.iteration}"
    started = run.started_ts
    duration = ((run.finished_ts or now) - started) if started else None
    if run.kind and status != 'pending':
        return batch_phase(run, status, duration)
    if status == 'pending':
        return 'waiting'
    if status == 'starting':
        return f"starting · {fmt_duration(duration)}"
    if status == 'training':
        facts = lab_facts(run.progress[-1].get('metrics') or {}) if run.progress else []
        return ' · '.join(['training', iters, *facts])
    if status == 'evaluating':
        done, total = run.eval_done()
        since = now - run.eval_start['ts'] if run.eval_start else None
        if not total:
            return 'eval starting'
        noun = 'eval ' if run.unit == 'episodes' else ''
        return f"{noun}{done}/{total} {run.unit} · {fmt_duration(since)}"
    if status == 'ok':
        return f"done · {iters} · {fmt_duration(duration)}"
    if status == 'early':
        stop = run.early_stop or {}
        return f"early stop at it {stop.get('iteration', run.iteration)} · {fmt_duration(duration)}"
    if status == 'lost':
        return f"process gone · {iters}"
    message = run.message()
    return f"{(run.end or run.entry).get('status', status)}: {message}" if message else f"{status} · {iters}"


def row_rate(run: Run, status: str, now: float) -> str:
    """A run row's speed line: steps/second and time left, or the evaluation's success so far."""
    sps = run.sps()
    if status == 'training':
        eta = run.eta(now)
        parts = [f"{sps:,.0f} sps" if sps else '', f"{fmt_duration(eta)} left" if eta is not None else '']
        return ' · '.join(part for part in parts if part)
    if status == 'evaluating' and running_rate(run) is not None:
        eta = run.eval_eta(now)
        parts = [f"success {fmt_pct(running_rate(run))}", f"{fmt_duration(eta)} left" if eta is not None else '']
        return ' · '.join(part for part in parts if part)
    if run.kind:
        return batch_headline(run, compact=True) if status in FINISHED else ''
    if status in FINISHED and sps:
        return f"{sps:,.0f} sps"
    return ''


def batch_phase(run: Run, status: str, duration) -> str:
    """The second line of an evaluation batch's entry (it has no training iterations)."""
    if status == 'evaluating':
        done, total = run.eval_done()
        if run.kind == 'report':
            return f"report · {fmt_duration(duration)}"
        if not total or (run.chain_start is None and run.eval_start is None):
            return f"starting · {fmt_duration(duration)}"
        unit = run.unit
        return f"{'chain' if run.kind == 'chain' else 'eval'} {done}/{total} {unit} · {fmt_duration(duration)}"
    wall = (run.end or {}).get('wall_seconds') or run.entry.get('wall_seconds') or duration
    if status == 'ok':
        resumed = (run.end or {}).get('resumed') or run.entry.get('resumed')
        return 'done earlier (resumed)' if resumed else f"done · {fmt_duration(wall)}"
    if status == 'lost':
        return 'process gone'
    message = run.message()
    return f"{status}: {message}" if message else status


def success_key(run: Run) -> str:
    """The success metric a run row's sparkline draws: balanced once it has two points, else the raw rate."""
    return 'balanced_success_rate' if len(run.series('balanced_success_rate')) >= 2 else 'success_rate'


def row_badge(run: Run, status: str):
    """What a run row shows after its sparkline: ('pill', text, color) for an evaluation's rate (final, or '~' while
    it runs); ('parts', [(text, color)], total) for a training run's latest success and hearts change (exit -
    entry; ``total`` adds the hearts picked up at full health, None in older logs); None before either."""
    evaluation = run.eval_rate()
    what = run.eval_rate_label()
    running = running_rate(run)
    if evaluation is None and status == 'evaluating' and running is not None:
        return 'pill', f"{what} ~{fmt_pct(running)}", rate_color(running)
    if evaluation is not None:
        return 'pill', f"{what} {fmt_pct(evaluation)}", rate_color(evaluation)
    points = run.series(success_key(run))
    if not points:
        return None
    real, total = run.last('health_change'), run.last('health_change_total')
    parts = [(fmt_pct(points[-1][1]), rate_color(points[-1][1]))]
    if real is not None:
        parts.append((f"{real:+.1f}♥", C.muted))
    return 'parts', parts, (f"total {total:+.1f}♥" if real is not None and total is not None else None)


def chain_caption(chain: dict, now: float) -> tuple[str, list[str]]:
    """An eval-chain card's second line (its run count) and third (elapsed time, runs a second, time left)."""
    status = chain['status']
    runs = chain['runs']
    sub = f"{runs} runs" + (f" · {chain['parallel']} parallel" if chain['parallel'] else '')
    start = (chain['progress'] or {}).get('from_step')
    if start:                                   # where it starts: the bar's label says only where runs got to
        sub += f" · from step {start}"
    timing = []
    if status == 'running' and chain['start']:
        timing.append(fmt_duration(now - chain['start']['ts']))
    elif status in ('pending', 'skipped'):
        sub = STATUS[status][1] + f" · {runs} runs"
    speed = chain_speed(chain)
    if speed:
        timing.append(speed)
    eta = chain_eta(chain, now)
    if eta is not None:
        timing.append(f"~{fmt_duration(eta)} left")
    return sub, timing


def win_words(progress: dict | None, start_too: bool = True) -> str:
    """What a chain's successes are, by the stretch of the route it plays (``runner.ChainTally``'s from_step, to_step
    and route_steps): only a chain from the route's first step to its end wins the game; any other reaches the
    step it stops at (the owner, Nov 23: a Dungeon 3 segment's "won" read as games won).  ``start_too``: with the
    step it starts from ('reached step 24 from step 6', the detail pane's); else without it (a bar's label: the
    chain card's caption says where it starts)."""
    start, end, steps = ((progress or {}).get(key) for key in ('from_step', 'to_step', 'route_steps'))
    if start is None or end is None or not steps:
        return 'reached the end'
    if end >= steps:
        return 'won the game' if start == 0 else ('finished the game' + (f' from step {start}' if start_too else ''))
    return f'reached step {end}' + (f' from step {start}' if start_too else '')


def chain_outcomes(runs: int, progress: dict | None, result: dict | None) -> dict | None:
    """A chain's runs by how they ended so far, from its latest ``chain_progress`` (``progress``; since the r40 GUI
    work it carries ``runner.ChainTally``'s deaths, stucks and errors) or, for an older stream, its successes alone
    (the summary's once it ended): {'total', 'done', 'wins', 'stucks', 'deaths', 'errors', 'other' (the runs that
    did not win, of a stream without the tally), 'won' (what a success is: ``win_words``), 'label' (the bar's: how
    the runs ended, short, '282 reached step 24 · 715 died · 3 stuck': a batch row says its run count beside it),
    'runs' ('4/250 runs': the chain card puts it before the label, its rows have no other)}; None before a run
    ended."""
    if progress is None and result is None:
        return None
    total = max(1, (result or {}).get('runs') or runs or (progress or {}).get('runs') or 1)
    tallied = progress is not None and 'deaths' in progress
    source = progress if tallied or result is None else result
    done = total if source is result else min(total, progress.get('done') or 0)
    wins = source.get('successes') or 0
    deaths, stucks, errors = ((progress.get('deaths') or 0, progress.get('stucks') or 0, progress.get('errors') or 0)
                              if tallied else (0, 0, 0))
    won = win_words(progress)
    if tallied:
        label = (f"{wins} {win_words(progress, start_too=False)} · {deaths} died · {stucks} stuck"
                 + (f" · {errors} error{'s' if errors != 1 else ''}" if errors else ''))
    elif source is result:
        label = f"{wins}/{total} = {fmt_pct(result.get('success_rate'))}"
    else:
        label = f"{wins} {win_words(progress, start_too=False)}"
    return {'total': total, 'done': done, 'wins': wins, 'stucks': stucks, 'deaths': deaths, 'errors': errors,
            'other': 0 if tallied else done - wins, 'won': won, 'label': label,
            'runs': '' if source is result and not tallied else f"{done}/{total} runs"}


def outcome_parts(outcomes: dict) -> list[tuple[int, QColor]]:
    """The stretches of an outcome bar in order (``chain_outcomes``): wins blue, stuck purple, deaths red, errors
    grey, then an older stream's runs that did not win (red, fainter)."""
    return [(outcomes['wins'], C.ok), (outcomes['stucks'], C.warn), (outcomes['deaths'], with_alpha(C.bad, 210)),
            (outcomes['errors'], C.muted), (outcomes['other'], with_alpha(C.bad, 170))]


def chain_tally(progress: dict | None) -> dict | None:
    """What a chain's latest ``chain_progress`` says beyond its endings (None for a stream without the tally):
    {'done', 'triforces': [{'level', 'runs', 'share' (of the runs done), 'color' (``rate_color``)}] in the route's
    order, 'furthest': {'step', 'room', 'steps', 'fraction', 'label'} or None before a run reached a route step}."""
    if progress is None or 'deaths' not in progress:
        return None
    done = progress.get('done') or 0
    triforces = []
    for level, runs in progress.get('triforces') or []:
        share = runs / done if done else None
        triforces.append({'level': level, 'runs': runs, 'share': share, 'color': rate_color(share)})
    step, steps, room = progress.get('furthest_step'), progress.get('route_steps'), progress.get('furthest_room')
    furthest = None
    if step is not None:
        place = 'the end' if steps and step >= steps else f"step {step}" + (f" of {steps}" if steps else '')
        furthest = {'step': step, 'room': room, 'steps': steps,
                    'fraction': min(1.0, step / steps) if steps else None,
                    'label': place + (f" · {room}" if room and room != 'the end' else '')}
    return {'done': done, 'triforces': triforces, 'furthest': furthest}


def chain_tally_sections(outcomes: dict | None, tally: dict | None) -> list:
    """Eval tab sections of a chain's runs so far: how they ended, the runs that took each triforce, the furthest
    route step reached."""
    if outcomes is None or not outcomes['done']:
        return []
    done = outcomes['done']
    won = outcomes.get('won', 'reached the end')
    rows = [(what, count / done, f"{count}/{done}", color) for what, count, color in (
        (won, outcomes['wins'], C.ok), ('stuck', outcomes['stucks'], C.warn), ('died', outcomes['deaths'], C.bad),
        ('errors', outcomes['errors'], C.muted), ('did not', outcomes['other'], C.bad)) if count or what == won]
    sections = [('bars', f"Runs so far ({done} of {outcomes['total']})", rows)]
    if tally and tally['triforces']:
        sections.append(('bars', 'Triforces taken', [(f"Dungeon {item['level']}", item['share'],
                                                      f"{item['runs']}/{done}", item['color'])
                                                     for item in tally['triforces']]))
    if tally and tally['furthest']:
        sections.append(('text', 'Furthest', [(tally['furthest']['label'], C.eval)]))
    return sections


def chain_lines(chain: dict | None) -> list[tuple[str, QColor]]:
    """An eval-chain card's lines below its bar: the first failures and errors of a finished chain, or its error."""
    lines = []
    if chain and chain['result']:
        result = chain['result']
        runs = result.get('runs') or 1
        for key, count in list((result.get('failures') or {}).items())[:5]:
            lines.append((f"{fmt_count_share(count, runs):>13}  {key}", C.bad))
        for error in (result.get('errors') or [])[:3]:
            lines.append((f"error: {error}", C.warn))
    elif chain and chain['error']:
        lines.append((str(chain['error'].get('message', '')), C.bad))
    return lines


# ------------------------------------------------------------------------------------------------------------ rooms
# A family trains in all its start rooms at once (wallmaster: 7x0d and 1x45), and its success each iteration is the
# share of the episodes that finished then that succeeded: with a few an iteration, mostly which rooms' episodes
# happened to finish (others s1b's wallmaster over its last 200 iterations: 2.3 episodes an iteration, 1x45's 0.8 at
# 98%, 7x0d's 0.9 at 3%; the family's rate 21% ± 28%).  The Rooms tab (and the web card's Rooms) splits it per start
# room and door from the progress events' ``room/...`` metrics (``triforce.metrics``), counting episodes.

ROOM_WINDOW = 50        # iterations the Rooms table counts and the smoothed success charts span
# The starts a room's metrics split its episodes by: the start state (a seed, or one of the pool's harvested states)
# and the enemy layout the reset rule served (the route's planned spawn cycle, or another reachable one).
ROOM_STARTS = (('seed', 'seed'), ('harvested', 'harvested'), ('route', 'route layout'), ('other', 'other layout'))
GAME_YAML = Path(__file__).resolve().parent / 'triforce' / 'game.yaml'
SUCCESS_NOTE = (
    "Success: the share of an iteration's finished episodes that ended in success (Link left by the route's door, "
    "or met the room's own goal).\nA family trains in all its rooms at once, so each iteration's value mixes them: "
    "with a few episodes an iteration it mostly says which rooms' episodes happened to finish.\n"
    f"Smoothed: successes over episodes in the last {ROOM_WINDOW} iterations.  The Rooms tab splits it per room.")
ROOM_NOTE = (
    "Success: successes over episodes in the window, each episode once (an iteration that finished 5 episodes "
    "weighs 5 times one that finished 1).  Seed / harvested: the start state; route / other layout: the enemy layout "
    "the reset served.  Hits: steps that lost health, an episode.  The family's row counts every episode, curriculum "
    f"starts too.  Charts: each room's success, smoothed the same way over {ROOM_WINDOW} iterations.")


# Which metric keys are rooms': an event has up to 500 keys, the same every iteration, so each key is looked at once
# (a 2,500-iteration family with 21 rooms read in 0.1 s, not 0.5).
_ROOM_SEEN: set[str] = set()                # the metric keys looked at
_ROOM_EPISODES: dict[str, str] = {}         # a room and door's ``.../episodes`` key -> the room and door
_ROOM_KEYS: dict[str, tuple] = {}           # a room and door -> its rate's and hits' keys, each start's two


def finite(value) -> float:
    """A metric's number, 0 for a missing or non-finite one."""
    return value if isinstance(value, (int, float)) and math.isfinite(value) else 0.0


def room_counts(metrics: dict) -> dict[str, tuple[int, ...]]:
    """One progress event's episodes per start room and door, as counts: '7:0x0d/W' -> (episodes, successes, hits,
    then each start's (``ROOM_STARTS``) episodes and successes), from ``room/<level>:0x<room>[:cave]/<door>/episodes``,
    ``.../success_rate``, ``.../hits`` (an episode) and each start's ``.../<start>_episodes`` and
    ``.../<start>_success_rate``; a room is there only when episodes finished in it.  Rates times episodes, rounded:
    the counts add up over iterations exactly.  Flat tuples of numbers: a family's 50,000 rooms' iterations are no
    work for the garbage collector."""
    new = metrics.keys() - _ROOM_SEEN
    if new:
        for key in new:
            if key.startswith('room/') and key.endswith('/episodes'):
                room = key[len('room/'):-len('/episodes')]
                _ROOM_KEYS[room] = (f'room/{room}/success_rate', f'room/{room}/hits', tuple(
                    (f'room/{room}/{start}_episodes', f'room/{room}/{start}_success_rate') for start, _ in ROOM_STARTS))
                _ROOM_EPISODES[key] = room
        _ROOM_SEEN.update(new)
    counts = {}
    for key in metrics.keys() & _ROOM_EPISODES.keys():
        episodes = round(finite(metrics[key]))
        if episodes <= 0:
            continue
        room = _ROOM_EPISODES[key]
        rate, hits, start_keys = _ROOM_KEYS[room]
        row = [episodes, round(finite(metrics.get(rate)) * episodes), round(finite(metrics.get(hits)) * episodes)]
        for count_key, rate_key in start_keys:
            count = round(finite(metrics.get(count_key)))
            row += (count, round(finite(metrics.get(rate_key)) * count))
        counts[room] = tuple(row)
    return counts


def yaml_value(text: str) -> str:
    """A one-line YAML scalar without its comment and quotes."""
    return text.split(' #', 1)[0].strip().strip('\'"')


def read_room_names(path: Path = GAME_YAML) -> dict[tuple[int, int, bool], str]:
    """game.yaml's room names: (level, room, in a cave) -> 'Second Factor' (its canonical mark ``*`` left off, as
    ``triforce._native.game_rooms`` gives them); {} without the file.  The standard library alone reads it (the GUI
    runs in ``uv run``'s environment, PySide6 and nothing else): each ``- level:`` entry's own ``location``,
    ``in_cave`` and ``name`` lines, two spaces in (an exit's are deeper)."""
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return {}
    entries: list[dict] = []
    for line in lines:
        if line.startswith('- level:'):
            entries.append({'level': line[len('- level:'):]})
        elif entries and line.startswith('  ') and line[2:3].isalpha():
            key, colon, value = line[2:].partition(':')
            if colon:
                entries[-1].setdefault(key, value)
    names = {}
    for entry in entries:
        name = yaml_value(entry.get('name', '')).rstrip('*').strip()
        try:
            key = (int(yaml_value(entry['level'])), int(yaml_value(entry.get('location', '')), 16),
                   yaml_value(entry.get('in_cave', '')) == 'true')
        except ValueError:
            continue
        if name:
            names[key] = name
    return names


_ROOM_NAMES: dict | None = None


def room_names() -> dict[tuple[int, int, bool], str]:
    """``read_room_names`` of this checkout's game.yaml, read once."""
    global _ROOM_NAMES  # pylint: disable=global-statement
    if _ROOM_NAMES is None:
        _ROOM_NAMES = read_room_names()
    return _ROOM_NAMES


def parse_room(room: str) -> tuple[int, int, bool, str] | None:
    """'7:0x0d/W' -> (7, 0x0d, False, 'W'); '0:0x1f:cave/S' -> (0, 0x1f, True, 'S'); None for another text."""
    place, _, door = room.partition('/')
    parts = place.split(':')
    try:
        return int(parts[0]), int(parts[1], 16), parts[2:3] == ['cave'], door
    except (IndexError, ValueError):
        return None


def room_order(room: str) -> tuple:
    """Rooms by level, room and door (the unparsable ones last, by name)."""
    parsed = parse_room(room)
    return (0, *parsed) if parsed else (1, 0, 0, False, room)


def room_label(room: str, names: dict | None = None) -> str:
    """'7:0x0d/W' -> '7x0d W' in the owner's notation (``ox1f`` on the overworld, ``emu.room_text``), with
    game.yaml's name where it has one: '3x59 E · Second Factor'."""
    parsed = parse_room(room)
    if parsed is None:
        return room
    level, number, cave, door = parsed
    text = f"{'o' if level == 0 else level}x{number:02x}" + (' cave' if cave else '') + (f" {door}" if door else '')
    name = (room_names() if names is None else names).get((level, number, cave))
    return f"{text} · {name}" if name else text


def room_rows(rooms: dict[str, list[tuple]], last: int, window: int = ROOM_WINDOW) -> list[dict]:
    """Each room and door's training (``Run.rooms``) over the ``window`` iterations up to ``last``, episode-weighted:
    {'room', 'episodes', 'rate' (successes / episodes: an iteration that finished 5 counts 5 times one that finished
    1), 'hits' (an episode), 'share' (of the rooms' episodes), 'starts' ({start: (episodes, rate)}), 'last' (its last
    iteration with episodes)}.  A room without episodes in the window keeps its row: rate, hits and share None."""
    rows = []
    for room in sorted(rooms, key=room_order):
        totals = [0] * (3 + 2 * len(ROOM_STARTS))
        for entry in rooms[room]:
            if last - window < entry[0] <= last:
                totals = [total + value for total, value in zip(totals, entry[1:])]
        episodes, successes, hits, *starts = totals
        rows.append({'room': room, 'episodes': episodes, 'rate': successes / episodes if episodes else None,
                     'hits': hits / episodes if episodes else None,
                     'starts': {start: (starts[2 * i], starts[2 * i + 1] / starts[2 * i])
                                for i, (start, _) in enumerate(ROOM_STARTS) if starts[2 * i]},
                     'last': rooms[room][-1][0] if rooms[room] else None})
    total = sum(row['episodes'] for row in rows)
    for row in rows:
        row['share'] = row['episodes'] / total if row['episodes'] else None
    return rows


def rolling_rate(counts: list[tuple], window: int = ROOM_WINDOW) -> list[tuple[int, float]]:
    """Success smoothed episode-weighted: at each iteration of ``counts`` ([(iteration, episodes, successes)] in
    order) that has episodes in its window, the successes over the episodes of the ``window`` iterations up to it."""
    points, first, episodes, successes = [], 0, 0, 0
    for iteration, count, won in counts:
        episodes, successes = episodes + count, successes + won
        while counts[first][0] <= iteration - window:
            episodes, successes = episodes - counts[first][1], successes - counts[first][2]
            first += 1
        if episodes > 0:
            points.append((iteration, successes / episodes))
    return points


def family_counts(run: 'Run', skip: int = 0) -> list[tuple[int, int, int]]:
    """The family's (iteration, episodes, successes) at each iteration that finished episodes (its progress events'
    ``episodes`` and ``success_rate``: every episode, curriculum starts too)."""
    rates = dict(run.series('success_rate', skip))
    return [(iteration, round(count), round(rates[iteration] * count))
            for iteration, count in run.series('episodes', skip) if count > 0 and iteration in rates]


def room_sections(run: 'Run', window: int = ROOM_WINDOW) -> list:
    """The Rooms tab's table (a BarList 'table' section: its header, then a row a room and door, then the family's)
    over the last ``window`` iterations, and what its numbers are; [] for a run without room metrics."""
    rooms = run.rooms()
    if not rooms:
        return []
    last = run.iteration
    rows = room_rows(rooms, last, window)
    starts = [(start, label) for start, label in ROOM_STARTS if any(start in row['starts'] for row in rows)]
    table = [['room · door', 'success', 'episodes', *[label for _, label in starts], 'hits/ep']]
    for row in rows:
        rate, episodes = row['rate'], row['episodes']
        cells = [(room_label(row['room']), C.text if episodes else C.muted),
                 (fmt_pct(rate), rate_color(rate) if episodes else C.faint),
                 (f"{episodes} · {fmt_pct(row['share'])}" if episodes else f"0 · last it {row['last']}",
                  C.text if episodes else C.faint)]
        for start, _ in starts:
            count, value = row['starts'].get(start, (0, None))
            cells.append((f"{fmt_pct(value)} · {count}", rate_color(value)) if count else ('–', C.faint))
        cells.append((f"{row['hits']:.1f}", C.muted) if episodes else ('–', C.faint))
        table.append(cells)
    family = [(count, won) for iteration, count, won in family_counts(run) if last - window < iteration <= last]
    episodes = sum(count for count, _ in family)
    rate = sum(won for _, won in family) / episodes if episodes else None
    table.append([('family (every episode)', C.muted), (fmt_pct(rate), rate_color(rate) if episodes else C.faint),
                  (str(episodes), C.muted), *[('', C.faint)] * len(starts), ('', C.faint)])
    first = max(run.first_iteration + 1, last - window + 1)
    return [('table', f"Rooms · last {window} iterations (it {first}–{last}) · episode-weighted", table),
            ('text', 'What the numbers are', [(ROOM_NOTE, C.faint)])]


def room_chart_data(run: 'Run', skip: int) -> list[tuple[str, list[dict]]]:
    """Each room and door's success over training, smoothed episode-weighted over ``ROOM_WINDOW`` iterations
    (``rolling_rate``), leaving out the run's first ``skip`` iterations: (title, series), in the table's order; the
    line in its last value's colour."""
    rooms, cutoff = run.rooms(), run.first_iteration + skip
    charts = []
    for room in sorted(rooms, key=room_order):
        points = rolling_rate([entry[:3] for entry in rooms[room] if entry[0] > cutoff])
        charts.append((room_label(room), [{'label': f'success ({ROOM_WINDOW} it)', 'points': points, 'width': 2.0,
                                           'color': rate_color(points[-1][1]) if points else C.muted}]))
    return charts


# The training charts of a run (the Charts tab, the web view): key -> (title, value format, y scale, empty text).
CHARTS = {
    'success': ('Success', fmt_pct, 'success', 'no data yet'),
    'reward': ('Reward / episode', lambda v: f'{v:.2f}', 'auto', 'no data yet'),
    'health': ('Health change', fmt_hearts_change, 'health', 'no data yet'),
    'length': ('Episode steps', lambda v: f'{v:.0f}', 'auto', 'no data yet'),
    'kl': ('Approx KL', lambda v: f'{v:.3f}', 'auto', 'no data yet'),
    'sps': ('Steps / second', lambda v: f'{v:.0f}', 'auto', 'no data yet'),
    'bombs': ('Bombs / episode', lambda v: f'{v:.2f}', 'auto', 'unavailable (no bomb measurements)'),
    'bomb_reward': ('Bomb reward / episode', lambda v: f'{v:+.2f}', 'auto', 'unavailable (no bomb measurements)'),
}


def chart_bounds(scale: str, series: list[dict], hlines) -> tuple[float, float]:
    """A chart's y range for its plotted series (those with points); health's zero reference must not expand its
    range."""
    values = [pt[1] for s in series for pt in s['points']]
    if scale != 'health':
        values.extend(value for value, _, _ in hlines)
    if not values:
        return (-0.2, 0.2) if scale == 'health' else (0.0, 1.0)
    low, high = min(values), max(values)
    if scale == 'success':
        if low < 0.25:
            return 0.0, 1.0
        low_band, high_band = math.floor(low * 10), math.ceil(high * 10)
        # Constant values still need a nonzero band (100%: 90–100%).
        if low_band == high_band:
            high_band = min(10, high_band + 1)
            low_band = high_band - 1
        return low_band / 10, high_band / 10
    if scale == 'health':
        return low - 0.2, high + 0.2
    pad = (high - low) * 0.1 or abs(high) * 0.1 or 1.0
    return low - pad, high + pad


def chart_ticks(scale: str, y0: float, y1: float) -> list[float]:
    """The y values of a chart's grid lines, bottom to top: every 10% of a success chart, else four intervals."""
    yspan = (y1 - y0) or 1
    intervals = round(yspan * 10) if scale == 'success' else 4
    return [y0 + yspan * i / intervals for i in range(intervals + 1)]


def startup_skip(run: Run, status: str, skip_startup: bool) -> tuple[int, str]:
    """(iterations the charts leave out, overlay text).  Skip startup leaves the run's first STARTUP_ITERATIONS out;
    until training gets past them the charts are greyed out over the raw points; a run that ended earlier just shows
    everything it has."""
    done = run.iterations_run
    past = done >= STARTUP_ITERATIONS
    skip = STARTUP_ITERATIONS if skip_startup and past else 0
    overlay = (f"Ignoring startup…  {done}/{STARTUP_ITERATIONS}"
               if skip_startup and not past and status in ('starting', 'training') else '')
    return skip, overlay


def wasted_series(run: Run, skip: int) -> list[tuple[float, float]]:
    """The health chart's ``total (+wasted)`` points: from the run's first iteration whose total differs from its
    real change on (every later one kept, even where the two agree again); [] for a run whose total never differs
    (the chart then shows 'real' alone)."""
    real = dict(run.series('health_change'))
    first = next((iteration for iteration, total in run.series('health_change_total')
                  if iteration not in real or not math.isclose(total, real[iteration], abs_tol=1e-9)), None)
    if first is None:
        return []
    return [point for point in run.series('health_change_total', skip) if point[0] >= first]


def run_chart_data(run: Run, skip: int) -> dict[str, tuple[list[dict], list[tuple]]]:
    """Each training chart's (series, horizontal lines) for a run, leaving out its first ``skip`` iterations."""
    stop = (run.start or {}).get('stop_success')
    hlines = [(stop, C.faint, f"early stop {fmt_pct(stop)}")] if stop is not None else []
    if run.eval_rate() is not None:
        hlines.append((run.eval_rate(), C.eval, f"eval {fmt_pct(run.eval_rate())}"))
    # A clip family's success per run-time clips switch state (round 22), only when the run logs it and plays clips
    # off in a real share of its episodes.
    episodes = {state: sum(value for _, value in run.series(f'clips/{state}/episodes')) or None
                for state in CLIP_SWITCHES}
    clip_series = [{'label': label, 'color': color, 'points': run.series(f'clips/{state}/success_rate', skip),
                    'width': 1.4} for state, label, color in (('on', 'clips on', C.eval),
                                                              ('off', 'clips off', C.text))
                   ] if clips_split_matters(episodes['on'], episodes['off']) else []
    earned, cost, net = bomb_reward_series(run, skip)
    wasted = wasted_series(run, skip)
    return {
        # Curriculum first: the legend drops entries from the left when the chart is small, so 'success' stays (the
        # owner, Nov 24, saw only 'curriculum').
        'success': ([
            {'label': 'curriculum', 'color': C.warn, 'points': run.series('curriculum/success_rate', skip),
             'width': 1.4},
            {'label': 'success', 'color': C.accent, 'points': run.series('success_rate', skip), 'width': 1.4,
             'alpha': 150},
            *[series for series in clip_series if series['points']],
            # The same success, episode-weighted over the last ROOM_WINDOW iterations (``SUCCESS_NOTE``).
            {'label': 'smoothed', 'color': C.text, 'points': rolling_rate(family_counts(run, skip)), 'width': 2.2},
            {'label': 'balanced', 'color': C.ok, 'points': run.series('balanced_success_rate', skip), 'width': 2.4},
        ], hlines),
        'reward': ([{'label': 'total', 'color': C.accent, 'points': run.series('reward/total', skip), 'area': True}],
                   []),
        # hearts at exit - entry; total adds the dropped hearts picked up at full health (absent in older logs), drawn
        # only from the run's first iteration where it differs from real (``wasted_series``).
        # Total first: the legend drops entries from the left when the title leaves no room, so 'real' stays.
        'health': ([
            *([{'label': 'total (+wasted)', 'color': C.accent, 'points': wasted, 'width': 1.4}] if wasted else []),
            {'label': 'real', 'color': C.ok, 'points': run.series('health_change', skip), 'area': True},
        ], [(0.0, C.faint, 'no change (exit = entry)')]),
        'length': ([{'label': 'steps', 'color': C.warn, 'points': run.series('episode_steps', skip), 'area': True}],
                   []),
        'kl': ([{'label': 'kl', 'color': C.eval, 'points': run.series('losses/approx_kl', skip)}], []),
        # The run's mean steps a second: the progress event's own 'sps', which every trainer writes; a lab run
        # (``triforce.lab.train``) keeps 'charts/SPS' out of its families' metrics.
        'sps': ([{'label': 'sps', 'color': C.muted, 'points': run.series('sps', skip, field=True), 'area': True}],
                []),
        'bombs': ([
            {'label': 'placed', 'color': C.accent, 'points': run.series('bombs/placed', skip), 'width': 1.4},
            {'label': 'hits', 'color': C.ok, 'points': run.series('bombs/hits', skip), 'area': True},
            {'label': 'misses', 'color': C.bad, 'points': run.series('bombs/misses', skip), 'width': 1.4},
            {'label': 'damage', 'color': C.eval, 'points': run.series('bombs/damage', skip), 'width': 2.4},
        ], []),
        'bomb_reward': ([
            {'label': 'earned', 'color': C.ok, 'points': earned, 'width': 1.4},
            {'label': 'cost', 'color': C.bad, 'points': cost, 'width': 1.4},
            {'label': 'net', 'color': C.accent, 'points': net, 'area': True, 'width': 2.4},
        ], [(0.0, C.faint, 'break-even')]),
    }


def run_eval_sections(run: Run) -> list:
    """The Eval tab of a run: its evaluation (or a chain's summary, or the evaluation running), the training's
    dropped hearts, and its problems."""
    sections = []
    if run.eval:
        ev = run.eval
        rows = [
            ('success', ev.get('success_rate'), f"{fmt_pct(ev.get('success_rate'))} of {ev.get('episodes')}",
             rate_color(ev.get('success_rate'))),
            # Hearts at the end / max hearts, averaged; episodes start with randomized hp, so the start figure
            # (absent in older logs) is the comparison.
            ('end health', ev.get('health'),
             (f"{fmt_pct(ev.get('health'))} (started {fmt_pct(ev['start_health'])})"
              if ev.get('start_health') is not None else fmt_pct(ev.get('health')))
             + f" · net {fmt_hearts_pair(ev.get('health_change'), ev.get('health_change_total'))}",
             C.ok)]
        if ev.get('hearts_dropped') is not None:
            rows.append(heart_drop_row('dropped hearts', ev['hearts_dropped'], ev['hearts_taken'],
                                       ev['hearts_left']))
        if ev.get('mean_bomb_placed') is not None:
            rows.append(bomb_row('bombs', ev))
        sections.append(('bars', f"Evaluation · act {ev['act']}" if ev.get('act') else 'Evaluation', rows))
        sections += clips_sections(ev)
        sections += decisions_section(ev)
        sections.append(('text', 'No progress · evaluation (action steps)', [
            (fmt_linger(ev), C.warn if ev.get('linger_max_steps') is not None else C.faint),
            ('Longest = episode longest quiet streak; tail = quiet steps at episode end. '
             'Means are per episode; worst is the largest streak across evaluated episodes.', C.muted)]))
        by_room = ev.get('by_room') or {}
        if by_room:
            # Success rate of the episodes that started in each room (a failure may happen in a later room).
            failures = ev.get('by_room_failures') or {}
            sections.append(('bars', 'By start room', [(room, value, fmt_room(value, failures.get(room)),
                                                        rate_color(value))
                                                       for room, value in sorted(by_room.items())]))
            room_linger = ev.get('by_room_linger') or {}
            sections.append(('text', 'No progress · by room (action steps)',
                             [(f'{room}: {fmt_linger(room_linger.get(room) or {})}',
                               C.warn if room_linger.get(room) else C.faint)
                              for room in sorted(by_room)]))
        by_state = ev.get('by_state') or {}
        if by_state:
            sections.append(('grid', 'By start state', sorted(by_state.items())))
        failures = eval_failures(ev)
        if failures:
            sections.append(('bars', f"Failures (share of all {ev.get('episodes')} episodes)",
                             failure_rows(failures, ev.get('episodes'))))
    elif run.chain is not None:
        tally = chain_tally(run.chain_progress)
        sections += (chain_tally_sections(row_outcomes(run), tally) if tally else []) + chain_sections(
            run.chain_result())
    elif run.chain_start is not None:
        tally = chain_tally(run.chain_progress)
        if tally is not None:
            sections += chain_tally_sections(row_outcomes(run), tally)
        else:
            done, total = run.eval_done()
            running = running_rate(run)
            sections.append(('bars', 'eval-chain (running)', [
                ('runs', done / total if total else 0.0, f"{done}/{total}", C.eval),
                ('reached the end so far', running, fmt_pct(running), rate_color(running))]))
    elif run.eval_start:
        done, total = run.eval_done()
        running = (run.eval_progress or {}).get('success_rate')
        sections.append(('bars', 'Evaluation (running)', [
            ('episodes', done / total if total else 0.0, f"{done}/{total}", C.eval),
            ('success so far', running, fmt_pct(running), rate_color(running))]))
    drops = [run.recent_mean(f'hearts/{key}') for key in ('dropped', 'taken', 'left')]
    if drops[0] is not None:
        if not sections:
            sections.append(('text', 'Evaluation', [('not evaluated yet', C.faint)]))
        sections.append(('bars', 'Training (last 10 iterations)', [heart_drop_row('dropped hearts', *drops)]))
    problems = [(str(e.get('message', '')), C.bad) for e in run.errors]
    if run.end and run.end.get('message') and all(run.end['message'] != text for text, _ in problems):
        problems.append((run.end['message'], C.warn))
    if problems:
        sections.append(('text', 'Problems', problems))
    return sections



# -------------------------------------------------------------------------------------------------------- painting

def rounded(rect: QRectF, radius: float) -> QPainterPath:
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    return path


def font(size: float, weight=QFont.Weight.Normal, mono=False) -> QFont:
    base = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont) if mono else QFont(QApplication.font())
    base.setPointSizeF(size)
    base.setWeight(weight)
    return base


def paint_lines(p: QPainter, rect: QRectF, color: QColor, spacing: float, width: float, offset: float = 0.0):
    """Diagonal lines across rect (caller clips)."""
    p.save()
    p.setClipRect(rect, Qt.ClipOperation.IntersectClip)
    p.setPen(QPen(color, width))
    h = rect.height()
    x = rect.left() - h + (offset % spacing) - spacing
    while x < rect.right() + spacing:
        p.drawLine(QPointF(x, rect.bottom()), QPointF(x + h, rect.top()))
        x += spacing
    p.restore()


def paint_fill(p: QPainter, rect: QRectF, fraction: float, color: QColor, t: float, *, hatch_to=None,
               stripes=False, shimmer=False):
    """One filled stretch of a bar (caller clips to the bar's rounded shape)."""
    if hatch_to is not None and hatch_to > fraction:
        hatch = QRectF(rect.left() + rect.width() * fraction, rect.top(), rect.width() * (hatch_to - fraction),
                       rect.height())
        p.fillRect(hatch, with_alpha(color, 28))
        paint_lines(p, hatch, with_alpha(color, 70), 7, 1.2)
    if fraction <= 0:
        return
    fill = QRectF(rect.left(), rect.top(), rect.width() * fraction, rect.height())
    gradient = QLinearGradient(0, fill.top(), 0, fill.bottom())
    gradient.setColorAt(0, color.lighter(125))
    gradient.setColorAt(1, color.darker(112))
    p.fillRect(fill, gradient)
    if stripes:
        paint_lines(p, fill, QColor(255, 255, 255, 38), 14, 5, t * 28)
    if shimmer and fill.width() > 6:
        band = max(60.0, rect.width() * 0.18)
        x = fill.left() - band + ((t * 0.55) % 1.0) * (fill.width() + band * 2)
        glow = QLinearGradient(x - band / 2, 0, x + band / 2, 0)
        glow.setColorAt(0, QColor(255, 255, 255, 0))
        glow.setColorAt(0.5, QColor(255, 255, 255, 60))
        glow.setColorAt(1, QColor(255, 255, 255, 0))
        p.save()
        p.setClipRect(fill, Qt.ClipOperation.IntersectClip)
        p.fillRect(QRectF(x - band / 2, fill.top(), band, fill.height()), glow)
        p.restore()
    # bright leading edge
    if fraction < 1.0:
        p.fillRect(QRectF(fill.right() - 2, fill.top(), 2, fill.height()), color.lighter(160))


def bar_label_text(text: str, width: float, size: float = 8.5) -> str:
    """A bar's label as it fits a bar ``width`` wide: cut at its end with an ellipsis, never at its start (a batch
    row's centred label once lost both ends: '000 runs · 282 reached ... · 3')."""
    return QFontMetrics(font(size, QFont.Weight.Bold)).elidedText(text, Qt.TextElideMode.ElideRight,
                                                                   max(0, int(width - 12)))


def fit_aside(variants: list[str], room: float, metrics: QFontMetrics) -> str:
    """The longest of ``variants`` (longest first) that fits ``room`` pixels, '' when none does: a card's load text
    (``job_load``) gives way before anything else on the card."""
    return next((text for text in variants if metrics.horizontalAdvance(text) <= room), '')


def paint_bar_label(p: QPainter, rect: QRectF, text: str, size: float = 8.5):
    """A bar's label, centred, cut at its end when too long (``bar_label_text``)."""
    p.setFont(font(size, QFont.Weight.Bold))
    text = bar_label_text(text, rect.width(), size)
    p.setPen(QColor(0, 0, 0, 150))
    p.drawText(rect.translated(0, 1), Qt.AlignmentFlag.AlignCenter, text)
    p.setPen(QColor('white'))
    p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


def outcome_text(outcomes: dict, with_runs: bool = False) -> str:
    """An outcome bar's label: how the runs ended (``chain_outcomes``' short label), after the runs done of the
    total with ``with_runs`` (the chain card's bar, whose card says them nowhere else)."""
    return f"{outcomes['runs']} · {outcomes['label']}" if with_runs and outcomes['runs'] else outcomes['label']


def paint_bar(p: QPainter, rect: QRectF, fraction: float, color: QColor, t: float, *, ticks: int = 0,
              label: str = '', **fill):
    """Rounded track + fill + iteration ticks + centered label."""
    radius = rect.height() / 2
    path = rounded(rect, radius)
    p.fillPath(path, C.track)
    p.save()
    p.setClipPath(path)
    paint_fill(p, rect, fraction, color, t, **fill)
    if 1 < ticks <= 80 and rect.width() / ticks >= 5:
        p.setPen(QPen(with_alpha(C.bg, 120), 1))
        for i in range(1, ticks):
            x = rect.left() + rect.width() * i / ticks
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
    p.restore()
    if label:
        paint_bar_label(p, rect, label, 8.5 if rect.height() < 20 else 9.5)


def paint_status_icon(p: QPainter, center: QPointF, status: str, t: float, radius: float = 8.0):
    color = STATUS.get(status, (C.muted, ''))[0]
    rect = QRectF(center.x() - radius, center.y() - radius, radius * 2, radius * 2)
    p.save()
    if status in ('pending', 'skipped'):
        p.setPen(QPen(C.idle, 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(rect.adjusted(1, 1, -1, -1))
        if status == 'skipped':
            p.drawLine(QPointF(center.x() - 3.5, center.y()), QPointF(center.x() + 3.5, center.y()))
    elif status in ACTIVE:
        p.setPen(QPen(with_alpha(color, 60), 2.4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(rect.adjusted(1, 1, -1, -1))
        pen = QPen(color, 2.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(rect.adjusted(1, 1, -1, -1), int(-(t * 400) % 360 * 16), 110 * 16)
    else:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawEllipse(rect)
        pen = QPen(C.bg, 2.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        x, y = center.x(), center.y()
        if status in ('ok', 'early', 'completed'):
            path = QPainterPath(QPointF(x - 3.6, y + 0.2))
            path.lineTo(x - 1.0, y + 2.8)
            path.lineTo(x + 3.8, y - 2.6)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        elif status == 'failed':
            p.drawLine(QPointF(x - 3, y - 3), QPointF(x + 3, y + 3))
            p.drawLine(QPointF(x - 3, y + 3), QPointF(x + 3, y - 3))
        else:                               # interrupted / lost: pause bars
            p.drawLine(QPointF(x - 2, y - 3), QPointF(x - 2, y + 3))
            p.drawLine(QPointF(x + 2, y - 3), QPointF(x + 2, y + 3))
    p.restore()


def paint_pill(p: QPainter, x: float, y: float, text: str, color: QColor, size: float = 8.5, right=False) -> float:
    """Rounded tag; returns its width.  ``right`` anchors x at the pill's right edge."""
    p.setFont(font(size, QFont.Weight.Bold))
    width = p.fontMetrics().horizontalAdvance(text) + 16
    height = p.fontMetrics().height() + 4
    left = x - width if right else x
    rect = QRectF(left, y, width, height)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(with_alpha(color, 45))
    p.drawRoundedRect(rect, height / 2, height / 2)
    p.setPen(color.lighter(115))
    p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
    return width


def paint_sparkline(p: QPainter, rect: QRectF, points: list[tuple[float, float]], color: QColor, lo=0.0, hi=1.0):
    p.save()
    p.setPen(QPen(with_alpha(C.border, 255), 1, Qt.PenStyle.DotLine))
    p.drawLine(QPointF(rect.left(), rect.bottom()), QPointF(rect.right(), rect.bottom()))
    if len(points) >= 2:
        points = thin(points, max(2, int(rect.width())))    # a point a pixel: a run's 500 iterations in 78 pixels
        x0, x1 = points[0][0], points[-1][0]
        span = (x1 - x0) or 1

        def at(point):
            return QPointF(rect.left() + (point[0] - x0) / span * rect.width(),
                           rect.bottom() - (min(hi, max(lo, point[1])) - lo) / (hi - lo) * rect.height())
        path = QPainterPath(at(points[0]))
        for point in points[1:]:
            path.lineTo(at(point))
        area = QPainterPath(path)
        area.lineTo(QPointF(rect.right(), rect.bottom()))
        area.lineTo(QPointF(rect.left(), rect.bottom()))
        gradient = QLinearGradient(0, rect.top(), 0, rect.bottom())
        gradient.setColorAt(0, with_alpha(color, 90))
        gradient.setColorAt(1, with_alpha(color, 0))
        p.fillPath(area, gradient)
        p.setPen(QPen(color, 1.6))
        p.drawPath(path)
        p.setBrush(color)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(at(points[-1]), 2.5, 2.5)
    p.restore()


# --------------------------------------------------------------------------------------------------------- widgets

class Clickable(QWidget):
    """Painted card that reports clicks and tracks hover."""
    clicked = Signal(object)

    def __init__(self, key):
        super().__init__()
        self.key = key
        self.hover = False
        self.selected = False
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def enterEvent(self, _event):
        self.hover = True
        self.update()

    def leaveEvent(self, _event):
        self.hover = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.key)

    def paint_card(self, p: QPainter) -> QRectF:
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        background = C.card_hi if (self.selected or self.hover) else C.card
        p.setPen(QPen(C.accent if self.selected else C.border, 1))
        p.setBrush(background)
        p.drawRoundedRect(rect, 10, 10)
        return rect


class Header(Clickable):
    """A plan's header: its name, status, timing and a segmented whole-plan bar.  Under a queue job it is the job's
    one box instead (``job_box``: who, the state and the plan's badges, the description, one line of facts, the
    plan's bar when it has several runs, the command), the job's own card hidden."""

    HEIGHT = 138
    BOX_TOP, BOX_ROW, BOX_LINE, BOX_BAR, BOX_BOTTOM, BOX_COUNTER = 12, 32, 21, 58, 10, 26

    def __init__(self, view):
        super().__init__('round')
        self.view = view
        self.setFixedHeight(self.HEIGHT)
        self.shown = {}
        self.settled = False        # nothing left to animate until the folder's data changes (FolderView.poll)
        self.box: dict | None = None    # the job's box (``job_box``) as last drawn, None for a folder no job owns
        self.aside = ''                 # its load text (``job_load``) as last drawn: the variant that fit, or ''

    def contextMenuEvent(self, event):
        self.view.context_menu(event.globalPos())       # a job's box: the same menu as its card

    def read_box(self, now: float) -> dict | None:
        """The box of the view's job with its plan, None when no job owns the folder (a run started at a shell)."""
        view = self.view
        if view.job is None or view.model is None:
            return None
        return job_box(view.job, view.model, now, view.place, getattr(view.owner, 'loads', None))

    def refresh(self):
        """Reads the box and fits the header to it (its description, its counters, its speed and its plan's bar come
        and go)."""
        self.box = self.read_box(time.time())
        box = self.box
        if box is None:
            self.setFixedHeight(self.HEIGHT)
        else:
            self.setFixedHeight(self.BOX_TOP + self.BOX_ROW + self.BOX_LINE * (2 + bool(box['description'])
                                                                               + len(box['flags']) + len(box['speed']))
                                + self.BOX_COUNTER * len(box['counters'])
                                + (self.BOX_BAR if box['bar'] else 0) + self.BOX_BOTTOM)
        self.setToolTip(box['load']['tip'] if box is not None and box['load'] else '')
        self.update()

    def targets(self) -> dict:
        """Each run's bar fill now, by run index."""
        model = self.view.model
        if model is None:
            return {}
        now = time.time()
        return {run.index: run.fraction(now, status) for run, status in zip(model.runs, model.statuses())}

    def step(self):
        """Eases each segment toward its run's progress (called every frame while ``animating``)."""
        for index, target in self.targets().items():
            self.shown[index] = ease(self.shown.get(index, 0.0), target)

    def animating(self) -> bool:
        """Is the header due a step and a repaint this frame?  Every frame while its plan runs (the shimmer and
        stripes of its segments) or a segment still eases toward its fill; never once a finished folder has settled.
        [currently running] keeps a day of finished folders (Nov 18: 153 of them stepped and repainted 30 times a
        second took a whole core)."""
        model = self.view.model
        if model is None or self.settled:
            return False
        if model.status() == 'running':
            return True
        if any(abs(self.shown.get(index, 0.0) - target) > 0.001 for index, target in self.targets().items()):
            return True
        self.settled = True
        return False

    def paintEvent(self, _event):
        model = self.view.model
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.paint_card(p)
        now, t = time.time(), self.view.owner.t
        box = self.box = self.read_box(now)
        if box is not None:
            self._paint_box(p, rect, box, model, now, t)
            return
        if model is None or not model.plan:
            p.setPen(C.muted)
            p.setFont(font(11))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.view.owner.empty_text)
            return
        left, right = rect.left() + 18, rect.right() - 18

        p.setFont(font(17, QFont.Weight.Bold))
        p.setPen(C.text)
        name = model.name
        p.drawText(QPointF(left, rect.top() + 34), name)
        x = left + p.fontMetrics().horizontalAdvance(name) + 12
        status = model.status()
        color, label = STATUS.get(status, (C.muted, status))
        x += paint_pill(p, x, rect.top() + 17, label.upper(), color) + 6
        x += paint_pill(p, x, rect.top() + 17, str(model.plan.get('kind', '')), C.muted) + 6
        where = checkout_label(model.plan)
        if where:
            paint_pill(p, x, rect.top() + 17, where, C.faint)

        meta = plan_meta(model, now)
        p.setFont(font(9.5))
        p.setPen(C.muted)
        p.drawText(QPointF(left, rect.top() + 58), p.fontMetrics().elidedText(
            '   ·   '.join(meta), Qt.TextElideMode.ElideRight, int(right - left)))
        bar = QRectF(left, rect.top() + 72, right - left, 24)
        self._paint_bar(p, bar, model, now, t)
        eta = model.eta(now)
        if eta is not None:
            p.setFont(font(10, QFont.Weight.Bold))
            p.setPen(C.text)
            p.drawText(QRectF(left, bar.bottom() + 8, right - left, 18), Qt.AlignmentFlag.AlignRight,
                       f"≈ {fmt_duration(eta)} left")

    def _paint_bar(self, p: QPainter, bar: QRectF, model: Training, now: float, t: float):
        """The plan's segmented bar (one segment per run, width by target steps) and its run counts under it."""
        statuses = model.statuses()
        status = model.status()
        weights = [run.target_steps or 1 for run in model.runs]
        total = sum(weights) or 1
        path = rounded(bar, bar.height() / 2)
        p.fillPath(path, C.track)
        p.save()
        p.setClipPath(path)
        x = bar.left()
        for run, run_status, weight in zip(model.runs, statuses, weights):
            seg = QRectF(x, bar.top(), bar.width() * weight / total, bar.height())
            hatch = 1.0 if run_status in ('early', 'failed', 'interrupted', 'lost') else None
            paint_fill(p, seg, self.shown.get(run.index, 0.0), STATUS.get(run_status, (C.muted, ''))[0], t,
                       hatch_to=hatch, stripes=run_status == 'evaluating', shimmer=run_status == 'training')
            x = seg.right()
            if x < bar.right() - 1:
                p.fillRect(QRectF(x - 1, bar.top(), 2, bar.height()), C.bg)
        fraction = model.fraction(now)
        if not model.runs:          # a plan without runs (an eval-chain): one stretch, its chain's runs done
            paint_fill(p, bar, fraction, STATUS.get(status, (C.muted, ''))[0], t, stripes=status == 'running')
        p.restore()
        paint_bar_label(p, bar, f'{fraction:.0%}', 9.5)
        p.setFont(font(9.5))
        p.setPen(C.muted)
        p.drawText(QPointF(bar.left(), bar.bottom() + 22), '   ·   '.join(plan_counts(model, statuses)))

    def _paint_box(self, p: QPainter, rect: QRectF, box: dict, model: Training, now: float, t: float):
        """The job's one box (``job_box``): its headline and badges, the description, the facts, the plan's bar when
        it has several runs, the command."""
        left, right = rect.left() + 18, rect.right() - 18
        width = int(right - left)
        y = rect.top() + self.BOX_TOP
        p.setFont(font(12, QFont.Weight.Bold))
        p.setPen(C.text)
        p.drawText(QPointF(left, y + 20), box['headline'])
        x = left + p.fontMetrics().horizontalAdvance(box['headline']) + 14
        pill_metrics = QFontMetrics(font(8.5, QFont.Weight.Bold))
        for text, color in box['pills']:            # the state first; a badge that does not fit is left out
            if x + pill_metrics.horizontalAdvance(text) + 16 > right:
                break
            x += paint_pill(p, x, y + 5, text, color) + 6
        self.aside = ''
        if box['load']:                             # its CPU and load at the right: cut first when the box is narrow
            p.setFont(font(9))
            self.aside = fit_aside(box['load']['variants'], right - x - ASIDE_GAP + 6, p.fontMetrics())
            p.setPen(C.muted)
            p.drawText(QRectF(left, y + 5, right - left, pill_metrics.height() + 4),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self.aside)
        y += self.BOX_ROW
        if box['description']:
            p.setFont(font(9.5))
            p.setPen(C.muted)
            p.drawText(QPointF(left, y + 14), p.fontMetrics().elidedText(box['description'],
                                                                         Qt.TextElideMode.ElideRight, width))
            y += self.BOX_LINE
        p.setFont(font(9.5))
        x = left
        for index, (text, color) in enumerate(box['facts']):
            part = ('   ·   ' if index else '') + text
            if x - left + p.fontMetrics().horizontalAdvance(part) > width:
                break
            p.setPen(color)
            p.drawText(QPointF(x, y + 14), part)
            x += p.fontMetrics().horizontalAdvance(part)
        y += self.BOX_LINE
        for text, color in box['flags']:
            p.setPen(color)
            p.drawText(QPointF(left, y + 14), p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, width))
            y += self.BOX_LINE
        for counter in box['counters']:
            paint_counter(p, QRectF(left, y + 2, right - left, CounterBar.HEIGHT), counter,
                          job_color(self.view.job, now))
            y += self.BOX_COUNTER
        p.setFont(font(9))
        for text, color in box['speed']:
            p.setPen(color)
            p.drawText(QPointF(left, y + 14), p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, width))
            y += self.BOX_LINE
        if box['bar']:
            self._paint_bar(p, QRectF(left, y + 6, right - left, 22), model, now, t)
            y += self.BOX_BAR
        p.setFont(font(8.5, mono=True))
        p.setPen(C.faint)
        p.drawText(QPointF(left, y + 14), p.fontMetrics().elidedText(box['command'], Qt.TextElideMode.ElideRight,
                                                                     width))


class TextLines(QWidget):
    """Lines of text one under another, each (text, colour, font), elided to the width; empty ones left out.  The
    first line may have an aside at its right (``set_aside``: a job's load text), drawn only in the room its line's
    text leaves whole, so it is what a narrow card loses first."""

    def __init__(self):
        super().__init__()
        self.lines: list[tuple[str, QColor, QFont]] = []
        self.aside: list[str] = []          # the first line's right-hand text, longest first (``fit_aside``)
        self.aside_font = font(9)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    @staticmethod
    def line_height(line_font: QFont) -> int:
        return QFontMetrics(line_font).height() + 4

    def set_lines(self, lines: list[tuple[str, QColor, QFont]]):
        self.lines = [line for line in lines if line[0]]
        self.setFixedHeight(sum(self.line_height(line_font) for _, _, line_font in self.lines))
        self.setVisible(bool(self.lines))
        self.update()

    def set_aside(self, variants: list[str]):
        self.aside = list(variants)
        self.update()

    def aside_text(self, width: float | None = None) -> str:
        """The aside as drawn at ``width`` (the widget's own by default): the longest variant that fits beside the
        first line's text whole, '' when none does."""
        if not self.aside or not self.lines:
            return ''
        text, _, line_font = self.lines[0]
        room = (self.width() if width is None else width) - QFontMetrics(line_font).horizontalAdvance(text)
        return fit_aside(self.aside, room - ASIDE_GAP, QFontMetrics(self.aside_font))

    def paintEvent(self, _event):
        p = QPainter(self)
        y = 0
        for index, (text, color, line_font) in enumerate(self.lines):
            height = self.line_height(line_font)
            p.setFont(line_font)
            p.setPen(color)
            p.drawText(QRectF(0, y, self.width(), height), Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, self.width()))
            aside = self.aside_text() if index == 0 else ''
            if aside:
                p.setFont(self.aside_font)
                p.setPen(C.muted)
                p.drawText(QRectF(0, y, self.width(), height),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, aside)
            y += height


def paint_counter(p: QPainter, rect: QRectF, counter: dict, color: QColor):
    """One counter of a job (``job_counters``) in ``rect``: its label when it has one, a progress bar of done / total
    with the numbers on it, then its rate and time left; a counter without a total: its number (no bar), its rate
    and its time against the job's estimate."""
    left, top, width, height = rect.left(), rect.top(), rect.width(), rect.height()
    label_w = 130.0 if counter['label'] else 0.0
    if label_w:
        p.setFont(font(9))
        p.setPen(C.muted)
        p.drawText(QRectF(left, top, label_w - 10, height), Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(counter['label'], Qt.TextElideMode.ElideRight, int(label_w - 10)))
    right_w = min(220.0, width * 0.35)
    area = QRectF(left + label_w, top + 3, max(60.0, width - label_w - right_w - 12), height - 6)
    if counter['fraction'] is not None:
        paint_bar(p, area, counter['fraction'], color, 0.0, label=counter['numbers'])
    else:
        p.setFont(font(9.5, QFont.Weight.Bold))
        p.setPen(C.text)
        p.drawText(area, Qt.AlignmentFlag.AlignVCenter, counter['numbers'])
    p.setFont(font(9))
    p.setPen(C.muted)
    p.drawText(QRectF(area.right() + 12, top, right_w, height), Qt.AlignmentFlag.AlignVCenter,
               '  ·  '.join(part for part in (counter['speed'], counter['time']) if part))


class CounterBar(QWidget):
    """One counter of a job in a job's card (``paint_counter``)."""

    HEIGHT = 22

    def __init__(self):
        super().__init__()
        self.counter: dict = {}
        self.color = C.accent
        self.setFixedHeight(self.HEIGHT)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set_counter(self, counter: dict, color: QColor):
        self.counter, self.color = counter, color
        self.update()

    def paintEvent(self, _event):
        if not self.counter:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        paint_counter(p, QRectF(0, 0, float(self.width()), float(self.height())), self.counter, self.color)


class StepList(QWidget):
    """A job's steps in order (a build, then its test suites), each its status icon and its name."""

    HEIGHT = 22

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.steps: list[dict] = []
        self.setFixedHeight(self.HEIGHT)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set_steps(self, steps: list[dict]):
        self.steps = steps
        self.setVisible(bool(steps))
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(font(9.5, QFont.Weight.DemiBold))
        x, cy = 7.0, self.height() / 2
        for step in self.steps:
            paint_status_icon(p, QPointF(x, cy), step['status'], self.view.owner.t, 6.5)
            p.setFont(font(9.5, QFont.Weight.DemiBold))
            p.setPen(C.text if step['status'] != 'pending' else C.muted)
            p.drawText(QPointF(x + 12, cy + 4.5), step['name'])
            x += 12 + p.fontMetrics().horizontalAdvance(step['name']) + 26


class JobCard(Clickable):
    """A queue job's card (``job_view``), drawn with widgets: who asked for it, its description and its state, a
    progress bar a counter (``CounterBar``), a running training's speed (``job_speed``), its steps (``StepList``), then
    what it is and where it runs; above its log folder's header and rows when it has one."""

    MARGIN, SPACING = 10, 3

    def __init__(self, view):
        super().__init__('round')
        self.view = view
        self._second = None         # the second the card was last refreshed in
        self.shown: dict = {}       # the ``job_view`` drawn
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, self.MARGIN, 16, self.MARGIN)
        layout.setSpacing(self.SPACING)
        self.head = TextLines()
        self.counters = QVBoxLayout()
        self.counters.setSpacing(self.SPACING)
        self.speed = TextLines()
        self.steps = StepList(view)
        self.foot = TextLines()
        layout.addWidget(self.head)
        layout.addLayout(self.counters)
        layout.addWidget(self.speed)
        layout.addWidget(self.steps)
        layout.addWidget(self.foot)
        self.bars: list[CounterBar] = []
        self.refresh()

    def refresh(self):
        """Reads its job's row as of the queue's last read into its widgets and fits the card to them."""
        job = self.view.job
        shown = self.shown = ({} if job is None else
                              job_view(job, time.time(), self.view.place, has_plan=self.view.model is not None,
                                       loads=getattr(self.view.owner, 'loads', None)))
        counters = shown.get('counters') or []
        while len(self.bars) > len(counters):
            bar = self.bars.pop()
            self.counters.removeWidget(bar)
            bar.deleteLater()
        while len(self.bars) < len(counters):
            bar = CounterBar()
            self.counters.addWidget(bar)
            self.bars.append(bar)
        for bar, counter in zip(self.bars, counters):
            bar.set_counter(counter, shown['color'])
        self.head.set_lines([] if not shown else [
            (shown['headline'], C.text, font(10.5, QFont.Weight.Bold)),
            (shown['description'], C.muted, font(9.5)),
            (shown['state'], shown['color'], font(9.5, QFont.Weight.Bold)),
            *[(line, flag['color'], font(9.5, QFont.Weight.Bold) if index == 0 else font(9))
              for flag in shown.get('flags') or [] for index, line in enumerate(flag_lines(flag))]])
        self.head.set_aside((shown.get('load') or {}).get('variants') or [])
        self.setToolTip((shown.get('load') or {}).get('tip') or '')
        self.speed.set_lines([(text, color, font(9)) for text, color in shown.get('speed') or []])
        self.steps.set_steps(shown.get('steps') or [])
        self.foot.set_lines([] if not shown else [(shown['note'], C.muted, font(9)),
                                                  (shown['command'], C.faint, font(8.5, mono=True))])
        parts = [widget.minimumHeight() for widget in (self.head, *self.bars, self.speed, self.steps, self.foot)
                 if not widget.isHidden()]
        self.setFixedHeight(2 * self.MARGIN + sum(parts) + self.SPACING * max(0, len(parts) - 1))
        self.update()

    def animating(self) -> bool:
        """Once a second while its job is live (its clocks move); never once it ended."""
        job = self.view.job
        if job is None or job.get('status') not in jobqueue.LIVE:
            return False
        second = int(time.time())
        due, self._second = second != self._second, second
        return due

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.paint_card(p)

    def contextMenuEvent(self, event):
        self.view.context_menu(event.globalPos())


def chain_sections(result: dict) -> list:
    """Eval tab sections of a chain's summary (a ``chain`` event, plus a batch entry's ``chain_*`` headline): its
    arrivals and success, then where the other runs ended, each with its share of all the chain's runs."""
    runs = result.get('runs') or result.get('chain_runs') or 0
    rows = [('success', result.get('success_rate'), f"{result.get('successes')}/{runs}",
             rate_color(result.get('success_rate')))]
    if result.get('chain_arrived') is not None:
        rate = result.get('chain_arrival_rate')
        rows.insert(0, (f"arrived {result.get('chain_target')}", rate, f"{result['chain_arrived']}/{runs}",
                        rate_color(rate)))
    sections = [('bars', 'eval-chain', rows)]
    failures = result.get('failures') or {}
    if failures:
        sections.append(('bars', f"Chain failures (share of all {runs} runs)", failure_rows(failures, runs)))
    if result.get('errors'):
        sections.append(('text', 'Chain errors', [(str(e), C.warn) for e in result['errors']]))
    return sections


def entry_summary(run: Run, status: str) -> list:
    """Charts-page sections of an evaluation batch's entry: what it measured, how long it took, what ran."""
    fields = {**run.entry, **(run.end or {})}
    value = run.eval_rate()
    rows = [(run.eval_rate_label(), value, fmt_pct(value) if value is not None else STATUS.get(status, ('', status))[1],
             rate_color(value) if value is not None else C.idle)]
    done, total = run.eval_done()
    if run.kind != 'report':
        unit = run.unit
        finished = run.eval_episodes() if status in FINISHED else None
        rows.append((unit, 1.0 if finished else (done / total if total else 0.0),
                     f"{finished}" if finished else f"{done}/{total}", C.eval))
    text = [(f"wall time {fmt_duration(fields.get('wall_seconds'))}" if fields.get('wall_seconds') else
             f"{STATUS.get(status, ('', status))[1]}", C.muted)]
    if fields.get('output'):
        text.append((f"output {fields['output']}", C.muted))
    if fields.get('resumed'):
        text.append(('measured by an earlier run of this batch (the result file was already there)', C.faint))
    for command in run.entry.get('command') or []:
        text.append(('$ ' + ' '.join(str(part) for part in command), C.faint))
    return [('bars', run.kind, rows), ('text', 'Details', text)]


TITLE_PLANS = 3     # running plans named in the window title; the rest are counted


def window_title(models: list, now: float) -> str:
    """The window title: the running plans with their progress, the first few by name (a compositor refuses a long
    title, and dozens of batch entries make one)."""
    running = [model for model in models if model.status() == 'running']
    if not running:
        return 'Triforce training'
    parts = [f"{model.fraction(now):.0%} {model.name}" for model in running[:TITLE_PLANS]]
    if len(running) > TITLE_PLANS:
        parts.append(f"+{len(running) - TITLE_PLANS} more")
    return ' · '.join(parts) + ' — Triforce training'


def running_rate(run: Run):
    """An evaluation's success so far: the family evaluation's running rate, or a chain's runs that reached the
    route's end over its runs done (None before the first one)."""
    if run.eval_progress is not None:
        return run.eval_progress.get('success_rate')
    done = (run.chain_progress or {}).get('done')
    return run.chain_progress.get('successes', 0) / done if done else None


def batch_headline(run: Run, compact: bool = False) -> str:
    """A finished batch entry's result in a few words: 'arrive 388/1000 = 38.8% · end 220/1000 = 22.0%' (compact:
    'arrive 38.8% · end 22.0%') or '98.3% · -0.12 ♥'."""
    fields = {**run.entry, **(run.end or {})}
    if run.kind == 'chain':
        runs = fields.get('chain_runs')
        parts = []
        if fields.get('chain_arrived') is not None:
            rate = f"{fields.get('chain_arrival_rate') or 0:.1%}"
            parts.append(f"arrive {rate}" if compact else f"arrive {fields['chain_arrived']}/{runs} = {rate}")
        if fields.get('chain_success_rate') is not None:
            rate = f"{fields['chain_success_rate']:.1%}"
            parts.append(f"end {rate}" if compact else f"end {fields.get('chain_successes')}/{runs} = {rate}")
        return ' · '.join(parts)
    if run.kind == 'eval' and fields.get('eval_success_rate') is not None:
        text = f"{fields['eval_success_rate']:.1%}"
        if fields.get('eval_health_change') is not None:
            text += f" · {fmt_hearts_change(fields['eval_health_change'])}"
        return text
    return ''


class RunRow(Clickable):
    """One specialist: status icon, name, phase, progress bar, numbers, success sparkline, eval pill."""
    HEIGHT = 56

    def __init__(self, view, index: int):
        super().__init__(index)
        self.view = view
        self.index = index
        self.shown = 0.0
        self.settled = False        # nothing left to animate until the folder's data changes (FolderView.poll)
        self.setFixedHeight(self.HEIGHT)

    def step(self):
        """Eases the bar toward the run's progress (called every frame while ``animating``)."""
        self.shown = ease(self.shown, self.target())

    def animating(self) -> bool:
        """While the run trains or evaluates, or its bar still eases; a settled row is not looked at again until
        its folder's data changes."""
        model = self.view.model
        if model is None or self.index >= len(model.runs) or self.settled:
            return False
        if model.run_status(model.runs[self.index]) in ACTIVE or abs(self.shown - self.target()) > 0.001:
            return True
        self.settled = True
        return False

    def target(self) -> float:
        """Bar fill: training progress, or episodes evaluated while evaluating."""
        model = self.view.model
        run = model.runs[self.index]
        return row_fraction(run, model.run_status(run), time.time())

    def paintEvent(self, _event):
        model = self.view.model
        if model is None or self.index >= len(model.runs):
            return
        run = model.runs[self.index]
        now, t = time.time(), self.view.owner.t
        status = model.run_status(run)
        color = STATUS.get(status, (C.muted, ''))[0]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.paint_card(p)
        if status in ACTIVE:
            p.fillRect(QRectF(rect.left() + 1, rect.top() + 10, 3, rect.height() - 20), color)
        width = rect.width()
        cy = rect.center().y()
        paint_status_icon(p, QPointF(rect.left() + 22, cy), status, t)

        # name + phase
        name_w = min(210.0, max(140.0, width * 0.2))
        p.setFont(font(11, QFont.Weight.Bold))
        p.setPen(C.text if status != 'pending' else C.muted)
        fm = p.fontMetrics()
        p.drawText(QPointF(rect.left() + 40, rect.top() + 23), fm.elidedText(run.name, Qt.TextElideMode.ElideRight,
                                                                          int(name_w)))
        p.setFont(font(9))
        p.setPen(color if status in ('failed', 'interrupted', 'lost') else C.muted)
        phase = row_phase(run, status, now)
        p.drawText(QPointF(rect.left() + 40, rect.top() + 41),
                   p.fontMetrics().elidedText(phase, Qt.TextElideMode.ElideRight, int(name_w)))

        # bar
        right_w = 320.0 if width > 760 else 150.0
        bar = QRectF(rect.left() + 40 + name_w + 14, cy - 8, max(60.0, width - name_w - right_w - 70), 16)
        label = row_bar_label(run, status, self.shown)
        hatch = 1.0 if status in ('early', 'failed', 'interrupted', 'lost') else None
        outcomes = row_outcomes(run)
        if outcomes is not None:            # a chain's entry: its runs by how they ended, as the chain card draws them
            paint_outcomes(p, bar, outcomes)
        elif status == 'starting':
            paint_bar(p, bar, 1.0, with_alpha(C.accent, 90), t, stripes=True, label=label)
        else:
            paint_bar(p, bar, self.shown, color, t,
                      ticks=run.target_iterations if status not in ('pending', 'evaluating') else 0,
                      label=label, hatch_to=hatch, stripes=status == 'evaluating', shimmer=status == 'training')

        # numbers
        nx = bar.right() + 16
        p.setFont(font(9.5, QFont.Weight.DemiBold))
        p.setPen(C.text if status != 'pending' else C.faint)
        p.drawText(QPointF(nx, rect.top() + 24), row_numbers(run, status))
        p.setFont(font(8.5))
        p.setPen(C.muted)
        p.drawText(QPointF(nx, rect.top() + 41), row_rate(run, status, now))

        if right_w >= 320:
            # success sparkline + eval
            spark = QRectF(rect.right() - 178, rect.top() + 12, 78, rect.height() - 24)
            points = run.series(success_key(run))
            if points:
                paint_sparkline(p, spark, points, rate_color(points[-1][1]))
            badge = row_badge(run, status)
            if badge is not None and badge[0] == 'pill':
                paint_pill(p, rect.right() - 12, cy - 10, badge[1], badge[2], 8.5, right=True)
            elif badge is not None:
                # latest success and hearts change (exit - entry), e.g. "89% -0.2♥", right-aligned after the sparkline;
                # below it the total change, which adds hearts picked up at full health (absent in older logs)
                _, parts, total = badge
                top = cy - 10 if total is None else cy - 17
                p.setFont(font(8.5, QFont.Weight.Bold))
                metrics = p.fontMetrics()
                x = rect.right() - 10
                for text, color in reversed(parts):
                    x -= metrics.horizontalAdvance(text)
                    p.setPen(color)
                    p.drawText(QRectF(x, top, metrics.horizontalAdvance(text) + 1, 20),
                               Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
                    x -= 6
                if total is not None:
                    p.setFont(font(7.5, QFont.Weight.DemiBold))
                    p.setPen(C.faint)
                    p.drawText(QRectF(rect.right() - 100, cy + 1, 90, 16),
                               Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, total)


def paint_outcomes(p: QPainter, bar: QRectF, outcomes: dict, with_runs: bool = False):
    """A chain's outcome bar (``chain_outcomes``): every run of it a block while there are 120 or fewer, else
    stretches; wins blue, stuck purple, deaths red, errors grey (``outcome_parts``), the runs still to come the
    empty track; its label on it."""
    total = outcomes['total']
    path = rounded(bar, bar.height() / 2)
    p.fillPath(path, C.track)
    p.save()
    p.setClipPath(path)
    parts = [(count, color) for count, color in outcome_parts(outcomes) if count > 0]
    if total <= 120:
        width = bar.width() / total
        gap = 2.0 if width > 6 else 0.0
        index = 0
        for count, color in parts:
            for _ in range(count):
                p.fillRect(QRectF(bar.left() + index * width, bar.top(), width - gap, bar.height()), color)
                index += 1
    else:
        x = bar.left()
        for count, color in parts:
            p.fillRect(QRectF(x, bar.top(), bar.width() * count / total, bar.height()), color)
            x += bar.width() * count / total
    p.restore()
    paint_bar_label(p, bar, outcome_text(outcomes, with_runs), 8.5 if bar.height() < 20 else 9.5)


def row_outcomes(run: Run) -> dict | None:
    """A chain entry's runs by how they ended so far (``chain_outcomes``; None for another entry, or before its
    first run ended)."""
    if run.kind != 'chain' and run.chain_start is None:
        return None
    return chain_outcomes(run.eval_done()[1], run.chain_progress, run.chain)


class OutcomeBar(QWidget):
    """A chain's runs by how they ended (``paint_outcomes``); before the first one ends a striped bar while it
    runs."""

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.outcomes: dict | None = None
        self.status = 'pending'
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        bar = QRectF(self.rect())
        if self.outcomes is not None:
            paint_outcomes(p, bar, self.outcomes, with_runs=True)
        else:
            running = self.status == 'running'
            paint_bar(p, bar, 1.0 if running else 0.0, STATUS.get(self.status, (C.muted, ''))[0], self.view.owner.t,
                      stripes=True, label='running' if running else '')


class TriforceTiles(QWidget):
    """How many of a chain's runs took each dungeon's triforce so far (``chain_tally``), in the route's order: a
    small bar a dungeon, filled by its share of the runs done (``rate_color``), its count on it."""

    GAP = 6.0

    def __init__(self):
        super().__init__()
        self.triforces: list[dict] = []
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, _event):
        if not self.triforces:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = min(92.0, (self.width() - self.GAP * (len(self.triforces) - 1)) / len(self.triforces))
        for index, item in enumerate(self.triforces):
            tile = QRectF(index * (width + self.GAP), 0, width, self.height())
            paint_bar(p, tile, item['share'] or 0.0, item['color'], 0.0, label=f"D{item['level']}  {item['runs']}")


class ReachBar(QWidget):
    """The furthest route step a chain's run reached (``chain_tally``): a bar of the route's steps, its step and
    room on it."""

    def __init__(self):
        super().__init__()
        self.furthest: dict | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, _event):
        if self.furthest is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        paint_bar(p, QRectF(self.rect()), self.furthest['fraction'] or 0.0, C.eval, 0.0, label=self.furthest['label'])


class ChainCard(Clickable):
    """A plan's eval-chain (a standalone chain, the 250-run test's, a round's): its name, run count, time, runs a
    second and time left; its runs by how they ended (``OutcomeBar``); from a chain's tally on, the runs that took
    each dungeon's triforce (``TriforceTiles``) and the furthest route step reached (``ReachBar``); a finished
    chain's success and first failures."""

    TOP = RunRow.HEIGHT + 12         # three lines on the left: name, runs, time and throughput
    TILES, REACH, ROW_GAP = 22, 16, 8

    def __init__(self, view):
        super().__init__('round')
        self.view = view
        self.lines: list[tuple[str, QColor]] = []
        self.outcomes = OutcomeBar(view)
        self.tiles = TriforceTiles()
        self.reach = ReachBar()
        for child in (self.outcomes, self.tiles, self.reach):
            child.setParent(self)
        self.tally: dict | None = None
        self.setFixedHeight(self.TOP)

    def refresh(self):
        chain = self.view.model.chain() if self.view.model else None
        self.lines = chain_lines(chain)
        self.tally = None if chain is None else chain_tally(chain['progress'])
        self.outcomes.outcomes = None if chain is None else chain_outcomes(chain['runs'], chain['progress'],
                                                                            chain['result'])
        self.outcomes.status = 'pending' if chain is None else chain['status']
        self.tiles.triforces = (self.tally or {}).get('triforces') or []
        self.reach.furthest = (self.tally or {}).get('furthest')
        self.tiles.setVisible(bool(self.tiles.triforces))
        self.reach.setVisible(self.reach.furthest is not None)
        self.setFixedHeight(self.TOP + self._tally_height() + (len(self.lines) * 18 + 6 if self.lines else 0))
        self.setVisible(chain is not None)
        self._place()
        self.update()

    def _tally_height(self) -> int:
        return sum(height + self.ROW_GAP for child, height in ((self.tiles, self.TILES), (self.reach, self.REACH))
                   if not child.isHidden())

    def _columns(self) -> tuple[float, float]:
        """(left of the bars, right of the bars): the name column, then the bars to the edge but for a finished
        chain's "NN% success"."""
        name_w = min(210.0, max(140.0, self.width() * 0.2))
        chain = self.view.model.chain() if self.view.model else None
        right_w = QFontMetrics(font(9.5, QFont.Weight.DemiBold)).horizontalAdvance('100.0% success') + 32.0 if (
            chain and chain['result']) else 0.0
        return 40 + name_w + 14, self.width() - 16 - right_w

    def _place(self):
        left, right = self._columns()
        self.outcomes.setGeometry(int(left), self.TOP // 2 - 8, int(max(60.0, right - left)), 16)
        y = self.TOP - 4
        for child, height in ((self.tiles, self.TILES), (self.reach, self.REACH)):
            if not child.isHidden():
                child.setGeometry(int(left), y, int(max(60.0, self.width() - 16 - left)), height)
                y += height + self.ROW_GAP

    def resizeEvent(self, _event):
        self._place()

    def animating(self) -> bool:
        chain = self.view.model.chain() if self.view.model else None
        return bool(chain) and chain['status'] == 'running'

    def paintEvent(self, _event):
        model = self.view.model
        chain = model.chain() if model else None
        if chain is None:
            return
        t, now = self.view.owner.t, time.time()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.paint_card(p)
        status = chain['status']
        icon_status = status if status != 'running' else 'evaluating'
        cy = rect.top() + self.TOP / 2
        paint_status_icon(p, QPointF(rect.left() + 22, cy), icon_status, t)
        name_w = min(210.0, max(140.0, rect.width() * 0.2))
        p.setFont(font(11, QFont.Weight.Bold))
        p.setPen(C.text if status != 'pending' else C.muted)
        p.drawText(QPointF(rect.left() + 40, rect.top() + 23), 'eval-chain')
        p.setFont(font(9))
        p.setPen(C.muted)
        # Second line: the run count; third: elapsed time, runs a second, time left (each elided to the name column).
        sub, timing = chain_caption(chain, now)
        metrics = p.fontMetrics()
        p.drawText(QPointF(rect.left() + 40, rect.top() + 41),
                   metrics.elidedText(sub, Qt.TextElideMode.ElideRight, int(name_w)))
        if timing:
            p.drawText(QPointF(rect.left() + 40, rect.top() + 57),
                       metrics.elidedText(' · '.join(timing), Qt.TextElideMode.ElideRight, int(name_w)))
        # The tally's rows: their names in the name column, beside the tiles and the furthest step's bar.
        for child, name in ((self.tiles, 'triforces'), (self.reach, 'furthest step')):
            if not child.isHidden():
                p.drawText(QRectF(rect.left() + 40, child.y(), name_w, child.height()), Qt.AlignmentFlag.AlignVCenter,
                           name)
        result = chain['result']
        if result is not None:
            p.setFont(font(9.5, QFont.Weight.DemiBold))
            p.setPen(rate_color(result.get('success_rate')))
            p.drawText(QPointF(self.outcomes.geometry().right() + 16, cy + 5),
                       f"{fmt_pct(result.get('success_rate'))} success")
        p.setFont(font(9, mono=True))
        y = rect.top() + self.TOP + self._tally_height() + 2
        for text, line_color in self.lines:
            p.setPen(line_color)
            p.drawText(QPointF(rect.left() + 40, y + 12),
                       p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(rect.width() - 60)))
            y += 18


# A chart line is stroked LINE_PIECE segments at a time, and the area under it filled without antialiasing.  Qt
# strokes a polyline as one outline and fills it scanline by scanline, antialiased: a family whose success swings 0 to
# 1 every iteration (wallmaster: 2 episodes an iteration) made one whose 2,000 segments cross every scanline, 250 ms a
# chart and 1-3 s a run's eight (the owner, Dec 7: "a big UI hang" on picking it); in pieces of 8, 10-30 ms.  The area
# is a faint gradient under the antialiased line: its own edge needs none (100-250 ms -> 5).
LINE_PIECE = 8


def decimate(points: list, x0: float, xspan: float, columns: int) -> tuple[list, list]:
    """A series as a chart ``columns`` pixels wide can show it: (line, top).  ``line`` keeps each pixel column's
    first, lowest, highest and last point, in order: the line through them covers the pixels the line through all of
    them does.  ``top``: each column's highest point, the outline of the area under the line."""
    line, top = [], []
    scale = columns / xspan
    start, count = 0, len(points)
    while start < count:
        column = int((points[start][0] - x0) * scale)
        end = start + 1
        while end < count and int((points[end][0] - x0) * scale) == column:
            end += 1
        low = high = start
        for index in range(start + 1, end):
            value = points[index][1]
            if value < points[low][1]:
                low = index
            elif value > points[high][1]:
                high = index
        line.extend(points[index] for index in sorted({start, low, high, end - 1}))
        top.append(points[high])
        start = end
    return line, top


class LineChart(QWidget):
    """Small line chart: x = iteration.  Its title in capitals unless ``upper`` is off (a room's: '7x0d W' is the
    owner's notation)."""

    def __init__(self, title: str, fmt=lambda v: f'{v:.2f}', *, scale='auto', legend_below=False,
                 empty='no data yet', upper: bool = True):
        super().__init__()
        self.title = title
        self.upper = upper
        self.scale = scale
        self.fmt = fmt
        self.legend_below = legend_below
        self.empty = empty
        self.legend_series: list[dict] = []
        self.series: list[dict] = []
        self.hlines: list[tuple[float, QColor, str]] = []
        self.overlay = ''
        self.setMinimumHeight(150)

    def set_data(self, series: list[dict], hlines=(), overlay: str = ''):
        """``overlay``: when set, the chart is greyed out under this text (e.g. while ignoring startup)."""
        self.legend_series = series
        self.series = [s for s in series if s['points']]
        self.hlines = list(hlines)
        self.overlay = overlay
        self.update()

    def y_bounds(self) -> tuple[float, float]:
        return chart_bounds(self.scale, self.series, self.hlines)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        self._paint_chart(p, rect)
        if self.overlay:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(with_alpha(C.bg, 200))
            p.drawRoundedRect(rect, 8, 8)
            p.setFont(font(10, QFont.Weight.Bold))
            p.setPen(C.muted)
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.overlay)

    def _paint_chart(self, p: QPainter, rect: QRectF):
        """Frame, title, legend, grid lines and series."""
        p.setPen(QPen(C.border, 1))
        p.setBrush(C.bg)
        p.drawRoundedRect(rect, 8, 8)
        p.setFont(font(9, QFont.Weight.Bold))
        p.setPen(C.muted)
        title = self.title.upper() if self.upper else self.title
        p.drawText(QPointF(rect.left() + 12, rect.top() + 20), title)
        if self.legend_below:
            # Dedicated rows keep the metric definitions visible even in narrow windows or historical logs.
            p.setFont(font(8.5, QFont.Weight.DemiBold))
            for i, series in enumerate(self.legend_series):
                value = self.fmt(series['points'][-1][1]) if series['points'] else 'unavailable'
                p.setPen(series['color'] if series['points'] else C.faint)
                p.drawText(QPointF(rect.left() + 12, rect.top() + 39 + i * 18),
                           f"{series['label']}: {value}")
            legend_height = len(self.legend_series) * 18 + 4
        else:
            # Legend: last values, right to left while they fit beside the title.
            limit = rect.left() + 12 + p.fontMetrics().horizontalAdvance(title) + 12
            x = rect.right() - 10
            p.setFont(font(8.5, QFont.Weight.DemiBold))
            for series in reversed(self.series):
                text = f"{series['label']} {self.fmt(series['points'][-1][1])}"
                width = p.fontMetrics().horizontalAdvance(text)
                if x - width < limit:
                    break
                p.setPen(series['color'])
                p.drawText(QPointF(x - width, rect.top() + 20), text)
                x -= width + 14
            legend_height = 0
        plot = QRectF(rect.left() + 46, rect.top() + 32 + legend_height,
                      rect.width() - 60, rect.height() - 52 - legend_height)
        if not self.series or plot.width() < 20 or plot.height() < 20:
            p.setFont(font(9))
            p.setPen(C.faint)
            p.drawText(plot, Qt.AlignmentFlag.AlignCenter, self.empty)
            return
        x0 = min(s['points'][0][0] for s in self.series)        # points run in iteration order
        x1 = max(s['points'][-1][0] for s in self.series)
        y0, y1 = self.y_bounds()
        xspan, yspan = (x1 - x0) or 1, (y1 - y0) or 1

        def at(px, py):
            return QPointF(plot.left() + (px - x0) / xspan * plot.width(),
                           plot.bottom() - (min(y1, max(y0, py)) - y0) / yspan * plot.height())

        p.setFont(font(8))
        ticks = chart_ticks(self.scale, y0, y1)
        for i, value in enumerate(ticks):
            y = plot.bottom() - plot.height() * i / (len(ticks) - 1)
            p.setPen(QPen(with_alpha(C.border, 200), 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(C.faint)
            p.drawText(QRectF(rect.left() + 2, y - 8, 40, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       self.fmt(value))
        p.drawText(QRectF(plot.left(), plot.bottom() + 3, 60, 14), Qt.AlignmentFlag.AlignLeft, f"it {x0:g}")
        p.drawText(QRectF(plot.right() - 60, plot.bottom() + 3, 60, 14), Qt.AlignmentFlag.AlignRight, f"it {x1:g}")
        for value, color, label in self.hlines:
            if not y0 <= value <= y1:
                continue
            y = at(x0, value).y()
            p.setPen(QPen(color, 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.drawText(QRectF(plot.left() + 4, y - 15, 160, 14), Qt.AlignmentFlag.AlignLeft, label)
        columns = max(1, int(plot.width()))
        for series in self.series:
            points = series['points']
            line, top = decimate(points, x0, xspan, columns)
            if series.get('area') and len(points) > 1:
                gradient = QLinearGradient(0, plot.top(), 0, plot.bottom())
                gradient.setColorAt(0, with_alpha(series['color'], 70))
                gradient.setColorAt(1, with_alpha(series['color'], 0))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(gradient)
                p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
                p.drawPolygon(QPolygonF([at(*point) for point in top] + [at(top[-1][0], y0), at(top[0][0], y0)]))
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
            pen = QPen(with_alpha(series['color'], series.get('alpha', 255)), series.get('width', 2.0))
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)        # the pieces meet without overlapping
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            if len(points) == 1:
                p.setBrush(series['color'])
                p.drawEllipse(at(*points[0]), 3, 3)
            else:
                corners = [at(*point) for point in line]
                for start in range(0, len(corners) - 1, LINE_PIECE):
                    p.drawPolyline(QPolygonF(corners[start:start + LINE_PIECE + 1]))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(series['color'])
                p.drawEllipse(at(*points[-1]), 3, 3)


class BarList(QWidget):
    """Painted sections: ('bars', title, [(label, value 0..1 or None, text, color)]), ('grid', title,
    [(label, value)]), ('table', title, [[column names], [(text, color)] a row...]), ('text', title,
    [(text, color)])."""
    ROW = 24
    TABLE_ROW = 21

    def __init__(self):
        super().__init__()
        self.sections = []
        self.empty = 'nothing yet'

    def set_sections(self, sections, empty='nothing yet'):
        self.sections = sections
        self.empty = empty
        self._resize()
        self.update()

    def resizeEvent(self, _event):
        self._resize()

    def _layout(self, width: float):
        """[(kind, y, height, payload)], total height."""
        items, y = [], 14.0
        fm = QFontMetrics(font(9))
        for kind, title, rows in self.sections:
            items.append(('title', y, 22, title))
            y += 26
            if kind == 'bars':
                for row in rows:
                    items.append(('bar', y, self.ROW, row))
                    y += self.ROW
            elif kind == 'grid':
                cell_w, cell_h = 64.0, 24.0
                per_row = max(1, int((width - 28) // (cell_w + 4)))
                for i, cell in enumerate(rows):
                    items.append(('cell', y + (i // per_row) * (cell_h + 4), cell_h, (i % per_row, cell_w, cell)))
                y += math.ceil(len(rows) / per_row) * (cell_h + 4) if rows else 0
            elif kind == 'table':
                # each column as wide as its widest text; the first (the row's name) gives way when they don't fit
                header, *body = rows
                heading = QFontMetrics(font(8, QFont.Weight.DemiBold))
                widths = [max([heading.horizontalAdvance(name.upper())]
                              + [fm.horizontalAdvance(row[i][0]) for row in body]) + 16.0
                          for i, name in enumerate(header)]
                widths[0] = max(60.0, min(widths[0], width - 28 - sum(widths[1:])))
                for i, row in enumerate([header, *body]):
                    items.append(('row', y, self.TABLE_ROW, (row, widths, i == 0)))
                    y += self.TABLE_ROW
            else:
                for text, color in rows:
                    height = fm.boundingRect(0, 0, int(width - 28), 10000, int(Qt.TextFlag.TextWordWrap), text).height()
                    items.append(('text', y, height + 4, (text, color)))
                    y += height + 6
            y += 14
        return items, y

    def _resize(self):
        _, height = self._layout(self.width())
        self.setMinimumHeight(int(height) + 10)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = self.width()
        if not self.sections:
            p.setFont(font(10))
            p.setPen(C.faint)
            p.drawText(QRectF(0, 20, width, 30), Qt.AlignmentFlag.AlignCenter, self.empty)
            return
        items, _ = self._layout(width)
        label_w = min(200.0, width * 0.32)
        # value text column: 100 px, wider for long texts (e.g. heart drops), up to 45% of the width
        p.setFont(font(9, QFont.Weight.DemiBold))
        text_w = max([100.0] + [p.fontMetrics().horizontalAdvance(payload[2]) + 4.0
                                for kind, _, _, payload in items if kind == 'bar'])
        text_w = min(text_w, max(100.0, width * 0.45))
        for kind, y, height, payload in items:
            if kind == 'title':
                p.setFont(font(9, QFont.Weight.Bold))
                p.setPen(C.muted)
                p.drawText(QPointF(14, y + 16), payload.upper())
            elif kind == 'bar':
                label, value, text, color = payload
                p.setFont(font(9))
                p.setPen(C.text)
                p.drawText(QRectF(14, y, label_w - 8, height), Qt.AlignmentFlag.AlignVCenter,
                           p.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, int(label_w - 8)))
                bar = QRectF(14 + label_w, y + 6, max(40.0, width - label_w - text_w - 30), height - 12)
                paint_bar(p, bar, value or 0.0, color, 0.0)
                p.setFont(font(9, QFont.Weight.DemiBold))
                p.setPen(color if value is not None else C.faint)
                p.drawText(QRectF(bar.right() + 10, y, text_w, height), Qt.AlignmentFlag.AlignVCenter, text)
            elif kind == 'cell':
                column, cell_w, (label, value) = payload
                cell = QRectF(14 + column * (cell_w + 4), y, cell_w, height)
                color = rate_color(value)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(with_alpha(color, 60 + int(150 * (value or 0))))
                p.drawRoundedRect(cell, 5, 5)
                p.setFont(font(8, QFont.Weight.DemiBold))
                p.setPen(C.text)
                p.drawText(cell, Qt.AlignmentFlag.AlignCenter, label)
            elif kind == 'row':
                cells, widths, header = payload
                x = 14.0
                p.setFont(font(8, QFont.Weight.DemiBold) if header else font(9))
                for i, (cell, cell_w) in enumerate(zip(cells, widths)):
                    text, color = (cell.upper(), C.muted) if header else cell
                    box = QRectF(x, y, cell_w - 16, height) if i == 0 else QRectF(x, y, cell_w, height)
                    p.setPen(color)
                    p.drawText(box, (Qt.AlignmentFlag.AlignLeft if i == 0 else Qt.AlignmentFlag.AlignRight)
                               | Qt.AlignmentFlag.AlignVCenter,
                               p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(box.width())))
                    x += cell_w
                if header:
                    p.setPen(QPen(C.border, 1))
                    p.drawLine(QPointF(14, y + height - 1), QPointF(x, y + height - 1))
            else:
                text, color = payload
                p.setFont(font(9))
                p.setPen(color)
                p.drawText(QRectF(14, y, width - 28, height), int(Qt.TextFlag.TextWordWrap), text)


class FolderCombo(QComboBox):
    """The log folder dropdown. Its list is a scrolling list no taller than the window: Fusion's own popup grows to
    fit every folder (``combobox-popup: 0`` in the stylesheet switches to the list popup, which honours
    ``maxVisibleItems``), and with 100+ log folders it ran off the screen."""

    def showPopup(self):
        row = max(self.view().sizeHintForRow(0), self.fontMetrics().height() + 6)
        self.setMaxVisibleItems(max(5, (self.window().height() - 40) // row))
        super().showPopup()


def scrolling(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(widget)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return area


class DetailPane(QWidget):
    """Selected run (or the whole round): charts, evaluation, rooms, console log, events.  The window redraws the
    selected run on every progress event of its plan; the Rooms and Events tabs, costly and unseen most of the time,
    are filled only while shown (``_when_shown``)."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.title = QLabel()
        self.title.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.title)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

        self.charts = {key: LineChart(title, fmt, scale=scale, empty=empty)
                       for key, (title, fmt, scale, empty) in CHARTS.items()}
        self.charts['success'].setToolTip(SUCCESS_NOTE)
        self.charts['bombs'].setToolTip(
            'Means per completed episode in each PPO iteration.\n'
            'Placed: bombs Link placed. Hits: enemy hits credited to bombs (the look-ahead credits a bomb\'s hits '
            'to the step that placed it). Misses: bombs that hit nothing.\n'
            'Damage: what those hits took off, in wood-sword hits (an enemy\'s HP lost; a kill counts the HP it had '
            'left). A bomb takes 4 off; damage per hit near 4 means the bombs hit tough enemies.')
        self.charts['bomb_reward'].setToolTip(
            'The bomb reward terms per completed episode, from the counts: earned = 0.5 per bomb hit '
            '(reward-bomb-hit) + 0.75 per forced drop armed (reward-armed-bomb-drop) + 0.5 per bomb pickup '
            '(reward-gained-bombs); cost = -0.25 per bomb placed (penalty-bomb-used); net = earned + cost.\n'
            'Net above zero: bombs pay for themselves.')
        grid_page = QWidget()
        grid = QGridLayout(grid_page)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.setSpacing(10)
        wide = ()
        row = col = 0
        for chart in self.charts.values():
            if chart in wide and col:
                row, col = row + 1, 0
            grid.addWidget(chart, row, col, 1, 2 if chart in wide else 1)
            if chart in wide or col:
                row, col = row + 1, 0
            else:
                col = 1
        self.summary = BarList()
        self.chart_stack = QStackedWidget()
        self.chart_stack.addWidget(scrolling(grid_page))
        self.chart_stack.addWidget(scrolling(self.summary))
        self.tabs.addTab(self.chart_stack, 'Charts')

        self.evaluation = BarList()
        self.tabs.addTab(scrolling(self.evaluation), 'Eval')

        # A family's training per start room and door (``room_sections``), each room's success over training below.
        self.rooms = BarList()
        self.room_charts: list[LineChart] = []
        rooms_page = QWidget()
        rooms_layout = QVBoxLayout(rooms_page)
        rooms_layout.setContentsMargins(0, 0, 0, 10)
        rooms_layout.addWidget(self.rooms)
        self.room_grid = QGridLayout()
        self.room_grid.setContentsMargins(10, 0, 10, 0)
        self.room_grid.setSpacing(10)
        rooms_layout.addLayout(self.room_grid)
        rooms_layout.addStretch(1)
        self.rooms_tab = scrolling(rooms_page)
        self.tabs.addTab(self.rooms_tab, 'Rooms')

        mono = font(9, mono=True)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(mono)
        self.log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.log.setMaximumBlockCount(5000)
        self.tabs.addTab(self.log, 'Log')
        self.events = QPlainTextEdit()
        self.events.setReadOnly(True)
        self.events.setFont(mono)
        self.events.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.tabs.addTab(self.events, 'Events')

        self._key = None
        self.skip_startup = True        # Window's 'skip startup' checkbox
        self._log_signature = None
        self._pending: dict[int, object] = {}       # tab index -> what fills it once it is shown
        self.tabs.currentChanged.connect(self._fill_pending)

    def _when_shown(self, page: QWidget, fill):
        """Fills ``page``'s tab now while it is shown, else once it is picked."""
        index = self.tabs.indexOf(page)
        if self.tabs.currentIndex() == index:
            self._pending.pop(index, None)
            fill()
        else:
            self._pending[index] = fill

    def _fill_pending(self, index: int):
        fill = self._pending.pop(index, None)
        if fill is not None:
            fill()

    def refresh(self, model: Training, selection, force: bool = False, job: dict | None = None,
                place: int | None = None):
        """Shows ``selection`` (a run index or 'round') of ``model``; a queue ``job`` without a log folder (no
        ``model``) by its card (``job_sections``)."""
        if (model is None or not model.plan) and job is not None:
            view = job_view(job, time.time(), place)
            key = ('job', json.dumps(view, default=str, sort_keys=True))
            if key != self._key or force:
                self._key = key
                self._show_job(job, view)
            return
        key = (id(model), selection, model.version if model else None)
        if key != self._key or force:
            self._key = key
            if model is None or not model.plan:
                self._clear()
                return
            if selection == 'round' or not isinstance(selection, int) or selection >= len(model.runs):
                self._show_round(model)
            else:
                self._show_run(model, model.runs[selection])
        self._refresh_log(model, selection)

    def _clear(self):
        """Nothing is selected (e.g. [currently running] with nothing shown): every tab is emptied, so nothing stale
        stays; the next selection fills them again."""
        self.title.setText('')
        for chart in self.charts.values():
            chart.set_data([])
        self.summary.set_sections([], '')
        self.evaluation.set_sections([], '')
        self.events.clear()
        self.log.clear()
        self._log_signature = None
        self._pending.clear()
        self._show_rooms(None, empty='')

    def _show_job(self, job: dict, view: dict):
        """A queue job without a log folder: its card (``job_view``: its counters as bars, its steps, who, what and
        where) is all there is to show."""
        self._clear()
        label = STATUS.get(job.get('status'), (C.muted, job.get('status')))[1]
        self.title.setText(f"<span style='font-size:15pt; font-weight:700'>{job.get('name') or ''}</span>"
                           f"&nbsp;&nbsp;<span style='color:{view['color'].name()}; font-weight:700'>"
                           f"{label}</span><br><span style='color:{C.faint.name()}'>{job.get('cwd') or ''}</span>")
        self.chart_stack.setCurrentIndex(1)
        self.summary.set_sections(job_sections(view))
        self.evaluation.set_sections([], 'no log folder')

    # -- run

    def _show_run(self, model: Training, run: Run):
        status = model.run_status(run)
        color, label = STATUS.get(status, (C.muted, status))
        where = (run.start or {}).get('run_dir') or run.entry.get('output') or run.entry.get('run_dir') or ''
        self.title.setText(f"<span style='font-size:15pt; font-weight:700'>{run.name}</span>"
                           f"&nbsp;&nbsp;<span style='color:{color.name()}; font-weight:700'>{label}</span>"
                           f"<br><span style='color:{C.faint.name()}'>{where}</span>")
        # An evaluation batch's entry has no training charts: its summary instead.
        self.chart_stack.setCurrentIndex(1 if run.kind else 0)
        if run.kind:
            self.summary.set_sections(entry_summary(run, status), 'nothing yet')
        # Skip startup: leave the run's first STARTUP_ITERATIONS out of the charts.
        skip, overlay = startup_skip(run, status, self.skip_startup)
        for key, (series, hlines) in run_chart_data(run, skip).items():
            self.charts[key].set_data(series, hlines, overlay)
        self.evaluation.set_sections(run_eval_sections(run), 'not evaluated yet')
        self._when_shown(self.rooms_tab, lambda: self._show_rooms(run, skip, overlay))
        self._when_shown(self.events, lambda: self._set_events([(run.name, event) for event in run.events]))

    def _show_rooms(self, run: Run | None, skip: int = 0, overlay: str = '',
                    empty: str = 'pick a family: its training per start room and door'):
        """The Rooms tab: a family's table (``room_sections``) over each room's success chart (``room_chart_data``,
        ``skip`` and ``overlay`` as the Charts tab's); ``empty`` without a run (a plan picked, nothing)."""
        sections, charts = (room_sections(run), room_chart_data(run, skip)) if run is not None else ([], [])
        self.rooms.set_sections(sections, "no per-room numbers in this run's progress events" if run is not None
                                else empty)
        while len(self.room_charts) > len(charts):
            chart = self.room_charts.pop()
            self.room_grid.removeWidget(chart)
            chart.deleteLater()
        while len(self.room_charts) < len(charts):
            chart = LineChart('', fmt_pct, scale='success', upper=False)
            chart.setToolTip(ROOM_NOTE)
            self.room_grid.addWidget(chart, len(self.room_charts) // 2, len(self.room_charts) % 2)
            self.room_charts.append(chart)
        for chart, (title, series) in zip(self.room_charts, charts):
            chart.title = title
            chart.set_data(series, [], overlay)

    # -- round

    def _show_round(self, model: Training):
        status = model.status()
        color, label = STATUS.get(status, (C.muted, status))
        self.title.setText(f"<span style='font-size:15pt; font-weight:700'>{model.name}</span>"
                           f"&nbsp;&nbsp;<span style='color:{color.name()}; font-weight:700'>{label}</span>"
                           f"<br><span style='color:{C.faint.name()}'>{model.dir}</span>")
        self.chart_stack.setCurrentIndex(1)
        evals, train, sps, wall, linger = [], [], [], [], []
        speeds = [run.sps() or 0 for run in model.runs]
        walls = [((run.finished_ts or time.time()) - run.started_ts) if run.started_ts else 0 for run in model.runs]
        for run, speed, seconds in zip(model.runs, speeds, walls):
            value = run.eval_rate()
            episodes = run.eval_episodes()
            ev = run.eval or {}
            text = f"{fmt_pct(value)}" + (f" · {episodes} ep" if episodes else '')
            if ev.get('health_change') is not None:
                text += f" · {fmt_hearts_pair(ev['health_change'], ev.get('health_change_total'))}"
            evals.append((run.name, value, text, rate_color(value)))
            linger.append((f'{run.name}: {fmt_linger(ev)}',
                           C.warn if ev.get('linger_max_steps') is not None else C.faint))
            value = run.train_success()
            real = run.last('health_change')
            hearts = '' if real is None else ' ' + fmt_hearts_pair(real, run.last('health_change_total'))
            train.append((run.name, value, fmt_pct(value) + hearts, rate_color(value)))
            sps.append((run.name, speed / max(speeds) if speed and max(speeds) else None,
                        f"{speed:,.0f}" if speed else '–', C.accent))
            wall.append((run.name, seconds / max(walls) if seconds and max(walls) else None,
                         fmt_duration(seconds) if seconds else '–', C.muted))
        chain = model.chain()
        tallied = [] if chain is None else chain_tally_sections(
            chain_outcomes(chain['runs'], chain['progress'], chain['result']), chain_tally(chain['progress']))
        if model.runs:
            self.summary.set_sections([('bars', 'Eval success', evals),
                                       ('text', 'Eval no progress (action steps)', linger),
                                       ('bars', 'Training success (last)', train),
                                       ('bars', 'Steps / second', sps), ('bars', 'Wall time', wall)])
        else:                       # a plan without runs (an eval-chain, the 250-run test's): its runs so far
            self.summary.set_sections(tallied, 'no run finished yet')

        sections = []
        if model.is_batch:
            rows = []
            for run, status in zip(model.runs, model.statuses()):
                value = run.eval_rate()
                text = batch_headline(run) or (f"{run.eval_rate_label()} {fmt_pct(value)}" if value is not None
                                               else STATUS.get(status, (C.muted, status))[1])
                rows.append((run.name, value, text,
                             rate_color(value) if value is not None else STATUS.get(status, (C.muted, ''))[0]))
            sections.append(('bars', 'Evaluations', rows))
        sections += tallied
        if chain and chain['result']:
            sections += chain_sections(chain['result'])
        errors = [(str(e.get('message', '')), C.bad) for e in model.round_errors()]
        for run in model.runs:
            errors += [(f"{run.name}: {e.get('message', '')}", C.bad) for e in run.errors]
        if errors:
            sections.append(('text', 'Errors', errors))
        self.evaluation.set_sections(sections, 'no chain results yet')

        def events():
            merged = [('round', event) for event in model.round_events]
            for run in model.runs:
                merged += [(run.name, event) for event in run.events
                           if event.get('event') not in ('progress', 'eval_progress')]
            merged.sort(key=lambda item: item[1].get('ts', 0))
            self._set_events(merged)
        self._when_shown(self.events, events)
        self._show_rooms(None)

    # -- text tabs

    def _set_events(self, events: list[tuple[str, dict]]):
        bar = self.events.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4
        lines = []
        for source, event in events[-600:]:
            kind = str(event.get('event', ''))
            color = EVENT_COLORS.get(kind, C.text).name()
            text = describe(event).replace('&', '&amp;').replace('<', '&lt;')
            lines.append(f"<span style='color:{C.faint.name()}'>{fmt_clock(event.get('ts'))}</span>&nbsp;&nbsp;"
                         f"<span style='color:{C.muted.name()}'>{source:<17}</span>&nbsp;"
                         f"<span style='color:{color}'>{kind:<17}</span>&nbsp;{text}".replace('  ', '&nbsp;&nbsp;'))
        self.events.setUpdatesEnabled(False)
        self.events.clear()
        self.events.appendHtml('<br>'.join(lines))
        self.events.setUpdatesEnabled(True)
        if at_bottom:
            bar.setValue(bar.maximum())

    def _refresh_log(self, model: Training, selection):
        if model is None:
            return
        if isinstance(selection, int) and selection < len(model.runs):
            path = model.runs[selection].log_path
        else:
            path = model.log_path
        try:
            stat = path.stat() if path else None
        except OSError:
            stat = None
        signature = (str(path), stat.st_size if stat else None, stat.st_mtime_ns if stat else None)
        if signature == self._log_signature:
            return
        self._log_signature = signature
        bar = self.log.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4
        self.log.setPlainText(read_tail(path) if stat else f'(no console log: {path})')
        if at_bottom or signature[0] != getattr(self, '_log_path', None):
            bar.setValue(bar.maximum())
        self._log_path = signature[0]


class FolderView(QWidget):
    """One entry of the left column: a queue job without a log folder: its card (``JobCard``: its bars and steps);
    a job with one: one box (the ``Header`` drawing ``job_box``), then its folder's rows and eval-chain card; a log
    folder no job owns: its header, rows and eval-chain card.  ``key``: the job's (``job_key``), else the folder's
    path (None for the empty view)."""

    def __init__(self, owner, model: 'Training | None', job: dict | None = None, place: int | None = None):
        super().__init__()
        self.owner = owner
        self.model = model
        self.job, self.place = job, place
        self.key = job_key(job) if job is not None else (model.dir if model else None)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.job_card = JobCard(self)
        self.job_card.clicked.connect(self._clicked)
        self.job_card.setVisible(job is not None and model is None)
        layout.addWidget(self.job_card)
        self.header = Header(self)
        self.header.clicked.connect(self._clicked)
        self.header.setVisible(model is not None or job is None)
        self.header.refresh()
        layout.addWidget(self.header)
        self.rows_layout = QVBoxLayout()
        self.rows_layout.setSpacing(6)
        layout.addLayout(self.rows_layout)
        self.chain_card = ChainCard(self)
        self.chain_card.clicked.connect(self._clicked)
        self.chain_card.setVisible(False)
        layout.addWidget(self.chain_card)
        self.rows: list[RunRow] = []
        self.rebuild_rows()

    @property
    def dir(self) -> Path | None:
        return self.model.dir if self.model else None

    def set_job(self, job: dict, place: int | None) -> bool:
        """The job's row as of the queue's last read; once it has a log folder its card becomes the one box (the
        header drawing ``job_box``) over the folder's rows (True when it just got it)."""
        self.job, self.place = job, place
        folder = job_folder(job)
        attached = self.model is None and folder is not None
        if attached:
            self.model = Training(folder)
            self.header.setVisible(True)
            self.job_card.setVisible(False)
        if self.model is None:
            self.job_card.refresh()
        else:
            self.header.settled = False
            self.header.refresh()
        return attached

    def _clicked(self, key):
        self.owner.select(self, key)

    def rebuild_rows(self):
        count = len(self.model.runs) if self.model else 0
        while len(self.rows) > count:
            row = self.rows.pop()
            self.rows_layout.removeWidget(row)
            row.deleteLater()
        while len(self.rows) < count:
            row = RunRow(self, len(self.rows))
            row.clicked.connect(self._clicked)
            self.rows_layout.addWidget(row)
            self.rows.append(row)
        for row in self.rows:
            row.shown = 0.0
            row.settled = False

    def poll(self, force: bool = False) -> bool:
        """Reads new events; True if anything changed.  What changed is repainted here: the frame timer only
        repaints what animates."""
        if self.model is None:
            self.header.update()
            return False
        changed = self.model.poll()
        if len(self.rows) != len(self.model.runs):
            self.rebuild_rows()
        if changed or force:
            self.chain_card.refresh()
            self.header.settled = False
            self.header.refresh()
            for row in self.rows:
                row.settled = False
                row.update()
        return changed

    def frame(self):
        """One animation frame: only what animates is stepped and repainted (a live job's card once a second, a live
        plan's header, a run that is training or evaluating, a bar still easing)."""
        if self.job_card.animating():           # once a second while the job is live: its clocks move
            if self.model is None:
                self.job_card.refresh()
            else:
                self.header.update()
        if self.header.animating():
            self.header.step()
            self.header.update()
        for row in self.rows:
            if row.animating():
                row.step()
                row.update()
        if self.chain_card.isVisible() and self.chain_card.animating():
            self.chain_card.update()

    def show_selection(self, key):
        """Highlights ``key`` (a run index or 'round'); None when another entry holds the selection."""
        for row in self.rows:
            row.selected = row.index == key
            row.update()
        self.header.selected = self.job_card.selected = key == 'round'
        self.header.update()
        self.job_card.update()

    def menu(self) -> QMenu | None:
        """The right click's menu on this entry's job (``job_moves``), None when it offers nothing (no job, or a job
        that isn't waiting).  Only the window acts on the queue; the web view stays read-only."""
        moves = job_moves(self.job)
        if not moves:
            return None
        menu = QMenu(self)
        for text, undo in moves:
            action = menu.addAction(text)
            if undo is None:
                action.setEnabled(False)
            else:
                action.triggered.connect(lambda _checked=False, undo=undo: self.move(undo))
        return menu

    def move(self, undo: bool):
        """The menu's choice: moves this entry's job (``move_job``), then the list re-sorts at once."""
        try:
            move_job(self.job['id'], undo)
        except (jobqueue.MoveError, OSError, sqlite3.Error) as error:
            self.owner.statusBar().showMessage(str(error), 15000)
        self.owner._scan_and_update()           # pylint: disable=protected-access

    def context_menu(self, position):
        menu = self.menu()
        if menu is not None:
            menu.exec(position)


# -------------------------------------------------------------------------------------------------------- run plan
# The Run plan tab (docs/run-plan.md §6): a retrain's plan as ``triforce.runplan``'s document draws it (read by
# ``read_queue`` in the scan's own queue transaction, and only while the tab is shown).  Top to bottom: the plan
# line (the picker, every item by state in one segmented bar), the target line ("Before [phase]": what is ahead of
# it, its long pole's head and its last leg), the NOW strip (running, ready, blocked, results in), the phase board
# (``runplan_board.board_layout``, painted by ``RunPlanBoard``) and the selected card's details.  Read-only: the one
# action, a right click on a card, copies its reference and the commands that ask about it.  Every state and mark is
# drawn with its own icon and colour (``runplan_board.STATES``, ``MARKS``, ``PHASES``): no green, nothing told by
# colour alone, progress always a widget.

RUNPLAN_FRAME = 0.1        # seconds between redraws of the moving icons and hatches while the tab is shown
RUNPLAN_NOW_MAX = 230      # pixels: the NOW strip's first height at most (it scrolls; the splitter moves it)
RUNPLAN_DETAIL = 440       # pixels: the detail pane's first width, at the board's right
JOB_LOOKS = {'queued': 'ready', 'running': 'in_progress', 'completed': 'done', 'failed': 'blocked',
             'interrupted': 'blocked', 'timeout': 'blocked', 'dead': 'blocked', 'skipped': 'blocked',
             'vanished': 'blocked', 'replaced': 'blocked',
             'unreadable': 'planned'}     # a linked job's status drawn as the item state alike


def plan_look(state: str, table: dict = runplan_board.STATES) -> tuple[str, QColor, str]:
    """A state's (icon, colour, style) by ``runplan_board``'s table, in the window's palette (``C``)."""
    icon, color, style = table.get(state, ('○', 'muted', 'plain'))
    return icon, getattr(C, color), style


def plan_icon(state: str, table: dict = runplan_board.STATES) -> tuple[str, QColor]:
    """A state's icon and colour, as a line of ``StateLines`` takes them."""
    icon, color, _ = plan_look(state, table)
    return icon, color


def ref_icon(plan: dict, ref: dict) -> tuple[str, QColor]:
    """A graph node's icon: an item's state's, a phase's state's."""
    if 'item' in ref:
        item = plan_item(plan, ref['item'])
        return plan_icon(item['state'] if item else 'planned')
    phase = next((phase for phase in plan.get('phases') or [] if phase['key'] == ref.get('phase')), None)
    return plan_icon(phase['state'] if phase else 'waiting', runplan_board.PHASES)


def plan_item(plan: dict, item_id) -> dict | None:
    return next((item for item in plan.get('items') or [] if item['id'] == item_id), None)


def ref_label(plan: dict, ref: dict) -> str:
    """``#57 Teacher: ganon``; ``phase stage1 starts``, ``phase data finished``."""
    if 'item' in ref:
        item = plan_item(plan, ref['item'])
        return f"#{ref['item']} {item['title']}" if item else f"#{ref['item']}"
    return f"phase {ref.get('phase')} " + ('starts' if ref.get('node') == 'start' else 'finished')


def plan_clock(ts) -> str:
    """``Dec 9 10:02``."""
    if ts is None:
        return ''
    moment = datetime.fromtimestamp(ts)
    return f"{moment:%b} {moment.day} {moment:%H:%M}"


def live_jobs(item: dict) -> list[dict]:
    """An item's jobs of its current start that are queued or running, with their queue rows."""
    return [job for job in item.get('jobs') or []
            if job.get('current') and not job.get('removed') and job.get('status') in jobqueue.LIVE and job.get('row')]


def item_fraction(item: dict, now: float) -> float | None:
    """A card's thin bar: the least done share among its running jobs' counters with a total, None without one."""
    shares = [counter['fraction'] for job in live_jobs(item) if job['status'] == 'running'
              for counter in job_counters(job['row'], now) if counter['fraction'] is not None]
    return min(shares) if shares else None


def item_tip(item: dict) -> str:
    """A card's tooltip: its title, state and owner, its marks with their reasons, why it is blocked, its time left
    and its current jobs."""
    lines = [f"#{item['id']} {item['title']}",
             f"{runplan_board.STATE_WORDS.get(item['state'], item['state'])} · {item.get('owner') or 'no owner'}"]
    if item.get('blocked_text'):
        lines.append(f"blocked: {item['blocked_text']}")
    lines += [f"{runplan_board.MARK_WORDS.get(mark['mark'], mark['mark'])}: {mark['text']}"
              for mark in item.get('marks') or []]
    if item.get('time_left_text'):
        lines.append(f"time left: {item['time_left_text']}")
    lines += [f"job #{job['job']} {job.get('name') or ''}: {job.get('tags') or job.get('status')}"
              for job in item.get('jobs') or [] if job.get('current') and not job.get('removed')]
    return '\n'.join(lines + ['right click: copy its reference and the commands that ask about it'])


def item_commands(item: dict) -> str:
    """What a right click on a card copies."""
    return (f"#{item['id']} {item['title']}\ntriforce plan item {item['id']}\n"
            f"triforce plan blockers {item['id']}\n")


def paint_plan_icon(p: QPainter, center: QPointF, icon: str, color: QColor, radius: float = 7.0):
    """A state's icon (``runplan_board``'s glyph) drawn as a shape: ✓ a filled disc with a check, ▶ a turning ring
    round a triangle (as a running job's), ● a ring round a dot, ○ a ring, ■ a filled square, ✕ a cross, ∅ a struck
    ring, ↯ a ring with a bolt, ! a ring with a bang, ✓? a disc with a question mark."""
    x, y, r = center.x(), center.y(), radius
    rect = QRectF(x - r, y - r, 2 * r, 2 * r)
    inner = rect.adjusted(1, 1, -1, -1)
    pen = QPen(color, 1.8)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.save()
    p.setBrush(Qt.BrushStyle.NoBrush)
    if icon in ('✓', '✓?'):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawEllipse(rect)
        if icon == '✓':
            check = QPen(C.bg, max(1.6, r / 3.6))
            check.setCapStyle(Qt.PenCapStyle.RoundCap)
            check.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(check)
            p.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath(QPointF(x - r * 0.45, y + r * 0.03))
            path.lineTo(x - r * 0.12, y + r * 0.36)
            path.lineTo(x + r * 0.48, y - r * 0.33)
            p.drawPath(path)
        else:
            p.setPen(QColor('white'))
            p.setFont(font(r * 1.05, QFont.Weight.Black))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, '?')
    elif icon == '▶':
        p.setPen(QPen(with_alpha(color, 70), 1.8))
        p.drawEllipse(inner)
        p.setPen(pen)
        p.drawArc(inner, int(-(time.monotonic() * 400) % 360 * 16), 110 * 16)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawPolygon(QPolygonF([QPointF(x - r * 0.28, y - r * 0.42), QPointF(x + r * 0.46, y),
                                 QPointF(x - r * 0.28, y + r * 0.42)]))
    elif icon == '●':
        p.setPen(pen)
        p.drawEllipse(inner)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawEllipse(center, r * 0.42, r * 0.42)
    elif icon == '■':
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(inner, 2.5, 2.5)
    elif icon == '✕':
        p.setPen(pen)
        d = r * 0.6
        p.drawLine(QPointF(x - d, y - d), QPointF(x + d, y + d))
        p.drawLine(QPointF(x - d, y + d), QPointF(x + d, y - d))
    else:
        ring = QPen(pen)
        if icon == '○':
            ring.setColor(color.lighter(160))
        p.setPen(ring)
        p.drawEllipse(inner)
        if icon == '∅':
            p.drawLine(QPointF(x - r * 0.55, y + r * 0.55), QPointF(x + r * 0.55, y - r * 0.55))
        elif icon == '↯':
            bolt = QPainterPath(QPointF(x + r * 0.22, y - r * 0.6))
            bolt.lineTo(x - r * 0.25, y + r * 0.05)
            bolt.lineTo(x + r * 0.22, y - r * 0.05)
            bolt.lineTo(x - r * 0.22, y + r * 0.6)
            p.drawPath(bolt)
        elif icon == '!':
            p.drawLine(QPointF(x, y - r * 0.5), QPointF(x, y + r * 0.1))
            p.drawPoint(QPointF(x, y + r * 0.45))
    p.restore()


def paint_star(p: QPainter, center: QPointF, radius: float, color: QColor):
    """The long pole's star (★), a shape not a hue."""
    points = [QPointF(center.x() + (radius if i % 2 == 0 else radius * 0.45) * math.sin(i * math.pi / 5),
                      center.y() - (radius if i % 2 == 0 else radius * 0.45) * math.cos(i * math.pi / 5))
              for i in range(10)]
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(color)
    p.drawPolygon(QPolygonF(points))
    p.restore()


def paint_swatch(p: QPainter, rect: QRectF, color: QColor, style: str):
    """One stretch of a segmented bar in its state's style: solid, moving (the running fill's moving hatch),
    outline, plain (grey) or hatched (cancelled)."""
    if style == 'solid':
        p.fillRect(rect, color)
    elif style == 'moving':
        p.fillRect(rect, color)
        paint_lines(p, rect, QColor(255, 255, 255, 70), 8, 3, time.monotonic() * 20)
    elif style == 'outline':
        p.fillRect(rect, with_alpha(color, 70))
        p.setPen(QPen(color.lighter(120), 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(rect.adjusted(0.6, 0.6, -0.6, -0.6))
    elif style == 'hatched':
        p.fillRect(rect, with_alpha(color, 40))
        paint_lines(p, rect, with_alpha(color, 170), 5, 1.2)
    else:
        p.fillRect(rect, color.lighter(125))


def paint_segments(p: QPainter, rect: QRectF, counts: dict):
    """Items by state as one bar (``runplan_board.segments``): a segment an item while each gets 5 pixels, else a
    stretch a state; empty, the bare track."""
    parts = runplan_board.segments(counts)
    total = sum(count for _, count in parts)
    path = rounded(rect, min(4.0, rect.height() / 2))
    p.save()
    p.fillPath(path, C.track)
    p.setClipPath(path)
    each = rect.width() / total if total else 0.0
    gap = 1.5 if each >= 5 else 0.0
    x = rect.left()
    for state, count in parts:
        _, color, style = plan_look(state)
        if gap:
            for index in range(count):
                paint_swatch(p, QRectF(x + index * each, rect.top(), each - gap, rect.height()), color, style)
        else:
            paint_swatch(p, QRectF(x, rect.top(), each * count, rect.height()), color, style)
        x += each * count
    p.restore()


def paint_counts(p: QPainter, x: float, cy: float, counts: dict, size: float = 9.0, right: float | None = None) -> float:
    """Each state's icon and count (``runplan_board.STATE_ORDER``), from ``x``; stops before ``right``.  Returns the
    x after the last."""
    p.setFont(font(size, QFont.Weight.Bold))
    radius = size * 0.62
    for state in runplan_board.STATE_ORDER:
        count = counts.get(state) or 0
        if not count:
            continue
        width = 2 * radius + 4 + p.fontMetrics().horizontalAdvance(str(count))
        if right is not None and x + width > right:
            break
        icon, color, _ = plan_look(state)
        paint_plan_icon(p, QPointF(x + radius, cy), icon, color, radius)
        p.setPen(C.text)
        p.drawText(QPointF(x + 2 * radius + 4, cy + p.fontMetrics().ascent() / 2 - 1), str(count))
        x += width + 10
    return x


def paint_badge(p: QPainter, x: float, y: float, mark: str, size: float = 8.0) -> float:
    """A mark's badge (``runplan_board.MARKS``): its icon in a pill, filled or outlined.  Returns its width."""
    icon, color, style = plan_look(mark, runplan_board.MARKS)
    p.setFont(font(size, QFont.Weight.Bold))
    width = p.fontMetrics().horizontalAdvance(icon) + 12
    height = p.fontMetrics().height() + 2
    rect = QRectF(x, y, width, height)
    p.setPen(QPen(color, 1.2))
    p.setBrush(color if style == 'badge' else with_alpha(color, 30))
    p.drawRoundedRect(rect.adjusted(0.6, 0.6, -0.6, -0.6), height / 2, height / 2)
    p.setPen(QColor('white') if style == 'badge' else color.lighter(130))
    p.drawText(rect, Qt.AlignmentFlag.AlignCenter, icon)
    return width


def two_lines(text: str, metrics: QFontMetrics, width: float) -> list[str]:
    """``text`` wrapped at its words into at most two lines of ``width`` pixels, the second elided."""
    words, first = text.split(), ''
    while words and metrics.horizontalAdvance((first + ' ' + words[0]).strip()) <= width:
        first = (first + ' ' + words.pop(0)).strip()
    if not first:
        return [metrics.elidedText(text, Qt.TextElideMode.ElideRight, int(width))]
    rest = ' '.join(words)
    return [first] + ([metrics.elidedText(rest, Qt.TextElideMode.ElideRight, int(width))] if rest else [])


class SegmentBar(QWidget):
    """Items by state as one segmented bar (``paint_segments``), then each state's icon and count."""

    def __init__(self, height: int = 14):
        super().__init__()
        self.counts: dict = {}
        self.setFixedHeight(max(height, 18))
        self.bar_height = height
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set_counts(self, counts: dict):
        self.counts = dict(counts)
        self.update()

    def counts_width(self) -> float:
        metrics = QFontMetrics(font(9.0, QFont.Weight.Bold))
        return sum(2 * 9.0 * 0.62 + 14 + metrics.horizontalAdvance(str(count))
                   for count in self.counts.values() if count)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        counts_w = self.counts_width()
        cy = self.height() / 2
        bar = QRectF(0, cy - self.bar_height / 2, max(40.0, self.width() - counts_w - 14), self.bar_height)
        paint_segments(p, bar, self.counts)
        paint_counts(p, bar.right() + 14, cy, self.counts)


def plan_line(text: str, color: QColor | None = None, size: float = 9.5, weight=QFont.Weight.Normal, icon=None,
              indent: int = 0, key=None) -> dict:
    """A line of ``StateLines``: its text, colour and font, an icon ((glyph, colour) of ``runplan_board``'s
    tables) before it, its indent (levels), the key a click on it reports.  JSON-safe (colours as #rrggbb, the
    weight as CSS's number): the web view draws the very same lines (``web_runplan``)."""
    return {'text': text, 'color': (color or C.text).name(), 'size': size, 'weight': weight.value,
            'icon': None if icon is None else [icon[0], icon[1].name()], 'indent': indent, 'key': key}


def line_font(line: dict) -> QFont:
    return font(line['size'], QFont.Weight(line['weight']))


class StateLines(QWidget):
    """Lines one under another, each with its state's icon before it (``paint_plan_icon``), indented, elided to the
    width; a line with a key is a link: hovering it points, a click reports the key (``clicked``)."""

    clicked = Signal(object)
    INDENT = 18.0

    def __init__(self):
        super().__init__()
        self.lines: list[dict] = []
        self.setMouseTracking(True)

    @staticmethod
    def line_height(line: dict) -> int:
        return QFontMetrics(line_font(line)).height() + 5

    def set_lines(self, lines: list[dict]):
        self.lines = [line for line in lines if line['text']]
        self.setFixedHeight(sum(self.line_height(line) for line in self.lines))
        self.setVisible(bool(self.lines))
        self.update()

    def texts(self) -> list[str]:
        return [line['text'] for line in self.lines]

    def line_at(self, y: float) -> dict | None:
        top = 0
        for line in self.lines:
            height = self.line_height(line)
            if top <= y < top + height:
                return line
            top += height
        return None

    def animating(self) -> bool:
        return any(line['icon'] and line['icon'][0] == '▶' for line in self.lines)

    def mouseMoveEvent(self, event):
        line = self.line_at(event.position().y())
        self.setCursor(Qt.CursorShape.PointingHandCursor if line and line['key'] is not None
                       else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event):
        line = self.line_at(event.position().y())
        if event.button() == Qt.MouseButton.LeftButton and line and line['key'] is not None:
            self.clicked.emit(line['key'])

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        y = 0
        for line in self.lines:
            height = self.line_height(line)
            x = line['indent'] * self.INDENT
            if line['icon']:
                radius = min(6.5, height / 2 - 2)
                paint_plan_icon(p, QPointF(x + radius + 1, y + height / 2), line['icon'][0], QColor(line['icon'][1]),
                                radius)
                x += 2 * radius + 8
            p.setFont(line_font(line))
            p.setPen(QColor(line['color']))
            p.drawText(QRectF(x, y, self.width() - x, height), Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(line['text'], Qt.TextElideMode.ElideRight, int(self.width() - x)))
            y += height


def job_lines(plan: dict, job: dict, indent: int = 0) -> list[dict]:
    """A linked job's lines: its icon, id, name and state (``jobqueue.tags``), then its failure, whether it was
    answered or is of an earlier round."""
    status = job.get('status') or 'unreadable'
    state = job.get('tags') or status
    notes = [note for note, shown in (('earlier round', not job.get('current')), ('answered', job.get('answered')),
                                      ('unlinked', job.get('removed'))) if shown]
    head = f"job #{job['job']} {job.get('name') or ''} · {state}" + (f" · {', '.join(notes)}" if notes else '')
    color = C.faint if plan.get('queue') == 'unreadable' else C.text
    lines = [plan_line(head, color, 9.5, QFont.Weight.DemiBold, plan_icon(JOB_LOOKS.get(status, 'planned')), indent)]
    if job.get('failure'):
        lines.append(plan_line(job['failure'], C.faint if job.get('answered') else C.bad, 9, indent=indent + 1))
    return lines


def counter_color(plan: dict, job: dict, now: float) -> QColor:
    """A linked job's bars: its card's colour (``job_color``), grey while the queue can't be read."""
    return C.faint if plan.get('queue') == 'unreadable' or not job.get('row') else job_color(job['row'], now)


def running_lines(plan: dict, item: dict) -> list[dict]:
    """An item in progress, as the NOW strip's running column shows it over its jobs' bars (which carry their own
    rate and time left): its icon, id, title and owner; OVERRUN and SLOW; without a live job, since when it is in
    progress and its time left."""
    live = live_jobs(item)
    warnings = [word for job in live for word, shown in (('OVERRUN', job.get('overrun')),
                                                         (job.get('slow') or '', job.get('slow'))) if shown]
    lines = [plan_line(f"#{item['id']} {item['title']}  ·  {item.get('owner') or 'no owner'}", C.text, 10,
                       QFont.Weight.Bold, plan_icon(item['state']))]
    if warnings:
        lines.append(plan_line(' · '.join(warnings), C.warn, 9, QFont.Weight.Bold, indent=1))
    if not live:
        left = item.get('time_left_text')
        lines.append(plan_line(f"in progress since {plan_clock(item.get('started_ts'))}, no live job"
                               + (f" · {left} left" if left else '')
                               + (' (over its estimate)' if item.get('over_estimate') else ''), C.muted, 9, indent=1))
    if plan.get('queue') == 'unreadable':
        lines.append(plan_line('queue unreadable', C.faint, 9, indent=1))
    return lines


class NowRunning(Clickable):
    """An item in progress in the NOW strip: its icon, id and title, its owner, its jobs and time left (SLOW and
    OVERRUN marked), and a bar a counter of each live job as the queue's cards draw it (``CounterBar``); without a
    live job, since when it is in progress."""

    def __init__(self):
        super().__init__(None)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(2)
        self.head = StateLines()
        self.head.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(self.head)
        self.bars_layout = QVBoxLayout()
        self.bars_layout.setSpacing(2)
        layout.addLayout(self.bars_layout)
        self.bars: list[CounterBar] = []

    def set_item(self, plan: dict, item: dict, now: float):
        self.key = item['id']
        live = live_jobs(item)
        self.head.set_lines(running_lines(plan, item))
        counters = [(counter, counter_color(plan, job, now)) for job in live
                    for counter in job_counters(job['row'], now)]
        while len(self.bars) > len(counters):
            bar = self.bars.pop()
            self.bars_layout.removeWidget(bar)
            bar.deleteLater()
        while len(self.bars) < len(counters):
            bar = CounterBar()
            self.bars_layout.addWidget(bar)
            self.bars.append(bar)
        for bar, (counter, color) in zip(self.bars, counters):
            bar.set_counter(counter, color)
        self.setFixedHeight(12 + self.head.height() + sum(bar.height() + 2 for bar in self.bars))
        self.setToolTip(item_tip(item))

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.paint_card(p)


NOW_COLUMNS = (('running', 'in_progress', 'RUNNING'), ('ready', 'ready', 'READY'), ('blocked', 'blocked', 'BLOCKED'),
               ('results_in', 'results_in', 'RESULTS IN'))


def now_lines(plan: dict, column: str) -> list[dict]:
    """A NOW column's lines but the running one's (its cards): ready: each item and its owner; blocked: each and
    why (its hold's reason or its job's failure); results in: each and its ended jobs, to be read and checked off."""
    lines = []
    for item_id in (plan.get('now_strip') or {}).get(column) or []:
        item = plan_item(plan, item_id)
        if item is None:
            continue
        icon = plan_icon('results_in', runplan_board.MARKS) if column == 'results_in' else plan_icon(item['state'])
        lines.append(plan_line(f"#{item['id']} {item['title']}  ({item.get('owner') or '—'})", C.text, 9.5,
                               QFont.Weight.DemiBold, icon, key=item['id']))
        if column == 'blocked':
            lines.append(plan_line(item.get('blocked_text') or '', C.bad, 9, indent=1, key=item['id']))
        elif column == 'results_in':
            ended = [f"job #{job['job']} {job.get('status')}" for job in item.get('jobs') or [] if job.get('current')]
            lines.append(plan_line(' · '.join(ended), C.muted, 9, indent=1, key=item['id']))
    return lines


class NowStrip(QWidget):
    """The NOW strip: four columns, what runs (``NowRunning`` cards), what is ready, what is blocked, what has
    results in; each headed by its icon, its name and its count.  A click on an entry selects its card."""

    selected = Signal(object)

    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        self.heads: dict[str, StateLines] = {}
        self.lists: dict[str, StateLines] = {}
        self.running_layout = QVBoxLayout()
        self.running_layout.setSpacing(6)
        self.running: list[NowRunning] = []
        for column, _, _ in NOW_COLUMNS:
            box = QVBoxLayout()
            box.setSpacing(4)
            head = self.heads[column] = StateLines()
            box.addWidget(head)
            if column == 'running':
                box.addLayout(self.running_layout)
            entries = self.lists[column] = StateLines()
            entries.clicked.connect(self.selected.emit)
            box.addWidget(entries)
            box.addStretch(1)
            layout.addLayout(box, 3 if column == 'running' else 2)

    def set_plan(self, plan: dict, now: float):
        strip = plan.get('now_strip') or {}
        for column, state, title in NOW_COLUMNS:
            table = runplan_board.MARKS if column == 'results_in' else runplan_board.STATES
            count = len(strip.get(column) or [])
            self.heads[column].set_lines([plan_line(f"{title}   {count}", C.muted if not count else C.text, 9.5,
                                                    QFont.Weight.Bold, plan_icon(state, table))])
            if column != 'running':
                self.lists[column].set_lines(now_lines(plan, column) or
                                             [plan_line('none', C.faint, 9, indent=1)])
        items = [item for item in map(lambda item_id: plan_item(plan, item_id), strip.get('running') or []) if item]
        while len(self.running) > len(items):
            card = self.running.pop()
            self.running_layout.removeWidget(card)
            card.deleteLater()
        while len(self.running) < len(items):
            card = NowRunning()
            card.clicked.connect(self.selected.emit)
            self.running_layout.addWidget(card)
            self.running.append(card)
        for card, item in zip(self.running, items):
            card.set_item(plan, item, now)
        self.lists['running'].set_lines([] if items else [plan_line('nothing in progress', C.faint, 9, indent=1)])


CONNECTOR_PENS = {      # kind -> (colour, width, style): the long pole by its weight, never by a hue
    'gate': (C.faint, 1.2, Qt.PenStyle.SolidLine),
    'selected': (C.text, 1.6, Qt.PenStyle.SolidLine),
    'blocked': (C.bad, 2.2, Qt.PenStyle.DashLine),
    'pole': (C.text, 3.6, Qt.PenStyle.SolidLine),
}


def rect_f(rect) -> QRectF:
    return QRectF(*rect)


class RunPlanBoard(QWidget):
    """The phase board: one custom-painted widget laid out by ``runplan_board.board_layout``.  A column a phase in
    order (a done or dropped one folded to its head: a click unfolds it, a click on its head folds it again), its
    head (number, title, icon, its items by state as a segmented bar, the counts, what it waits on), its item cards
    (icon, id, owner, title on two lines, marks, time left, a thin bar for a live job; the long pole's framed twice
    and starred), a "N cancelled" line per column (a click lists them), and the connectors: the gates between heads,
    the long pole to the target phase (thick), the selected card's (what it waits for, what waits for it) and the
    chain from it to a blocked item (dashed, red).  A click on a card selects it (``selected``); a right click copies
    its reference and the commands that ask about it."""

    selected = Signal(object)

    def __init__(self):
        super().__init__()
        self.plan: dict = {}
        self.target: str | None = None
        self.selection: int | None = None
        self.unfolded: set[str] = set()
        self.view_width = 900.0
        self.layout_: dict = runplan_board.board_layout({}, self.view_width)
        self.setMouseTracking(True)

    def set_plan(self, plan: dict, target: str | None, selection: int | None, view_width: float):
        self.plan, self.target, self.selection, self.view_width = plan, target, selection, view_width
        self.relayout()

    def relayout(self):
        self.layout_ = runplan_board.board_layout(self.plan, self.view_width, target=self.target,
                                                  selected=self.selection, unfolded=frozenset(self.unfolded))
        self.setFixedSize(math.ceil(self.layout_['width']), math.ceil(self.layout_['height']))
        self.update()

    def animating(self) -> bool:
        return any(item['state'] == 'in_progress' for item in self.plan.get('items') or [])

    def card_at(self, point: QPointF) -> dict | None:
        return next((card for card in self.layout_['cards'] if rect_f(card['rect']).contains(point)), None)

    def card_rect(self, item_id) -> QRectF | None:
        card = next((card for card in self.layout_['cards'] if card['item'] == item_id), None)
        return rect_f(card['rect']) if card else None

    def mousePressEvent(self, event):
        point = event.position()
        card = self.card_at(point)
        if card is not None:
            if event.button() == Qt.MouseButton.RightButton:
                item = plan_item(self.plan, card['item'])
                QApplication.clipboard().setText(item_commands(item))
                self.setToolTip(f"copied #{item['id']} and: triforce plan item {item['id']}, "
                                f"triforce plan blockers {item['id']}")
            elif event.button() == Qt.MouseButton.LeftButton:
                self.selected.emit(card['item'])
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        for column in self.layout_['columns']:
            fold = column['cancelled']
            if column['folded'] or (column['state'] in runplan_board.FOLDED_STATES and
                                    rect_f(column['head']).contains(point)):
                if rect_f(column['rect']).contains(point) or rect_f(column['head']).contains(point):
                    self.unfolded ^= {column['key']}
                    self.relayout()
                    return
            if fold is not None and rect_f(fold['rect']).contains(point):
                self.unfolded.add(column['key'])
                self.relayout()
                return
            if (column['key'] in self.unfolded and column['state'] not in runplan_board.FOLDED_STATES
                    and rect_f(column['head']).contains(point)):
                self.unfolded.discard(column['key'])
                self.relayout()
                return
        self.selected.emit(None)        # the background: no card selected

    def mouseMoveEvent(self, event):
        point = event.position()
        card = self.card_at(point)
        column = next((column for column in self.layout_['columns'] if rect_f(column['head']).contains(point)
                       or (column['folded'] and rect_f(column['rect']).contains(point))), None)
        clickable = card is not None or (column is not None and (column['folded'] or column['key'] in self.unfolded
                                                                  or column['state'] in runplan_board.FOLDED_STATES))
        clickable = clickable or any(column['cancelled'] and rect_f(column['cancelled']['rect']).contains(point)
                                     for column in self.layout_['columns'])
        self.setCursor(Qt.CursorShape.PointingHandCursor if clickable else Qt.CursorShape.ArrowCursor)
        if card is not None:
            self.setToolTip(item_tip(plan_item(self.plan, card['item'])))
        elif column is not None:
            phase = self.phase(column['key'])
            self.setToolTip(f"{phase['position']} {phase['title']} ({phase['key']}): "
                            f"{runplan_board.PHASE_WORDS.get(phase['state'], phase['state'])}"
                            + (f"\n{phase['gate_text']}" if phase.get('gate_text') else '')
                            + (f"\n{phase['description']}" if phase.get('description') else ''))
        else:
            self.setToolTip('')

    def phase(self, key: str) -> dict:
        return next(phase for phase in self.plan.get('phases') or [] if phase['key'] == key)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for column in self.layout_['columns']:
            self.paint_column(p, column, self.phase(column['key']))
        for card in self.layout_['cards']:
            self.paint_card(p, card, plan_item(self.plan, card['item']))
        for connector in self.layout_['connectors']:
            self.paint_connector(p, connector)

    def paint_column(self, p: QPainter, column: dict, phase: dict):
        head = rect_f(column['head'])
        icon, color, _ = plan_look(phase['state'], runplan_board.PHASES)
        p.setPen(QPen(C.text if column['target'] else C.border, 1.6 if column['target'] else 1))
        p.setBrush(C.card)
        p.drawRoundedRect(head.adjusted(0.5, 0.5, -0.5, -0.5), 9, 9)
        counts = phase.get('counts') or {}
        total = sum(counts.get(state) or 0 for state in runplan_board.STATE_ORDER if state != 'cancelled')
        if column['folded']:
            p.setFont(font(10, QFont.Weight.Bold))
            p.setPen(C.muted)
            p.drawText(QRectF(head.left(), head.top() + 6, head.width(), 18), Qt.AlignmentFlag.AlignCenter,
                       str(phase['position']))
            paint_plan_icon(p, QPointF(head.center().x(), head.top() + 38), icon, color, 8)
            p.setFont(font(8.5))
            p.drawText(QRectF(head.left(), head.top() + 52, head.width(), 16), Qt.AlignmentFlag.AlignCenter,
                       f"{counts.get('done') or 0}/{total}")
            paint_segments(p, QRectF(head.left() + 10, head.top() + 74, head.width() - 20, 8), counts)
            p.setFont(font(8.5, QFont.Weight.DemiBold))
            p.setPen(C.faint)
            p.save()
            p.translate(head.center().x() + 4, head.bottom() + 12)
            p.rotate(90)
            p.drawText(QPointF(0, 0), QFontMetrics(p.font()).elidedText(phase['title'], Qt.TextElideMode.ElideRight,
                                                                         240))
            p.restore()
            return
        paint_plan_icon(p, QPointF(head.left() + 18, head.top() + 18), icon, color, 8)
        p.setFont(font(10.5, QFont.Weight.Bold))
        p.setPen(C.text)
        tag_w = 0.0
        if column['target']:
            tag_w = paint_pill(p, head.right() - 8, head.top() + 8, 'BEFORE', C.text, 7.5, right=True) + 6
        title = f"{phase['position']}  {phase['title']}"
        p.setFont(font(10.5, QFont.Weight.Bold))
        p.setPen(C.text)
        p.drawText(QRectF(head.left() + 32, head.top() + 8, head.width() - 40 - tag_w, 20),
                   Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, int(head.width() - 40 - tag_w)))
        paint_segments(p, QRectF(head.left() + 10, head.top() + 32, head.width() - 20, 12), counts)
        paint_counts(p, head.left() + 10, head.top() + 56, counts, 8.5, head.right() - 8)
        words = runplan_board.phase_words(phase)
        p.setFont(font(8.5))
        p.setPen(C.bad if phase['state'] == 'empty' else C.muted)
        for index, line in enumerate(two_lines(words, p.fontMetrics(), head.width() - 20)):
            p.drawText(QPointF(head.left() + 10, head.top() + 76 + index * 13), line)
        fold = column['cancelled']
        if fold is not None:
            rect = rect_f(fold['rect'])
            paint_plan_icon(p, QPointF(rect.left() + 10, rect.center().y()), *plan_icon('cancelled'), 6)
            p.setFont(font(9))
            p.setPen(C.faint)
            p.drawText(rect.adjusted(24, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, f"{fold['count']} cancelled  ▸")

    def paint_card(self, p: QPainter, card: dict, item: dict):
        rect = rect_f(card['rect'])
        icon, color, _ = plan_look(item['state'])
        if card['pole']:
            p.setPen(QPen(C.text, 1.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect.adjusted(-3.5, -3.5, 3.5, 3.5), 11, 11)
        border = (C.accent, 1.8) if card['selected'] else (C.text, 1.4) if card['pole'] else (
            (C.muted, 1.2) if card['related'] else (C.border, 1.0))
        path = rounded(rect.adjusted(0.5, 0.5, -0.5, -0.5), 8)
        p.fillPath(path, C.card_hi if card['selected'] else C.card)
        p.save()
        p.setClipPath(path)
        p.fillRect(QRectF(rect.left(), rect.top(), 4, rect.height()), color if item['state'] != 'planned'
                   else C.idle.lighter(140))
        if item['state'] == 'cancelled':
            paint_lines(p, rect, with_alpha(C.faint, 60), 9, 1.2)
        p.restore()
        p.setPen(QPen(*border))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        left, top, width = rect.left() + 12, rect.top(), rect.width()
        paint_plan_icon(p, QPointF(left + 7, top + 15), icon, color, 7)
        p.setFont(font(9, QFont.Weight.Bold))
        p.setPen(C.muted)
        number = f"#{item['id']}"
        p.drawText(QPointF(left + 20, top + 19), number)
        right = rect.right() - 8
        if card['pole']:
            paint_star(p, QPointF(right - 6, top + 14), 6.5, C.text)
            right -= 18
        owner_left = left + 26 + p.fontMetrics().horizontalAdvance(number)
        p.setFont(font(8.5))
        p.setPen(C.muted)
        p.drawText(QRectF(owner_left, top + 6, right - owner_left, 18),
                   Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(item.get('owner') or '—', Qt.TextElideMode.ElideRight,
                                              int(right - owner_left)))
        p.setFont(font(9.5, QFont.Weight.DemiBold))
        p.setPen(C.faint if item['state'] == 'cancelled' else C.text)
        for index, line in enumerate(two_lines(item['title'], p.fontMetrics(), width - 22)):
            p.drawText(QPointF(left, top + 35 + index * 14), line)
        x, row = left, top + 49
        for mark in item.get('marks') or []:
            x += paint_badge(p, x, row, mark['mark']) + 4
        aside, aside_color = item.get('time_left_text') or '', C.muted
        if item['state'] == 'blocked' and item.get('blocked_text'):
            aside, aside_color = item['blocked_text'], C.bad
        p.setFont(font(8.5, QFont.Weight.DemiBold if aside_color == C.bad else QFont.Weight.Normal))
        fraction = item_fraction(item, time.time())
        right = rect.right() - 8
        if fraction is not None:      # a live job's thin bar, in the row's room before its time left
            aside_w = p.fontMetrics().horizontalAdvance(aside) + 12 if aside else 0.0
            bar_color = C.faint if self.plan.get('queue') == 'unreadable' else C.accent
            bar_right = max(x + 30, right - aside_w)
            paint_bar(p, QRectF(x, row + 6, bar_right - x, 4), fraction, bar_color, 0.0)
            x = bar_right + 6
        if aside and right > x:
            p.setPen(aside_color)
            p.drawText(QRectF(x, row, right - x, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(aside, Qt.TextElideMode.ElideRight, int(right - x)))

    def paint_connector(self, p: QPainter, connector: dict):
        color, width, style = CONNECTOR_PENS[connector['kind']]
        if connector['kind'] == 'gate' and not connector['finished']:
            color = C.muted
        start, c1, c2, end = (QPointF(*point) for point in connector['points'])
        path = QPainterPath(start)
        path.cubicTo(c1, c2, end)
        pen = QPen(color, width, style)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        dx, dy = end.x() - c2.x(), end.y() - c2.y()
        length = math.hypot(dx, dy) or 1.0
        ux, uy = dx / length, dy / length
        size = 5 + width * 1.4
        head = QPolygonF([end, QPointF(end.x() - ux * size - uy * size * 0.6, end.y() - uy * size + ux * size * 0.6),
                          QPointF(end.x() - ux * size + uy * size * 0.6, end.y() - uy * size - ux * size * 0.6)])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawPolygon(head)


def tree_lines(plan: dict, tree: dict, indent: int = 0) -> list[dict]:
    """A blockers tree (``TREE``) as lines: each node's icon (an item's state, a phase's), its text, indented by
    depth; a node already shown says "see above" and is not repeated (its text says so)."""
    ref = tree.get('ref') or {}
    table = runplan_board.STATES if 'item' in ref else runplan_board.PHASES
    lines = [plan_line(tree.get('text') or ref_label(plan, ref), C.faint if tree.get('repeat') else C.text, 9,
                       icon=plan_icon(tree.get('state') or '', table), indent=indent, key=ref.get('item'))]
    for child in tree.get('children') or []:
        if isinstance(child, dict):
            lines += tree_lines(plan, child, indent + 1)
    return lines


def detail_lines(plan: dict, item: dict) -> tuple[list[dict], list[dict]]:
    """The detail pane of a card: (the lines above its jobs: title, facts, marks, what it waits for and its
    blockers; the lines under them: what needs it, its other links, its history, newest last)."""
    phase = next((phase for phase in plan.get('phases') or [] if phase['key'] == item['phase']), {})
    facts = [runplan_board.STATE_WORDS.get(item['state'], item['state']), f"owner {item.get('owner') or 'none'}",
             f"{phase.get('title') or item['phase']} ({item['phase']})"]
    if item.get('estimate'):
        facts.append(f"estimate {jobqueue.short(item['estimate'])}")
    if item.get('time_left_text'):
        facts.append(f"{item['time_left_text']} left" + (', over its estimate' if item.get('over_estimate') else ''))
    if item.get('key'):
        facts.append(f"key {item['key']}")
    if item.get('closing'):
        facts.append('closing item: waits for the rest of its phase')
    if item.get('auto_done'):
        facts.append('done by its jobs completing (stored at the next `triforce plan settle`)')
    if item.get('manual'):
        facts.append('manual: its jobs never check it off')
    head = [plan_line(f"#{item['id']} {item['title']}", C.text, 11, QFont.Weight.Bold, plan_icon(item['state'])),
            plan_line(' · '.join(facts), C.muted, 9, indent=1),
            plan_line(item.get('description') or '', C.muted, 9, indent=1)]
    if item.get('blocked_text'):
        head.append(plan_line(f"blocked: {item['blocked_text']}", C.bad, 9.5, QFont.Weight.Bold,
                              plan_icon('blocked'), indent=1))
    for mark in item.get('marks') or []:
        head.append(plan_line(f"{runplan_board.MARK_WORDS.get(mark['mark'], mark['mark'])}: {mark['text']}",
                              plan_look(mark['mark'], runplan_board.MARKS)[1].lighter(130), 9, QFont.Weight.DemiBold,
                              plan_icon(mark['mark'], runplan_board.MARKS), indent=1, key=mark.get('root')))
    for label, text, color in (('done', item.get('done_note'), C.ok), ('cancelled', item.get('cancel_reason'), C.faint),
                               ('anyway', item.get('anyway'), C.text)):
        if text:
            head.append(plan_line(f"{label}: {text}", color, 9, indent=1))
    waits = item.get('waits_for') or []
    if waits:
        head.append(plan_line('WAITS FOR', C.muted, 8.5, QFont.Weight.Bold))
        head += [plan_line(ref_label(plan, wait['ref']) + ('  (closing: the rest of its phase)'
                                                          if wait.get('why') == 'closing' else '')
                           + ('  ✓' if wait.get('finished') else ''),
                           C.muted if wait.get('finished') else C.text, 9, icon=ref_icon(plan, wait['ref']),
                           indent=1, key=wait['ref'].get('item')) for wait in waits]
    blockers = item.get('blockers') or {}
    if blockers.get('children'):
        head.append(plan_line('BLOCKERS', C.muted, 8.5, QFont.Weight.Bold))
        for child in blockers['children']:
            if isinstance(child, dict):
                head += tree_lines(plan, child, 1)
    tail = []
    needs = item.get('needed_by') or []
    if needs:
        tail.append(plan_line('NEEDED BY', C.muted, 8.5, QFont.Weight.Bold))
        tail += [plan_line(ref_label(plan, need['ref']), C.text, 9, icon=ref_icon(plan, need['ref']), indent=1,
                           key=need['ref'].get('item')) for need in needs]
    links = item.get('links') or []
    if links:
        tail.append(plan_line('LINKS', C.muted, 8.5, QFont.Weight.Bold))
        tail += [plan_line(f"{link['kind']} {link['value']}", C.text, 9, indent=1) for link in links]
    events = item.get('events') or []
    if events:
        tail.append(plan_line('HISTORY', C.muted, 8.5, QFont.Weight.Bold))
        tail += [plan_line(f"{plan_clock(event['ts'])}   {event['text']}", C.muted, 9, indent=1) for event in events]
    return head, tail


class RunPlanDetail(QWidget):
    """The selected card's every field: its state and facts, its marks with their reasons, what it waits for and
    the tree of its blockers, its jobs (each one's state and a bar a counter, ``CounterBar``), what needs it, its
    other links and its recent history.  A click on an item's line selects that card (``selected``)."""

    selected = Signal(object)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(4)
        self.head = StateLines()
        self.head.clicked.connect(self.selected.emit)
        layout.addWidget(self.head)
        self.jobs_layout = QVBoxLayout()
        self.jobs_layout.setSpacing(2)
        layout.addLayout(self.jobs_layout)
        self.tail = StateLines()
        self.tail.clicked.connect(self.selected.emit)
        layout.addWidget(self.tail)
        layout.addStretch(1)
        self.job_widgets: list[QWidget] = []

    def show_item(self, plan: dict, item: dict | None, now: float):
        for widget in self.job_widgets:
            self.jobs_layout.removeWidget(widget)
            widget.deleteLater()
        self.job_widgets = []
        if item is None:
            self.head.set_lines([plan_line('Click a card for its details; right click copies its reference and '
                                           'the commands that ask about it.', C.faint, 9.5)])
            self.tail.set_lines([])
            return
        head, tail = detail_lines(plan, item)
        self.head.set_lines(head)
        self.tail.set_lines(tail)
        jobs = item.get('jobs') or []
        if jobs:
            title = StateLines()
            title.set_lines([plan_line('JOBS', C.muted, 8.5, QFont.Weight.Bold)])
            self.job_widgets.append(title)
        for job in jobs:
            lines = StateLines()
            lines.set_lines(job_lines(plan, job, 1))
            self.job_widgets.append(lines)
            if job.get('row') and job.get('status') in jobqueue.LIVE:
                for counter in job_counters(job['row'], now):
                    bar = CounterBar()
                    bar.set_counter(counter, counter_color(plan, job, now))
                    bar.setContentsMargins(36, 0, 0, 0)
                    self.job_widgets.append(bar)
        for widget in self.job_widgets:
            self.jobs_layout.addWidget(widget)


def target_texts(plan: dict, phase: dict | None) -> tuple[str, list[dict]]:
    """The target line's: (its summary beside the picker: the items ahead of the phase and its earliest time, or
    that it can start; the lines under it: the long pole's head, what must move now, and its last leg)."""
    if phase is None:
        return 'no phases', []
    target = phase.get('target') or {}
    left = target.get('left') or 0
    if phase['state'] in runplan_board.FOLDED_STATES:
        summary = f"phase {phase['key']} is {runplan_board.PHASE_WORDS[phase['state']]}"
    elif not left:
        summary = 'nothing ahead of it: it can start' if phase.get('gate_met', True) else phase.get('gate_text', '')
    else:
        summary = f"{left} item{'s' if left != 1 else ''} ahead" + (f" · {target['eta_text']}"
                                                                     if target.get('eta_text') else '')
    lines = []
    head = target.get('head')
    if head:
        lines.append(plan_line(f"head: {target.get('head_text') or ref_label(plan, head)}", C.text, 10,
                               QFont.Weight.Bold, ref_icon(plan, head), key=head.get('item')))
    leg = target.get('last_leg')
    if leg:
        lines.append(plan_line(f"last leg: {leg['text']}", C.text if leg.get('item') else C.muted, 9.5,
                               icon=ref_icon(plan, {'item': leg['item']}) if leg.get('item') else None,
                               key=leg.get('item')))
    elif left:
        lines.append(plan_line('last leg: not yet', C.muted, 9.5))
    pole = (target.get('long_pole') or {}).get('text')
    if pole:
        lines.append(plan_line(f"long pole ★  {pole}", C.muted, 9))
    return summary, lines


def section_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(f"color: {C.muted.name()}; font-weight: 700; letter-spacing: 1px; padding: 4px 2px 0 2px;")
    return label


class RunPlanTab(QWidget):
    """The window's Run plan tab (docs/run-plan.md §6), drawn from ``runplan``'s document (``show_document``); the
    window reads one on its scan only while the tab is shown (``read_queue`` with ``versions``: the closed plans
    picked beside the active ones).  The plan picked, the target phase and the selected card are view state, kept
    for the session.  Empty and error states are drawn as one line (no ``plan.db`` yet, a newer schema, no active
    plan, an inconsistent record), never raised."""

    wants_scan = Signal()

    def __init__(self):
        super().__init__()
        self.document: dict = {}
        self.plan: dict = {}
        self.version: str | None = None          # the plan picked
        self.asked: set[str] = set()             # closed plans picked (read beside the active ones)
        self.targets: dict[str, str] = {}        # plan version -> the target phase picked
        self.selections: dict[str, int] = {}     # plan version -> the selected card
        self.scrolled: set[str] = set()          # plans whose board was scrolled to its first phase not done
        self._frame = 0.0
        self._sized = False                      # the NOW strip / board / detail split set to the first plan shown
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(6)

        top = QHBoxLayout()
        self.plan_combo = QComboBox()
        self.plan_combo.setStyleSheet('min-width: 150px;')
        self.plan_combo.activated.connect(self._plan_picked)
        top.addWidget(self.plan_combo)
        self.plan_status = QLabel()
        self.plan_status.setTextFormat(Qt.TextFormat.RichText)
        top.addWidget(self.plan_status)
        self.plan_bar = SegmentBar(14)
        top.addWidget(self.plan_bar, 1)
        layout.addLayout(top)

        target = QHBoxLayout()
        before = QLabel('BEFORE')
        before.setStyleSheet('font-weight: 800; letter-spacing: 1px;')
        target.addWidget(before)
        self.target_combo = QComboBox()
        self.target_combo.setStyleSheet('min-width: 150px;')
        self.target_combo.activated.connect(self._target_picked)
        target.addWidget(self.target_combo)
        self.target_text = QLabel()
        self.target_text.setStyleSheet('font-weight: 700;')
        target.addWidget(self.target_text, 1)
        layout.addLayout(target)
        self.target_lines = StateLines()
        self.target_lines.clicked.connect(self.select)
        layout.addWidget(self.target_lines)

        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.RichText)
        self.message.hide()
        layout.addWidget(self.message)

        self.body = QSplitter(Qt.Orientation.Vertical)
        now_page = QWidget()
        now_layout = QVBoxLayout(now_page)
        now_layout.setContentsMargins(0, 0, 0, 0)
        now_layout.setSpacing(4)
        now_layout.addWidget(section_label('NOW'))
        self.now = NowStrip()
        self.now.selected.connect(self.select)
        now_layout.addWidget(self.now)
        self.unplanned = QLabel()
        self.unplanned.setWordWrap(True)
        self.unplanned.setStyleSheet(f"color: {C.faint.name()};")
        now_layout.addWidget(self.unplanned)
        now_layout.addStretch(1)
        self.now_scroll = scrolling(now_page)
        self.body.addWidget(self.now_scroll)

        board_page = QWidget()
        board_layout = QVBoxLayout(board_page)
        board_layout.setContentsMargins(0, 0, 0, 0)
        board_layout.setSpacing(2)
        board_layout.addWidget(section_label('PHASES'))
        self.board = RunPlanBoard()
        self.board.selected.connect(self.select)
        self.board_scroll = QScrollArea()
        self.board_scroll.setWidget(self.board)
        self.board_scroll.setWidgetResizable(False)
        board_layout.addWidget(self.board_scroll, 1)
        # the selected card's details at the board's right (as the Jobs tab's are), shown while a card is selected
        self.lower = QSplitter(Qt.Orientation.Horizontal)
        self.lower.addWidget(board_page)
        self.detail = RunPlanDetail()
        self.detail.selected.connect(self.select)
        self.detail_scroll = scrolling(self.detail)
        self.detail_scroll.hide()
        self.lower.addWidget(self.detail_scroll)
        self.lower.setStretchFactor(0, 3)
        self.lower.setStretchFactor(1, 1)
        self.lower.splitterMoved.connect(lambda *_: self._fit_board())
        self.body.addWidget(self.lower)
        self.body.setStretchFactor(0, 1)
        self.body.setStretchFactor(1, 3)
        layout.addWidget(self.body, 1)
        self.show_document(runplan.error_document('reading the run plan…', time.time()))

    @property
    def versions(self) -> tuple[str, ...]:
        """The closed plans to read beside the active ones (picked in the picker)."""
        return tuple(sorted(self.asked))

    def _plan_picked(self, index: int):
        version = self.plan_combo.itemData(index)
        if version is None or version == self.version:
            return
        self.version = version
        if not any(plan['plan']['version'] == version for plan in self.document.get('plans') or []):
            self.asked.add(version)
            self.wants_scan.emit()
        else:
            self.show_document(self.document)

    def _target_picked(self, index: int):
        key = self.target_combo.itemData(index)
        if key and self.version:
            self.targets[self.version] = key
            self.show_document(self.document)
            column = next((column for column in self.board.layout_['columns'] if column['key'] == key), None)
            if column is not None:          # the target's column in view
                x, y, w, h = column['head']
                self.board_scroll.ensureVisible(int(x + w / 2), int(y + h / 2), int(w / 2 + 40), 20)

    def select(self, item_id):
        """Selects a card (from the board, the NOW strip, the target line or the detail pane) and shows it; None
        (a click on the board's background) clears the selection and hides the detail pane."""
        if not self.version:
            return
        if item_id is None:
            self.selections.pop(self.version, None)
            self._draw(time.time())
            return
        if plan_item(self.plan, item_id) is None:
            return
        self.selections[self.version] = item_id
        item = plan_item(self.plan, item_id)
        phase = next((phase for phase in self.plan.get('phases') or [] if phase['key'] == item['phase']), None)
        if phase and phase['state'] in runplan_board.FOLDED_STATES:
            self.board.unfolded.add(phase['key'])
        self._draw(time.time())
        rect = self.board.card_rect(item_id)
        if rect is not None:
            self.board_scroll.ensureVisible(int(rect.center().x()), int(rect.center().y()),
                                            int(rect.width() / 2 + 40), int(rect.height() / 2 + 20))

    def show_document(self, document: dict):
        """Draws a document of ``runplan`` (``runplan.document`` or ``runplan.error_document``)."""
        self.document = document
        plans = document.get('plans') or []
        others = document.get('others') or []
        entries = [(plan['plan']['version'], f"{plan['plan']['version']}  ·  {plan['plan']['status']}")
                   for plan in plans]
        entries += [(other['version'], f"{other['version']}  ·  {other['status']}") for other in others]
        if [self.plan_combo.itemData(index) for index in range(self.plan_combo.count())] != [v for v, _ in entries]:
            self.plan_combo.clear()
            for version, label in entries:
                self.plan_combo.addItem(label, version)
        shown = {plan['plan']['version']: plan for plan in plans}
        if self.version not in shown:
            self.version = plans[0]['plan']['version'] if plans else None
        self.plan = shown.get(self.version) or {}
        index = self.plan_combo.findData(self.version)
        if index >= 0:
            self.plan_combo.setCurrentIndex(index)
        message = ''
        if document.get('error'):
            message = f"<span style='color:{C.warn.name()}; font-weight:700'>{html.escape(document['error'])}</span>"
        elif not plans:
            message = (f"<span style='color:{C.muted.name()}'>no active run plan"
                       + (': pick a closed one above' if others else ': <tt>triforce plan new VERSION</tt>')
                       + '</span>')
        elif self.plan.get('inconsistent'):
            message = (f"<span style='color:{C.bad.name()}; font-weight:700'>the record is inconsistent: "
                       f"{html.escape(self.plan['inconsistent'])}</span>")
        self.message.setText(message)
        self.message.setVisible(bool(message))
        for widget in (self.plan_status, self.plan_bar, self.target_combo, self.target_text, self.target_lines,
                       self.body):
            widget.setVisible(bool(self.plan))
        self.plan_combo.setVisible(bool(entries))
        if self.plan:
            self._draw(document.get('now') or time.time())

    def _draw(self, now: float):
        plan = self.plan
        meta = plan['plan']
        total = sum((plan.get('counts') or {}).values())
        status = f"{html.escape(meta['status'])} · {total} items"
        if plan.get('queue') == 'unreadable':
            status += f" · <span style='color:{C.warn.name()}; font-weight:700'>queue unreadable</span>"
        self.plan_status.setText(f"<span style='color:{C.muted.name()}'>{status}</span>")
        self.plan_bar.set_counts(plan.get('counts') or {})
        phases = runplan_board.column_order(plan)
        keys = [phase['key'] for phase in phases]
        if [self.target_combo.itemData(index) for index in range(self.target_combo.count())] != keys:
            self.target_combo.clear()
            for phase in phases:
                self.target_combo.addItem(f"{phase['position']}  {phase['title']}", phase['key'])
        target = self.targets.get(meta['version'])
        if target not in keys:
            target = plan.get('default_target') or next(
                (phase['key'] for phase in phases if phase['state'] not in runplan_board.FOLDED_STATES),
                keys[-1] if keys else None)
        self.target_combo.setCurrentIndex(max(0, self.target_combo.findData(target)))
        goal = runplan_board.target_phase(plan, target)
        summary, lines = target_texts(plan, goal)
        self.target_text.setText(summary)
        self.target_lines.set_lines(lines)
        self.now.set_plan(plan, now)
        if not self._sized and self.isVisible():
            self._sized = True
            QTimer.singleShot(0, self._size_body)
        unplanned = plan.get('unplanned') or []
        self.unplanned.setText('not in the plan: ' + ' · '.join(
            f"job #{job['job']} {job['name']} ({job['status']}"
            + (f" {jobqueue.short(now - job['admitted_ts'])}" if job.get('admitted_ts') else '') + ')'
            for job in unplanned) if unplanned and meta['status'] == 'active' else '')
        self.unplanned.setVisible(bool(unplanned) and meta['status'] == 'active')
        selection = self.selections.get(meta['version'])
        if plan_item(plan, selection) is None:
            selection = None
        self.board.set_plan(plan, target, selection, float(self.board_scroll.viewport().width()))
        self.detail.show_item(plan, plan_item(plan, selection), now)
        if self.detail_scroll.isHidden() == (selection is not None):
            self.detail_scroll.setVisible(selection is not None)
            if selection is not None:
                total = sum(self.lower.sizes())
                self.lower.setSizes([max(300, total - RUNPLAN_DETAIL), RUNPLAN_DETAIL])
            QTimer.singleShot(0, self._fit_board)
        if meta['version'] not in self.scrolled and self.isVisible():
            self.scrolled.add(meta['version'])
            self.board_scroll.horizontalScrollBar().setValue(int(self.board.layout_['scroll_to']))

    def _size_body(self):
        """The first split: the NOW strip as tall as it needs (at most ``RUNPLAN_NOW_MAX``), the board the rest."""
        total = sum(self.body.sizes())
        strip = min(RUNPLAN_NOW_MAX, self.now_scroll.widget().sizeHint().height() + 4)
        self.body.setSizes([strip, max(240, total - strip)])

    def _fit_board(self):
        """Lays the board out again for its viewport's width (the tab resized, the detail pane shown or hidden)."""
        if self.plan:
            self.board.view_width = float(self.board_scroll.viewport().width())
            self.board.relayout()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_board()

    def frame(self):
        """Redraws the moving icons and hatches (in progress), every ``RUNPLAN_FRAME`` seconds while shown."""
        tick = time.monotonic()
        if not self.plan or not self.isVisible() or tick - self._frame < RUNPLAN_FRAME:
            return
        self._frame = tick
        if self.board.animating():
            self.board.update()
            self.plan_bar.update()
        for widget in [self.target_lines, *self.now.heads.values(), *(card.head for card in self.now.running)]:
            if widget.animating():
                widget.update()


MACHINE_MS = 2000      # status bar refresh
NVIDIA_SMI = ['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits']


def read_cpu_times(path: str = '/proc/stat') -> tuple[int, int] | None:
    """(idle, total) jiffies of all CPUs from /proc/stat's first line (idle includes iowait), or None."""
    try:
        with open(path, encoding='utf-8') as file:
            fields = [int(value) for value in file.readline().split()[1:]]
    except (OSError, ValueError):
        return None
    if len(fields) < 4:
        return None
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
    return idle, sum(fields[:8])        # user nice system idle iowait irq softirq steal (guest is inside user)


def cpu_percent(previous: tuple[int, int] | None, current: tuple[int, int] | None) -> float | None:
    """Busy share of all CPUs between two read_cpu_times samples, in percent (None without two samples)."""
    if previous is None or current is None or current[1] <= previous[1]:
        return None
    idle, total = current[0] - previous[0], current[1] - previous[1]
    return max(0.0, min(100.0, 100.0 * (total - idle) / total))


def parse_gpu_utilization(text: str) -> float | None:
    """Mean utilization.gpu of nvidia-smi's csv lines (one per GPU), or None."""
    values = []
    for line in text.splitlines():
        try:
            values.append(float(line.strip()))
        except ValueError:
            continue
    return sum(values) / len(values) if values else None


def machine_text(cpu: float | None, gpu: float | None, load: tuple[float, float, float] | None) -> str:
    """The status bar line: 'CPU 63%   GPU 22%   load 14.2 12.8 11.0' ('–' for an unknown value)."""
    pct = lambda value: '–' if value is None else f"{value:.0f}%"   # noqa: E731
    loads = '–' if load is None else ' '.join(f"{value:.1f}" for value in load)
    return f"CPU {pct(cpu)}    GPU {pct(gpu)}    load {loads}"


class MachineStatus(QObject):
    """CPU %, GPU % and load average for the status bar.  ``sample()`` reads /proc/stat and the load average and
    starts one nvidia-smi query in the background (none while one is running); ``changed`` fires on each new
    value.  Without nvidia-smi the GPU stays unknown."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cpu = self.gpu = None
        self.load = None
        self._times = read_cpu_times()
        self._process = QProcess(self)
        self._process.finished.connect(self._gpu_done)
        self._process.errorOccurred.connect(self._gpu_error)
        self._gpu_available = True

    def sample(self):
        times = read_cpu_times()
        self.cpu = cpu_percent(self._times, times) if times is not None else None
        self._times = times or self._times
        try:
            self.load = os.getloadavg()
        except OSError:
            self.load = None
        if self._gpu_available and self._process.state() == QProcess.ProcessState.NotRunning:
            self._process.start(NVIDIA_SMI[0], NVIDIA_SMI[1:])
        self.changed.emit()

    def _gpu_done(self, code: int, _status):
        text = bytes(self._process.readAllStandardOutput().data()).decode('utf-8', 'replace')
        self.gpu = parse_gpu_utilization(text) if code == 0 else None
        self.changed.emit()

    def _gpu_error(self, error):
        """No nvidia-smi (or it can't start): the GPU stays unknown and is not asked again."""
        if error == QProcess.ProcessError.FailedToStart:
            self._gpu_available = False
            self.gpu = None
            self.changed.emit()

    def text(self) -> str:
        return machine_text(self.cpu, self.gpu, self.load)


class Window(QMainWindow):
    """Folder picker on top; one log folder, or every job of the queue and live folder ([currently running]), on the
    left; details on the right.  ``auto_live`` (set by picking [currently running], or at startup without a folder;
    cleared by picking a folder) keeps [currently running] selected: it shows the live jobs and folders and the
    finished ones not cleared yet, and nothing while none is live; a job that starts appears by itself."""

    def __init__(self, root: Path, initial: Path | None, loads: 'jobload.JobLoads | None' = None):
        super().__init__()
        self.root = root
        # The running jobs' CPU and load (``jobload``), shared with the web view's thread when one runs (``main``).
        self.loads = loads if loads is not None else jobload.JobLoads()
        self.views: list[FolderView] = []
        self.auto_live = initial is None
        self.live_mode = False
        self.kept: list[Path] = []          # folders no job owns shown in this [currently running] session (live or
                                            # finished; 'Clear finished' drops the finished ones, RECENT_SECONDS
                                            # expires them)
        self.left_live: dict[Path, float] = {}  # kept folders no longer live -> when the window first saw that
        self.live_dirs: list[Path] = []     # live folders no job owns (a run started at a terminal)
        self.cleared: set = set()           # finished entries (job keys, folders) 'Clear finished' hid (for good)
        self._heading_at: int | None = None
        self.queue_live: list[tuple[dict, int | None]] = []    # the queue's live jobs and places (``queue_listing``)
        self.queue_ended: list[dict] = []   # the queue's jobs that ended in the last RECENT_SECONDS, last one first
        self.queue_rows: dict[str, tuple[dict, int | None]] = {}   # job key -> (row, place) as of the last scan
        self.claimed: set[Path] = set()     # the log folders of the queue's jobs (resolved): shown under their job
        self.scanner = LiveScanner()
        self.selection: tuple[object, object] | None = None    # (view key, run index | 'round')
        self.auto_selection = True
        self.t = 0.0
        self._t0 = time.monotonic()
        self.dirs: list[Path] = []
        self.setWindowTitle('Triforce training')
        self.resize(1500, 920)

        central = QWidget()
        central.setObjectName('root')
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(14, 12, 14, 14)
        outer.setSpacing(10)

        top = QHBoxLayout()
        brand = QLabel("<span style='font-size:13pt; font-weight:800'>▲ Triforce</span>"
                       f"<span style='color:{C.muted.name()}'>&nbsp;&nbsp;training monitor</span>")
        top.addWidget(brand)
        top.addStretch(1)
        # The Jobs tab's controls, hidden while the Run plan tab is shown.
        self.jobs_controls = QWidget()
        controls = QHBoxLayout(self.jobs_controls)
        controls.setContentsMargins(0, 0, 0, 0)
        self.skip_startup = QCheckBox('Skip startup')
        self.skip_startup.setChecked(True)
        self.skip_startup.setToolTip(f"Charts leave out each run's first {STARTUP_ITERATIONS} iterations "
                                     "(few finished episodes, wild swings)")
        self.skip_startup.toggled.connect(self._skip_startup_toggled)
        controls.addWidget(self.skip_startup)
        self.combo = FolderCombo()
        self.combo.activated.connect(self._picked)
        controls.addWidget(self.combo)
        self.clear_button = QPushButton('Clear finished')
        self.clear_button.setToolTip("Hides the folders whose training has finished from [currently running], "
                                     "leaving the live ones; trainings that start later still appear")
        self.clear_button.clicked.connect(self.clear_finished)
        controls.addWidget(self.clear_button)
        open_button = QPushButton('Open…')
        open_button.clicked.connect(self._open)
        controls.addWidget(open_button)
        top.addWidget(self.jobs_controls)
        outer.addLayout(top)
        # Two top-level tabs under the header row (docs/run-plan.md §6): Jobs (the queue and the runs) and Run plan.
        self.page_tabs = QTabBar()
        self.page_tabs.setDrawBase(False)
        self.page_tabs.setExpanding(False)
        self.page_tabs.addTab('Jobs')
        self.page_tabs.addTab('Run plan')
        outer.addWidget(self.page_tabs)
        self.pages = QStackedWidget()
        outer.addWidget(self.pages, 1)
        jobs_page = QWidget()
        jobs_layout = QVBoxLayout(jobs_page)
        jobs_layout.setContentsMargins(0, 0, 0, 0)
        jobs_layout.setSpacing(10)
        self.pages.addWidget(jobs_page)
        self.run_plan = RunPlanTab()
        self.run_plan.wants_scan.connect(self._scan_and_update)
        self.pages.addWidget(self.run_plan)
        self.page_tabs.currentChanged.connect(self._page_changed)
        # The queues by name, their places taken, the ignored queues' file's warning (``read_queue``).
        self.queues: dict = {}
        self.queues_label = QLabel()
        self.queues_label.setWordWrap(True)
        self.queues_label.setTextFormat(Qt.TextFormat.RichText)
        self.queues_label.hide()
        jobs_layout.addWidget(self.queues_label)
        # The running jobs' CPU and load summed beside the machine's, and what is outside the queue (``loads_line``).
        self.loads_label = QLabel()
        self.loads_label.setWordWrap(True)
        self.loads_label.setTextFormat(Qt.TextFormat.RichText)
        self.loads_label.hide()
        jobs_layout.addWidget(self.loads_label)

        splitter = self.jobs_splitter = QSplitter(Qt.Orientation.Horizontal)
        jobs_layout.addWidget(splitter, 1)
        left = QWidget()
        self.views_layout = QVBoxLayout(left)
        self.views_layout.setContentsMargins(0, 0, 6, 0)
        self.views_layout.setSpacing(18)
        self.views_layout.addStretch(1)
        # [currently running]: the live folders first, then this heading and the finished ones.
        self.finished_heading = QLabel(f"FINISHED · LAST {RECENT_SECONDS // 60} MIN", left)
        self.finished_heading.setStyleSheet(f"color: {C.muted.name()}; font-weight: 700; padding: 6px 2px 0 2px;")
        self.finished_heading.hide()
        splitter.addWidget(scrolling(left))
        self.detail = DetailPane()
        splitter.addWidget(self.detail)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([860, 600])

        self._scan()
        if initial is not None:
            self.load(initial)
        else:
            self._update_mode()
        if not self.views:
            self._show([])

        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self.poll)
        self.poll_timer.start(POLL_MS)
        self.scan_timer = QTimer(self)
        self.scan_timer.timeout.connect(self._scan_and_update)
        self.scan_timer.start(2000)
        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self.frame)
        self.frame_timer.start(FRAME_MS)

        # Machine load, like btop's header: CPU % (from /proc/stat between two samples), GPU % (nvidia-smi, run
        # asynchronously so the window never waits for it) and the load average.
        self.machine = MachineStatus(self)
        self.machine_label = QLabel()
        self.machine_label.setStyleSheet(f"color: {C.muted.name()}; padding: 0 8px;")
        self.statusBar().addPermanentWidget(self.machine_label)
        self.statusBar().setSizeGripEnabled(False)
        self.machine.changed.connect(lambda: self.machine_label.setText(self.machine.text()))
        self.machine.sample()
        self.machine_timer = QTimer(self)
        self.machine_timer.timeout.connect(self.machine.sample)
        self.machine_timer.start(MACHINE_MS)
        self._sample_loads()
        self.load_timer = QTimer(self)
        self.load_timer.timeout.connect(self._sample_loads)
        self.load_timer.start(int(jobload.INTERVAL * 1000))

    def _sample_loads(self):
        """Samples the running jobs' CPU and load (``jobload.JobLoads.sample``: at most every ``jobload.INTERVAL``
        seconds, whichever of the window and the web view asks), shows the line over the list and refreshes the
        running jobs' cards and boxes with them."""
        self.loads.sample([job for job, _ in self.queue_rows.values()])
        line = loads_line(self.loads.summary)
        self.loads_label.setText(loads_html(line))
        self.loads_label.setToolTip(loads_tip(line))
        self.loads_label.setVisible(bool(line))
        for view in self.views:
            if view.job is not None and view.job.get('status') == 'running':
                (view.job_card if view.model is None else view.header).refresh()

    # -- folders and modes

    def _shown(self) -> list:
        """The keys of the shown views (``FolderView.key``: a job's, a folder's path), top to bottom."""
        return [view.key for view in self.views if view.key is not None]

    def _scan(self):
        """Reads the job queue (``read_queue``: its live jobs and those that ended in the last ``RECENT_SECONDS``),
        lists the log folders (dropdown: the root's and the queue's jobs', every checkout's) and finds the live ones
        no job owns (``live_dirs``); [currently running] can always be picked."""
        dirs = find_log_dirs(self.root)
        root = self.root.resolve()
        now = time.time()
        shown = self.pages.currentWidget() is self.run_plan
        jobs, self.queues, document = read_queue(now, plan_versions=self.run_plan.versions if shown else None)
        if document is not None:
            self.run_plan.show_document(document)
        self.queues_label.setText(queues_html(self.queues))
        self.queues_label.setVisible(bool(self.queues))
        self.queue_live, self.queue_ended = queue_listing(jobs, now)
        self.queue_rows = {job_key(job): (job, place)
                           for job, place in self.queue_live + [(job, None) for job in self.queue_ended]}
        folders = [folder for folder in map(job_folder, jobs) if folder is not None]
        self.claimed = {folder.resolve() for folder in folders}
        listed = {path.resolve() for path in dirs}
        dirs += [folder for folder in dict.fromkeys(folders) if folder.resolve() not in listed]
        if not self.live_mode:
            dirs += [shown for shown in self._shown() if isinstance(shown, Path) and shown not in dirs]
        self.live_dirs = self.scanner.live([path for path in dirs if path.resolve() not in self.claimed])
        if dirs != self.dirs or self.combo.count() == 0:
            self.dirs = dirs
            self.combo.blockSignals(True)
            self.combo.clear()
            self.combo.addItem(LIVE_LABEL, LIVE_KEY)
            for path in dirs:
                where = '' if path.parent.resolve() == root else (checkout_label(self.scanner.plan(path))
                                                                  or str(path.parent))
                self.combo.addItem(f"{path.name}  ({where})" if where else path.name, str(path))
            self.combo.blockSignals(False)
        self.combo.model().item(0).setEnabled(True)
        self._sync_clear()
        self._sync_combo()

    def _sync_combo(self):
        self.combo.blockSignals(True)
        if self.live_mode:
            self.combo.setCurrentIndex(0)
        else:
            shown = self._shown()
            index = self.combo.findData(str(shown[0])) if shown else -1
            if index >= 0:
                self.combo.setCurrentIndex(index)
        self.combo.blockSignals(False)

    def _page_changed(self, index: int):
        """Shows a top-level tab; the Run plan tab is read at once (and then on every scan while shown)."""
        self.pages.setCurrentIndex(index)
        self.jobs_controls.setVisible(self.pages.currentWidget() is not self.run_plan)
        if self.pages.currentWidget() is self.run_plan:
            self._scan_and_update()

    def _scan_and_update(self):
        self._scan()
        self._update_mode()

    def _update_mode(self):
        """[currently running] stays selected once entered (by picking it, or at startup without a folder): it shows
        the live jobs and folders and the finished ones not cleared yet, or nothing while none is live.  A folder the
        user picked stays put."""
        if self.live_mode:
            self.kept += [path for path in self.live_dirs if path not in self.kept]
            self._expire_finished(time.time())
            self._show_live()
        elif self.auto_live:
            self._enter_live()

    @property
    def empty_text(self) -> str:
        """What an empty view says."""
        return 'nothing is running' if self.live_mode else f"no training logs under {self.root}"

    def _expire_finished(self, now: float):
        """Drops the kept folders that stopped being live more than ``RECENT_SECONDS`` ago (by the window's own
        clock: a training whose process dies has no finish stamp, and should still be seen as 'process gone' for the
        hour), and those a job owns by now (shown under the job)."""
        self.kept = [path for path in self.kept if path.resolve() not in self.claimed]
        ended = {path: self.left_live.get(path, now) for path in self.kept if path not in self.live_dirs}
        self.left_live = {path: seen for path, seen in ended.items() if now - seen <= RECENT_SECONDS}
        self.kept = [path for path in self.kept if path in self.live_dirs or path in self.left_live]

    def _enter_live(self):
        self.live_mode = True
        self.kept = list(self.live_dirs)
        self._show_live()
        self._sync_clear()
        self._sync_combo()

    def _finished(self) -> list:
        """[currently running]'s finished entries, the one that ended last first (one that ends joins at the top, the
        others keep their order): the queue's jobs that ended in the last ``RECENT_SECONDS`` and the kept folders
        whose training ended (``plan_ended``), minus what 'Clear finished' hid."""
        ended = [(job.get('finished_ts') or 0.0, job_key(job)) for job in self.queue_ended]
        ended += [(plan_ended(self.scanner.plan(path)) or 0.0, path) for path in self.kept
                  if path not in self.live_dirs]
        return [key for _, key in sorted(ended, key=lambda item: item[0], reverse=True) if key not in self.cleared]

    def _show_live(self):
        """[currently running]: the running jobs and live folders, the one that began to run last on top (a job that
        starts is added at the top and pushes the others down), the queued jobs after them in the order they will
        start (``queue_listing``), then the 'finished' heading and the finished ones."""
        running = [(job.get('admitted_ts') or 0.0, job_key(job)) for job, _ in self.queue_live
                   if job.get('status') == 'running']
        running += [(parse_time(self.scanner.plan(path).get('created')) or 0.0, path) for path in self.kept
                    if path in self.live_dirs]
        live = [key for _, key in sorted(running, key=lambda item: item[0], reverse=True)]
        live += [job_key(job) for job, _ in self.queue_live if job.get('status') == 'queued']
        finished = self._finished()
        heading = len(live) if finished else None
        if live + finished != self._shown() or heading != self._heading_at or not self.views:
            self._show(live + finished, heading)
        attached = [view.set_job(*self.queue_rows[view.key]) for view in self.views
                    if view.job is not None and view.key in self.queue_rows]
        if any(attached):
            self.poll(force=True)

    def _sync_clear(self):
        """'Clear finished' is there only in [currently running], enabled while it shows a finished entry."""
        finished = len(self._finished()) if self.live_mode else 0
        self.clear_button.setVisible(self.live_mode)
        self.clear_button.setEnabled(finished > 0)
        self.clear_button.setText(f"Clear finished ({finished})" if finished else 'Clear finished')

    def clear_finished(self):
        """Hides the finished entries of [currently running] for the rest of the session: only the live ones stay,
        a cleared one doesn't come back, jobs that start later are added as before."""
        if not self.live_mode:
            return
        self._scan()
        self.cleared |= set(self._finished())
        self.kept = [path for path in self.kept if path in self.live_dirs]
        self._update_mode()
        self._sync_clear()

    def _enter_folder(self, path: Path):
        self.live_mode = False
        self.kept = []
        self._show([path])
        self._scan()

    def load(self, log_dir: Path):
        """Shows one log folder."""
        self._enter_folder(log_dir)

    def _show(self, keys: list, heading_at: int | None = None):
        """Shows these entries top to bottom (the 'finished' heading before ``keys[heading_at]``): a job of the queue
        by its key (``queue_rows``), a folder by its path; the views (and their state) of those already shown are
        reused."""
        existing = {view.key: view for view in self.views if view.key is not None}
        views = []
        for key in keys:
            view = existing.get(key)
            if view is None:
                job, place = (None, None) if isinstance(key, Path) else self.queue_rows[key]
                folder = key if job is None else job_folder(job)
                model = None
                if folder is not None:
                    model = Training(folder)
                    model.poll()
                view = FolderView(self, model, job, place)
            views.append(view)
        if not views:
            empty = next((view for view in self.views if view.key is None), None)
            views = [empty or FolderView(self, None)]
        for view in self.views:
            self.views_layout.removeWidget(view)
            if view not in views:
                view.deleteLater()
        self.views_layout.removeWidget(self.finished_heading)
        for index, view in enumerate(views):
            self.views_layout.insertWidget(index, view)
        self.views = views
        self._heading_at = heading_at if heading_at is not None and keys else None
        if self._heading_at is not None:
            self.views_layout.insertWidget(self._heading_at, self.finished_heading)
        self.finished_heading.setVisible(self._heading_at is not None)
        if self.selection is not None and self.selection[0] not in keys:
            self.selection = None
            self.auto_selection = True
        self._sync_clear()
        self.poll(force=True)

    def _picked(self, index: int):
        data = self.combo.itemData(index)
        if data == LIVE_KEY:
            if not self.live_mode:
                self.auto_live = True
                self._enter_live()
            return
        path = Path(data)
        if self.live_mode or self._shown()[:1] != [path]:
            self.auto_live = False
            self.load(path)

    def _skip_startup_toggled(self, checked: bool):
        self.detail.skip_startup = checked
        self._refresh_detail(force=True)

    def _open(self):
        chosen = QFileDialog.getExistingDirectory(self, 'Training log folder', str(self.root))
        if not chosen:
            return
        path = Path(chosen)
        if (path / PLAN_FILE).is_file():
            self.auto_live = False
            self.load(path)
        else:
            self.root = path
            self.auto_live = True
            self.live_mode, self.kept = False, []
            self._show([])
            self._scan()
            self._update_mode()

    # -- selection and updates

    def select(self, view: FolderView, key):
        """A click on an entry's job card, header or chain card ('round') or one of its runs (index).  Following the
        active run resumes only when the click lands on what auto-selection would pick anyway."""
        self.selection = (view.key, key)
        self.auto_selection = self.selection == self._auto_target()
        self._apply_selection()

    def _selected_view(self) -> FolderView | None:
        if self.selection is None:
            return None
        return next((view for view in self.views if view.key == self.selection[0]), None)

    def _refresh_detail(self, force: bool = False):
        view = self._selected_view()
        if view is None:
            self.detail.refresh(None, None, force=force)
        else:
            self.detail.refresh(view.model, self.selection[1], force=force, job=view.job, place=view.place)

    def _apply_selection(self):
        for view in self.views:
            selected = self.selection is not None and view.key == self.selection[0]
            view.show_selection(self.selection[1] if selected else None)
        self._refresh_detail()

    def _auto_target(self) -> tuple[object, object] | None:
        """The active run of the topmost entry that has one, else the topmost entry."""
        for view in self.views:
            active = view.model.active_index() if view.model else None
            if active is not None:
                return view.key, active
        return (self.views[0].key, 'round') if self.views else None

    def _auto_select(self) -> bool:
        """Moves the selection to the auto target; True if it changed."""
        target = self._auto_target()
        if target == self.selection:
            return False
        self.selection = target
        return True

    def poll(self, force: bool = False):
        changed = any([view.poll(force) for view in self.views])   # a list: every view polls
        if self.auto_selection and self._auto_select():
            force = True
        if changed or force:
            self._apply_selection()
            now = time.time()
            self.setWindowTitle(window_title([view.model for view in self.views if view.model is not None], now))
        else:
            self._refresh_detail()      # console log may still be growing

    def frame(self):
        self.t = time.monotonic() - self._t0
        for view in self.views:
            view.frame()
        self.run_plan.frame()


# -------------------------------------------------------------------------------------------------------- web view
# The runs going on now, served over HTTP beside the window (or without one, ``--web-only``): one page that polls
# one JSON snapshot.  Read-only: GET ``/`` and ``/api/state``, nothing else.  The server's thread keeps its own
# Training models, read by the same code as the window's, so neither ever waits for the other.

WEB_PORT = 22222
WEB_HOST = '0.0.0.0'
WEB_EXPIRE = 60.0           # seconds a finished run stays on the page
WEB_POLL = 1.0              # seconds between snapshots
WEB_SCAN = 2.0              # seconds between log folder scans (the window's scan timer)
WEB_LOG_LINES = 15          # console log lines per card
WEB_LOG_BYTES = 16 * 1024   # read from the end of a console log for them
WEB_POINTS = 400            # chart points per series sent to the page (evenly thinned, the last one kept)
WEB_ROOM_POINTS = 120       # a room's smoothed success chart's


def json_safe(value):
    """``value`` with every non-finite float as None (JSON has no NaN or infinity)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def web_sections(sections: list) -> list:
    """BarList sections for the page: ['bars', title, [[label, value, text, color]]], ['grid', title, [[label,
    value, color]]], ['table', title, [[column names], [[text, color]] a row...]], ['text', title, [[text, color]]]
    (colors as #rrggbb)."""
    result = []
    for kind, title, rows in sections:
        if kind == 'bars':
            rows = [[label, value, text, color.name()] for label, value, text, color in rows]
        elif kind == 'grid':
            rows = [[label, value, rate_color(value).name()] for label, value in rows]
        elif kind == 'table':
            rows = [list(rows[0])] + [[[text, color.name()] for text, color in row] for row in rows[1:]]
        else:
            rows = [[text, color.name()] for text, color in rows]
        result.append([kind, title, rows])
    return result


def thin(points: list, limit: int = WEB_POINTS) -> list:
    """At most ``limit`` evenly spaced points, the last one always among them."""
    if len(points) <= limit:
        return points
    step = (len(points) - 1) / (limit - 1)
    return [points[round(i * step)] for i in range(limit)]


def web_chart(key: str, title: str, fmt, scale: str, empty: str, overlay: str, series: list[dict], hlines,
              note: str = '', points: int = WEB_POINTS, upper: bool = True) -> dict:
    """One chart for the page, as ``LineChart`` draws it: y range, grid lines with their labels, the horizontal lines
    inside the range, each series with at most ``points`` points (``thin``), its tooltip (``note``) and whether its
    title is drawn in capitals."""
    plotted = [s for s in series if s['points']]
    y0, y1 = chart_bounds(scale, plotted, hlines)
    return {
        'key': key, 'title': title, 'upper': upper, 'empty': empty, 'overlay': overlay, 'y': [y0, y1], 'note': note,
        'ticks': [[value, fmt(value)] for value in chart_ticks(scale, y0, y1)],
        'hlines': [[value, color.name(), label] for value, color, label in hlines if y0 <= value <= y1],
        'series': [{'label': s['label'], 'color': s['color'].name(), 'last': fmt(s['points'][-1][1]),
                    'points': thin(s['points'], points), 'area': bool(s.get('area')), 'width': s.get('width', 2.0),
                    'alpha': s.get('alpha', 255) / 255} for s in plotted]}


def web_charts(run: Run, status: str) -> list[dict]:
    """A run's training charts for the page, as the Charts tab draws them (startup skipped)."""
    skip, overlay = startup_skip(run, status, True)
    return [web_chart(key, *CHARTS[key], overlay, series, hlines, SUCCESS_NOTE if key == 'success' else '')
            for key, (series, hlines) in run_chart_data(run, skip).items()]


def web_rooms(run: Run, status: str) -> dict | None:
    """A family's Rooms for the page, as the Rooms tab draws them: its table (``room_sections``) and each room's
    success chart (``room_chart_data``, startup skipped; smoothed, so ``WEB_ROOM_POINTS`` points draw it: a family
    can have ten rooms); None for a run without room metrics."""
    if run.kind or not run.rooms():
        return None
    skip, overlay = startup_skip(run, status, True)
    return {'sections': web_sections(room_sections(run)),
            'charts': [web_chart(f'room{index}', title, fmt_pct, 'success', 'no episodes yet', overlay, series, [],
                                 ROOM_NOTE, WEB_ROOM_POINTS, upper=False)
                       for index, (title, series) in enumerate(room_chart_data(run, skip))]}


def log_tail(path: Path | None, lines: int = WEB_LOG_LINES) -> list[str]:
    """The last lines of a console log (none without one)."""
    if path is None:
        return []
    text = read_tail(path, WEB_LOG_BYTES)
    return text.split('\n')[-lines:] if text else []


def run_speed(run: Run, status: str) -> str:
    """A run's throughput: steps/second while it trains (and once trained), an evaluation's episodes (a chain's
    runs, in runs a second) per second while it evaluates or once it has."""
    start, progress, _ = run._eval_events()
    if (run.kind or status == 'evaluating') and start and progress:
        done, seconds = progress.get('done') or 0, progress['ts'] - start['ts']
        if run.chain_start is not None:
            return fmt_rate(done / seconds, 'runs') if done > 0 and seconds > 0 else ''
        return fmt_episode_rate(done, seconds)
    sps = run.sps() if not run.kind else None
    return f"{sps:,.0f} sps" if sps else ''


def run_outcome(run: Run, status: str) -> str:
    """The row's speed line without what the card's speed and time left already say: an evaluation's success so
    far, a finished batch entry's result."""
    running = running_rate(run)
    if status == 'evaluating' and running is not None:
        return f"success {fmt_pct(running)}"
    return batch_headline(run, compact=True) if run.kind and status in FINISHED else ''


def chain_eta(chain: dict, now: float):
    """Seconds left in a running eval-chain at its pace so far (None before its first run finishes)."""
    start, progress = chain['start'], chain['progress']
    done = (progress or {}).get('done') or 0
    if chain['status'] != 'running' or not done or start is None:
        return None
    return max(0.0, (progress['ts'] - start['ts']) / done * (chain['runs'] - done) - (now - progress['ts']))


def web_badge(badge) -> dict:
    """``row_badge`` for the page: {'pill': bool, 'parts': [[text, color]], 'note': text}."""
    if badge is None:
        return {'pill': False, 'parts': [], 'note': ''}
    if badge[0] == 'pill':
        return {'pill': True, 'parts': [[badge[1], badge[2].name()]], 'note': ''}
    return {'pill': False, 'parts': [[text, color.name()] for text, color in badge[1]], 'note': badge[2] or ''}


def bar_style(status: str) -> str:
    """How the page draws a status's bar, as the window does: shimmer while training, stripes while evaluating or
    starting, hatched for an unhappy ending."""
    if status in ('early', 'failed', 'interrupted', 'lost'):
        return 'hatch'
    return status if status in ('starting', 'training', 'evaluating', 'running') else ''


def plan_fields(model: Training) -> dict:
    """What every card of a plan says about it."""
    return {'plan': model.name, 'plan_kind': str(model.plan.get('kind') or ''), 'checkout': checkout_label(model.plan)}


def css_color(color: QColor) -> str:
    """A colour for the page, its alpha kept: ``rgba(255,77,94,0.824)``."""
    return f"rgba({color.red()},{color.green()},{color.blue()},{color.alphaF():.3f})"


def web_job(job: dict, place: int | None, now: float, model: Training | None = None, loads=None) -> dict:
    """A queue job as the page lists it, as the window draws it: {'id': its key, 'status', 'color', 'place' (in line,
    while queued), 'ended', 'folder': its log folder ('' without one), 'plan': its folder's plan line while it runs
    (``WebState``), else None, 'box': the one box of a job whose plan is read (``model``: ``job_box``, its pills,
    facts, flags and speed as [text, colour]), else None; and its card (``job_view``), which the page draws for a job
    without a box: 'headline', 'description', 'state', 'counters' (``job_counters``: the page draws each one's bar),
    'speed' ([text, colour], ``job_speed``), 'steps' ([{'name', 'status', 'label', 'color'}]), 'note', 'command'};
    'load' ({'text', 'tip'}: its CPU and load at the right of its first line, ``job_load``'s longest variant, which
    the page cuts first when the card is narrow; None without one)."""
    folder = job_folder(job)
    view = job_view(job, now, place, has_plan=folder is not None, loads=loads)
    box = None
    if model is not None and model.plan:
        box = job_box(job, model, now, place, loads)
        box = {**box, 'pills': [[text, color.name()] for text, color in box['pills']],
               'facts': [[text, color.name()] for text, color in box['facts']],
               'flags': [[text, color.name()] for text, color in box['flags']],
               'speed': [[text, color.name()] for text, color in box['speed']]}
    return {'id': job_key(job), 'status': job.get('status') or '', 'color': view['color'].name(),
            'place': place, 'ended': job.get('status') in jobqueue.ENDED, 'headline': view['headline'],
            'description': view['description'], 'state': view['state'], 'counters': view['counters'],
            'speed': [[text, color.name()] for text, color in view['speed']],
            'steps': [{**step, 'label': STATUS.get(step['status'], (C.muted, step['status']))[1],
                       'color': STATUS.get(step['status'], (C.muted, ''))[0].name()} for step in view['steps']],
            'note': view['note'], 'command': view['command'], 'folder': str(folder) if folder else '', 'plan': None,
            'box': box,
            'load': {'text': view['load']['variants'][0], 'tip': view['load']['tip']} if view['load'] else None,
            'flags': [{'level': flag['level'], 'code': flag['code'], 'text': flag['text'],
                       'color': flag['color'].name()} for flag in view['flags']]}


def web_outcomes(outcomes: dict | None) -> dict | None:
    """``chain_outcomes`` for the page: {'total', 'done', 'label', 'parts': [[runs, css colour]] (``outcome_parts``,
    the empty ones left out)}."""
    if outcomes is None:
        return None
    return {'total': outcomes['total'], 'done': outcomes['done'], 'label': outcomes['label'],
            'parts': [[count, css_color(color)] for count, color in outcome_parts(outcomes) if count > 0]}


def web_tally(tally: dict | None) -> dict | None:
    """``chain_tally`` for the page: {'triforces': [[label, runs, share, colour]], 'furthest': {'fraction', 'label'}
    or None}."""
    if tally is None:
        return None
    furthest = tally['furthest']
    return {'triforces': [[f"D{item['level']}", item['runs'], item['share'], item['color'].name()]
                          for item in tally['triforces']],
            'furthest': None if furthest is None else {'fraction': furthest['fraction'], 'label': furthest['label']}}


def run_card(model: Training, run: Run, status: str, now: float) -> dict:
    """One run's card: a training run of a round or an evaluation of a batch (its row and its detail tabs); a chain
    entry's runs by how they ended (``outcomes``) and its tally."""
    eta = run.eta(now) if status == 'training' else run.eval_eta(now) if status == 'evaluating' else None
    started = run.started_ts
    elapsed = ((run.finished_ts or now) - started) if started else None
    fraction = row_fraction(run, status, now)
    metrics = (run.progress[-1].get('metrics') or {}) if run.progress else {}
    log = run.log_path
    outcomes = row_outcomes(run)
    charts, rooms = web_drawings(run, status)
    return {
        **plan_fields(model), 'kind': run.kind or 'train', 'name': run.name,
        'family': run.entry.get('specialist') or (run.start or {}).get('specialist') or '',
        'where': (run.start or {}).get('run_dir') or run.entry.get('output') or run.entry.get('run_dir') or '',
        'fraction': 1.0 if status == 'starting' else fraction,
        'bar_label': outcomes['label'] if outcomes else row_bar_label(run, status, fraction),
        'bar': bar_style(status), 'outcomes': web_outcomes(outcomes),
        'tally': web_tally(chain_tally(run.chain_progress)), 'numbers': row_numbers(run, status),
        'phase': row_phase(run, status, now), 'outcome': run_outcome(run, status), 'speed': run_speed(run, status),
        'elapsed': fmt_duration(elapsed) if elapsed is not None else '', 'eta': fmt_duration(eta) if eta is not None
        else '', 'badge': web_badge(row_badge(run, status)), 'clips': fmt_clips(metrics),
        'act': str(run.entry.get('act') or (run.eval or {}).get('act') or ''), 'lines': [],
        'charts': charts, 'rooms': rooms,
        'summary': web_sections(entry_summary(run, status)) if run.kind else [],
        'eval': web_sections(run_eval_sections(run)), 'log': log_tail(log), 'log_name': log.name,
    }


def web_drawings(run: Run, status: str) -> tuple[list[dict], dict | None]:
    """A run's charts and rooms for the page (``web_charts``, ``web_rooms``), drawn again only when its events or its
    status change: the page asks every second, a family has a progress event every few seconds, and drawing a
    2,500-iteration family's took 40 ms (a lab run's eight, the GUI's window waiting on them)."""
    key = (len(run.events), status)
    if run.web_drawn is None or run.web_drawn[0] != key:
        run.web_drawn = (key, [] if run.kind else web_charts(run, status), web_rooms(run, status))
    return run.web_drawn[1], run.web_drawn[2]


def chain_card(model: Training, chain: dict, now: float) -> dict:
    """A plan's eval-chain card (a standalone eval-chain, the 250-run test's, or the chain after a round): what its
    chain card draws (its runs by how they ended, the triforces taken, the furthest step) and the round's Eval
    tab."""
    status = chain['status']
    sub, _ = chain_caption(chain, now)
    outcomes = chain_outcomes(chain['runs'], chain['progress'], chain['result'])
    total, done, wins = ((outcomes['total'], outcomes['done'], outcomes['wins']) if outcomes
                         else (chain['runs'], 0, 0))
    started = (chain['start'] or {}).get('ts')
    end = (chain['result'] or chain['error'] or {}).get('ts') or model.finished_ts
    elapsed = ((end or now) - started) if started else None
    eta = chain_eta(chain, now)
    rate = wins / done if done else None
    result = chain['result']
    log = model.log_path
    tally = chain_tally(chain['progress'])
    return {
        **plan_fields(model), 'kind': 'eval-chain', 'name': 'eval-chain', 'family': str(model.plan.get('route') or ''),
        'where': '',
        'fraction': (done / total if total else 0.0) if outcomes else (1.0 if status == 'running' else 0.0),
        'bar_label': outcome_text(outcomes, with_runs=True) if outcomes else ('running' if status == 'running' else ''),
        'bar': bar_style(status), 'outcomes': web_outcomes(outcomes), 'tally': web_tally(tally),
        'numbers': f"{done} / {total} runs", 'phase': sub, 'outcome': '', 'speed': chain_speed(chain),
        'elapsed': fmt_duration(elapsed) if elapsed is not None else '',
        'eta': fmt_duration(eta) if eta is not None else '',
        'badge': web_badge(None if rate is None else ('pill', f"success {fmt_pct(rate)}", rate_color(rate))),
        'clips': '', 'act': '', 'lines': [[text, color.name()] for text, color in chain_lines(chain)], 'charts': [],
        'summary': [], 'eval': web_sections(chain_tally_sections(outcomes, tally)
                                            + (chain_sections(result) if result else [])),
        'log': log_tail(log), 'log_name': log.name if log else '',
    }


class MachineSampler:
    """``MachineStatus`` without Qt, for the web view's thread: at most one sample every MACHINE_MS, nvidia-smi run
    synchronously (with a timeout).  Without nvidia-smi the GPU stays unknown and is not asked again."""

    def __init__(self):
        self.cpu = self.gpu = self.load = None
        self._times = read_cpu_times()
        self._gpu_available = True
        self._at = None

    def sample(self):
        times = read_cpu_times()
        self.cpu = cpu_percent(self._times, times) if times is not None else None
        self._times = times or self._times
        try:
            self.load = os.getloadavg()
        except OSError:
            self.load = None
        if self._gpu_available:
            try:
                done = subprocess.run(NVIDIA_SMI, capture_output=True, text=True, timeout=5)
                self.gpu = parse_gpu_utilization(done.stdout) if done.returncode == 0 else None
            except OSError:
                self._gpu_available, self.gpu = False, None
            except subprocess.SubprocessError:
                self.gpu = None

    def line(self) -> str:
        """The status bar line, sampled again when the last sample is MACHINE_MS old."""
        now = time.monotonic()
        if self._at is None or now - self._at >= MACHINE_MS / 1000:
            self._at = now
            self.sample()
        return machine_text(self.cpu, self.gpu, self.load)


def web_runplan(document: dict, now: float) -> dict:
    """The run plan's document (``read_queue``'s) as the page draws it, with the window's own lines for its texts
    (``plan_line``'s, so the page and the window say the same): each item's detail (``detail_lines``), its card's
    thin bar (``item_fraction``) and, in progress, its NOW card's lines (``running_lines``); each phase's target line
    (``target_texts``); the NOW columns' (``now_lines``); each linked job's lines (``job_lines``) and, live, its
    counters (``job_counters``, as the queue's cards draw them) and their colour (``counter_color``), its queue row
    left out."""
    plans = []
    for plan in document.get('plans') or []:
        items = []
        for item in plan.get('items') or []:
            jobs = []
            for job in item.get('jobs') or []:
                row = job.get('row')
                live = row is not None and job.get('status') in jobqueue.LIVE
                jobs.append({**{key: value for key, value in job.items() if key != 'row'},
                             'counters': job_counters(row, now) if live else [],
                             'color': counter_color(plan, job, now).name(), 'lines': job_lines(plan, job, 1)})
            head, tail = detail_lines(plan, item)
            items.append({**item, 'jobs': jobs, 'detail': {'head': head, 'tail': tail},
                          'running': running_lines(plan, item) if item['state'] == 'in_progress' else [],
                          'fraction': item_fraction(item, now)})
        targets = {phase['key']: dict(zip(('summary', 'lines'), target_texts(plan, phase)))
                   for phase in plan.get('phases') or []}
        columns = {column: now_lines(plan, column) for column, _, _ in NOW_COLUMNS if column != 'running'}
        # the board's connectors (``runplan_board.connections``): the gates; each phase's long pole; each card's
        edges = {'gates': runplan_board.connections(plan),
                 'poles': {phase['key']: [edge for edge in runplan_board.connections(plan, phase['key'])
                                          if edge[0] == 'pole'] for phase in plan.get('phases') or []},
                 'items': {item['id']: [edge for edge in runplan_board.connections(plan, None, item['id'])
                                        if edge[0] != 'gate'] for item in plan.get('items') or []}}
        words = {phase['key']: runplan_board.phase_words(phase) for phase in plan.get('phases') or []}
        plans.append({**plan, 'items': items, 'view': {'targets': targets, 'now': columns, 'edges': edges,
                                                        'phase_words': words}})
    return {**document, 'plans': plans}


class WebState:
    """What the page shows: the queue's jobs as [currently running] lists them (``queue_listing``: the running ones,
    the one that began to run last first, the queued ones in the order they will start with their place in line,
    then those that ended in the last ``RECENT_SECONDS``), each by its card (``web_job``: ``job_view``, as the window
    draws it) and, while its log folder's plan runs, that plan's line; the running plans no job owns (a run
    started at a terminal); then the runs going on now on top, the one that started last first (a run that starts is
    added at the top and pushes the others down), below them the runs that ended, the one that ended last first (a
    run that ends joins them at their top, so below the running cards nothing changes places).

    Its folders are the logs root's and the queue's jobs' (every checkout's), each read by its own ``Training``.  A
    card is a training run of a round, an evaluation of a batch, or a plan's eval-chain; pending runs are only listed
    in their plan's line.  A run that ended stays ``expire`` seconds after its end (the time its events or plan
    record; a run seen running that ended without one, e.g. its process died, from when it was seen ended), so runs
    that ended before the server started never show.  ``clock`` is the time source (tests inject one); ``machine``
    returns the machine line; ``loads`` samples the running jobs' CPU and load (``jobload.JobLoads``, the window's
    when both run: one sampler in the process)."""

    def __init__(self, root: Path, *, clock=time.time, expire: float = WEB_EXPIRE, machine=None,
                 scan_every: float = WEB_SCAN, loads: 'jobload.JobLoads | None' = None):
        self.root = root
        self.clock = clock
        self.expire = expire
        self.machine = machine if machine is not None else MachineSampler().line
        self.loads = loads if loads is not None else jobload.JobLoads()
        self.scan_every = scan_every
        self.scanner = LiveScanner()
        self.models: dict[Path, Training] = {}
        self.dropped: set[Path] = set()       # finished folders already shown and let go (not read again)
        self.seen_active: set[str] = set()
        self.ended: dict[str, float] = {}     # cards seen active that ended without a time of their own
        self.first_seen: dict[str, float] = {}
        self._scanned = None
        self.jobs: list[dict] = []            # the queue's jobs as of the last scan (``read_queue``)
        self.queues: dict = {}                # the queues by name and the ignored file's warning (``read_queue``)
        self.plan_only: dict[str, Training] = {}   # listed jobs' plans this state reads no events of (``_jobs``)
        self._lock = threading.Lock()
        self.snapshot: dict = {}
        self._body = json.dumps({'loading': True, 'cards': [], 'plans': [], 'jobs': []}).encode()
        self.runplan: dict = {}               # the run plan's document for the page (``web_runplan``)
        self._runplan_body = json.dumps({'loading': True, 'plans': [], 'others': []}).encode()

    def body(self) -> bytes:
        """The latest snapshot as JSON."""
        with self._lock:
            return self._body

    def runplan_body(self) -> bytes:
        """The run plan's latest document as JSON (``/api/runplan``)."""
        with self._lock:
            return self._runplan_body

    def _recent(self, plan: dict, now: float) -> bool:
        """Did the plan end (or last write itself) under ``expire`` seconds ago?"""
        ended = parse_time(plan.get('finished')) or parse_time(plan.get('updated'))
        return ended is not None and now - ended < self.expire

    def scan(self, now: float):
        """Reads the job queue and the run plan around it (``read_queue``: every scan, whatever the page shows: the
        server can't know which tab a browser has open) and finds the folders to read: the root's and the queue's
        jobs' whose plan runs, or ended within ``expire`` seconds."""
        dirs = find_log_dirs(self.root)
        self.jobs, self.queues, document = read_queue(now, plan_versions=())
        runplan_view = json_safe(web_runplan(document, now))
        body = json.dumps(runplan_view, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        with self._lock:
            self.runplan, self._runplan_body = runplan_view, body
        listed = {path.resolve() for path in dirs}
        folders = [folder for folder in map(job_folder, self.jobs) if folder is not None]
        candidates = dirs + [folder for folder in dict.fromkeys(folders) if folder.resolve() not in listed]
        live = set(self.scanner.live(candidates))
        self.dropped -= live
        for path in candidates:
            if path in self.models or path in self.dropped:
                continue
            if path in live or self._recent(self.scanner.plan(path), now):
                self.models[path] = Training(path)

    def _visible(self, key: str, active: bool, ended, now: float) -> tuple[bool, float | None, float | None]:
        """(shown, seconds left on the page, when it ended) of a card: active ones always, ended ones ``expire``
        seconds after ``ended`` (or after they were seen ended)."""
        if active:
            self.seen_active.add(key)
            self.ended.pop(key, None)
            return True, None, None
        if ended is None and key in self.seen_active:
            ended = self.ended.setdefault(key, now)
        if ended is None or now - ended >= self.expire:
            return False, None, None
        return True, self.expire - (now - ended), ended

    def _cards(self, model: Training, now: float) -> list[dict]:
        cards = []
        for run in model.runs:
            status = model.run_status(run)
            if status in ('pending', 'skipped'):
                continue
            key = f"{model.dir}#{run.index}"
            shown, left, ended = self._visible(key, status in ACTIVE, run.finished_ts or model.finished_ts, now)
            if shown:
                started = run.started_ts or self.first_seen.setdefault(key, now)
                cards.append({'id': key, 'started_ts': started, 'ended_ts': ended, 'status': status,
                              'expires_in': left, **run_card(model, run, status, now)})
        chain = model.chain()
        if chain is not None and chain['status'] not in ('pending', 'skipped'):
            key = f"{model.dir}#chain"
            ended = (chain['result'] or chain['error'] or {}).get('ts') or model.finished_ts
            shown, left, ended = self._visible(key, chain['status'] == 'running', ended, now)
            if shown:
                started = (chain['start'] or {}).get('ts') or self.first_seen.setdefault(key, now)
                cards.append({'id': key, 'started_ts': started, 'ended_ts': ended, 'status': chain['status'],
                              'expires_in': left, **chain_card(model, chain, now)})
        for card in cards:
            color, label = STATUS.get(card['status'], (C.muted, card['status']))
            card.update(status_label=label, color=color.name(), active=card['status'] in ACTIVE,
                        started=fmt_clock(card['started_ts']))
        return cards

    def _plan_line(self, model: Training, now: float) -> dict:
        """A running plan's line: its share done, time left, run counts and timing, and the runs it has queued."""
        statuses = model.statuses()
        queued = [run.name for run, status in zip(model.runs, statuses) if status == 'pending']
        chain = model.chain()
        if chain is not None and chain['status'] == 'pending':
            queued.append('eval-chain')
        eta = model.eta(now)
        color, label = STATUS.get(model.status(), (C.muted, model.status()))
        return {'id': str(model.dir), **plan_fields(model), 'status': model.status(), 'status_label': label,
                'color': color.name(), 'fraction': model.fraction(now), 'eta': fmt_duration(eta) if eta is not None
                else '', 'meta': plan_meta(model, now), 'counts': plan_counts(model, statuses), 'queued': queued,
                'created_ts': model.created_ts}

    def _jobs(self, plans: list[dict], now: float) -> list[dict]:
        """The queue's jobs (``web_job``), in [currently running]'s order, each with its folder's model when this
        state reads it (its one box); a job whose log folder's plan runs takes that plan's line out of ``plans``."""
        live, ended = queue_listing(self.jobs, now)
        owned = {str(Path(plan['id']).resolve()): plan for plan in plans}
        models = {str(path.resolve()): model for path, model in self.models.items()}

        def model_of(job):
            """The job's folder's model: this state's (it reads its events), else one that reads only its plan
            (a job that ended and whose runs left the page still shows its box)."""
            folder = job_folder(job)
            if folder is None:
                return None
            key = str(folder.resolve())
            if key in models:
                return models[key]
            plan_only = self.plan_only.setdefault(key, Training(folder))
            plan_only._load_plan()      # pylint: disable=protected-access
            return plan_only
        jobs = [web_job(job, place, now, model_of(job), self.loads)
                for job, place in live + [(job, None) for job in ended]]
        listed = {str(Path(job['folder']).resolve()) for job in jobs if job['folder']}
        self.plan_only = {key: model for key, model in self.plan_only.items() if key in listed}
        for job in jobs:
            plan = owned.get(str(Path(job['folder']).resolve())) if job['folder'] else None
            if plan is not None:
                job['plan'] = plan
                plans.remove(plan)
        return jobs

    def refresh(self) -> dict:
        """Reads what changed and builds a new snapshot; returns it (the server's thread calls this)."""
        now = self.clock()
        tick = time.monotonic()
        if self._scanned is None or tick - self._scanned >= self.scan_every:
            self._scanned = tick
            self.scan(now)
        cards, plans = [], []
        for path, model in list(self.models.items()):
            model.poll()
            shown = self._cards(model, now)
            cards += shown
            if model.status() == 'running':
                plans.append(self._plan_line(model, now))
            elif not shown and not self._recent(model.plan, now):
                del self.models[path]
                self.dropped.add(path)
        # Running cards first, newest start on top; then the ended ones, newest end on top.
        cards.sort(key=lambda card: (not card['active'], -(card['started_ts'] if card['active'] else card['ended_ts']),
                                     card['id']))
        plans.sort(key=lambda plan: (-(plan['created_ts'] or 0), plan['id']))
        self.loads.sample(self.jobs)
        jobs = self._jobs(plans, now)
        snapshot = json_safe({'now': now, 'clock': fmt_clock(now), 'host': socket.gethostname(),
                              'machine': self.machine(), 'expire': self.expire, 'queues': self.queues, 'jobs': jobs,
                              'loads': loads_line(self.loads.summary), 'plans': plans, 'cards': cards})
        body = json.dumps(snapshot, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        with self._lock:
            self.snapshot, self._body = snapshot, body
        return snapshot


WEB_PALETTE = ('bg', 'card', 'card_hi', 'border', 'track', 'text', 'muted', 'faint', 'accent', 'eval', 'ok', 'warn',
               'bad', 'idle')


def web_page() -> bytes:
    """The page, in the window's palette (``C``: ``--card-hi`` etc.), with the run plan's icons and colours
    (``runplan_board``'s tables)."""
    palette = ''.join(f"--{name.replace('_', '-')}:{getattr(C, name).name()};" for name in WEB_PALETTE)
    looks = json.dumps({'states': runplan_board.STATES, 'marks': runplan_board.MARKS,
                        'phases': runplan_board.PHASES, 'state_words': runplan_board.STATE_WORDS,
                        'mark_words': runplan_board.MARK_WORDS, 'phase_words': runplan_board.PHASE_WORDS,
                        'order': runplan_board.STATE_ORDER}, ensure_ascii=False)
    return WEB_PAGE.replace('/*PALETTE*/', palette).replace('/*RUNPLAN_LOOKS*/null', looks).encode('utf-8')


# The page: no external assets; it asks for api/state every second and updates its cards in place (newest start
# first), so open sections and scroll positions stay.
WEB_PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Triforce training</title>
<style>
:root{/*PALETTE*/color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,
  "Noto Sans",sans-serif;overflow-anchor:none;-webkit-text-size-adjust:100%}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--border);
  padding:9px 16px;display:flex;flex-wrap:wrap;gap:4px 18px;align-items:baseline}
.brand{font-weight:800;font-size:17px}
.brand small{color:var(--muted);font-weight:400;font-size:13px;margin-left:6px}
.machine{color:var(--muted);white-space:pre;font-variant-numeric:tabular-nums}
.conn{margin-left:auto;color:var(--faint);font-size:12px;font-variant-numeric:tabular-nums}
.conn.lost{color:var(--bad);font-weight:700}
main{padding:12px 16px 48px;max-width:2600px;margin:0 auto}
#jobs{display:flex;flex-direction:column;gap:6px;margin-bottom:14px}
#jobs:empty{display:none}
.job{background:var(--card);border:1px solid var(--border);border-left:3px solid var(--c);border-radius:10px;
  padding:7px 12px;min-width:0}
.job.ended{opacity:.8}
.jhd{font-weight:700;font-size:14px;display:flex;align-items:baseline;gap:0 12px}
.jhl{flex:0 1 auto;min-width:0;overflow-wrap:anywhere}
.jload{flex:0 100000 auto;min-width:0;margin-left:auto;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;
  color:var(--muted);font-weight:400;font-size:12.5px;font-variant-numeric:tabular-nums}
.jdesc{color:var(--muted);font-size:13px;overflow-wrap:anywhere}
.jstate{color:var(--c);font-weight:700;font-size:13px;font-variant-numeric:tabular-nums}
.jnote{color:var(--muted);font-size:12.5px}
.jflag{display:inline-block;margin:3px 0 0;padding:1px 8px;border-radius:9px;background:var(--f);color:#fff;
  font-weight:700;font-size:12.5px}
.jflagt{color:var(--f);font-size:12.5px;overflow-wrap:anywhere}
.jfacts{font-size:12.5px;font-variant-numeric:tabular-nums;display:flex;flex-wrap:wrap;gap:0 8px;margin:1px 0 3px}
.jfacts i{font-style:normal;color:var(--faint)}
.jhd .pill{font-size:11px;vertical-align:2px}
.jcmd{color:var(--faint);font:11.5px/1.5 ui-monospace,"DejaVu Sans Mono",Menlo,Consolas,monospace;white-space:pre;
  overflow-x:auto}
.ctrs{display:flex;flex-direction:column;gap:4px;margin:5px 0 3px}
.ctr{display:flex;align-items:center;gap:10px;font-size:12.5px;font-variant-numeric:tabular-nums}
.ctr .cl{flex:0 0 120px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ctr .bar{flex:1 1 auto;height:16px;min-width:60px}
.ctr .cnum{flex:1 1 auto;font-weight:700}
.ctr .cr{flex:0 0 auto;color:var(--muted);white-space:nowrap}
.steps{display:flex;flex-wrap:wrap;gap:4px 16px;margin:5px 0 3px;font-size:12.5px;font-weight:600}
.step{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
.step i{font-style:normal;font-weight:400;color:var(--muted)}
.sdot{width:11px;height:11px;border-radius:50%;background:var(--s);display:inline-block}
.step.running .sdot{background:none;border:2px solid var(--s);border-top-color:transparent;
  animation:spin 1s linear infinite}
.step.pending .sdot{background:none;border:2px solid var(--s)}
.tally:empty{display:none}
.tiles{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.tiles .bar{flex:1 1 56px;max-width:110px;height:18px}
.reach{display:flex;align-items:center;gap:8px;margin-top:6px;font-size:12px}
.reach i{font-style:normal;color:var(--faint);white-space:nowrap}
.reach .bar{flex:1 1 auto;height:16px}
.jh{color:var(--muted);font-weight:700;font-size:12px;letter-spacing:.04em;text-transform:uppercase;
  padding:6px 2px 0}
#plans{display:flex;flex-direction:column;gap:6px;margin-bottom:14px}
#queues{color:var(--muted);font-size:12.5px;margin:0 2px 10px;overflow-wrap:anywhere}
#queues b{letter-spacing:.04em;margin-right:8px}
#queues .qwarn{color:var(--warn);font-weight:700}
#loads{color:var(--muted);font-size:12.5px;margin:-6px 2px 10px;overflow-wrap:anywhere;
  font-variant-numeric:tabular-nums}
#loads b{letter-spacing:.04em;margin-right:8px}
#loads .qwarn{color:var(--warn);font-weight:700}
.plan{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:7px 12px;display:flex;
  flex-wrap:wrap;gap:3px 12px;align-items:center;font-size:13px}
.plan .pname{font-weight:700;font-size:14px}
.mini{display:inline-block;width:110px;height:8px;border-radius:4px;background:var(--track);overflow:hidden;
  vertical-align:middle}
.mini>span{display:block;height:100%;background:var(--c)}
.muted{color:var(--muted)}.faint{color:var(--faint)}
.queued{color:var(--muted);flex-basis:100%}
.queued b{color:var(--faint);font-weight:600}
.plan.nested{border:none;border-top:1px solid var(--border);border-radius:0;padding:6px 0 0;margin-top:6px;
  background:none}
#empty{color:var(--muted);text-align:center;padding:70px 10px;font-size:16px}
#empty small{display:block;color:var(--faint);font-size:13px;margin-top:6px}
#cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,640px),1fr));gap:14px;align-items:start}
.card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:12px 14px 10px;min-width:0;
  position:relative}
.card.active{border-left:3px solid var(--c)}
.card.finished{opacity:.8}
.top{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px}
.dot{width:11px;height:11px;border-radius:50%;background:var(--c);flex:none;display:inline-block}
.active .dot,.plan .dot{box-shadow:0 0 0 0 var(--c);animation:pulse 1.6s ease-out infinite}
.name{font-weight:700;font-size:16px;overflow-wrap:anywhere}
.family{color:var(--muted)}
.pill{display:inline-block;border-radius:9px;padding:0 8px;font-size:11px;font-weight:700;line-height:18px;
  border:1px solid currentColor;white-space:nowrap}
.pill:empty{display:none}
.pill.status{color:var(--c);text-transform:uppercase}
.pill.kind,.pill.ends{color:var(--muted)}
.badge{margin-left:auto;display:flex;gap:6px;align-items:baseline;font-weight:700;font-size:13px}
.badge .note{color:var(--faint);font-size:11px;font-weight:600}
.badge .pill{font-size:12px}
.sub{color:var(--muted);font-size:12.5px;margin-top:3px;overflow-wrap:anywhere}
.where{color:var(--faint);font-size:12px;overflow-wrap:anywhere}
.phase{color:var(--muted);font-size:13px;margin:6px 0 4px}
.phase.bad{color:var(--c)}
.bar{position:relative;height:20px;border-radius:10px;background:var(--track);overflow:hidden}
.bar .fill{position:absolute;left:0;top:0;bottom:0;width:0;background-color:var(--c);transition:width .9s ease}
.bar.training .fill{background-image:linear-gradient(100deg,transparent 35%,rgba(255,255,255,.28) 50%,
  transparent 65%);background-size:300% 100%;animation:shimmer 2.4s linear infinite}
.bar.evaluating .fill,.bar.running .fill,.bar.starting .fill{background-image:repeating-linear-gradient(-45deg,
  rgba(255,255,255,.2) 0 6px,transparent 6px 12px);background-size:17px 17px;animation:stripes 1s linear infinite}
.bar.starting .fill{opacity:.4}
.bar.hatch .fill{background-image:repeating-linear-gradient(-45deg,rgba(14,17,22,.55) 0 3px,transparent 3px 8px)}
.bar .blocks{position:absolute;inset:0;display:flex}
.bar .blocks span{height:100%;flex:none}
.bar .label{position:absolute;inset:0;display:block;text-align:center;overflow:hidden;text-overflow:ellipsis;
  padding:0 6px;line-height:20px;font-weight:700;font-size:12px;text-shadow:0 1px 2px #000,0 0 3px #000;
  white-space:nowrap}
.ctr .bar .label,.reach .bar .label{line-height:16px}
.tiles .bar .label{line-height:18px}
.facts{display:flex;flex-wrap:wrap;gap:2px 16px;margin:7px 0 2px;font-size:13px;font-variant-numeric:tabular-nums}
.facts span{white-space:nowrap}
.facts i{font-style:normal;color:var(--faint);margin-right:4px}
.lines{font:12px/1.5 ui-monospace,"DejaVu Sans Mono",Menlo,Consolas,monospace;white-space:pre;overflow-x:auto}
.lines:empty{display:none}
details{margin-top:8px;border-top:1px solid var(--border);padding-top:6px}
summary{cursor:pointer;color:var(--muted);font-weight:700;font-size:12px;letter-spacing:.04em;
  text-transform:uppercase;user-select:none}
.charts{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,270px),1fr));gap:8px;margin-top:6px}
details.d-more{border-top:none;margin-top:4px;padding-top:0}
details.d-more>summary{font-size:11px;padding:4px 0}
.charts svg{width:100%;height:auto;display:block}
svg .ct{font:700 11.5px system-ui,sans-serif;fill:var(--muted)}
svg .cl{font:600 10.5px system-ui,sans-serif}
svg .ca{font:10px system-ui,sans-serif;fill:var(--faint)}
svg .ce{font:11px system-ui,sans-serif;fill:var(--faint)}
svg .co{font:700 12px system-ui,sans-serif;fill:var(--muted)}
.sections{margin-top:4px}
.sec{margin:8px 0 10px}
.st{color:var(--muted);font-weight:700;font-size:11.5px;text-transform:uppercase;letter-spacing:.03em;
  margin-bottom:3px}
.brow{display:grid;grid-template-columns:minmax(70px,30%) minmax(40px,1fr) auto;gap:10px;align-items:center;
  min-height:22px;font-size:12.5px}
.bl{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bt{height:10px;border-radius:5px;background:var(--track);overflow:hidden}
.bt span{display:block;height:100%}
.bv{font-weight:600;max-width:52vw;overflow-wrap:anywhere}
.cells{display:flex;flex-wrap:wrap;gap:4px}
.cell{width:64px;height:24px;border-radius:5px;display:flex;align-items:center;justify-content:center;
  font-size:10.5px;font-weight:600}
.tl{font-size:12.5px;margin:2px 0;overflow-wrap:anywhere}
.empty{color:var(--faint);font-size:13px;padding:6px 0}
.tw{overflow-x:auto}
.rt{border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums;white-space:nowrap}
.rt th{color:var(--muted);font-weight:700;font-size:11px;text-transform:uppercase;text-align:right;
  padding:2px 0 3px 16px;border-bottom:1px solid var(--border)}
.rt td{text-align:right;padding:2px 0 2px 16px;font-weight:600}
.rt th:first-child,.rt td:first-child{text-align:left;padding-left:0}
pre.log{margin:6px 0 0;background:#11141a;border-radius:8px;padding:8px 10px;color:#c9cfdb;
  font:12px/1.45 ui-monospace,"DejaVu Sans Mono",Menlo,Consolas,monospace;max-height:330px;overflow:auto;
  white-space:pre}
nav.tabs{display:flex;gap:4px;align-items:baseline}
nav.tabs a{color:var(--muted);text-decoration:none;font-weight:600;padding:2px 10px 4px;border-bottom:2px solid
  transparent}
nav.tabs a.on{color:var(--text);border-bottom-color:var(--ok)}
#runplan .rl{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;line-height:1.55}
#runplan .rl.link{cursor:pointer}
#runplan .rl.link:hover{text-decoration:underline}
.ic{display:inline-block;width:1.25em;text-align:center;color:var(--c);font-weight:700;font-style:normal}
.ic.run,.ic-moving{animation:blink 1.2s ease-in-out infinite}
.ic-plain,.ic.plain{color:color-mix(in srgb,var(--c) 50%,white 50%)}
.rp-line{display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px;margin:2px 0 6px}
.rp-line select{background:var(--card);color:var(--text);border:1px solid var(--border);border-radius:6px;
  padding:4px 8px;font:inherit}
.rp-line .grow{flex:1 1 260px;min-width:160px;display:flex;align-items:center;gap:12px}
.rp-line .grow .seg{flex:1 1 auto}
.rp-before{font-weight:800;letter-spacing:.06em}
#rp-msg{font-weight:700;margin:8px 2px}
.rp-h{color:var(--muted);font-weight:700;font-size:12px;letter-spacing:.08em;margin:12px 2px 4px}
.seg{display:flex;gap:1.5px;height:12px;border-radius:4px;overflow:hidden;background:var(--track)}
.seg.wide{gap:0}
.sw{display:block;height:100%;min-width:1px}
.sw-solid{background:var(--c)}
.sw-moving{background:var(--c) repeating-linear-gradient(-45deg,rgba(255,255,255,.28) 0 3px,transparent 3px 8px);
  background-size:17px 17px;animation:stripes 1s linear infinite}
.sw-outline{background:color-mix(in srgb,var(--c) 30%,transparent);box-shadow:inset 0 0 0 1px var(--c)}
.sw-plain{background:color-mix(in srgb,var(--c) 80%,white 20%)}
.sw-hatched{background:repeating-linear-gradient(-45deg,var(--c) 0 1px,transparent 1px 5px)}
.cnts{display:inline-flex;gap:10px;font-weight:700;font-size:12.5px;white-space:nowrap}
.rp-now{display:grid;grid-template-columns:3fr 2fr 2fr 2fr;gap:14px}
.rp-now>div{min-width:0}
.rp-now .nh{font-weight:700;font-size:13px;margin-bottom:4px}
.nr{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:6px 10px;margin-bottom:6px;
  cursor:pointer}
#rp-unplanned{color:var(--faint);font-size:12.5px;margin:6px 2px 0}
.rp-board{position:relative;overflow:auto;max-height:72vh;border:1px solid var(--border);border-radius:10px;
  scrollbar-color:#2a3140 transparent;
  background:var(--bg)}
.rp-inner{position:relative;display:inline-flex;align-items:flex-start;gap:34px;padding:12px}
.rp-inner svg{position:absolute;left:0;top:0;pointer-events:none;overflow:visible}
.col{flex:none;width:214px;display:flex;flex-direction:column;gap:10px}
.col.folded{width:58px;cursor:pointer}
.ph{height:96px;background:var(--card);border:1px solid var(--border);border-radius:9px;padding:5px 10px;
  display:flex;flex-direction:column;gap:3px;overflow:hidden}
.col.target .ph{border:1.5px solid var(--text)}
.ph .pt{font-weight:700;white-space:nowrap;overflow:hidden;display:flex;gap:4px;align-items:baseline}
.ph .pt b{flex:1 1 auto;overflow:hidden;text-overflow:ellipsis}
.ph .pg{color:var(--muted);font-size:11px;line-height:1.25;max-height:2.5em;overflow:hidden;display:-webkit-box;
  -webkit-line-clamp:2;-webkit-box-orient:vertical}
.ph .pg.bad{color:var(--bad)}
.col.folded .ph{padding:6px 4px;align-items:center;text-align:center;font-size:12px;color:var(--muted)}
.col.folded .seg{width:100%}
.col.folded .vt{writing-mode:vertical-rl;color:var(--faint);font-weight:600;font-size:12px;white-space:nowrap;
  align-self:center}
.pc{position:relative;height:70px;flex:none;background:var(--card);border:1px solid var(--border);border-radius:8px;
  padding:4px 8px 4px 12px;cursor:pointer;overflow:hidden;font-size:12.5px}
.pc:before{content:'';position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--c)}
.pc.sel{border:1.8px solid var(--accent);background:var(--card-hi)}
.pc.rel{border-color:var(--muted)}
.pc.pole{border:1.4px solid var(--text);outline:1.4px solid var(--text);outline-offset:2px}
.pc.cancelled{background:repeating-linear-gradient(-45deg,transparent 0 8px,rgba(91,100,117,.25) 8px 9px),
  var(--card)}
.pc .r1{display:flex;gap:4px;align-items:baseline;color:var(--muted);font-weight:700;font-size:12px;line-height:16px}
.pc .r1 .own{margin-left:auto;font-weight:400;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pc .star{font-size:14px;color:var(--text);line-height:1}
.pc .tt{font-weight:600;line-height:1.25;overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;
  -webkit-box-orient:vertical;height:2.5em}
.pc.cancelled .tt{color:var(--faint)}
.pc .r3{display:flex;gap:4px;align-items:center;font-size:11.5px;margin-top:2px;white-space:nowrap}
.pc .r3 .as{margin-left:auto;color:var(--muted);overflow:hidden;text-overflow:ellipsis}
.pc .r3 .as.bad{color:var(--bad);font-weight:600}
.pc .thin{flex:1 1 auto;min-width:30px;height:4px;border-radius:2px;background:var(--track);overflow:hidden}
.pc .thin span{display:block;height:100%;border-radius:2px;background:var(--accent)}
.mk{display:inline-block;border-radius:8px;padding:0 5px;font-size:11px;font-weight:700;line-height:15px;
  border:1px solid var(--c);color:var(--c)}
.mk.badge{background:var(--c);color:#fff}
.pfold{color:var(--faint);font-size:12.5px;cursor:pointer;padding:2px 4px}
#rp-detail{margin-top:12px;background:var(--card);border:1px solid var(--border);border-radius:10px;
  padding:10px 14px}
#rp-detail .ctr{margin-left:36px}
@keyframes blink{50%{opacity:.45}}
@keyframes shimmer{from{background-position:150% 0}to{background-position:-150% 0}}
@keyframes stripes{from{background-position:0 0}to{background-position:17px 0}}
@keyframes pulse{0%{box-shadow:0 0 0 0 var(--c)}70%{box-shadow:0 0 0 7px transparent}100%{box-shadow:0 0 0 0
  transparent}}
@keyframes spin{to{transform:rotate(360deg)}}
@media (max-width:520px){main{padding:10px 8px 40px}header{padding:6px 10px;gap:0 12px}.brand{font-size:15px}
  .brand small{display:none}.machine{font-size:12px}.conn{font-size:11px}.card{padding:10px 10px 8px}
  .badge{margin-left:0;flex-basis:100%}.plan{padding:6px 10px}.mini{width:80px}summary{padding:6px 0}
  pre.log{font-size:11px;max-height:260px}.plan .faint,.where{display:none}}
</style></head>
<body>
<header><span class="brand">&#9650; Triforce<small>training monitor</small></span>
<nav class="tabs"><a href="#" id="tab-jobs">Jobs</a><a href="#runplan" id="tab-runplan">Run plan</a></nav>
<span class="machine" id="machine"></span><span class="conn" id="conn">connecting…</span></header>
<main><div id="jobspage"><div id="queues"></div><div id="loads"></div><div id="jobs"></div><div id="plans"></div>
<div id="empty" hidden></div>
<div id="cards"></div></div>
<div id="runplan" hidden><div id="rp-msg" hidden></div><div id="rp-body">
<div class="rp-line"><select id="rp-plan"></select><span id="rp-status" class="muted"></span>
<span class="grow" id="rp-bar"></span></div>
<div class="rp-line"><span class="rp-before">BEFORE</span><select id="rp-target"></select><b id="rp-summary"></b></div>
<div id="rp-lines"></div>
<div class="rp-h">NOW</div><div class="rp-now" id="rp-now"></div><div id="rp-unplanned"></div>
<div class="rp-h">PHASES</div><div class="rp-board" id="rp-board"><div class="rp-inner" id="rp-inner"></div></div>
<div id="rp-detail"></div></div></div></main>
<script>
'use strict';
const $ = (selector, root = document) => root.querySelector(selector);
const esc = text => String(text ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;',
                                                                 '"': '&quot;'})[c]);
const cards = new Map();
// A wide screen opens every section of a new card; a phone opens the charts' first two (success, reward) and the
// evaluation, the other charts and the log one tap away.  Whatever is opened or closed stays so on that card.
const WIDE = matchMedia('(min-width: 900px)').matches;
const MAIN_CHARTS = 2;
let gradients = 0;

function setText(el, text) { text = text ?? ''; if (el.textContent !== text) el.textContent = text; }
function setHTML(el, html) { if (el._html !== html) { el._html = html; el.innerHTML = html; } }
function rgba(hex, alpha) {
  const v = parseInt(hex.slice(1), 16);
  return `rgba(${v >> 16},${(v >> 8) & 255},${v & 255},${alpha.toFixed(3)})`;
}
const pct = value => value == null ? 0 : Math.max(0, Math.min(100, value * 100));

function sectionsHtml(sections, empty) {
  if (!sections.length) return `<div class="empty">${esc(empty)}</div>`;
  return sections.map(([kind, title, rows]) => {
    let body;
    if (kind === 'bars') {
      body = rows.map(([label, value, text, color]) =>
        `<div class="brow"><span class="bl" title="${esc(label)}">${esc(label)}</span>` +
        `<span class="bt"><span style="width:${pct(value)}%;background:${color}"></span></span>` +
        `<span class="bv" style="color:${value == null ? 'var(--faint)' : color}">${esc(text)}</span></div>`).join('');
    } else if (kind === 'grid') {
      body = '<div class="cells">' + rows.map(([label, value, color]) =>
        `<span class="cell" title="${esc(label)} ${Math.round(pct(value))}%" ` +
        `style="background:${rgba(color, (60 + 150 * (value || 0)) / 255)}">${esc(label)}</span>`).join('') + '</div>';
    } else if (kind === 'table') {
      const [head, ...cells] = rows;
      body = '<div class="tw"><table class="rt"><tr>' + head.map(name => `<th>${esc(name)}</th>`).join('') +
        '</tr>' + cells.map(row => '<tr>' + row.map(([text, color]) =>
          `<td style="color:${color}">${esc(text)}</td>`).join('') + '</tr>').join('') + '</table></div>';
    } else {
      body = rows.map(([text, color]) => `<div class="tl" style="color:${color}">${esc(text)}</div>`).join('');
    }
    return `<div class="sec"><div class="st">${esc(title)}</div>${body}</div>`;
  }).join('');
}

// One chart as the window's LineChart paints it: title, last values, grid, iteration range, reference lines, series.
function chartSvg(chart) {
  const W = 420, H = 190, P = {l: 46, t: 32, w: W - 60, h: H - 52};
  const title = chart.upper === false ? chart.title : chart.title.toUpperCase();
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(chart.title)}">` +
    (chart.note ? `<title>${esc(chart.note)}</title>` : '') +
    `<rect x=".5" y=".5" width="${W - 1}" height="${H - 1}" rx="8" fill="var(--bg)" stroke="var(--border)"/>` +
    `<text x="12" y="20" class="ct">${esc(title)}</text>`;
  let x = W - 10;
  const limit = 12 + title.length * 6.6 + 12;
  for (const series of [...chart.series].reverse()) {
    const text = `${series.label} ${series.last}`, width = text.length * 5.4;
    if (x - width < limit) break;
    svg += `<text x="${x}" y="20" text-anchor="end" class="cl" fill="${series.color}">${esc(text)}</text>`;
    x -= width + 14;
  }
  const overlay = chart.overlay ? `<rect x=".5" y=".5" width="${W - 1}" height="${H - 1}" rx="8" fill="var(--bg)" ` +
    `fill-opacity=".78"/><text x="${W / 2}" y="${H / 2 + 4}" text-anchor="middle" class="co">` +
    `${esc(chart.overlay)}</text>` : '';
  if (!chart.series.length) {
    return svg + `<text x="${P.l + P.w / 2}" y="${P.t + P.h / 2}" text-anchor="middle" class="ce">` +
      `${esc(chart.empty)}</text>${overlay}</svg>`;
  }
  let x0 = Infinity, x1 = -Infinity;
  for (const series of chart.series) for (const [px] of series.points) { x0 = Math.min(x0, px); x1 = Math.max(x1, px); }
  const [y0, y1] = chart.y, xspan = (x1 - x0) || 1, yspan = (y1 - y0) || 1;
  const X = v => (P.l + (v - x0) / xspan * P.w).toFixed(1);
  const Y = v => (P.t + P.h - (Math.min(y1, Math.max(y0, v)) - y0) / yspan * P.h).toFixed(1);
  const intervals = Math.max(1, chart.ticks.length - 1);
  chart.ticks.forEach(([value, label], i) => {
    const y = (P.t + P.h - P.h * i / intervals).toFixed(1);
    svg += `<line x1="${P.l}" x2="${P.l + P.w}" y1="${y}" y2="${y}" stroke="var(--border)" stroke-opacity=".8"/>` +
      `<text x="42" y="${+y + 3}" text-anchor="end" class="ca">${esc(label)}</text>`;
  });
  svg += `<text x="${P.l}" y="${P.t + P.h + 13}" class="ca">it ${x0}</text>` +
    `<text x="${P.l + P.w}" y="${P.t + P.h + 13}" text-anchor="end" class="ca">it ${x1}</text>`;
  for (const [value, color, label] of chart.hlines) {
    const y = Y(value);
    svg += `<line x1="${P.l}" x2="${P.l + P.w}" y1="${y}" y2="${y}" stroke="${color}" stroke-dasharray="4 3"/>` +
      `<text x="${P.l + 4}" y="${y - 4}" class="ca" fill="${color}" style="fill:${color}">${esc(label)}</text>`;
  }
  for (const series of chart.series) {
    const points = series.points, color = series.color;
    const line = points.map(([px, py], i) => `${i ? 'L' : 'M'}${X(px)} ${Y(py)}`).join('');
    const [lx, ly] = points[points.length - 1];
    if (series.area && points.length > 1) {
      const id = `g${++gradients}`;
      svg += `<defs><linearGradient id="${id}" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="${color}" ` +
        `stop-opacity=".27"/><stop offset="1" stop-color="${color}" stop-opacity="0"/></linearGradient></defs>` +
        `<path d="${line}L${X(lx)} ${Y(y0)}L${X(points[0][0])} ${Y(y0)}Z" fill="url(#${id})"/>`;
    }
    if (points.length > 1) {
      svg += `<path d="${line}" fill="none" stroke="${color}" stroke-opacity="${series.alpha}" ` +
        `stroke-width="${series.width}" stroke-linejoin="round"/>`;
    }
    svg += `<circle cx="${X(lx)}" cy="${Y(ly)}" r="3" fill="${color}"/>`;
  }
  return svg + overlay + '</svg>';
}

function skeleton() {
  const el = document.createElement('article');
  el.className = 'card';
  el.innerHTML = '<div class="top"><span class="dot"></span><span class="name"></span><span class="family"></span>' +
    '<span class="pill status"></span><span class="pill kind"></span>' +
    '<span class="pill ends"></span>' +
    '<span class="badge"></span></div><div class="sub"></div><div class="where"></div><div class="phase"></div>' +
    '<div class="bar"><div class="fill"></div><div class="blocks"></div><div class="label"></div></div>' +
    '<div class="tally"></div><div class="facts"></div><div class="lines"></div>' +
    '<details class="d-charts" open><summary>Charts</summary><div class="charts main"></div>' +
    `<details class="d-more"${WIDE ? ' open' : ''}><summary>More charts</summary><div class="charts more"></div>` +
    '</details></details>' +
    '<details class="d-rooms" open><summary>Rooms</summary><div class="sections rooms"></div>' +
    '<div class="charts rooms"></div></details>' +
    '<details class="d-summary" open><summary>Summary</summary><div class="sections summary"></div></details>' +
    '<details class="d-eval" open><summary>Eval</summary><div class="sections eval"></div></details>' +
    `<details class="d-log"${WIDE ? ' open' : ''}><summary>Log</summary><pre class="log"></pre></details>`;
  return el;
}

function update(el, card) {
  el.style.setProperty('--c', card.color);
  el.classList.toggle('active', card.active);
  el.classList.toggle('finished', !card.active);
  setText($('.name', el), card.name);
  setText($('.family', el), card.family && card.family !== card.name ? card.family : '');
  setText($('.pill.status', el), card.status_label);
  setText($('.pill.kind', el), card.kind);
  setText($('.pill.ends', el), card.active || card.expires_in == null ? '' :
    `ended · gone in ${Math.max(0, Math.ceil(card.expires_in))}s`);
  const badge = card.badge;
  setHTML($('.badge', el), badge.parts.map(([text, color]) => badge.pill ?
    `<span class="pill" style="color:${color}">${esc(text)}</span>` : `<span style="color:${color}">${esc(text)}</span>`)
    .join('') + (badge.note ? `<span class="note">${esc(badge.note)}</span>` : ''));
  setText($('.sub', el), [card.plan + (card.plan_kind ? ` (${card.plan_kind})` : ''), card.checkout,
    card.act ? `act ${card.act}` : '', `started ${card.started}`].filter(Boolean).join('  ·  '));
  setText($('.where', el), card.where);
  const phase = $('.phase', el);
  setText(phase, card.phase);
  phase.classList.toggle('bad', ['failed', 'interrupted', 'lost'].includes(card.status));
  const bar = $('.bar', el);
  bar.className = 'bar ' + card.bar;
  const outcomes = card.outcomes;
  $('.fill', bar).style.width = (outcomes ? 0 : pct(card.fraction)) + '%';
  let blocks = '';
  if (outcomes) {
    // a chain's runs by how they ended: a block a run while 120 or fewer, else stretches
    const total = outcomes.total;
    if (total <= 120) {
      const gap = bar.clientWidth / total > 6 ? 2 : 0;
      for (const [count, color] of outcomes.parts) {
        blocks += (`<span style="width:calc(${100 / total}% - ${gap}px);margin-right:${gap}px;` +
          `background:${color}"></span>`).repeat(count);
      }
    } else {
      blocks = outcomes.parts.map(([count, color]) =>
        `<span style="width:${100 * count / total}%;background:${color}"></span>`).join('');
    }
  }
  setHTML($('.blocks', bar), blocks);
  setText($('.label', bar), card.bar_label);
  setHTML($('.tally', el), tallyHtml(card.tally));
  const facts = [[card.numbers, ''], [card.speed, ''], [card.elapsed, 'elapsed'], [card.eta, 'left'],
                 [card.outcome, ''], [card.clips, '']].filter(([text]) => text);
  setHTML($('.facts', el), facts.map(([text, what]) =>
    what === 'left' ? `<span>${esc(text)}<i style="margin:0 0 0 4px">left</i></span>` :
    `<span>${what ? `<i>${what}</i>` : ''}${esc(text)}</span>`).join(''));
  setHTML($('.lines', el), card.lines.map(([text, color]) => `<div style="color:${color}">${esc(text)}</div>`)
    .join(''));
  $('.d-charts', el).hidden = !card.charts.length;
  if (card.charts.length) {
    // nothing plotted yet (a run just starting): one line, not eight empty charts
    const plotted = card.charts.some(chart => chart.series.length);
    setHTML($('.charts.main', el), plotted ? card.charts.slice(0, MAIN_CHARTS).map(chartSvg).join('') :
      `<div class="empty">${esc(card.charts[0].overlay || card.charts[0].empty)}</div>`);
    $('.d-more', el).hidden = !plotted;
    if (plotted) setHTML($('.charts.more', el), card.charts.slice(MAIN_CHARTS).map(chartSvg).join(''));
  }
  // a family's training per start room and door (``web_rooms``): its table, each room's success chart
  const rooms = card.rooms;
  $('.d-rooms', el).hidden = !rooms;
  if (rooms) {
    setHTML($('.sections.rooms', el), sectionsHtml(rooms.sections, ''));
    setHTML($('.charts.rooms', el), rooms.charts.map(chartSvg).join(''));
  }
  $('.d-summary', el).hidden = !card.summary.length;
  setHTML($('.summary', el), sectionsHtml(card.summary, ''));
  setHTML($('.eval', el), sectionsHtml(card.eval, card.kind === 'eval-chain' ? 'no chain results yet' :
                                                  'not evaluated yet'));
  const log = $('.log', el), details = $('.d-log', el);
  details.hidden = !card.log_name;
  setText($('summary', details), card.log_name ? `Log · ${card.log_name}` : 'Log');
  const text = card.log.join('\n') || '(nothing logged yet)';
  if (log.textContent !== text) {
    const bottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
    log.textContent = text;
    if (bottom) log.scrollTop = log.scrollHeight;
  }
}

// A plan's line: its share done, time left, run counts and timing, the runs it has queued (``nested``: under its
// job's header).
function planHtml(plan, nested) {
  const queued = plan.queued.length ? `<span class="queued"><b>queued</b> ${esc(plan.queued.join(', '))}</span>` : '';
  return `<div class="plan${nested ? ' nested' : ''}" style="--c:${plan.color}"><span class="dot"></span>` +
    `<span class="pname">${esc(plan.plan)}</span><span class="pill" style="color:var(--muted)">` +
    `${esc(plan.plan_kind)}</span>` +
    (plan.checkout ? `<span class="pill" style="color:var(--faint)">${esc(plan.checkout)}</span>` : '') +
    `<span class="mini"><span style="width:${pct(plan.fraction)}%"></span></span><b>` +
    `${Math.floor(pct(plan.fraction))}%</b>` +
    (plan.eta ? `<span>≈ ${esc(plan.eta)} left</span>` : '') +
    `<span class="muted">${esc(plan.counts.join('  ·  '))}</span>` +
    `<span class="faint">${esc(plan.meta.join('  ·  '))}</span>${queued}</div>`;
}

// A bar with its fill and its label, as the cards' (``cls``: its sizing).
function barHtml(fraction, color, label, cls) {
  return `<div class="bar ${cls || ''}"><div class="fill" style="width:${pct(fraction)}%;background-color:${color}">` +
    `</div><div class="label">${esc(label)}</div></div>`;
}

// One counter of a job (``job_counters``): its label, its bar of done / total (a counter without a total: its
// number), its rate and time left.
function counterHtml(counter, color) {
  const right = [counter.speed, counter.time].filter(Boolean).join('  ·  ');
  return '<div class="ctr">' + (counter.label ? `<span class="cl">${esc(counter.label)}</span>` : '') +
    (counter.fraction == null ? `<span class="cnum">${esc(counter.numbers)}</span>` :
      barHtml(counter.fraction, color, counter.numbers)) +
    `<span class="cr">${esc(right)}</span></div>`;
}

// A chain's tally (``chain_tally``): a small bar a dungeon's triforce, the furthest route step's bar.
function tallyHtml(tally) {
  if (!tally) return '';
  return (tally.triforces.length ? '<div class="tiles">' + tally.triforces.map(([label, runs, share, color]) =>
    barHtml(share, color, `${label}  ${runs}`)).join('') + '</div>' : '') +
    (tally.furthest ? '<div class="reach"><i>furthest step</i>' +
      barHtml(tally.furthest.fraction, 'var(--eval)', tally.furthest.label) + '</div>' : '');
}

// A job's red flags and notes (``jobs.flag``), on its box and on its card alike.
function flagsHtml(job) {
  return job.flags.map(flag => `<div style="--f:${flag.color}"><span class="jflag">` +
    `${flag.level === 'red' ? '⚑ RED FLAG' : '● note'} ${esc(flag.code)}</span>` +
    `<div class="jflagt">${esc(flag.text)}</div></div>`).join('');
}

// A running training's steps a second under its counters (``job_speed``), SLOW in the warning colour.
function speedHtml(lines) {
  return lines.map(([text, color]) => `<div class="jnote" style="color:${color}">${esc(text)}</div>`).join('');
}

// A job's headline row: who (and a box's state and badges) at the left, its CPU and load at the right
// (``job_load``), which alone is cut when the row is narrow: nothing else on the card gives way for it.
function headHtml(job, left) {
  return `<div class="jhd"><span class="jhl">${left}</span>` + (job.load ?
    `<span class="jload" title="${esc(job.load.tip)}">${esc(job.load.text)}</span>` : '') + '</div>';
}

// A job with a plan, as the window draws its one box (``job_box``): who with the state and the plan's badges, the
// description, one line of facts, the plan's bar when it has several runs (its line's share done and counts), the
// command. Its runs' cards follow below with every other card.
function boxHtml(job) {
  const box = job.box, plan = job.plan;
  return `<div class="job${job.ended ? ' ended' : ''}" style="--c:${job.color}">` +
    headHtml(job, `${esc(box.headline)} ` + box.pills.map(([text, color]) =>
      `<span class="pill" style="color:${color}">${esc(text)}</span>`).join(' ')) +
    (box.description ? `<div class="jdesc">${esc(box.description)}</div>` : '') +
    '<div class="jfacts">' + box.facts.map(([text, color]) => `<span style="color:${color}">${esc(text)}</span>`)
      .join('<i>·</i>') + '</div>' + flagsHtml(job) +
    (box.counters.length ? '<div class="ctrs">' + box.counters.map(counter => counterHtml(counter, job.color))
      .join('') + '</div>' : '') + speedHtml(box.speed) +
    (box.bar && plan ? '<div class="ctr">' + barHtml(plan.fraction, job.color, `${Math.floor(pct(plan.fraction))}%`) +
      `<span class="cr">${esc(plan.counts.join('  ·  '))}</span></div>` : '') +
    `<div class="jcmd">${esc(box.command)}</div></div>`;
}

// A job of the queue: its one box when it has a plan, else its card as the window draws it (``job_view``): who, its
// description and state, a bar a counter, a running training's speed, its steps, its command.
function jobHtml(job) {
  if (job.box) return boxHtml(job);
  const steps = job.steps.map(step => `<span class="step ${esc(step.status)}" style="--s:${step.color}">` +
    `<span class="sdot"></span>${esc(step.name)}<i>${esc(step.label)}</i></span>`).join('');
  return `<div class="job${job.ended ? ' ended' : ''}" style="--c:${job.color}">` +
    headHtml(job, esc(job.headline)) +
    (job.description ? `<div class="jdesc">${esc(job.description)}</div>` : '') +
    `<div class="jstate">${esc(job.state)}</div>` +
    flagsHtml(job) +
    (job.counters.length ? '<div class="ctrs">' + job.counters.map(counter => counterHtml(counter, job.color))
      .join('') + '</div>' : '') + speedHtml(job.speed) +
    (steps ? `<div class="steps">${steps}</div>` : '') +
    (job.note ? `<div class="jnote">${esc(job.note)}</div>` : '') +
    `<div class="jcmd">${esc(job.command)}</div>` + (job.plan ? planHtml(job.plan, true) : '') + '</div>';
}

function render(state) {
  // Keep what is on screen where it is when cards come, go or grow above it (Safari has no scroll anchoring).
  let anchor = null, anchorTop = 0;
  if (window.scrollY > 0) {
    for (const el of cards.values()) {
      const rect = el.getBoundingClientRect();
      if (rect.bottom > 0 && (!anchor || rect.top < anchorTop)) { anchor = el; anchorTop = rect.top; }
    }
  }
  setText($('#machine'), state.machine || '');
  // The queues by name with their places taken, and why the queues' file is ignored while it is (``read_queue``).
  const queues = state.queues || {};
  setHTML($('#queues'), queues.summary ? `<b>QUEUES</b>${esc(queues.summary)}` +
    (queues.warning ? `<div class="qwarn">${esc(queues.warning)}</div>` : '') : '');
  // The running jobs' CPU and load summed beside the machine's, and what is outside the queue (``loads_line``).
  const loads = state.loads;
  const top = loads && loads.top ? 'Busiest outside the queue: ' + loads.top : '';
  setHTML($('#loads'), loads ? `<b>LOAD</b>${esc(loads.jobs)} &middot; ${esc(loads.machine)} &middot; ` +
    `<span class="${loads.warn ? 'qwarn' : ''}" title="${esc(top)}">${esc(loads.outside)}</span>` : '');
  // The queue's jobs, as [currently running] lists them: the live ones, then the ones that ended under a heading.
  const jobs = state.jobs || [];
  const ended = jobs.findIndex(job => job.ended);
  setHTML($('#jobs'), jobs.map((job, index) =>
    (index === ended ? '<div class="jh">Finished &middot; last 60 min</div>' : '') + jobHtml(job)).join(''));
  setHTML($('#plans'), (state.plans || []).map(plan => planHtml(plan, false)).join(''));
  const container = $('#cards'), seen = new Set();
  let previous = null;
  for (const card of state.cards || []) {
    seen.add(card.id);
    let el = cards.get(card.id);
    if (!el) { el = skeleton(); cards.set(card.id, el); }
    const next = previous ? previous.nextSibling : container.firstChild;
    if (next !== el) container.insertBefore(el, next);
    update(el, card);
    previous = el;
  }
  for (const [id, el] of cards) if (!seen.has(id)) { el.remove(); cards.delete(id); }
  if (anchor && anchor.isConnected) {
    const shift = anchor.getBoundingClientRect().top - anchorTop;
    if (Math.abs(shift) > 0.5) window.scrollBy(0, shift);
  }
  const empty = $('#empty');
  empty.hidden = !!((state.cards || []).length || jobs.some(job => !job.ended)) || state.loading;
  setHTML(empty, (state.plans || []).length ? 'Nothing is running right now; the plans above have runs queued.' :
    'Nothing is running.<small>Jobs, trainings and evaluations that start appear here by themselves.</small>');
  const active = jobs.filter(job => job.status === 'running').length + (state.plans || []).length;
  document.title = active ? `${active} running — Triforce training` : 'Triforce training';
}

function show(state) {
  render(state);
  const conn = $('#conn');
  conn.classList.remove('lost');
  setText(conn, state.loading ? 'loading…' : `${state.host} · ${state.clock}`);
}

// The Run plan tab (``web_runplan``: runplan's document with the window's own lines): the plan line, the target line
// ("Before [phase]"), the NOW strip, the phase board with its connectors (``runplan_board.connections``, one SVG
// over the board) and the selected card's details.  Asked for only while the tab is shown (``#runplan``).
const LOOKS = /*RUNPLAN_LOOKS*/null;     // ``runplan_board``'s icons and colours of every state and mark
const FOLDED = ['done', 'dropped'];
const rp = {doc: null, version: null, targets: {}, selections: {}, unfolded: new Set(), scrolled: new Set()};
const runplanShown = () => location.hash === '#runplan';
const WORDS = {states: 'state_words', marks: 'mark_words', phases: 'phase_words'};

function lookIcon(state, table) {
  const [glyph, color, style] = LOOKS[table][state] || ['○', 'muted', 'plain'];
  return `<span class="ic ic-${style}" style="--c:var(--${color})" title="${esc(LOOKS[WORDS[table]][state] || state)}">` +
    `${esc(glyph)}</span>`;
}

// The window's lines (``plan_line``): an icon, the text in its colour, size and weight, indented; a link selects.
function linesHtml(lines) {
  return lines.filter(line => line.text).map(line => {
    const icon = line.icon ? `<span class="ic${line.icon[0] === '▶' ? ' run' : line.icon[0] === '○' ? ' plain' : ''}" ` +
      `style="--c:${line.icon[1]}">` +
      `${esc(line.icon[0])}</span>` : '';
    const link = line.key != null;
    return `<div class="rl${link ? ' link' : ''}"${link ? ` data-item="${line.key}"` : ''} style="padding-left:` +
      `${line.indent * 18}px;color:${line.color};font-size:${(line.size * 4 / 3).toFixed(1)}px;` +
      `font-weight:${line.weight}">${icon}${esc(line.text)}</div>`;
  }).join('');
}

// Items by state as one bar: a segment an item while there are 60 or fewer, else a stretch a state.
function segHtml(counts) {
  const parts = LOOKS.order.filter(state => counts[state]).map(state => [state, counts[state]]);
  const total = parts.reduce((sum, [, count]) => sum + count, 0), each = total <= 60;
  return `<div class="seg${each ? '' : ' wide'}">` + parts.map(([state, count]) => {
    const [, color, style] = LOOKS.states[state];
    const span = `<span class="sw sw-${style}" style="--c:var(--${color});flex:${each ? 1 : count} 1 0" ` +
      `title="${count} ${esc(LOOKS.state_words[state])}"></span>`;
    return each ? span.repeat(count) : span;
  }).join('') + '</div>';
}

function countsHtml(counts) {
  return '<span class="cnts">' + LOOKS.order.filter(state => counts[state]).map(state =>
    `<span>${lookIcon(state, 'states')}${counts[state]}</span>`).join('') + '</span>';
}

function cardHtml(plan, item, pole, selected, related) {
  const color = (LOOKS.states[item.state] || [0, 'muted'])[1];
  const marks = (item.marks || []).map(mark => {
    const [glyph, markColor, style] = LOOKS.marks[mark.mark] || ['?', 'muted', 'outline'];
    return `<span class="mk${style === 'badge' ? ' badge' : ''}" style="--c:var(--${markColor})" ` +
      `title="${esc(LOOKS.mark_words[mark.mark] + ': ' + mark.text)}">${esc(glyph)}</span>`;
  }).join('');
  const blocked = item.state === 'blocked' && item.blocked_text;
  const aside = blocked ? item.blocked_text : (item.time_left_text || '');
  const tip = [`#${item.id} ${item.title}`, `${LOOKS.state_words[item.state]} · ${item.owner || 'no owner'}`,
    ...(blocked ? [`blocked: ${item.blocked_text}`] : []),
    ...(item.marks || []).map(mark => `${LOOKS.mark_words[mark.mark]}: ${mark.text}`)].join('\n');
  const cls = ['pc', item.state, pole && 'pole', selected && 'sel', related && 'rel'].filter(Boolean).join(' ');
  return `<div class="${cls}" data-item="${item.id}" style="--c:var(--${item.state === 'planned' ? 'faint' : color})" ` +
    `title="${esc(tip)}"><div class="r1">${lookIcon(item.state, 'states')}#${item.id}` +
    `<span class="own">${esc(item.owner || '—')}</span>${pole ? '<span class="star">★</span>' : ''}</div>` +
    `<div class="tt">${esc(item.title)}</div><div class="r3">${marks}` + (item.fraction != null ?
      `<span class="thin"><span style="width:${pct(item.fraction)}%` +
      `${plan.queue === 'unreadable' ? ';background:var(--faint)' : ''}"></span></span>` : '') +
    `<span class="as${blocked ? ' bad' : ''}">${esc(aside)}</span></div></div>`;
}

// A phase's column: its head (number, title, icon, its items by state, the counts, what it waits on), its cards,
// its cancelled items folded into one line; a done or dropped phase folded to its head until clicked.
function columnHtml(plan, phase, items, target, pole, selected, related) {
  const key = esc(phase.key), counts = phase.counts || {};
  const folded = FOLDED.includes(phase.state) && !rp.unfolded.has(phase.key);
  if (folded) {
    const total = LOOKS.order.filter(state => state !== 'cancelled').reduce((sum, state) => sum + (counts[state] || 0), 0);
    return `<div class="col folded" data-col="${key}" data-fold="${key}" title="${esc(phase.title)}: ` +
      `${esc(LOOKS.phase_words[phase.state])} (click to unfold)"><div class="ph"><b>${phase.position}</b>` +
      `${lookIcon(phase.state, 'phases')}<span>${counts.done || 0}/${total}</span>${segHtml(counts)}</div>` +
      `<div class="vt">${esc(phase.title)}</div></div>`;
  }
  const words = plan.view.phase_words[phase.key];
  let cards = '', hidden = 0;
  for (const id of phase.items) {
    const item = items.get(id);
    if (!item) continue;
    if (item.state === 'cancelled' && !rp.unfolded.has(phase.key)) { hidden++; continue; }
    cards += cardHtml(plan, item, pole.has(id), id === selected, related.has(id));
  }
  const refold = rp.unfolded.has(phase.key) ? ` data-fold="${key}"` : '';
  return `<div class="col${target ? ' target' : ''}" data-col="${key}"><div class="ph"${refold} title="` +
    `${esc(phase.key + ': ' + (phase.description || phase.title))}"><div class="pt">${lookIcon(phase.state, 'phases')}` +
    `<b>${phase.position}&nbsp;&nbsp;${esc(phase.title)}</b>` +
    (target ? '<span class="pill" style="color:var(--text)">BEFORE</span>' : '') + `</div>${segHtml(counts)}` +
    `${countsHtml(counts)}<div class="pg${phase.state === 'empty' ? ' bad' : ''}">${esc(words)}</div></div>${cards}` +
    (hidden ? `<div class="pfold" data-unfold="${key}">${lookIcon('cancelled', 'states')}${hidden} cancelled ▸</div>` :
      '') + '</div>';
}

// A connector from what is waited for to what waits, as ``runplan_board._anchor`` places it: left to right, out of
// one card's right edge into the other's left; in one column, out of the right edge and back in; backwards, out of
// the left edge into the right one.
function anchor(a, b) {
  const sy = a.y + a.h / 2, ey = b.y + b.h / 2, BEND = 36;
  if (b.x >= a.x + a.w) {
    const s = [a.x + a.w, sy], e = [b.x, ey], bow = Math.max(BEND, (e[0] - s[0]) / 2);
    return [s, [s[0] + bow, sy], [e[0] - bow, ey], e];
  }
  if (b.x + b.w <= a.x) return [[a.x, sy], [a.x - BEND, sy + BEND], [b.x + b.w + BEND, ey + BEND], [b.x + b.w, ey]];
  const right = Math.max(a.x + a.w, b.x + b.w);
  return [[a.x + a.w, sy], [right + BEND, sy], [right + BEND, ey], [b.x + b.w, ey]];
}
const PENS = {gate: ['var(--faint)', 1.2, ''], selected: ['var(--text)', 1.6, ''], blocked: ['var(--bad)', 2.2, '7 5'],
              pole: ['var(--text)', 3.6, '']};

function drawEdges(inner, items, edges) {
  const box = inner.getBoundingClientRect();
  const head = key => inner.querySelector(`.col[data-col="${CSS.escape(key)}"] > .ph`);
  const node = ref => {
    if (ref.item == null) return head(ref.phase);
    const item = items.get(ref.item);
    return inner.querySelector(`.pc[data-item="${ref.item}"]`) || (item ? head(item.phase) : null);
  };
  const rectOf = el => {
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return {x: r.left - box.left, y: r.top - box.top, w: r.width, h: r.height};
  };
  let svg = `<svg width="${inner.scrollWidth}" height="${inner.scrollHeight}"><defs>` +
    Object.entries(PENS).map(([kind, [color]]) => `<marker id="ah-${kind}" viewBox="0 0 10 10" refX="8" refY="5" ` +
      `markerUnits="userSpaceOnUse" markerWidth="${kind === 'pole' ? 14 : 10}" markerHeight="${kind === 'pole' ? 14 : 10}" ` +
      `orient="auto"><path d="M0 0L10 5L0 10z" style="fill:${color}"/></marker>`).join('') + '</defs>';
  const seen = new Set();
  for (const [kind, from, to, finished] of edges) {
    const a = rectOf(node(from)), b = rectOf(node(to));
    if (!a || !b || (a.x === b.x && a.y === b.y)) continue;
    const seenKey = kind + JSON.stringify([a, b]);
    if (seen.has(seenKey)) continue;
    seen.add(seenKey);
    const [s, c1, c2, e] = anchor(a, b);
    const [color, width, dash] = PENS[kind];
    const stroke = kind === 'gate' && !finished ? 'var(--muted)' : color;
    svg += `<path d="M${s} C${c1} ${c2} ${e}" fill="none" style="stroke:${stroke}" stroke-width="${width}" ` +
      `${dash ? `stroke-dasharray="${dash}" ` : ''}stroke-linecap="round" marker-end="url(#ah-${kind})"/>`;
  }
  const old = inner.querySelector('svg');
  if (old) old.remove();
  inner.insertAdjacentHTML('beforeend', svg + '</svg>');
}

function renderRunplan(doc) {
  rp.doc = doc;
  const plans = doc.plans || [], others = doc.others || [];
  const options = plans.map(plan => [plan.plan.version, `${plan.plan.version} · ${plan.plan.status}`, false])
    .concat(others.map(other => [other.version, `${other.version} · ${other.status} (in the window)`, true]));
  setHTML($('#rp-plan'), options.map(([version, label, closed]) =>
    `<option value="${esc(version)}"${closed ? ' disabled' : ''}>${esc(label)}</option>`).join(''));
  if (!plans.some(plan => plan.plan.version === rp.version)) rp.version = plans.length ? plans[0].plan.version : null;
  $('#rp-plan').value = rp.version || '';
  const plan = plans.find(plan => plan.plan.version === rp.version);
  const message = doc.loading ? ['loading…', 'muted'] : doc.error ? [doc.error, 'warn'] :
    !plans.length ? ['no active run plan' + (others.length ? '' : ': triforce plan new VERSION'), 'muted'] :
    plan.inconsistent ? ['the record is inconsistent: ' + plan.inconsistent, 'bad'] : null;
  const msg = $('#rp-msg');
  msg.hidden = !message;
  if (message) { setText(msg, message[0]); msg.style.color = `var(--${message[1]})`; }
  $('#rp-body').hidden = !plan;
  if (!plan) return;
  const total = Object.values(plan.counts).reduce((sum, count) => sum + count, 0);
  setHTML($('#rp-status'), `${esc(plan.plan.status)} · ${total} items` + (plan.queue === 'unreadable' ?
    ' · <b style="color:var(--warn)">queue unreadable</b>' : ''));
  setHTML($('#rp-bar'), segHtml(plan.counts) + countsHtml(plan.counts));
  const phases = [...plan.phases].sort((a, b) => a.position - b.position);
  setHTML($('#rp-target'), phases.map(phase =>
    `<option value="${esc(phase.key)}">${phase.position}  ${esc(phase.title)}</option>`).join(''));
  let target = rp.targets[rp.version];
  if (!phases.some(phase => phase.key === target)) {
    target = plan.default_target || (phases.find(phase => !FOLDED.includes(phase.state)) || phases[phases.length - 1]
      || {}).key;
  }
  $('#rp-target').value = target;
  const line = plan.view.targets[target] || {summary: '', lines: []};
  setText($('#rp-summary'), line.summary);
  setHTML($('#rp-lines'), linesHtml(line.lines));

  const items = new Map(plan.items.map(item => [item.id, item]));
  const strip = plan.now_strip || {};
  const columns = [['running', 'in_progress', 'states', 'RUNNING'], ['ready', 'ready', 'states', 'READY'],
                   ['blocked', 'blocked', 'states', 'BLOCKED'], ['results_in', 'results_in', 'marks', 'RESULTS IN']];
  setHTML($('#rp-now'), columns.map(([column, state, table, title]) => {
    const ids = strip[column] || [];
    const body = column === 'running' ?
      ids.map(id => items.get(id)).filter(Boolean).map(item => `<div class="nr" data-item="${item.id}">` +
        linesHtml(item.running) + item.jobs.filter(job => job.current && job.counters.length).map(job =>
          '<div class="ctrs">' + job.counters.map(counter => counterHtml(counter, job.color)).join('') + '</div>')
          .join('') + '</div>').join('') || '<div class="faint">nothing in progress</div>' :
      linesHtml(plan.view.now[column] || []) || '<div class="faint">none</div>';
    return `<div><div class="nh" style="color:var(--${ids.length ? 'text' : 'muted'})">${lookIcon(state, table)} ` +
      `${title}&nbsp;&nbsp;${ids.length}</div>${body}</div>`;
  }).join(''));
  const unplanned = plan.plan.status === 'active' ? plan.unplanned || [] : [];
  setText($('#rp-unplanned'), unplanned.length ? 'not in the plan: ' + unplanned.map(job =>
    `job #${job.job} ${job.name} (${job.status})`).join(' · ') : '');

  const selected = items.has(rp.selections[rp.version]) ? rp.selections[rp.version] : null;
  const goal = phases.find(phase => phase.key === target);
  const pole = new Set(((goal && goal.target && goal.target.long_pole.refs) || []).filter(ref => ref.item != null)
    .map(ref => ref.item));
  const chosen = items.get(selected);
  const related = new Set(chosen ? [...chosen.waits_for || [], ...chosen.needed_by || []].map(edge => edge.ref.item)
    .filter(id => id != null) : []);
  const inner = $('#rp-inner');
  setHTML(inner, phases.map(phase => columnHtml(plan, phase, items, phase.key === target, pole, selected, related))
    .join(''));
  const edges = plan.view.edges;
  drawEdges(inner, items, [...edges.gates, ...(selected != null ? edges.items[selected] || [] : []),
                           ...(edges.poles[target] || [])]);
  if (!rp.scrolled.has(rp.version)) {
    rp.scrolled.add(rp.version);
    const first = inner.querySelector('.col:not(.folded)');
    if (first) $('#rp-board').scrollLeft = Math.max(0, first.offsetLeft - 12);
  }
  setHTML($('#rp-detail'), chosen ? linesHtml(chosen.detail.head) + (chosen.jobs.length ?
    '<div class="rl" style="color:var(--muted);font-size:11.3px;font-weight:700">JOBS</div>' : '') +
    chosen.jobs.map(job => linesHtml(job.lines) + job.counters.map(counter => counterHtml(counter, job.color))
      .join('')).join('') + linesHtml(chosen.detail.tail) :
    '<div class="faint">Click a card for its details.</div>');
}

function selectItem(id) {
  const plan = (rp.doc.plans || []).find(plan => plan.plan.version === rp.version);
  const item = plan && plan.items.find(item => item.id === id);
  if (!item) return;
  rp.selections[rp.version] = id;
  const phase = plan.phases.find(phase => phase.key === item.phase);
  if (phase && FOLDED.includes(phase.state)) rp.unfolded.add(phase.key);
  renderRunplan(rp.doc);
  const card = $(`#rp-inner .pc[data-item="${id}"]`);
  if (card) card.scrollIntoView({block: 'nearest', inline: 'nearest'});
}

$('#runplan').addEventListener('click', event => {
  const item = event.target.closest('[data-item]'), unfold = event.target.closest('[data-unfold]');
  const fold = event.target.closest('[data-fold]');
  if (item) { selectItem(+item.dataset.item); return; }
  if (unfold) rp.unfolded.add(unfold.dataset.unfold);
  else if (fold) rp.unfolded.has(fold.dataset.fold) ? rp.unfolded.delete(fold.dataset.fold) :
    rp.unfolded.add(fold.dataset.fold);
  else if (event.target.closest('#rp-board')) delete rp.selections[rp.version];     // the background: none
  else return;
  renderRunplan(rp.doc);
});
$('#rp-plan').addEventListener('change', event => { rp.version = event.target.value; renderRunplan(rp.doc); });
$('#rp-target').addEventListener('change', event => {
  rp.targets[rp.version] = event.target.value;
  renderRunplan(rp.doc);
});

function showTab() {
  const plan = runplanShown();
  $('#jobspage').hidden = plan;
  $('#runplan').hidden = !plan;
  $('#tab-jobs').classList.toggle('on', !plan);
  $('#tab-runplan').classList.toggle('on', plan);
}

// One poll a second of the shown tab's snapshot: api/state for Jobs, api/runplan for Run plan.
let generation = 0;
async function poll(mine) {
  const plan = runplanShown();
  try {
    const response = await fetch(plan ? 'api/runplan' : 'api/state', {cache: 'no-store'});
    if (!response.ok) throw new Error(response.status);
    const data = await response.json();
    if (mine !== generation) return;
    if (plan) {
      renderRunplan(data);
      const conn = $('#conn');
      conn.classList.remove('lost');
      setText(conn, data.loading ? 'loading…' : new Date(data.now * 1000).toLocaleTimeString());
    } else {
      show(data);
    }
  } catch (error) {
    if (mine !== generation) return;
    const conn = $('#conn');
    conn.classList.add('lost');
    setText(conn, 'connection lost, retrying…');
  }
  setTimeout(() => poll(mine), 1000);
}
window.addEventListener('hashchange', () => { showTab(); poll(++generation); });
showTab();
const INITIAL = /*STATE*/null;      // the snapshot when the page was served: the first paint has the cards
const INITIAL_RUNPLAN = /*RUNPLAN*/null;    // and the run plan's, for a page opened on #runplan
if (INITIAL) show(INITIAL);
if (INITIAL_RUNPLAN && runplanShown()) renderRunplan(INITIAL_RUNPLAN);
setTimeout(() => poll(generation), (runplanShown() ? INITIAL_RUNPLAN : INITIAL) ? 1000 : 0);
</script>
</body></html>
'''


class WebHandler(BaseHTTPRequestHandler):
    """GET (and HEAD) ``/`` (the page), ``/api/state`` (the snapshot) and ``/api/runplan`` (the run plan's document,
    ``web_runplan``); 404 for anything else."""

    server_version = 'triforce-training-gui'

    def do_GET(self):
        self._respond(True)

    def do_HEAD(self):
        self._respond(False)

    def _respond(self, with_body: bool):
        path = urlsplit(self.path).path
        if path == '/':
            # '<' only occurs inside JSON strings, where \u003c means the same and can't end the script element;
            # both snapshots are in the page, so its first paint has the cards, or the plan (``#runplan``)
            page = self.server.web.page
            for mark, body in ((b'/*STATE*/null', self.server.web.state.body()),
                               (b'/*RUNPLAN*/null', self.server.web.state.runplan_body())):
                before, after = page.split(mark, 1)
                page = before + body.replace(b'<', b'\\u003c') + after
            data = page
            kind = 'text/html; charset=utf-8'
        elif path == '/api/state':
            data, kind = self.server.web.state.body(), 'application/json; charset=utf-8'
        elif path == '/api/runplan':
            data, kind = self.server.web.state.runplan_body(), 'application/json; charset=utf-8'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        if with_body:
            self.wfile.write(data)

    def log_message(self, *_args):
        """Quiet: the page asks every second."""


class WebServer:
    """The web view: binds at construction (OSError when the port is taken), then ``start`` runs the HTTP server and
    the snapshot thread (``poll=False``: no snapshot thread; the caller refreshes ``state``)."""

    def __init__(self, state: WebState, host: str = WEB_HOST, port: int = WEB_PORT, interval: float = WEB_POLL):
        self.state = state
        self.interval = interval
        self.page = web_page()
        self.httpd = ThreadingHTTPServer((host, port), WebHandler)
        self.httpd.daemon_threads = True
        self.httpd.web = self
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    @property
    def url(self) -> str:
        host = self.httpd.server_address[0]
        if host in ('0.0.0.0', '::', ''):
            host = socket.gethostname()
        return f"http://{host}:{self.port}/"

    def start(self, poll: bool = True):
        self._threads = [threading.Thread(target=self.httpd.serve_forever, name='web-http', daemon=True)]
        if poll:
            self._threads.append(threading.Thread(target=self._poll, name='web-state', daemon=True))
        for thread in self._threads:
            thread.start()

    def _poll(self):
        """Snapshots until stopped; a failed one is reported and the next one tried (the page keeps the last)."""
        while not self._stop.is_set():
            try:
                self.state.refresh()
            except Exception as error:      # noqa: BLE001 - the thread must outlive one bad read
                print(f"training-gui: web snapshot failed: {error!r}", file=sys.stderr)
            self._stop.wait(self.interval)

    def wait(self):
        """Blocks until ``stop`` (from another thread) or Ctrl-C."""
        while not self._stop.wait(0.5):
            pass

    def stop(self):
        self._stop.set()
        if self._threads:
            self.httpd.shutdown()       # waits for serve_forever, which only a started server runs
        self.httpd.server_close()


def resolve(path_arg) -> tuple[Path, Path | None]:
    """(logs root, initial folder or None)."""
    if path_arg:
        path = Path(path_arg).expanduser().resolve()
        if (path / PLAN_FILE).is_file():
            return path.parent, path
        return path, None
    root = os.environ.get(LOGS_DIR_ENV)
    return (Path(root).expanduser().resolve() if root else Path(__file__).resolve().parent / 'logs'), None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Each running job's card shows at its top right (cut first when the card is narrow):\n"
               + '\n'.join(textwrap.fill(text, 100, initial_indent='  ', subsequent_indent='    ')
                           for text in LOAD_MEANINGS)
               + "\nThe line over the list sums them over the running jobs beside the machine's busy cores and load "
                 "average;\nwhat is left is outside the queue (in the warning colour while more than "
                 f"{jobload.OUTSIDE_CORES:g} cores are, for a minute).")
    parser.add_argument('path', nargs='?', help=f"log folder (has {PLAN_FILE}) or logs root "
                                                f"(default ${LOGS_DIR_ENV} or logs/ next to this script)")
    parser.add_argument('--web-port', type=int, default=WEB_PORT, metavar='N',
                        help=f"port of the web view of the runs going on now (default {WEB_PORT})")
    parser.add_argument('--web-host', default=WEB_HOST, metavar='HOST',
                        help=f"address the web view binds (default {WEB_HOST}: every interface)")
    web = parser.add_mutually_exclusive_group()
    web.add_argument('--no-web', action='store_true', help="no web view")
    web.add_argument('--web-only', action='store_true', help="only the web view, no window (needs no display)")
    parser.add_argument('--web-expire', type=float, default=WEB_EXPIRE, help=argparse.SUPPRESS)  # tests: seconds
    args = parser.parse_args(argv)
    root, initial = resolve(args.path)
    server = None
    loads = jobload.JobLoads()          # one sampler for the window and the web view
    if not args.no_web:
        try:
            server = WebServer(WebState(root, expire=args.web_expire, loads=loads), args.web_host, args.web_port)
        except OSError as error:
            print(f"training-gui: the web view's port {args.web_host}:{args.web_port} is unavailable "
                  f"({error.strerror or error}): is another training-gui running?  "
                  "--web-port N for another port, --no-web for no web view", file=sys.stderr, flush=True)
            return 1
        server.start()
        print(f"training-gui: web view at {server.url}", flush=True)
    if args.web_only:
        try:
            server.wait()
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
        return 0
    app = QApplication(sys.argv[:1])
    app.setApplicationName('Triforce training')
    apply_theme(app)
    window = Window(root, initial, loads)
    window.show()
    code = app.exec()
    if server is not None:
        server.stop()
    return code


if __name__ == '__main__':
    sys.exit(main())
