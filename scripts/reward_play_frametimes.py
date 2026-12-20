"""Reward play's frame times in real time: reward-play.py's window on its own timer and event loop, driven through its
input path (press/release) by 2.0.5.0's best recorded game from the hand-over, for SECONDS of wall time.  Prints the
distribution of every phase (emulate, render, panels, paints, the time between two presented frames and the frames
each showed, the scorer's lag, gc pauses, the slow Qt events and what overlapped each long gap) and writes per-frame
CSVs to target/reward-play/<OUT_STEM>*.csv.  Offscreen by default; RP_PLATFORM=wayland (or xcb) shows the window on
the desktop.  Run it outside the queue, at normal priority, as the owner runs the tool.

    .venv/bin/python scripts/reward_play_frametimes.py . 60 frametimes-after
    RP_PLATFORM=wayland .venv/bin/python scripts/reward_play_frametimes.py . 60 frametimes-after-wayland
"""

import csv
import gc
import os
import sys
import time
from pathlib import Path

if os.environ.get('RP_PLATFORM', 'offscreen') == 'offscreen':
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
ROOT = Path(sys.argv[1]).resolve()
SECONDS = float(sys.argv[2])
STEM = sys.argv[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from triforce import _native, reward_play, reward_play_view  # noqa: E402
from triforce.emu_view import GAME_INPUTS  # noqa: E402

OUT = ROOT / 'target' / 'reward-play'
SOURCE = Path.home() / 'triforce-shared/replays/2.0.5.0/best/2.0.5.0_d3first_single-run_single-network_124021f.tfreplay'
clock = time.perf_counter

slow = []                 # (event type, receiver class, ms) of every event that took over 4 ms


class TimedApp(QApplication):
    def notify(self, receiver, event):  # pylint: disable=invalid-name
        start = clock()
        kind = event.type()
        out = super().notify(receiver, event)
        took = clock() - start
        if kind == QEvent.Type.Paint or kind == QEvent.Type.UpdateRequest:
            key = f"{kind.name}->{type(receiver).__name__}"
            every.setdefault(key, []).append(took * 1000)
        if took > 0.004:
            slow.append((kind.name if hasattr(kind, 'name') else str(kind), type(receiver).__name__, took * 1000,
                         start))
        return out


every = {}
app = TimedApp([])
print(f"platform {app.platformName()}, screen {app.primaryScreen().refreshRate():.2f} Hz", flush=True)
if os.environ.get('RP_NOSTYLE'):
    reward_play_view.STYLE = ''
rec = _native.Replay(SOURCE.read_bytes())
source = rec.source
inputs, inputs2 = rec.inputs(), rec.inputs2()
session = reward_play.PlaySession('d3first', OUT / 'played')
session.start_power_on(source['name'], delay=source['delay'])
session.set_sound = lambda on, speed=1.0: None
window = reward_play_view.Window(session, scale=3, sound=False, timer=True)
window.resize(window.sizeHint())
if app.platformName() == 'offscreen':
    window._fitted = True                   # its 800x600 screen would shrink the picture: measure the asked scale
window.show()
window.place()


def where():
    handle = window.windowHandle()
    screen = handle.screen() if handle is not None else None
    return (f"screen {screen.name()} {screen.refreshRate():.2f} Hz dpr {screen.devicePixelRatio()}"
            if screen is not None else 'no screen')

rows = []                 # one per emulated frame
paints = []               # (time, frame shown) per game picture painted
ticks = []                # (start, end) per tick
gcs = []
held = set()
cur = {}
phases = {}              # name -> durations of every call
stamped = []             # (start, duration, name) of every timed call


def timed(name, fn):
    def wrapper(*args, **kwargs):
        start = clock()
        try:
            return fn(*args, **kwargs)
        finally:
            took = clock() - start
            cur[name] = cur.get(name, 0.0) + took
            phases.setdefault(name, []).append(took)
            stamped.append((start, took, name))
    return wrapper


step = session.step


def stepped(pad, pad2=0):
    start = clock()
    out = step(pad, pad2)
    took = clock() - start
    closed = out if isinstance(out, list) else ([] if out is None else [out])
    rows.append({'t': start, 'frame': session.frames, 'emulate': took, 'closed': len(closed)})
    return out


session.step = stepped
run_frame = window.run_frame


def driven():
    frame = session.frames
    byte, byte2 = int(inputs[frame]), int(inputs2[frame]) if len(inputs2) else 0
    names = {name for name, bit in GAME_INPUTS.items() if byte & bit}
    if byte2:
        names.add('UP_A_2')
    global held  # pylint: disable=global-statement
    for name in held - names:
        window.release(name)
    for name in names - held:
        window.press(name)
    held = names
    run_frame()


window.run_frame = driven
window.show_picture = timed('render', window.show_picture)
window.refresh = timed('panels', window.refresh)
paint = reward_play_view.GameView.paintEvent


def painted(self, event):
    start = clock()
    paint(self, event)
    paints.append((start, window.frame, clock() - start))


reward_play_view.GameView.paintEvent = painted

chart = window.timeline.paintEvent
charts = []


def charted(event):
    start = clock()
    chart(event)
    charts.append(clock() - start)


window.timeline.paintEvent = charted
tick = window.tick
behind = []


def ticked(*args):
    start = clock()
    cur.clear()
    tick(*args)
    ticks.append((start, clock(), dict(cur)))
    if len(ticks) % 30 == 0 and not window.paused:
        behind.append(int(session.now().get('behind', 0)))


if hasattr(window, 'timer'):                # the 2 ms QTimer loop (before)
    window.timer.timeout.disconnect()
    window.timer.timeout.connect(ticked)
window.tick = ticked                        # the display's beat and the watchdog call it by name (after)
gc_start = [0.0]


def on_gc(phase, info):
    if phase == 'start':
        gc_start[0] = clock()
    else:
        gcs.append((gc_start[0], clock() - gc_start[0], info.get('generation')))


gc.callbacks.append(on_gc)
window.press('PAUSE')
began = clock()
QTimer.singleShot(int(SECONDS * 1000), app.quit)
app.exec()
gc.callbacks.remove(on_gc)
wall = clock() - began
if hasattr(session, 'close'):
    session.close()

ms = lambda xs: np.asarray(xs) * 1000.0  # noqa: E731


def dist(name, xs):
    xs = ms(xs)
    if not len(xs):
        print(f"{name:>22}: none")
        return
    print(f"{name:>22}: n {len(xs):6d}  p50 {np.percentile(xs, 50):6.2f}  p99 {np.percentile(xs, 99):6.2f}  "
          f"max {xs.max():7.2f} ms  over 17 ms {np.mean(xs > 17.0) * 100:5.2f}%")


frames = len(rows)
print(f"{STEM}: {wall:.1f} s wall, {frames} frames emulated ({frames / wall:.2f} fps), {len(ticks)} ticks, "
      f"{len(paints)} picture paints, load {os.getloadavg()[0]:.1f}, nice {os.nice(0)}, {where()}, "
      f"locked {window.locked_rate() if hasattr(window, 'locked_rate') else None}")
dist('emulate+score', [r['emulate'] for r in rows])
dist('  frames closing steps', [r['emulate'] for r in rows if r['closed']])
dist('  frames closing none', [r['emulate'] for r in rows if not r['closed']])
dist('tick (all phases)', [b - a for a, b, _ in ticks])
dist('render', phases.get('render', []))
dist('panels (refresh calls)', phases.get('panels', []))
dist('chart paint', charts)
dist('game picture paint', [d for _, _, d in paints])
if behind:
    print(f"{'scorer behind (frames)':>22}: n {len(behind)}  p50 {np.percentile(behind, 50):.0f}  "
          f"p99 {np.percentile(behind, 99):.0f}  max {max(behind)}")
gaps = [ticks[i + 1][0] - ticks[i][1] for i in range(len(ticks) - 1)]
dist('between ticks (Qt)', gaps)
shown = [(t, f) for t, f, _ in paints]
new = [(t, f) for i, (t, f) in enumerate(shown) if i == 0 or f != shown[i - 1][1]]
intervals = [new[i + 1][0] - new[i][0] for i in range(len(new) - 1)]
skips = [new[i + 1][1] - new[i][1] for i in range(len(new) - 1)]
dist('PRESENTED intervals', intervals)
print(f"{'frames per present':>22}: 1: {sum(s == 1 for s in skips)}  2: {sum(s == 2 for s in skips)}  "
      f"3+: {sum(s >= 3 for s in skips)}  (a present showing 2+ new frames: a visible jump)")
dist('gc pauses', [d for _, d, _ in gcs])
by_kind = {}
for kind, receiver, ms_, _ in slow:
    by_kind.setdefault((kind, receiver), []).append(ms_)
for (kind, receiver), times in sorted(by_kind.items(), key=lambda kv: -len(kv[1]))[:8]:
    print(f"{'slow event':>22}: {kind} -> {receiver}: {len(times)} over 4 ms, max {max(times):.1f} ms")
# What overlapped each long gap between two presented frames (over 25 ms).
causes = {}
for i in range(len(new) - 1):
    a, b = new[i][0], new[i + 1][0]
    if b - a <= 0.025:
        continue
    seen = {f"{k}->{r}" for k, r, ms_, t in slow if a <= t <= b and ms_ > 8}
    seen |= {name for t, took, name in stamped if a <= t <= b and took > 0.004}
    seen |= {'gc' for t, d, _ in gcs if a <= t <= b and d > 0.004}
    for cause in seen or {'(nothing over 4-8 ms in the app: the compositor)'}:
        causes[cause] = causes.get(cause, 0) + 1
print(f"{'gaps over 25 ms':>22}: {sum(1 for x in intervals if x > 0.025)}; overlapping: "
      + ', '.join(f"{k} {v}" for k, v in sorted(causes.items(), key=lambda kv: -kv[1])[:8]))
with open(OUT / f"{STEM}.csv", 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['t_ms', 'frame', 'emulate_ms', 'closed_steps'])
    for r in rows:
        w.writerow([f"{(r['t'] - began) * 1000:.3f}", r['frame'], f"{r['emulate'] * 1000:.3f}", r['closed']])
with open(OUT / f"{STEM}-presents.csv", 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['t_ms', 'frame', 'paint_ms'])
    for t, fr, d in paints:
        w.writerow([f"{(t - began) * 1000:.3f}", fr, f"{d * 1000:.3f}"])
with open(OUT / f"{STEM}-ticks.csv", 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['start_ms', 'tick_ms', 'render_ms', 'panels_ms', 'chart_ms'])
    for a, b, c in ticks:
        w.writerow([f"{(a - began) * 1000:.3f}", f"{(b - a) * 1000:.3f}"] +
                   [f"{c.get(k, 0.0) * 1000:.3f}" for k in ('render', 'panels', 'chart')])
for key, times in sorted(every.items(), key=lambda kv: -sum(kv[1]))[:10]:
    t = np.asarray(times)
    print(f"{'all ' + key:>40}: n {len(t)}  p50 {np.percentile(t, 50):.2f}  p99 {np.percentile(t, 99):.2f}  "
          f"total {t.sum() / 1000:.2f} s")
