"""The window of ``reward-play.py`` (``docs/reward-play.md`` §6): the game, and beside it what training would pay.

- **The game** (``GameView``): the NES picture at a whole-number scale with a status strip (room, route step, family,
  hearts, frame), the pause bars while paused, DONE at the ending; the sound as emu-zelda plays it (within
  ``emu_view.SOUND_BAND`` of the NES's rate).
- **Now**: the room, the route step and its way, the family (hybrid on d2first), the episode, the hearts and the heart
  price (the heart-value term the next half heart lost pays, and the flat penalty), the objective and its targets.
- **The step**: the last step's label, how it was read (exact or near, its frames, the flags) and its terms, paid and
  as the network would be paid for the label.
- **Tabs**: the log (steps newest first), the session's terms, the route steps, the room visits, the marks.
- **The timeline** (``Timeline``): the running total and each step's bar, the marks as lines.

Colours (``C``, ``value_color``; the owner, colourblind): below zero red, always; above zero blue; ``GOLD_AT`` (+1.0:
a room's success, a new room, a kill's credit) or more gold; zero the text's colour; never purple, never green.

Inputs (``KEYS_HELP``): the game's buttons as emu-zelda's (keyboard and the PS5 pad through ``emu_view.Pad``), and
the window's: ``PAUSE``, ``SAVE``, ``STATE`` (save), ``LOAD`` (the last state), ``MARK`` (W: a text typed while
paused), ``MUSIC`` (M: the music off and on, the low-hearts beep with it; the sound effects always stay), ``BEEP`` (H:
the low-hearts beep alone), ``FASTER``, ``SLOWER``.  Playback (``Recording``) runs the replay's frames instead, with
the same panels.
"""

import gc
import time
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QKeyEvent, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QBoxLayout, QHeaderView, QInputDialog, QLabel, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from . import emu_view
from .emu_view import FRAME_H, FRAME_W, MAX_CATCH_UP, NES_FPS, PADS, rate_of, sound_allowed, step_rate
from .reward_play import Mark, Recording, Step, Totals
from .visit_index import HEARTS, health

STATUS_H = 12                            # the status strip, in NES pixels (scaled with the picture)
PANEL_W = 620                            # the panels' width, in screen pixels
LOG_ROWS = 400                           # steps the log keeps (the totals keep every one)
REFRESH = 0.1                            # seconds between two refreshes of the cards while playing
LOG_REFRESH = 0.5                        # seconds between two looks at the log's new rows
AGGREGATES = 1.0                         # seconds between two refills of the shown aggregate tab and the timeline
LOCK = 0.015                             # a display this close to the game's rate shows one frame each refresh
FREEZE = 5.0                             # seconds between two gc.freeze() (the old objects out of the collector's way)
BEHIND_SHOWN = 6                         # the Now card says how far the scoring lags past this many frames
FIT_MARGIN = (40, 90)                    # the window's frame and title bar beside its contents, in screen pixels
HELP_H = 110                             # the keys' help under the picture
PANEL_MIN_H = 720                        # the panels' least height

KEY_INPUTS = {**{key: name for key, name in emu_view.KEY_INPUTS.items() if name in PADS[0] or name in PADS[1]},
              Qt.Key.Key_P: 'PAUSE', Qt.Key.Key_S: 'SAVE', Qt.Key.Key_F5: 'STATE', Qt.Key.Key_F9: 'LOAD',
              Qt.Key.Key_W: 'MARK', Qt.Key.Key_M: 'MUSIC', Qt.Key.Key_H: 'BEEP', Qt.Key.Key_Minus: 'SLOWER',
              Qt.Key.Key_Plus: 'FASTER', Qt.Key.Key_Equal: 'FASTER'}
KEYS_HELP = """Keyboard: arrows, Z = B, X = A, Enter = Start, Shift = Select, 2 = Up+A on controller 2;
  P = pause, W = mark a weird reward here (type a note), M = music off/on (the low-hearts beep with it; the sound
  effects stay), H = the low-hearts beep alone, S = save the replay and its summary, F5 = save the state,
  F9 = load the last state saved, - and + = 5 frames a second slower / faster.
Controller (PS5): d-pad, cross = B, circle = A, Options = Start, L3 = Select, R3 = Up+A on controller 2;
  Create = pause, triangle = mark, square = save, L1 = save the state, R1 = load the last state.
Colours: below zero red, above zero blue, +1.0 or more gold.
Closing the window saves the replay first if it holds frames no saved file holds."""


class C:
    """The training GUI's dark palette (``training-gui.py``): colorblind-safe, never red against green; a penalty red,
    a reward blue, a big reward gold."""
    bg = QColor('#0e1116')
    card = QColor('#161a22')
    border = QColor('#262c38')
    text = QColor('#e7e9ee')
    muted = QColor('#8a93a6')
    faint = QColor('#5b6475')
    gold = QColor('#f2c14e')
    ok = QColor('#3d8bff')
    bad = QColor('#ff4d5e')


GOLD_AT = 1.0                            # a value this big or bigger is very good: gold

STYLE = f"""
QWidget {{ background: {C.bg.name()}; color: {C.text.name()}; font-size: 12px; }}
QLabel#card {{ background: {C.card.name()}; border: 1px solid {C.border.name()}; border-radius: 6px; padding: 6px; }}
QTableWidget {{ background: {C.card.name()}; gridline-color: {C.border.name()}; border: 1px solid {C.border.name()}; }}
QHeaderView::section {{ background: {C.card.name()}; color: {C.muted.name()}; border: none; padding: 2px; }}
QTabWidget::pane {{ border: 1px solid {C.border.name()}; }}
QTabBar::tab {{ background: {C.card.name()}; color: {C.muted.name()}; padding: 4px 10px; }}
QTabBar::tab:selected {{ color: {C.text.name()}; border-bottom: 2px solid {C.ok.name()}; }}
"""


def value_color(value: float) -> QColor:
    """Red below zero (always), blue above, gold at ``GOLD_AT`` or more, the text's colour at zero."""
    if value < 0:
        return C.bad
    if value >= GOLD_AT:
        return C.gold
    return C.ok if value > 0 else C.text


def signed(value: Optional[float]) -> str:
    return '-' if value is None else f"{value:+.3f}"


def esc(text) -> str:
    return str(text).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def span(text, color: QColor) -> str:
    return f'<span style="color:{color.name()}">{esc(text)}</span>'


def now_html(now: dict, hybrid: bool, route: str) -> str:
    """The Now card: room, route step, family, hearts and their price, the objective."""
    family = now.get('family') or '-'
    if now.get('family') and hybrid:
        family += ' ' + span('(hybrid: d2first task, d3first reward)', C.muted)
    lines = [
        f"<b>{esc(now.get('room') or '-')}</b> &nbsp; route {esc(route)} step {esc(now.get('route_step'))}"
        f" {span(now.get('step_text') or '', C.muted)} {span(now.get('way') or '', C.muted)}",
        f"family <b>{family}</b> &nbsp; episode {esc(now.get('episode') or '-')}",
        f"hearts <b>{now.get('health', 0):g}/{now.get('max_health', 0):g}</b> &nbsp; half heart costs "
        + (span(signed(now.get('heart_price')), value_color(now['heart_price'] or 0)) + ' (heart price) + '
           if now.get('heart_price') is not None else span('no heart price here, ', C.muted))
        + span(signed(now.get('flat_price')), C.bad) + ' (flat)',
        f"objective {esc(now.get('objective') or '-')}",
        f"{span(str(now.get('steps', 0)) + ' steps', C.muted)} &nbsp; "
        f"{span(str(now.get('unscored', 0)) + ' frames unscored', C.muted)}"
        + (f" &nbsp; {span('scoring ' + str(now['behind']) + ' frames behind', C.muted)}"
           if now.get('behind', 0) > BEHIND_SHOWN else ''),
    ]
    if now.get('problem'):
        lines.append(span('unscored here: ' + now['problem'], C.bad))
    if now.get('desyncs'):
        lines.append(span(f"the picture's machine differed from the scorer's {now['desyncs']} times (restarted from "
                          "it): please report", C.bad))
    return '<br>'.join(lines)


def step_html(step: Optional[Step]) -> str:
    """The step card: the label, how it was read, the totals paid and as the network."""
    if step is None:
        return span('no step yet', C.muted)
    flags = ', '.join(step.flags)
    head = (f"<b>{esc(step.action)}</b> &nbsp; {step.frames} frames &nbsp; "
            f"{span(flags, C.ok if step.exact else C.muted)}")
    paid = f"paid {span(signed(step.total), value_color(step.total))}"
    if step.network is not None:
        net = step.network
        frames = span(f"({net['frames']} frames)", C.muted)
        paid += f" &nbsp; as the network {span(signed(net['total']), value_color(net['total']))} {frames}"
    elif step.exact:
        paid += ' ' + span('(the network\'s own step)', C.muted)
    where = span(f"{step.room} step {step.route_step} {step.family}"
                 + (f" ended: {step.ending}" if step.ending else ''), C.muted)
    return '<br>'.join([head, paid, where])


def _item(text, color: Optional[QColor] = None, align_right: bool = False) -> QTableWidgetItem:
    item = QTableWidgetItem(str(text))
    if color is not None:
        item.setForeground(color)
    if align_right:
        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return item


def table(headers: List[str], widths: List[int]) -> QTableWidget:
    """A read-only table; ``widths`` the columns' but the last (which stretches): fixed, so filling it measures
    nothing (a column sized to its contents measures every row at each item set)."""
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
    t.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    t.horizontalHeader().setStretchLastSection(True)
    for column, width in enumerate(widths):
        t.setColumnWidth(column, width)
    t.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
    t.verticalHeader().setDefaultSectionSize(18)
    return t


def fill(t: QTableWidget, rows: List[list]):
    """``rows``: lists of (text, colour or None, right-aligned) cells."""
    t.setUpdatesEnabled(False)
    t.setRowCount(len(rows))
    for r, row in enumerate(rows):
        set_row(t, r, row)
    t.setUpdatesEnabled(True)


def set_row(t: QTableWidget, r: int, row: list):
    for c, (text, color, right) in enumerate(row):
        t.setItem(r, c, _item(text, color, right))


def term_rows(terms: dict) -> List[list]:
    return [[(name, None, False), (f"{value:+.4f}", value_color(value), True)]
            for name, value in sorted(terms.items(), key=lambda kv: kv[1])]


def log_row(s: Step) -> list:
    top = ', '.join(f"{k} {v:+.2f}" for k, v in sorted(s.terms.items(), key=lambda kv: -abs(kv[1]))[:2])
    return [(s.start, None, True), (s.room, None, False), (s.route_step, None, True), (s.action, None, False),
            (f"{s.total:+.3f}", value_color(s.total), True), (top, None, False),
            (', '.join(s.flags), C.ok if s.exact else C.muted, False)]


class FixedLabel(QLabel):
    """A word-wrapped label the layout treats as fixed (``Window.fit`` sets its height for its width): a height-for-
    width item in a box layout gets squeezed under its neighbour."""

    def hasHeightForWidth(self) -> bool:  # pylint: disable=invalid-name
        return False


class GameView(QWidget):
    """The picture, scaled sharp, with its status strip and the pause or DONE overlay."""

    def __init__(self, scale: int):
        super().__init__()
        self.scale = scale
        self.picture = QImage(FRAME_W, FRAME_H, QImage.Format.Format_RGB32)
        self.picture.fill(QColor(0, 0, 0))
        self.status = ''
        self.overlay: Optional[str] = None
        self.font_ = QFont()
        self.font_.setPixelSize(max(10, 5 * scale))
        self.setFixedSize(FRAME_W * scale, (FRAME_H + STATUS_H) * scale)
        # It covers itself whole: a new frame repaints it alone, nothing behind it.
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def set_scale(self, scale: int):
        self.scale = scale
        self.font_.setPixelSize(max(10, 5 * scale))
        self.setFixedSize(FRAME_W * scale, (FRAME_H + STATUS_H) * scale)
        self.update()

    def set_picture(self, pixels):
        """The frame (a (240, 256, 3) array) as RGB32: Qt scales that format without converting each pixel (half the
        paint's time at 3x on a 2x display), and repaints the picture alone (the strip changes with the panels)."""
        if pixels is not None:
            self.picture = QImage(pixels.tobytes(), FRAME_W, FRAME_H, FRAME_W * 3,
                                  QImage.Format.Format_RGB888).convertToFormat(QImage.Format.Format_RGB32)
            self.update(0, 0, FRAME_W * self.scale, FRAME_H * self.scale)

    def paintEvent(self, _event):  # pylint: disable=invalid-name
        s = self.scale
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        picture = QRect(0, 0, FRAME_W * s, FRAME_H * s)
        painter.drawImage(picture, self.picture)
        strip = QRect(0, FRAME_H * s, FRAME_W * s, STATUS_H * s)
        painter.fillRect(strip, C.card)
        painter.setPen(C.text)
        painter.setFont(self.font_)
        painter.drawText(strip.adjusted(4 * s, 0, -4 * s, 0), Qt.AlignmentFlag.AlignVCenter, self.status)
        if self.overlay:
            band = QRect(0, picture.center().y() - 14 * s, picture.width(), 28 * s)
            painter.fillRect(band, QColor(0, 0, 0, 180))
            painter.setPen(QColor(255, 255, 255))
            font = QFont(self.font_)
            font.setPixelSize(10 * s)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(band, Qt.AlignmentFlag.AlignCenter, self.overlay)
        painter.end()


class Timeline(QWidget):
    """The session's running total (a white line) over each step's total (bars: red below zero, blue above, gold at
    ``GOLD_AT`` or more), the marks as faint vertical lines; the last ``window`` steps.  Drawn once per ``set`` (or
    resize) into a pixmap: the window's other repaints only copy it."""

    def __init__(self, window: int = 600):
        super().__init__()
        self.window = window
        self.steps: List[Step] = []
        self.marks: List[Mark] = []
        self._drawn: Optional[QPixmap] = None
        self.setMinimumHeight(150)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def set(self, steps: List[Step], marks: List[Mark]):
        self.steps, self.marks = steps, marks
        self._drawn = None
        self.update()

    def paintEvent(self, _event):  # pylint: disable=invalid-name
        if self._drawn is None or self._drawn.size() != self.size():
            self._drawn = QPixmap(self.size())
            painter = QPainter(self._drawn)
            self.draw(painter)
            painter.end()
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._drawn)
        painter.end()

    def draw(self, painter: QPainter):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(36, 8, -8, -16)
        painter.fillRect(self.rect(), C.card)
        steps = self.steps[-self.window:]
        if not steps:
            painter.setPen(C.muted)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, 'the timeline fills as steps are scored')
            return
        offset = sum(s.total for s in self.steps[:-len(steps)]) if len(self.steps) > len(steps) else 0.0
        running, total = [], offset
        for s in steps:
            total += s.total
            running.append(total)
        top = max(max(running), max(s.total for s in steps), 0.0)
        bottom = min(min(running), min(s.total for s in steps), 0.0)
        span_ = (top - bottom) or 1.0
        y = lambda v: rect.bottom() - (v - bottom) / span_ * rect.height()  # noqa: E731
        x = lambda i: rect.left() + (i + 0.5) / len(steps) * rect.width()   # noqa: E731
        painter.setPen(QPen(C.border, 1))
        painter.drawLine(QPointF(rect.left(), y(0)), QPointF(rect.right(), y(0)))
        width = max(1.0, rect.width() / len(steps) - 1)
        for i, s in enumerate(steps):
            painter.fillRect(QRectF(x(i) - width / 2, min(y(0), y(s.total)), width, abs(y(s.total) - y(0))),
                             value_color(s.total))
        first = steps[0].start
        painter.setPen(QPen(C.faint, 1, Qt.PenStyle.DashLine))
        for mark in self.marks:
            if mark.frame >= first:
                i = next((k for k, s in enumerate(steps) if s.end >= mark.frame), len(steps) - 1)
                painter.drawLine(QPointF(x(i), rect.top()), QPointF(x(i), rect.bottom()))
        path = QPainterPath(QPointF(x(0), y(running[0])))
        for i, v in enumerate(running[1:], 1):
            path.lineTo(QPointF(x(i), y(v)))
        painter.setPen(QPen(C.text, 2))
        painter.drawPath(path)
        painter.setPen(C.muted)
        painter.drawText(QRectF(0, rect.top() - 6, 34, 14), Qt.AlignmentFlag.AlignRight, f"{top:+.1f}")
        painter.drawText(QRectF(0, rect.bottom() - 8, 34, 14), Qt.AlignmentFlag.AlignRight, f"{bottom:+.1f}")
        painter.drawText(QRectF(rect.left(), rect.bottom() + 2, rect.width(), 14), Qt.AlignmentFlag.AlignLeft,
                         f"total {running[-1]:+.2f} (white line); each step: red below 0, blue above, gold at "
                         f"{GOLD_AT:+.1f} or more; the last {len(steps)}")


class Window(QWidget):
    """The game and its rewards (module doc).  ``session``: a ``PlaySession`` (play) or a ``Recording``
    (playback).  ``press(name)`` / ``release(name)`` are every input's way in (keys, the pad, tests); ``tick()``
    runs the frames due (on a 1 ms precise timer)."""

    def __init__(self, session, scale: int = 3, sound: bool = True, pad: Optional[emu_view.Pad] = None,
                 timer: bool = True, music: bool = True):
        super().__init__()
        self.session, self.pad = session, pad
        self.playback = isinstance(session, Recording)
        self.sound = sound and not self.playback
        self.music = self.beep = music           # the songs and the low-hearts beep (the effects always play)
        self.paused = True
        self.started = False                     # the first game button (or PAUSE) starts the game
        self.held: set = set()
        self.latched = [0, 0]
        self.rate_steps = 0
        self.heard: Optional[tuple] = None
        self.saved: Optional[Path] = None
        self.saved_frames = 0
        self.state_saved: Optional[Path] = None
        self.frame = 0
        self._clock: Optional[tuple] = None
        self._refreshed = 0.0
        self._refresh_posted = False
        self._aggregated = 0.0                   # when the aggregate tabs and the timeline were last filled
        self._log_steps = 0                      # steps the log shows
        self._last_shown: Optional[Step] = None  # the step the step card and the terms show
        self._marks_shown = -1
        self._logged = 0.0
        self._title = ''
        self._frozen = 0.0
        self._playback_totals: Optional[Totals] = None
        self._playback_count = 0
        self.setStyleSheet(STYLE)
        self.game = GameView(scale)
        self.now_card = FixedLabel()
        self.step_card = FixedLabel()
        for card, height in ((self.now_card, 150), (self.step_card, 72)):
            card.setObjectName('card')
            card.setTextFormat(Qt.TextFormat.RichText)
            card.setWordWrap(True)
            # A fixed height: new text never lays the panel out again (a relayout repaints all of it).
            card.setFixedHeight(height)
            card.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.terms = table(['term', 'paid', 'as the network'], [250, 100])
        self.log = table(['frame', 'room', 'step', 'action', 'paid', 'largest terms', 'reading'],
                         [52, 44, 36, 100, 62, 290])
        self.session_terms = table(['term', 'total'], [330])
        self.route_steps = table(['route step', 'total', 'largest terms'], [80, 80])
        self.visits = table(['room', 'visit', 'family', 'total', 'largest terms'], [56, 44, 110, 72])
        self.marks = table(['frame', 'room', 'step', 'after', 'note'], [60, 50, 40, 100])
        tabs = QTabWidget()
        for widget, name in ((self.log, 'Log'), (self.session_terms, 'Session'), (self.route_steps, 'Route steps'),
                             (self.visits, 'Room visits'), (self.marks, 'Marks')):
            tabs.addTab(widget, name)
        tabs.currentChanged.connect(self._tab_shown)
        self.tabs = tabs
        self.timeline = Timeline()
        side = QVBoxLayout()
        side.addWidget(self.now_card)
        side.addWidget(self.step_card)
        side.addWidget(self.terms, 2)
        side.addWidget(tabs, 3)
        side.addWidget(self.timeline, 2)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(PANEL_W)
        self.panel = panel
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.addWidget(self.game)
        help_label = FixedLabel(KEYS_HELP if not self.playback else 'P = pause, - and + = the rate')
        help_label.setStyleSheet(f"color: {C.muted.name()}; font-size: 11px;")
        help_label.setWordWrap(True)
        help_label.setFixedWidth(self.game.width())
        self.help_label = help_label
        left.addWidget(help_label)
        left.addStretch(1)
        # The picture and its help in a box of their size (``fit``): a layout short of room squeezes a box's
        # contents over each other, never a fixed widget.
        self.left_box = QWidget()
        self.left_box.setLayout(left)
        self.asked_scale = scale
        self._fitted = False
        self.body = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self.body.addWidget(self.left_box, 0, Qt.AlignmentFlag.AlignTop)
        self.body.addWidget(panel)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._mix()
        self._update_sound()
        self.show_picture()                      # the start's picture while the game waits, paused
        self.refresh(force=True)
        if timer:
            # A 1 ms precise timer, not the display's frame callbacks: under load the compositor sends those late and
            # unevenly (measured: a third over 17 ms apart, up to 50 ms), the timer keeps within a millisecond.
            self.timer = QTimer(self)
            self.timer.setTimerType(Qt.TimerType.PreciseTimer)
            self.timer.timeout.connect(self.tick)
            self.timer.start(1)
        gc.freeze()

    def _tab_shown(self, _index: int):
        self._aggregated = self._refreshed = 0.0
        self.refresh()

    # ---- inputs
    def press(self, name: str):
        if name in ('FASTER', 'SLOWER'):
            self.rate_steps = step_rate(self.rate_steps, 1 if name == 'FASTER' else -1)
            self._clock = None
            self._update_sound()
        elif name == 'PAUSE':
            self.paused = not self.paused
            self.started = True
            self._clock = None
            self._update_sound()
        elif self.playback:
            return
        elif name == 'SAVE':
            self.save()
        elif name == 'STATE':
            self.state_saved = self.session.save_state()
            print(f"state saved {self.state_saved}", flush=True)
        elif name == 'LOAD':
            if self.state_saved is not None:
                self.session.load_state(self.state_saved)
                print(f"state loaded {self.state_saved}", flush=True)
                self.game.set_picture(self.session.screen())
        elif name == 'MARK':
            self.ask_mark()
        elif name in ('MUSIC', 'BEEP'):
            if name == 'MUSIC':
                self.music = not self.music
                self.beep = self.music
            else:
                self.beep = not self.beep
            self._mix()
            print(f"music {'on' if self.music else 'off'}, low-hearts beep {'on' if self.beep else 'off'}",
                  flush=True)
        else:
            for pad, inputs in enumerate(PADS):
                if name in inputs:
                    self.held.add(name)
                    self.latched[pad] |= inputs[name]
                    if self.paused and not self.started:
                        self.paused, self.started = False, True
                        self._clock = None
                        self._update_sound()
            return                               # a game button: the panels follow at their own pace
        self.refresh(force=True)

    def release(self, name: str):
        self.held.discard(name)

    def ask_mark(self, text: Optional[str] = None) -> Mark:
        """Pauses and asks for the mark's note (``text`` given: no dialog, as tests mark)."""
        was = self.paused
        self.paused = True
        # The dialog takes the key releases: nothing stays held through it.
        self.held.clear()
        self.latched = [0, 0]
        self._update_sound()
        if text is None:
            text, ok = QInputDialog.getText(self, 'Mark a weird reward', 'What is weird here?')
            text = text if ok else ''
        mark = self.session.mark(text)
        print(f"marked frame {mark.frame} {mark.room}: {mark.text}", flush=True)
        self.paused = was
        self._clock = None
        self._update_sound()
        return mark

    def buttons(self, pad: int = 0) -> int:
        inputs = PADS[pad]
        byte = self.latched[pad]
        for name in self.held:
            byte |= inputs.get(name, 0)
        return byte

    def keyPressEvent(self, event: QKeyEvent):  # pylint: disable=invalid-name
        name = KEY_INPUTS.get(Qt.Key(event.key()))
        if name is None or (event.isAutoRepeat() and name not in ('FASTER', 'SLOWER')):
            super().keyPressEvent(event)
            return
        self.press(name)

    def focusOutEvent(self, event):  # pylint: disable=invalid-name
        """Keys released elsewhere never reach the window: nothing stays held once it loses the focus."""
        self.held.clear()
        super().focusOutEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent):  # pylint: disable=invalid-name
        name = KEY_INPUTS.get(Qt.Key(event.key()))
        if name is None or event.isAutoRepeat():
            super().keyReleaseEvent(event)
            return
        self.release(name)

    # ---- running
    @property
    def rate(self) -> float:
        return rate_of(self.rate_steps)

    def locked_rate(self) -> Optional[float]:
        """The display's refresh rate at the normal rate when it is within ``LOCK`` of the game's: the game then runs
        at the display's (60 Hz is 0.16% slower than the NES), so it never shows a frame twice to keep up."""
        handle = self.windowHandle()
        if self.rate_steps != 0 or handle is None or handle.screen() is None:
            return None
        hz = handle.screen().refreshRate()
        return hz if abs(hz - NES_FPS) <= LOCK * NES_FPS else None

    def effective_rate(self) -> float:
        return self.locked_rate() or self.rate

    def run_frame(self):
        """One frame: the game's (play) or the replay's (playback)."""
        if self.playback:
            if self.session.player.step(1, True) == 0:
                self.paused = True
            self.frame = self.session.player.frame
            return
        byte, byte2 = self.buttons(0), self.buttons(1)
        self.latched = [0, 0]
        self.session.step(byte, byte2)
        self.frame += 1

    def frames_due(self, now: float) -> int:
        """Frames to run now to keep the rate: an accumulator from the clock's anchor; a window further behind than
        ``MAX_CATCH_UP`` frames drops the time (the clock starts again)."""
        rate = self.effective_rate()
        if self._clock is None or self._clock[2] != rate:
            self._clock = (now, self.frame, rate)
        due = int((now - self._clock[0]) * rate) - (self.frame - self._clock[1]) + 1
        if due > MAX_CATCH_UP:
            self._clock, due = (now, self.frame, rate), 1
        return max(0, due)

    def tick(self, now: Optional[float] = None):
        """Reads the pad, runs the frames due and puts the last on the picture; the panels after Qt has drawn it (a
        posted refresh, at most every ``REFRESH`` seconds)."""
        now = time.perf_counter() if now is None else now
        if self.pad is not None:
            for name, down in self.pad.poll():
                if name in PAD_ALIASES:
                    name = PAD_ALIASES[name]
                (self.press if down else self.release)(name)
        if self.paused:
            return
        due = self.frames_due(now)
        for _ in range(due):
            self.run_frame()
        if due:
            self.show_picture()
        if not self._refresh_posted and now - self._refreshed >= REFRESH:
            self._refresh_posted = True
            QTimer.singleShot(0, self._posted_refresh)

    def _posted_refresh(self):
        self._refresh_posted = False
        self.refresh()

    def show_picture(self):
        """The game's last frame onto the picture (repainted with the next update); a replay has none before its
        first frame."""
        if self.playback:
            if self.session.player.frame > 0:
                self.game.set_picture(self.session.player.screen())
            return
        self.game.set_picture(self.session.screen())

    def _update_sound(self):
        if self.playback:
            return
        rate = self.effective_rate()
        want = self.sound and not self.paused and sound_allowed(rate)
        asked = (want, rate / NES_FPS if want else 1.0)
        if asked != self.heard:
            error = self.session.set_sound(*asked)
            if error:
                print(f"no sound: {error}", flush=True)
            self.heard = asked

    def _mix(self):
        """The music and the low-hearts beep as asked; the sound effects always."""
        if not self.playback:
            self.session.set_mix(music=self.music, effects=True, heart_beep=self.beep)

    # ---- files
    def save(self) -> Optional[Path]:
        if self.playback:
            return None
        self.saved = self.session.save()
        self.saved_frames = self.session.frames
        print(f"saved {self.saved} (summary {self.saved.with_suffix('.md').name})", flush=True)
        return self.saved

    def autosave(self) -> Optional[Path]:
        if not self.playback and self.session.frames > self.saved_frames and self.session.steps:
            return self.save()
        return None

    def closeEvent(self, event):  # pylint: disable=invalid-name
        self.autosave()
        super().closeEvent(event)

    # ---- the panels
    def _steps(self) -> List[Step]:
        return self.session.closed_by(self.frame) if self.playback else self.session.steps

    def _totals(self, steps: List[Step]) -> Totals:
        """The session's totals; in playback those of the steps closed so far (added as they close, rebuilt when the
        replay goes back)."""
        if not self.playback:
            return self.session.totals
        if self._playback_totals is None or len(steps) < self._playback_count:
            self._playback_totals, self._playback_count = Totals(), 0
        for step in steps[self._playback_count:]:
            self._playback_totals.add(step)
        self._playback_count = len(steps)
        return self._playback_totals

    def refresh(self, force: bool = False):
        """The panels from the session, at most every ``REFRESH`` seconds unless ``force``: the cards, the step's
        terms when a step closed, the log's new rows; the shown aggregate tab and the timeline every ``AGGREGATES``
        seconds (``force``: every tab)."""
        clock = time.perf_counter()
        if not force and clock - self._refreshed < REFRESH:
            return
        self._refreshed = clock
        steps = self._steps()
        last = steps[-1] if steps else None
        if self.playback:
            ram = self.session.player.ram()
            now = {'room': last.room if last else None, 'route_step': last.route_step if last else None,
                   'family': last.family if last else None, 'episode': last.episode if last else None,
                   'frame': self.frame, 'steps': len(steps), 'unscored': 0, 'health': health(ram),
                   'max_health': ((ram[HEARTS] >> 4) & 0x0F) + 1, 'flat_price': None}
        else:
            now = self.session.now()
        route = self.session.route
        text = now_html(now, self.session.hybrid, route)
        if text != self.now_card.text():
            self.now_card.setText(text)
        if force or last is not self._last_shown:
            self._last_shown = last
            self.step_card.setText(step_html(last))
            self._fill_terms(last)
        if force or clock - self._logged >= LOG_REFRESH:
            self._logged = clock
            self._fill_log(steps)
        marks = self.session.marks
        if force or len(marks) != self._marks_shown:
            self._marks_shown = len(marks)
            fill(self.marks, [[(m.frame, None, True), (m.room, None, False), (m.route_step, None, True),
                               (m.action, None, False), (m.text, None, False)] for m in marks])
        if force or clock - self._aggregated >= AGGREGATES:
            self._aggregated = clock
            self._fill_aggregates(steps, every=force)
            self.timeline.set(steps, marks)
        locked = self.locked_rate()
        state = 'paused' if self.paused else f"{self.effective_rate():.1f} fps{' (display)' if locked else ''}"
        if not self.playback and self.session.done:
            self.game.overlay = 'DONE: ' + self.session.done
        else:
            self.game.overlay = 'PAUSED' if self.paused else None
        saved = f"   saved {self.saved.name}" if self.saved else ''
        self.game.status = (f"{now.get('room') or '-'}  step {now.get('route_step')}  {now.get('family') or ''}  "
                            f"hearts {now.get('health', 0):g}/{now.get('max_health', 0):g}  frame {now.get('frame')}  "
                            f"{state}{saved}")
        self.game.update()
        title = (f"reward-play {route} - {now.get('room') or '-'} - {'paused' if self.paused else 'playing'}"
                 + (' - playback' if self.playback else ''))
        if title != self._title:
            self._title = title
            self.setWindowTitle(title)
        if clock - self._frozen >= FREEZE:
            # What is alive now stays: the collector's full passes skip it (no pause that grows with the session).
            self._frozen = clock
            gc.freeze()

    def _fill_aggregates(self, steps: List[Step], every: bool):
        """The aggregate tabs from the totals: the shown one (``every``: all)."""
        shown = self.tabs.currentWidget()
        totals = self._totals(steps)
        top = lambda terms: ', '.join(f"{k} {v:+.2f}" for k, v in sorted(terms.items(), key=lambda kv: -abs(kv[1]))[:3])  # noqa: E731
        if every or shown is self.session_terms:
            fill(self.session_terms, term_rows(totals.session))
        if every or shown is self.route_steps:
            fill(self.route_steps, [[(k, None, True), (f"{Totals.total(v):+.3f}", value_color(Totals.total(v)), True),
                                     (top(v), None, False)] for k, v in totals.steps.items()])
        if every or shown is self.visits:
            fill(self.visits, [[(v['room'], None, False), (v['visit'], None, True), (v['family'], None, False),
                                (f"{Totals.total(v['terms']):+.3f}", value_color(Totals.total(v['terms'])), True),
                                (top(v['terms']), None, False)] for v in totals.visits])

    def _fill_terms(self, step: Optional[Step]):
        if step is None:
            fill(self.terms, [])
            return
        network = dict(step.network['terms']) if step.network else (step.terms if step.exact else {})
        names = sorted(set(step.terms) | set(network), key=lambda n: step.terms.get(n, network.get(n, 0.0)))
        rows = []
        for name in names:
            paid, net = step.terms.get(name), network.get(name)
            rows.append([(name, None, False),
                         ('' if paid is None else f"{paid:+.4f}", value_color(paid or 0.0), True),
                         ('' if net is None else f"{net:+.4f}", value_color(net or 0.0), True)])
        fill(self.terms, rows)

    def _fill_log(self, steps: List[Step]):
        """The log, newest first: the new steps' rows put on top (the whole log again only when the steps went back
        or too many came at once)."""
        count = len(steps)
        if count < self._log_steps or count - self._log_steps > LOG_ROWS:
            fill(self.log, [log_row(s) for s in steps[-LOG_ROWS:][::-1]])
        elif count > self._log_steps:
            self.log.setUpdatesEnabled(False)
            for s in steps[self._log_steps:]:
                self.log.insertRow(0)
                set_row(self.log, 0, log_row(s))
            if self.log.rowCount() > LOG_ROWS:
                self.log.setRowCount(LOG_ROWS)
            self.log.setUpdatesEnabled(True)
        self._log_steps = count

    # ---- placement
    def showEvent(self, event):  # pylint: disable=invalid-name
        super().showEvent(event)
        handle = self.windowHandle()
        if handle is not None and not self._fitted:
            self._fitted = True
            handle.screenChanged.connect(self.fit)
            self.fit(handle.screen())

    def fit(self, screen=None):
        """The picture's scale and the panels' place for the screen the window is on (the compositor chooses it on
        Wayland): beside the game at the asked scale if that fits, else under it (a portrait screen), else a smaller
        scale.  A window larger than its screen gets squeezed, its panels drawn over the picture: each frame would
        then repaint them too."""
        if screen is None:
            return
        room = screen.availableGeometry()
        width, height = room.width() - FIT_MARGIN[0], room.height() - FIT_MARGIN[1]
        chosen = (1, False)
        for scale in range(self.asked_scale, 0, -1):
            game_w, game_h = FRAME_W * scale, (FRAME_H + STATUS_H) * scale + HELP_H
            if game_w + PANEL_W <= width and max(game_h, PANEL_MIN_H) <= height:
                chosen = (scale, False)
                break
            if max(game_w, PANEL_W) <= width and game_h + PANEL_MIN_H <= height:
                chosen = (scale, True)
                break
        scale, under = chosen
        self.game.set_scale(scale)
        self.help_label.setFixedWidth(self.game.width())
        self.help_label.setFixedHeight(self.help_label.heightForWidth(self.game.width()))
        spacing = self.left_box.layout().spacing()
        self.left_box.setFixedSize(self.game.width(), self.game.height() + spacing + self.help_label.height())
        self.panel.setFixedWidth(max(self.game.width(), PANEL_W) if under else PANEL_W)
        self.panel.setMinimumHeight(PANEL_MIN_H if under else 0)
        self.body.setDirection(QBoxLayout.Direction.TopToBottom if under else QBoxLayout.Direction.LeftToRight)
        self.adjustSize()

    def place(self):
        from PySide6.QtGui import QGuiApplication  # pylint: disable=import-outside-toplevel
        screens = QGuiApplication.screens()
        if not screens:
            return
        rects = [(s.geometry().x(), s.geometry().y(), s.geometry().width(), s.geometry().height()) for s in screens]
        screen = rects[emu_view.centermost(rects)]
        frame = self.frameGeometry()
        self.move(*emu_view.centred(screen, (frame.width(), frame.height())))


# The pad's window buttons as this window names them (``emu_view.PAD_INPUTS`` maps square, L1, triangle, R1 to
# emu-zelda's save, state, new seed, same seed).
PAD_ALIASES = {'RESET_NEW': 'MARK', 'RESET_SAME': 'LOAD'}


def offscreen_image(window: Window) -> QImage:
    """The window as an image (tests and screenshots, offscreen included)."""
    window.show_picture()
    window.refresh(force=True)
    return window.grab().toImage()

