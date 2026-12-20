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

Colours are the training GUI's (``C``): good is blue, bad is red, purple between; never red against green.

Inputs (``KEYS_HELP``): the game's buttons as emu-zelda's (keyboard and the PS5 pad through ``emu_view.Pad``), and
the window's: ``PAUSE``, ``SAVE``, ``STATE`` (save), ``LOAD`` (the last state), ``MARK`` (a text typed while paused),
``FASTER``, ``SLOWER``.  Playback (``Recording``) runs the replay's frames instead, with the same panels.
"""

import time
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QKeyEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QHBoxLayout, QHeaderView, QInputDialog, QLabel, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from . import emu_view
from .emu_view import FRAME_H, FRAME_W, MAX_CATCH_UP, NES_FPS, PADS, rate_of, sound_allowed, step_rate
from .reward_play import Mark, Recording, Step, Totals
from .visit_index import HEARTS, health

STATUS_H = 12                            # the status strip, in NES pixels (scaled with the picture)
PANEL_W = 620                            # the panels' width, in screen pixels
LOG_ROWS = 400                           # steps the log keeps (the totals keep every one)
REFRESH = 0.1                            # seconds between two refreshes of the panels while playing

KEY_INPUTS = {**{key: name for key, name in emu_view.KEY_INPUTS.items() if name in PADS[0] or name in PADS[1]},
              Qt.Key.Key_P: 'PAUSE', Qt.Key.Key_S: 'SAVE', Qt.Key.Key_F5: 'STATE', Qt.Key.Key_F9: 'LOAD',
              Qt.Key.Key_M: 'MARK', Qt.Key.Key_Minus: 'SLOWER', Qt.Key.Key_Plus: 'FASTER', Qt.Key.Key_Equal: 'FASTER'}
KEYS_HELP = """Keyboard: arrows, Z = B, X = A, Enter = Start, Shift = Select, 2 = Up+A on controller 2;
  P = pause, M = mark a weird reward here (type a note), S = save the replay and its summary, F5 = save the state,
  F9 = load the last state saved, - and + = 5 frames a second slower / faster.
Controller (PS5): d-pad, cross = B, circle = A, Options = Start, L3 = Select, R3 = Up+A on controller 2;
  Create = pause, triangle = mark, square = save, L1 = save the state, R1 = load the last state.
Closing the window saves the replay first if it holds frames no saved file holds."""


class C:
    """The training GUI's dark palette (``training-gui.py``): colorblind-safe, never red against green; good is blue,
    bad is red, in between purple; activity gold."""
    bg = QColor('#0e1116')
    card = QColor('#161a22')
    border = QColor('#262c38')
    text = QColor('#e7e9ee')
    muted = QColor('#8a93a6')
    faint = QColor('#5b6475')
    accent = QColor('#f2c14e')
    ok = QColor('#3d8bff')
    warn = QColor('#a95cf0')
    bad = QColor('#ff4d5e')


STYLE = f"""
QWidget {{ background: {C.bg.name()}; color: {C.text.name()}; font-size: 12px; }}
QLabel#card {{ background: {C.card.name()}; border: 1px solid {C.border.name()}; border-radius: 6px; padding: 6px; }}
QTableWidget {{ background: {C.card.name()}; gridline-color: {C.border.name()}; border: 1px solid {C.border.name()}; }}
QHeaderView::section {{ background: {C.card.name()}; color: {C.muted.name()}; border: none; padding: 2px; }}
QTabWidget::pane {{ border: 1px solid {C.border.name()}; }}
QTabBar::tab {{ background: {C.card.name()}; color: {C.muted.name()}; padding: 4px 10px; }}
QTabBar::tab:selected {{ color: {C.text.name()}; border-bottom: 2px solid {C.accent.name()}; }}
"""


def value_color(value: float, scale: float = 0.05) -> QColor:
    """Blue for a reward, red for a penalty, purple for one near zero (within ``scale``)."""
    if value > scale:
        return C.ok
    if value < -scale:
        return C.bad
    return C.warn if value else C.muted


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
        f"objective {span(now.get('objective') or '-', C.accent)}",
        f"{span(str(now.get('steps', 0)) + ' steps', C.muted)} &nbsp; "
        f"{span(str(now.get('unscored', 0)) + ' frames unscored', C.muted)} &nbsp; frame {now.get('frame', 0)}",
    ]
    if now.get('problem'):
        lines.append(span('unscored here: ' + now['problem'], C.bad))
    return '<br>'.join(lines)


def step_html(step: Optional[Step]) -> str:
    """The step card: the label, how it was read, the totals paid and as the network."""
    if step is None:
        return span('no step yet', C.muted)
    flags = ', '.join(step.flags)
    head = (f"<b>{esc(step.action)}</b> &nbsp; {step.frames} frames &nbsp; "
            f"{span(flags, C.ok if step.exact else C.warn)}")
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


def table(headers: List[str]) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
    t.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    t.verticalHeader().setDefaultSectionSize(18)
    return t


def fill(t: QTableWidget, rows: List[list]):
    """``rows``: lists of (text, colour or None, right-aligned) cells."""
    t.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, (text, color, right) in enumerate(row):
            t.setItem(r, c, _item(text, color, right))


def term_rows(terms: dict) -> List[list]:
    return [[(name, None, False), (f"{value:+.4f}", value_color(value), True)]
            for name, value in sorted(terms.items(), key=lambda kv: kv[1])]


class GameView(QWidget):
    """The picture, scaled sharp, with its status strip and the pause or DONE overlay."""

    def __init__(self, scale: int):
        super().__init__()
        self.scale = scale
        self.picture = QImage(FRAME_W, FRAME_H, QImage.Format.Format_RGB888)
        self.picture.fill(QColor(0, 0, 0))
        self.status = ''
        self.overlay: Optional[str] = None
        self.setFixedSize(FRAME_W * scale, (FRAME_H + STATUS_H) * scale)

    def set_picture(self, pixels):
        if pixels is not None:
            self.picture = QImage(pixels.tobytes(), FRAME_W, FRAME_H, FRAME_W * 3, QImage.Format.Format_RGB888).copy()

    def paintEvent(self, _event):  # pylint: disable=invalid-name
        s = self.scale
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        picture = QRect(0, 0, FRAME_W * s, FRAME_H * s)
        painter.drawImage(picture, self.picture)
        strip = QRect(0, FRAME_H * s, FRAME_W * s, STATUS_H * s)
        painter.fillRect(strip, C.card)
        painter.setPen(C.text)
        font = QFont()
        font.setPixelSize(max(10, 5 * s))
        painter.setFont(font)
        painter.drawText(strip.adjusted(4 * s, 0, -4 * s, 0), Qt.AlignmentFlag.AlignVCenter, self.status)
        if self.overlay:
            band = QRect(0, picture.center().y() - 14 * s, picture.width(), 28 * s)
            painter.fillRect(band, QColor(0, 0, 0, 180))
            painter.setPen(QColor(255, 255, 255))
            font.setPixelSize(10 * s)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(band, Qt.AlignmentFlag.AlignCenter, self.overlay)
        painter.end()


class Timeline(QWidget):
    """The session's running total (a line, gold) over each step's total (bars: blue up, red down, purple near
    zero), the marks as faint vertical lines; the last ``window`` steps."""

    def __init__(self, window: int = 600):
        super().__init__()
        self.window = window
        self.steps: List[Step] = []
        self.marks: List[Mark] = []
        self.setMinimumHeight(150)

    def set(self, steps: List[Step], marks: List[Mark]):
        self.steps, self.marks = steps, marks
        self.update()

    def paintEvent(self, _event):  # pylint: disable=invalid-name
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(36, 8, -8, -16)
        painter.fillRect(self.rect(), C.card)
        steps = self.steps[-self.window:]
        if not steps:
            painter.setPen(C.muted)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, 'the timeline fills as steps are scored')
            painter.end()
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
        painter.setPen(QPen(C.accent, 2))
        painter.drawPath(path)
        painter.setPen(C.muted)
        painter.drawText(QRectF(0, rect.top() - 6, 34, 14), Qt.AlignmentFlag.AlignRight, f"{top:+.1f}")
        painter.drawText(QRectF(0, rect.bottom() - 8, 34, 14), Qt.AlignmentFlag.AlignRight, f"{bottom:+.1f}")
        painter.drawText(QRectF(rect.left(), rect.bottom() + 2, rect.width(), 14), Qt.AlignmentFlag.AlignLeft,
                         f"running total {running[-1]:+.2f} (gold) and each step's (bars), the last {len(steps)} steps")
        painter.end()


class Window(QWidget):
    """The game and its rewards (module doc).  ``session``: a ``PlaySession`` (play) or a ``Recording``
    (playback).  ``press(name)`` / ``release(name)`` are every input's way in (keys, the pad, tests); ``tick()``
    runs the frames due."""

    def __init__(self, session, scale: int = 3, sound: bool = True, pad: Optional[emu_view.Pad] = None,
                 timer: bool = True):
        super().__init__()
        self.session, self.pad = session, pad
        self.playback = isinstance(session, Recording)
        self.sound = sound and not self.playback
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
        self._shown = None                       # (steps, marks) the tables were last filled for
        self._playback_totals: Optional[Totals] = None
        self._playback_count = 0
        self.setStyleSheet(STYLE)
        self.game = GameView(scale)
        self.now_card = QLabel()
        self.step_card = QLabel()
        for card in (self.now_card, self.step_card):
            card.setObjectName('card')
            card.setTextFormat(Qt.TextFormat.RichText)
            card.setWordWrap(True)
        self.terms = table(['term', 'paid', 'as the network'])
        self.log = table(['frame', 'room', 'step', 'action', 'paid', 'largest terms', 'reading'])
        self.session_terms = table(['term', 'total'])
        self.route_steps = table(['route step', 'total', 'largest terms'])
        self.visits = table(['room', 'visit', 'family', 'total', 'largest terms'])
        self.marks = table(['frame', 'room', 'step', 'after', 'note'])
        tabs = QTabWidget()
        for widget, name in ((self.log, 'Log'), (self.session_terms, 'Session'), (self.route_steps, 'Route steps'),
                             (self.visits, 'Room visits'), (self.marks, 'Marks')):
            tabs.addTab(widget, name)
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
        left = QVBoxLayout()
        left.addWidget(self.game)
        help_label = QLabel(KEYS_HELP if not self.playback else 'P = pause, - and + = the rate')
        help_label.setStyleSheet(f"color: {C.muted.name()}; font-size: 11px;")
        help_label.setWordWrap(True)
        help_label.setFixedWidth(self.game.width())
        left.addWidget(help_label)
        left.addStretch(1)
        layout = QHBoxLayout(self)
        layout.addLayout(left)
        layout.addWidget(panel)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._update_sound()
        self.refresh(force=True)
        if timer:
            self.timer = QTimer(self)
            self.timer.setTimerType(Qt.TimerType.PreciseTimer)
            self.timer.timeout.connect(self.tick)
            self.timer.start(2)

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

    def tick(self, now: Optional[float] = None):
        """Reads the pad, runs the frames due at the rate (at most ``MAX_CATCH_UP``), refreshes the panels."""
        if self.pad is not None:
            for name, down in self.pad.poll():
                if name in PAD_ALIASES:
                    name = PAD_ALIASES[name]
                (self.press if down else self.release)(name)
        if self.paused:
            return
        now = time.perf_counter() if now is None else now
        if self._clock is None:
            self._clock = (now, self.frame)
        due = int((now - self._clock[0]) * self.rate) - (self.frame - self._clock[1]) + 1
        if due > MAX_CATCH_UP:
            self._clock, due = (now, self.frame), 1
        for _ in range(max(0, due)):
            self.run_frame()
        if due > 0:
            self.show_picture()
            self.refresh()

    def show_picture(self):
        """The game's last frame onto the picture."""
        self.game.set_picture(self.session.player.screen() if self.playback else self.session.screen())

    def _update_sound(self):
        if self.playback:
            return
        want = self.sound and not self.paused and sound_allowed(self.rate)
        asked = (want, self.rate / NES_FPS if want else 1.0)
        if asked != self.heard:
            error = self.session.set_sound(*asked)
            if error:
                print(f"no sound: {error}", flush=True)
            self.heard = asked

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
        """The panels from the session (at most every ``REFRESH`` seconds unless ``force``)."""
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
        self.now_card.setText(now_html(now, self.session.hybrid, route))
        self.step_card.setText(step_html(last))
        shown = (len(steps), len(self.session.marks))
        if shown != self._shown:
            # The tables only when a step closed or a mark came: a refill is the costly part.
            self._shown = shown
            self._fill_terms(last)
            self._fill_log(steps)
            totals = self._totals(steps)
            fill(self.session_terms, term_rows(totals.session))
            top = lambda terms: ', '.join(f"{k} {v:+.2f}" for k, v in sorted(terms.items(), key=lambda kv: -abs(kv[1]))[:3])  # noqa: E731
            fill(self.route_steps, [[(k, None, True), (f"{Totals.total(v):+.3f}", value_color(Totals.total(v)), True),
                                     (top(v), None, False)] for k, v in totals.steps.items()])
            fill(self.visits, [[(v['room'], None, False), (v['visit'], None, True), (v['family'], None, False),
                                (f"{Totals.total(v['terms']):+.3f}", value_color(Totals.total(v['terms'])), True),
                                (top(v['terms']), None, False)] for v in totals.visits])
            marks = self.session.marks
            fill(self.marks, [[(m.frame, None, True), (m.room, None, False), (m.route_step, None, True),
                               (m.action, None, False), (m.text, C.accent, False)] for m in marks])
            self.timeline.set(steps, marks)
        state = 'paused' if self.paused else f"{self.rate:.1f} fps"
        if not self.playback and self.session.done:
            self.game.overlay = 'DONE: ' + self.session.done
        else:
            self.game.overlay = 'PAUSED' if self.paused else None
        saved = f"   saved {self.saved.name}" if self.saved else ''
        self.game.status = (f"{now.get('room') or '-'}  step {now.get('route_step')}  {now.get('family') or ''}  "
                            f"hearts {now.get('health', 0):g}/{now.get('max_health', 0):g}  frame {now.get('frame')}  "
                            f"{state}{saved}")
        self.game.update()
        self.setWindowTitle(f"reward-play {route} - {now.get('room') or '-'} - {state}"
                            + (' - playback' if self.playback else ''))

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
        shown = steps[-LOG_ROWS:][::-1]
        rows = []
        for s in shown:
            top = ', '.join(f"{k} {v:+.2f}" for k, v in sorted(s.terms.items(), key=lambda kv: -abs(kv[1]))[:2])
            rows.append([(s.start, None, True), (s.room, None, False), (s.route_step, None, True),
                         (s.action, None, False), (f"{s.total:+.3f}", value_color(s.total), True),
                         (top, None, False), (', '.join(s.flags), C.ok if s.exact else C.muted, False)])
        fill(self.log, rows)

    # ---- placement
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

