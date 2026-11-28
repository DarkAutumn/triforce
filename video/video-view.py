#!/usr/bin/env python3
"""The video's viewer: the world (the overworld and the dungeons, their monsters on layers of their own) with a
replay played over it, or one render or canvas alone. Pan and zoom as in zelda-map.py, everything moving at the
chosen frames a second.

    .venv/bin/python video/video-view.py                              # the world, the golden replay as an overlay
    .venv/bin/python video/video-view.py --replay RUN.tfreplay --mode as-played --skip-menus
    .venv/bin/python video/video-view.py --no-dungeons --no-overworld-enemies --replay-enemies --clouds
    .venv/bin/python video/video-view.py overworld                    # one render
    .venv/bin/python video/video-view.py room-1-73 [--unlit]
    .venv/bin/python video/video-view.py canvas:dungeon1 --arrival left --spawn-cycle 4
    .venv/bin/python video/video-view.py canvas:dungeons --focus dungeon5 --dim 0.7 --transparency 0.3

A replay is drawn one of two ways. As played: the whole screen, status bar and all, what play-zelda.py shows, set
beside the overworld four times its size. Overlay: only the play area, in the world where its room is: over the
overworld or the dungeons the room is replaced by the game being played, and a room scroll slides it to the next
room as the screen does; it never shows the menuing. Either can leave the menuing and the room scrolls out of its
timeline.

The monsters come two ways, each a layer of its own over the maps: every room's monsters where the game places them
for a chosen arrival (the overworld's, the dungeons'), and the monsters the replay meets (Monsters from the replay):
each room the replay visits shows the monsters of its next visit where they really spawned, none while the replay
is in it and none after its last visit; As spawn clouds draws their spawn clouds instead. The first time for a
replay it is read once (some 30 seconds) and kept.

The controls are in the panel on the right and in the menus; the keys: space plays and pauses, . and , step one
frame, r goes back to the start, + and - change the frames a second by 10 (0 back to 60), e shows or hides the
monsters, m the monsters from the replay, c their spawn clouds, f follows the game with the camera (a drag stops
it), g zooms to the game, Home fits the whole picture, the mouse wheel and Page Up / Page Down zoom, a left drag and
the arrow keys pan. The window's view is a camera, 1920 x 1080 screen pixels by default (the video's frame; --camera
WxH, the screen permitting): any zoom, resampled by area. The checkerboard is where nothing is drawn; the status bar
names the pixel under the cursor and its room.
"""

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'py'))

import trivideo  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, QSignalBlocker, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QAction, QActionGroup, QBrush, QColor, QImage, QKeySequence, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QCheckBox, QComboBox, QDockWidget, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QVBoxLayout, QWidget)

FIT_MARGIN = 12         # pixels around the picture when fitted
ZOOM_STEP = 1.15        # per wheel notch or Page Up / Page Down
MAX_SCALE = 32.0        # screen pixels per picture pixel: a picture can be 8192 wide and a tile is 8
PAN_STEP = 0.10         # of the view, per arrow key
DRAG_THRESHOLD = 4      # pixels before a press becomes a drag
CHECKER = 8             # checkerboard square, screen pixels
CHECKER_COLORS = (QColor('#202020'), QColor('#2a2a2a'))
FPS = 60                # the video's frames a second
FPS_STEP = 10           # + and -, as in play-zelda.py
FPS_RANGE = (10, 600)
GOLDEN = Path(__file__).resolve().parent.parent / 'corpus' / 'replays' / 'golden-d3first-51-networks.tfreplay'
AS_PLAYED_SCALE = 4     # the as-played screen in the world: 1024 x 960 ...
AS_PLAYED_AT = (16 * 256 + 512, 224)  # ... right of the overworld, above the dungeons
BACKGROUNDS = ('overworld', 'dungeons')  # the maps behind, each on or off (in the first quest they never overlap)
BACKGROUND_LABELS = {'overworld': 'Overworld', 'dungeons': 'Dungeons'}
MODES = ('off', 'as-played', 'overlay')
MODE_LABELS = {'off': 'Off', 'as-played': 'As played', 'overlay': 'Overlay'}


class SceneView(QWidget):
    """A scene as a zoomable, pannable picture: a scale (screen px per picture px) and the screen position of the
    picture's top-left corner. Each paint shoots the view through trivideo's camera at the current frame."""

    def __init__(self, scene: trivideo.Scene, on_hover, on_moved):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(400, 300)
        self.scene = scene
        self.on_hover = on_hover
        self.on_moved = on_moved  # the user moved the camera
        self.frame = 0
        self.scale = 1.0
        self.origin = QPointF(0, 0)
        self.fitted = True
        self._press: QPoint | None = None
        self._last = QPointF()
        self._dragging = False
        tile = QPixmap(2 * CHECKER, 2 * CHECKER)
        tile.fill(CHECKER_COLORS[0])
        tiler = QPainter(tile)
        tiler.fillRect(CHECKER, 0, CHECKER, CHECKER, CHECKER_COLORS[1])
        tiler.fillRect(0, CHECKER, CHECKER, CHECKER, CHECKER_COLORS[1])
        tiler.end()
        self.checker = QBrush(tile)

    def set_scene(self, scene: trivideo.Scene):
        self.scene = scene
        self.update()

    def fit_scale(self, w: float | None = None, h: float | None = None) -> float:
        w, h = w or self.scene.width, h or self.scene.height
        return max(1e-3, min((self.width() - 2 * FIT_MARGIN) / w, (self.height() - 2 * FIT_MARGIN) / h))

    def fit(self):
        """Home: the whole picture, centred."""
        self.scale = self.fit_scale()
        self.origin = QPointF((self.width() - self.scene.width * self.scale) / 2,
                              (self.height() - self.scene.height * self.scale) / 2)
        self.fitted = True
        self.update()

    def frame_rect(self, x: float, y: float, w: float, h: float):
        """Zoom so the picture's rectangle fills the view, centred on it."""
        self.scale = min(MAX_SCALE, self.fit_scale(w, h))
        self.center_on(x + w / 2, y + h / 2)

    def center_on(self, x: float, y: float):
        """Put picture point (x, y) in the middle of the view, the picture on whole screen pixels (so a whole-number
        zoom stays sharp as the camera moves)."""
        ratio = self.devicePixelRatioF()
        self.origin = QPointF(round((self.width() / 2 - x * self.scale) * ratio) / ratio,
                              round((self.height() / 2 - y * self.scale) * ratio) / ratio)
        self.fitted = False
        self.update()

    def zoom_at(self, pos: QPointF, factor: float):
        """Zoom by ``factor`` keeping the picture point under ``pos`` in place."""
        scale = min(MAX_SCALE, max(self.fit_scale() / 2, self.scale * factor))
        if scale == self.scale:
            return
        anchor = (pos - self.origin) / self.scale
        self.origin = pos - anchor * scale
        self.scale = scale
        self.fitted = False
        self.update()

    def pan(self, dx: float, dy: float):
        self.origin += QPointF(dx, dy)
        self.fitted = False
        self.on_moved()
        self.update()

    def picture_point(self, pos: QPointF) -> tuple[int, int] | None:
        x = int((pos.x() - self.origin.x()) // self.scale)
        y = int((pos.y() - self.origin.y()) // self.scale)
        if 0 <= x < self.scene.width and 0 <= y < self.scene.height:
            return x, y
        return None

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.checker)
        ratio = self.devicePixelRatioF()
        width, height = round(self.width() * ratio), round(self.height() * ratio)
        if width > 0 and height > 0:
            rgba = self.scene.shoot(-self.origin.x() / self.scale, -self.origin.y() / self.scale,
                                    self.scale * ratio, width, height, self.frame)
            image = QImage(rgba, width, height, width * 4, QImage.Format.Format_RGBA8888)
            image.setDevicePixelRatio(ratio)
            painter.drawImage(QPointF(0, 0), image)
        painter.end()

    def resizeEvent(self, _event):
        if self.fitted:
            self.fit()

    def wheelEvent(self, event):
        notches = event.angleDelta().y() / 120
        if notches:
            self.zoom_at(event.position(), ZOOM_STEP ** notches)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._press, self._dragging = event.position().toPoint(), False
            self._last = event.position()

    def mouseMoveEvent(self, event):
        self.on_hover(self.picture_point(event.position()))
        if self._press is None:
            return
        if not self._dragging and (event.position().toPoint() - self._press).manhattanLength() >= DRAG_THRESHOLD:
            self._dragging = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        if self._dragging:
            delta = event.position() - self._last
            self._last = event.position()
            self.pan(delta.x(), delta.y())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._press, self._dragging = None, False
            self.unsetCursor()

    def keyPressEvent(self, event):
        step_x, step_y = self.width() * PAN_STEP, self.height() * PAN_STEP
        key = event.key()
        center = QPointF(self.width() / 2, self.height() / 2)
        if key == Qt.Key.Key_Left:
            self.pan(step_x, 0)
        elif key == Qt.Key.Key_Right:
            self.pan(-step_x, 0)
        elif key == Qt.Key.Key_Up:
            self.pan(0, step_y)
        elif key == Qt.Key.Key_Down:
            self.pan(0, -step_y)
        elif key == Qt.Key.Key_PageUp:
            self.zoom_at(center, ZOOM_STEP)
        elif key == Qt.Key.Key_PageDown:
            self.zoom_at(center, 1 / ZOOM_STEP)
        else:
            super().keyPressEvent(event)


def map_with_enemies(name: str, lit: bool, arrival: str, spawn_cycle: int, edge_cell: int) -> trivideo.Canvas:
    """A canvas of the map `name` (item `map`) and, when it has them, its monsters on the layer above (`enemies`)."""
    rooms = trivideo.canvas(name, lit, arrival, spawn_cycle, edge_cell)
    canvas = trivideo.Canvas.empty(name, rooms.width, rooms.height).add('map', rooms)
    if f'{name}-enemies' in trivideo.CANVAS_NAMES:
        canvas.add('enemies', trivideo.canvas(f'{name}-enemies', lit, arrival, spawn_cycle, edge_cell), z=1)
    return canvas


def world_canvas(lit: bool, arrival: str, spawn_cycle: int, edge_cell: int) -> trivideo.Canvas:
    """The world: the overworld and the dungeons where trivideo places them, each map's monsters a layer above.
    `out-of-cave` places only the overworld's monsters (dungeons have no caves); the dungeons' are placed `up`."""
    world = trivideo.Canvas.empty('world', *trivideo.WORLD_SIZE)
    for name, (x, y) in (('overworld', trivideo.WORLD_OVERWORLD), ('dungeons', trivideo.WORLD_DUNGEONS)):
        placed = 'up' if name == 'dungeons' and arrival == 'out-of-cave' else arrival
        world.add(name, trivideo.canvas(name, lit, placed, spawn_cycle, edge_cell), x, y, z=0)
        world.add(f'{name}-enemies', trivideo.canvas(f'{name}-enemies', lit, placed, spawn_cycle, edge_cell),
                  x, y, z=1)
    return world


class Background:
    """Work for the window done in threads, by kind: the newest request of a kind wins (an older one's result is
    dropped), and the window takes the results on its own thread (`take`)."""

    def __init__(self):
        self.jobs: dict[str, int] = {}
        self.done: dict[str, tuple[int, object]] = {}
        self.running: set[str] = set()

    def start(self, kind: str, work, wait: bool = False):
        job = self.jobs[kind] = self.jobs.get(kind, 0) + 1
        self.running.add(kind)

        def run():
            try:
                result = work()
            except BaseException as e:  # a Rust panic too: reported, never a job left running forever
                result = e if isinstance(e, Exception) else RuntimeError(str(e))
            if self.jobs.get(kind) == job:  # an older job finishing late never replaces the newest's result
                self.done[kind] = (job, result)
        if wait:
            run()
        else:
            threading.Thread(target=run, daemon=True).start()

    def cancel(self, kind: str):
        self.jobs[kind] = self.jobs.get(kind, 0) + 1
        self.running.discard(kind)

    def take(self, kind: str):
        """The newest request's result once it is done (a value or the exception), else None."""
        done = self.done.pop(kind, None)
        if done is None or done[0] != self.jobs.get(kind):
            return None
        self.running.discard(kind)
        return done[1]

    def busy(self) -> set[str]:
        return set(self.running)


class Window(QMainWindow):
    """The viewer. `world`: the world canvas with the background, monster and replay controls; else one canvas (with
    an `enemies` item to show or hide) or one render (`canvas` None)."""

    def __init__(self, title: str, canvas: trivideo.Canvas | None, scene: trivideo.Scene, world: bool):
        super().__init__()
        self.title, self.canvas, self.world = title, canvas, world
        self.has_enemies = canvas is not None and (world or any(i['name'] == 'enemies' for i in canvas.items()))
        self.backgrounds = {name: True for name in BACKGROUNDS}  # each map drawn or not
        self.enemies = True
        self.overworld_enemies = True
        self.dungeon_enemies = True
        self.replay_enemies = False  # the monsters the replay meets, from its index
        self.clouds = False  # ... drawn as their spawn clouds
        self.background = Background()  # the replay's monsters and camera path, made in threads
        self.path = None  # the camera's path along Link (trivideo.follow_path), once made
        self.replay_path: Path | None = None
        self.replay: trivideo.Replay | None = None
        self.opened: tuple[Path, trivideo.Replay] | None = None  # the last replay opened and the file it is of
        self.mode = 'off'
        self.skip_menus = False
        self.skip_scrolls = False
        self.follow = True
        self.fps = FPS
        self.playing = True
        self.anchor = (time.monotonic(), 0)  # (clock, frame) the playing clock counts from
        self.point: tuple[int, int] | None = None
        self.view = SceneView(scene, self.show_point, self.camera_moved)
        self.setCentralWidget(self.view)
        self.statusBar()  # created now, so its height is known when the camera is sized
        self.build_actions()
        self.build_menus()
        self.build_panel()
        self.sync()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(4)
        self.poller = QTimer(self)  # what the threads finish: the replay's monsters, the camera path
        self.poller.timeout.connect(self.poll_background)
        self.poller.start(200)

    # --- actions, menus, the panel ---

    def action(self, text: str, slot, shortcut=None, checkable=False) -> QAction:
        action = QAction(text, self)
        if shortcut is not None:
            action.setShortcuts([QKeySequence(s) for s in ([shortcut] if isinstance(shortcut, str) else shortcut)])
        action.setCheckable(checkable)
        action.triggered.connect(slot)
        self.addAction(action)
        return action

    def build_actions(self):
        self.act_open = self.action('&Open replay...', self.open_replay, 'Ctrl+O')
        self.act_quit = self.action('&Quit', self.close, 'Ctrl+Q')
        self.act_background = {}
        for name in BACKGROUNDS:
            act = self.action(BACKGROUND_LABELS[name], lambda on, n=name: self.set_background(n, on), checkable=True)
            self.act_background[name] = act
        self.act_enemies = self.action('&Enemies', lambda on: self.set_enemies(enemies=on), 'E', checkable=True)
        self.act_ow_enemies = self.action('&Overworld enemies', lambda on: self.set_enemies(overworld=on),
                                          checkable=True)
        self.act_dg_enemies = self.action('&Dungeon enemies', lambda on: self.set_enemies(dungeons=on),
                                          checkable=True)
        self.act_replay_enemies = self.action('&Monsters from the replay', lambda on: self.set_replay_enemies(on=on),
                                              'M', checkable=True)
        self.act_clouds = self.action('As spawn &clouds', lambda on: self.set_replay_enemies(clouds=on),
                                      'C', checkable=True)
        self.act_follow = self.action('&Follow the game', self.set_follow, 'F', checkable=True)
        self.act_frame_game = self.action('&Zoom to the game', lambda: self.frame_game(), 'G')
        self.act_fit = self.action('F&it the whole picture', self.fit, 'Home')
        self.mode_group = QActionGroup(self)
        self.act_mode = {}
        for mode in MODES:
            act = self.action(MODE_LABELS[mode], lambda _=False, m=mode: self.set_mode(m), checkable=True)
            self.mode_group.addAction(act)
            self.act_mode[mode] = act
        self.act_skip_menus = self.action('Skip &menuing', lambda on: self.set_skips(menus=on), checkable=True)
        self.act_skip_scrolls = self.action('Skip room &scrolls', lambda on: self.set_skips(scrolls=on),
                                            checkable=True)
        self.act_play = self.action('&Play / pause', self.toggle_play, 'Space')
        self.act_step = self.action('Step &forward', lambda: self.step(1), '.')
        self.act_back = self.action('Step &back', lambda: self.step(-1), ',')
        self.act_restart = self.action('&Restart', self.restart, 'R')
        self.act_faster = self.action('&Faster (+10 fps)', lambda: self.set_fps(self.fps + FPS_STEP), ['+', '='])
        self.act_slower = self.action('&Slower (-10 fps)', lambda: self.set_fps(self.fps - FPS_STEP), '-')
        self.act_normal = self.action('&Normal (60 fps)', lambda: self.set_fps(FPS), '0')

    def build_menus(self):
        bar = self.menuBar()
        file = bar.addMenu('&File')
        if self.world:
            file.addAction(self.act_open)
        file.addAction(self.act_quit)
        view = bar.addMenu('&View')
        if self.world:
            background = view.addMenu('&Background')
            for act in self.act_background.values():
                background.addAction(act)
        if self.has_enemies:
            view.addAction(self.act_enemies)
        if self.world:
            view.addAction(self.act_ow_enemies)
            view.addAction(self.act_dg_enemies)
            view.addAction(self.act_replay_enemies)
            view.addAction(self.act_clouds)
            view.addSeparator()
            view.addAction(self.act_follow)
            view.addAction(self.act_frame_game)
        view.addAction(self.act_fit)
        if self.world:
            replay = bar.addMenu('&Replay')
            mode = replay.addMenu('&Mode')
            for act in self.act_mode.values():
                mode.addAction(act)
            replay.addAction(self.act_skip_menus)
            replay.addAction(self.act_skip_scrolls)
            replay.addSeparator()
        else:
            replay = bar.addMenu('&Play')
        for act in (self.act_play, self.act_step, self.act_back, self.act_restart):
            replay.addAction(act)
        speed = bar.addMenu('&Speed')
        for act in (self.act_faster, self.act_slower, self.act_normal):
            speed.addAction(act)

    def build_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        if self.world:
            box = QGroupBox('Background')
            box_layout = QVBoxLayout(box)
            self.check_background = {}
            for name in BACKGROUNDS:
                check = QCheckBox(BACKGROUND_LABELS[name])
                check.toggled.connect(lambda on, n=name: self.set_background(n, on))
                box_layout.addWidget(check)
                self.check_background[name] = check
            layout.addWidget(box)
        if self.has_enemies:
            box = QGroupBox('Monsters')
            box_layout = QVBoxLayout(box)
            self.check_enemies = QCheckBox('Enemies')
            self.check_enemies.toggled.connect(lambda on: self.set_enemies(enemies=on))
            box_layout.addWidget(self.check_enemies)
            if self.world:
                self.check_ow_enemies = QCheckBox('Overworld enemies')
                self.check_ow_enemies.toggled.connect(lambda on: self.set_enemies(overworld=on))
                self.check_dg_enemies = QCheckBox('Dungeon enemies')
                self.check_dg_enemies.toggled.connect(lambda on: self.set_enemies(dungeons=on))
                box_layout.addWidget(self.check_ow_enemies)
                box_layout.addWidget(self.check_dg_enemies)
                self.check_replay_enemies = QCheckBox('Monsters from the replay')
                self.check_replay_enemies.setToolTip('Each room the replay visits shows the monsters of its next '
                                                     'visit where they spawned; gone after its last visit')
                self.check_replay_enemies.toggled.connect(lambda on: self.set_replay_enemies(on=on))
                self.check_clouds = QCheckBox('As spawn clouds')
                self.check_clouds.toggled.connect(lambda on: self.set_replay_enemies(clouds=on))
                self.label_background = QLabel()
                for widget in (self.check_replay_enemies, self.check_clouds, self.label_background):
                    box_layout.addWidget(widget)
            layout.addWidget(box)
        if self.world:
            box = QGroupBox('Replay')
            box_layout = QVBoxLayout(box)
            self.label_replay = QLabel()
            self.label_replay.setWordWrap(True)
            open_button = QPushButton('Open...')
            open_button.clicked.connect(self.open_replay)
            self.combo_mode = QComboBox()
            for mode in MODES:
                self.combo_mode.addItem(MODE_LABELS[mode], mode)
            self.combo_mode.currentIndexChanged.connect(lambda i: self.set_mode(MODES[i]))
            self.check_skip_menus = QCheckBox('Skip menuing')
            self.check_skip_menus.toggled.connect(lambda on: self.set_skips(menus=on))
            self.check_skip_scrolls = QCheckBox('Skip room scrolls')
            self.check_skip_scrolls.toggled.connect(lambda on: self.set_skips(scrolls=on))
            self.check_follow = QCheckBox('Follow the game')
            self.check_follow.toggled.connect(self.set_follow)
            game_button = QPushButton('Zoom to the game')
            game_button.clicked.connect(lambda: self.frame_game())
            for widget in (self.label_replay, open_button, self.combo_mode, self.check_skip_menus,
                           self.check_skip_scrolls, self.check_follow, game_button):
                box_layout.addWidget(widget)
            layout.addWidget(box)
        box = QGroupBox('Playback')
        box_layout = QVBoxLayout(box)
        row = QHBoxLayout()
        back, self.button_play, forward, restart = (QPushButton(t) for t in ('<', 'Pause', '>', 'Restart'))
        back.clicked.connect(lambda: self.step(-1))
        self.button_play.clicked.connect(self.toggle_play)
        forward.clicked.connect(lambda: self.step(1))
        restart.clicked.connect(self.restart)
        for button in (back, self.button_play, forward, restart):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(button)
        box_layout.addLayout(row)
        row = QHBoxLayout()
        slower, faster = QPushButton('-'), QPushButton('+')
        slower.clicked.connect(lambda: self.set_fps(self.fps - FPS_STEP))
        faster.clicked.connect(lambda: self.set_fps(self.fps + FPS_STEP))
        self.label_fps = QLabel()
        self.label_fps.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for widget in (slower, self.label_fps, faster):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(widget)
        box_layout.addLayout(row)
        self.label_frame = QLabel()
        box_layout.addWidget(self.label_frame)
        layout.addWidget(box)
        layout.addStretch(1)
        for widget in panel.findChildren(QWidget):
            if isinstance(widget, (QCheckBox, QComboBox, QPushButton)):
                widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keys stay with the view and the menus
        dock = QDockWidget('Controls', self)
        dock.setObjectName('controls')
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setWidget(panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    def sync(self):
        """Every menu item and panel widget showing the state, without their signals firing."""
        def check(widget, on):
            with QSignalBlocker(widget):
                widget.setChecked(on)
        if self.world:
            for name in BACKGROUNDS:
                check(self.act_background[name], self.backgrounds[name])
                check(self.check_background[name], self.backgrounds[name])
            for mode in MODES:
                check(self.act_mode[mode], mode == self.mode)
            with QSignalBlocker(self.combo_mode):
                self.combo_mode.setCurrentIndex(MODES.index(self.mode))
            overlay, off = self.mode == 'overlay', self.mode == 'off'
            for widget in (self.act_skip_menus, self.check_skip_menus):
                check(widget, self.skip_menus or overlay)
                widget.setEnabled(not overlay and not off)
            for widget in (self.act_skip_scrolls, self.check_skip_scrolls):
                check(widget, self.skip_scrolls)
                widget.setEnabled(not off)
            for widget in (self.act_follow, self.check_follow):
                check(widget, self.follow)
                widget.setEnabled(not off)
            self.act_frame_game.setEnabled(not off)
            name = self.replay_path.name if self.replay_path else 'none'
            self.label_replay.setText(f'File: {name}')
            check(self.act_ow_enemies, self.overworld_enemies)
            check(self.check_ow_enemies, self.overworld_enemies)
            check(self.act_dg_enemies, self.dungeon_enemies)
            check(self.check_dg_enemies, self.dungeon_enemies)
            for widget in (self.act_ow_enemies, self.check_ow_enemies, self.act_dg_enemies, self.check_dg_enemies):
                widget.setEnabled(self.enemies)
            for widget in (self.act_replay_enemies, self.check_replay_enemies):
                check(widget, self.replay_enemies)
                widget.setEnabled(self.enemies and not off)
            for widget in (self.act_clouds, self.check_clouds):
                check(widget, self.clouds)
                widget.setEnabled(self.enemies and self.replay_enemies and not off)
            self.label_background.setText(self.background_status())
            self.label_background.setVisible(bool(self.label_background.text()))
        if self.has_enemies:
            check(self.act_enemies, self.enemies)
            check(self.check_enemies, self.enemies)
        self.button_play.setText('Pause' if self.playing else 'Play')
        self.label_fps.setText(f'{self.fps} fps')
        self.update_title()
        self.show_point(self.point)

    # --- the canvas and the scene ---

    def rebuild(self):
        """Items shown as the state says, and the scene made again from the canvas."""
        if self.canvas is None:
            return
        if self.world:
            for name in BACKGROUNDS:
                self.canvas.set(name, visible=self.backgrounds[name])
            self.canvas.set('overworld-enemies', visible=self.enemies and self.overworld_enemies)
            self.canvas.set('dungeons-enemies', visible=self.enemies and self.dungeon_enemies)
            if self.has_item('replay-enemies'):
                self.canvas.set('replay-enemies', visible=self.enemies and self.replay_enemies)
        elif self.has_enemies:
            self.canvas.set('enemies', visible=self.enemies)
        self.view.set_scene(self.canvas.scene())
        self.update_title()

    def has_item(self, name: str) -> bool:
        return any(i['name'] == name for i in self.canvas.items())

    def set_background(self, name: str, on: bool):
        self.backgrounds[name] = on
        self.rebuild()
        self.sync()

    def set_enemies(self, enemies=None, overworld=None, dungeons=None):
        self.enemies = self.enemies if enemies is None else enemies
        self.overworld_enemies = self.overworld_enemies if overworld is None else overworld
        self.dungeon_enemies = self.dungeon_enemies if dungeons is None else dungeons
        self.rebuild()
        self.sync()

    # --- the monsters the replay meets ---

    def set_replay_enemies(self, on=None, clouds=None):
        changed = clouds is not None and clouds != self.clouds
        self.replay_enemies = self.replay_enemies if on is None else on
        self.clouds = self.clouds if clouds is None else clouds
        if self.replay_enemies and (changed or not self.has_item('replay-enemies')):
            self.make_replay_enemies()
        else:
            self.rebuild()
        self.sync()

    def make_replay_enemies(self, wait: bool = False):
        """Drop the replay's monsters canvas and, when they are wanted, make it again for the replay as it is now
        (its timeline) in a thread (`wait`: here and now): the first time for a replay its index is made (one pass,
        some 30 seconds)."""
        if self.has_item('replay-enemies'):
            self.canvas.remove('replay-enemies')
            self.rebuild()
        if not self.replay_enemies or self.replay is None:
            self.background.cancel('enemies')
            return
        replay, clouds = self.replay, self.clouds
        self.background.start('enemies', lambda: trivideo.replay_enemies(replay, clouds), wait)
        if wait:
            self.poll_background()

    def make_path(self, wait: bool = False):
        """The camera's path along Link for the replay as it is now (an overlay's), made in a thread (`wait`: here and
        now)."""
        self.path = None
        if self.replay is None or self.mode != 'overlay':
            self.background.cancel('path')
            return
        replay = self.replay
        self.background.start('path', lambda: trivideo.follow_path(replay), wait)
        if wait:
            self.poll_background()

    def poll_background(self):
        """Take what the threads finished (the newest of each kind), or show how far they are."""
        enemies = self.background.take('enemies')
        if enemies is not None:
            if isinstance(enemies, Exception):
                QMessageBox.warning(self, 'video-view', f'monsters from the replay: {enemies}')
                self.replay_enemies = False
            else:
                self.canvas.add('replay-enemies', enemies, z=1)
                self.rebuild()
            self.sync()
        path = self.background.take('path')
        if path is not None:
            if isinstance(path, Exception):
                QMessageBox.warning(self, 'video-view', f'the camera path along Link: {path}')
            else:
                self.path = path
                self.follow_game()
            self.sync()
        if self.world and self.background.busy():
            self.label_background.setText(self.background_status())
            self.label_background.setVisible(True)

    def background_status(self) -> str:
        busy = self.background.busy()
        if not busy:
            return ''
        frame, frames = trivideo.index_progress()
        if frames and frame < frames:
            return f'reading the replay ({100 * frame // frames}%)...'
        return 'placing the monsters...' if 'enemies' in busy else 'tracing Link...'

    def load_replay(self, start: int):
        """The replay item made again for the mode and skips, its frame 0 at replay frame `start` (the replay this
        window last opened from the same file reopened: it seeks at once to where it has played)."""
        if any(i['name'] == 'replay' for i in self.canvas.items()):
            self.canvas.remove('replay')
        self.replay = None
        if self.mode != 'off' and self.replay_path is not None:
            try:
                args = (self.mode, self.skip_menus, self.skip_scrolls, start)
                if self.opened is not None and self.opened[0] == self.replay_path:
                    self.replay = self.opened[1].reopen(*args)
                else:
                    self.replay = trivideo.replay(self.replay_path, *args)
                self.opened = (self.replay_path, self.replay)
            except ValueError as e:
                QMessageBox.warning(self, 'video-view', str(e))
                self.mode = 'off'
            else:
                if self.mode == 'as-played':
                    x, y = AS_PLAYED_AT
                    self.canvas.add('replay', self.replay, x, y, z=2, scale=AS_PLAYED_SCALE)
                else:
                    self.canvas.add('replay', self.replay, z=2)
        self.jump(self.first_frame())
        self.rebuild()
        self.follow_game()
        self.make_replay_enemies()  # on the new replay's own timeline
        self.make_path()

    def first_frame(self) -> int:
        """The replay's first frame that draws something (in an overlay, the first showing a room)."""
        first = self.replay.first_drawn(0) if self.replay is not None else None
        return first or 0

    def replay_frame_now(self) -> int:
        """The replay frame shown now (the start when there is none)."""
        if self.replay is None:
            return 0
        return self.replay.replay_frame(self.view.frame) or self.replay.start

    def set_mode(self, mode: str):
        if mode == self.mode:
            return
        here = self.replay_frame_now()
        self.mode = mode
        self.load_replay(here)
        self.sync()

    def set_skips(self, menus=None, scrolls=None):
        here = self.replay_frame_now()
        self.skip_menus = self.skip_menus if menus is None else menus
        self.skip_scrolls = self.skip_scrolls if scrolls is None else scrolls
        self.load_replay(here)
        self.sync()

    def open_replay(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open a replay', str(self.replay_path or GOLDEN.parent),
                                              'Replays (*.tfreplay);;All files (*)')
        if path:
            self.replay_path = Path(path)
            if self.mode == 'off':
                self.mode = 'overlay'
            self.load_replay(0)
            self.sync()

    # --- the camera ---

    def game_rect(self) -> tuple[float, float, float, float] | None:
        """Where the replay's picture is in the world now."""
        if self.replay is None:
            return None
        pos = self.replay.position(self.view.frame)
        if pos is None:
            return None
        x, y, w, h = pos
        if self.mode == 'as-played':
            ax, ay = AS_PLAYED_AT
            return ax + x * AS_PLAYED_SCALE, ay + y * AS_PLAYED_SCALE, w * AS_PLAYED_SCALE, h * AS_PLAYED_SCALE
        return x, y, w, h

    def follow_game(self):
        """With follow on, centre the camera: on Link along the path (an overlay, once the path is made), else on the
        game's picture."""
        if not self.follow:
            return
        if self.mode == 'overlay' and self.path is not None:
            if (at := self.path.at(self.view.frame)) is not None:
                self.view.center_on(*at)
        elif (rect := self.game_rect()) is not None:
            x, y, w, h = rect
            self.view.center_on(x + w / 2, y + h / 2)

    def frame_game(self, margin: float = 0.0):
        """Zoom so the game's picture fills the view, with `margin` of its own size around it each side."""
        if (rect := self.game_rect()) is not None:
            x, y, w, h = rect
            self.view.frame_rect(x - margin * w, y - margin * h, w * (1 + 2 * margin), h * (1 + 2 * margin))

    def fit(self):
        self.follow = False
        self.view.fit()
        self.sync()

    def set_follow(self, on: bool):
        self.follow = on
        self.follow_game()
        self.sync()

    def camera_moved(self):
        if self.follow:
            self.follow = False
            self.sync()

    # --- time ---

    def moving(self) -> bool:
        scene = self.view.scene
        return scene.live or scene.period > 1

    def jump(self, frame: int):
        """Show `frame`; past the replay's end, stop at its last frame."""
        frame = max(0, frame)
        if self.replay is not None and self.replay.replay_frame(frame) is None:
            # A render has at most a frame for each replay frame from its start; the last is found from there.
            frame = min(frame, self.replay.replay_frames - self.replay.start)
            while frame > 0 and self.replay.replay_frame(frame) is None:
                frame -= 1
            self.playing = False
        self.view.frame = frame
        self.anchor = (time.monotonic(), frame)
        self.follow_game()
        self.view.update()
        self.show_point(self.point)

    def tick(self):
        """Advance the frame by the clock at the chosen frames a second; a slow paint skips frames."""
        if self.playing and self.moving():
            clock, frame = self.anchor
            now = frame + int((time.monotonic() - clock) * self.fps)
            if now != self.view.frame:
                self.view.frame = now
                if self.replay is not None and self.replay.replay_frame(now) is None:
                    self.jump(now)
                    self.sync()
                    return
                self.follow_game()
                self.view.update()
                self.show_point(self.point)

    def toggle_play(self):
        self.playing = not self.playing
        self.anchor = (time.monotonic(), self.view.frame)
        self.sync()

    def step(self, frames: int):
        self.playing = False
        self.jump(self.view.frame + frames)
        self.sync()

    def restart(self):
        if self.replay is not None and self.replay.start != 0:
            self.load_replay(0)
        else:
            self.jump(self.first_frame())
        self.sync()

    def set_fps(self, fps: int):
        self.fps = min(FPS_RANGE[1], max(FPS_RANGE[0], fps))
        self.anchor = (time.monotonic(), self.view.frame)
        self.sync()

    # --- the window ---

    def camera_size(self) -> tuple[int, int]:
        """The view's size in physical pixels: what the camera shoots."""
        ratio = self.view.devicePixelRatioF()
        return round(self.view.width() * ratio), round(self.view.height() * ratio)

    def size_camera(self, width: int, height: int):
        """Resize the window so the view (the camera) is `width` x `height` physical pixels (the screen permitting)."""
        ratio = self.view.devicePixelRatioF()
        self.resize(self.width() - self.view.width() + round(width / ratio),
                    self.height() - self.view.height() + round(height / ratio))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_title()

    def update_title(self):
        scene = self.view.scene
        moving = f', loops every {scene.period} frames' if scene.period > 1 and not scene.live else ''
        width, height = self.camera_size()
        self.setWindowTitle(f'video-view: {self.title} ({scene.width} x {scene.height}{moving}); '
                            f'camera {width} x {height}')

    def show_point(self, point: tuple[int, int] | None):
        self.point = point
        frame = self.view.frame
        text = f'frame {frame}'
        if self.replay is not None:
            replay_frame = self.replay.replay_frame(frame)
            text += f' (replay frame {replay_frame} of {self.replay.replay_frames})'
        self.label_frame.setText(text + ('' if self.playing else ', paused'))
        text += f'   {self.fps} fps' + ('' if self.playing else ' (paused)')
        if point is not None:
            x, y = point
            text += f'   x {x}  y {y}'
            for level, room, rx, ry in self.view.scene.rooms:
                if rx <= x < rx + 256 and ry <= y < ry + 176:
                    text += f'   L{level} 0x{room:02x}'
                    break
        self.statusBar().showMessage(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument('name', nargs='?',
                        help=f'show one render ({", ".join(trivideo.RENDER_NAMES)}, room-<level>-<room hex>) or '
                             f'canvas:NAME ({", ".join(trivideo.CANVAS_NAMES)}) instead of the world')
    parser.add_argument('--replay', type=Path, default=GOLDEN, help='the world: the replay to play (default the '
                                                                     "corpus's golden run, power on to the end)")
    parser.add_argument('--mode', choices=MODES, default='overlay', help='the world: how the replay is drawn')
    parser.add_argument('--skip-menus', action='store_true', help='leave the menuing out of the replay as played')
    parser.add_argument('--skip-scrolls', action='store_true', help='leave the room scrolls out of the replay')
    parser.add_argument('--start', type=int, default=0, help='the replay frame to start at')
    parser.add_argument('--no-overworld', action='store_true', help='the world: no overworld map')
    parser.add_argument('--no-dungeons', action='store_true', help='the world: no dungeons map')
    parser.add_argument('--no-overworld-enemies', action='store_true', help="the world: hide the overworld's monsters")
    parser.add_argument('--no-dungeon-enemies', action='store_true', help="the world: hide the dungeons' monsters")
    parser.add_argument('--replay-enemies', action='store_true',
                        help="the world: the monsters the replay meets, each room's next visit's")
    parser.add_argument('--clouds', action='store_true', help='with --replay-enemies: their spawn clouds')
    parser.add_argument('--no-follow', action='store_true', help="the world: the camera doesn't follow the game")
    parser.add_argument('--fps', type=int, default=FPS, help=f'frames a second (default {FPS})')
    parser.add_argument('--unlit', action='store_true', help='dark dungeon rooms unlit')
    parser.add_argument('--arrival', choices=trivideo.ARRIVALS, default='up',
                        help="how Link enters each room, which places its monsters (default up)")
    parser.add_argument('--spawn-cycle', type=int, default=0, help='SpawnCycle before entering, 0-8')
    parser.add_argument('--edge-cell', type=lambda v: int(v, 0), default=0x40,
                        help='CurEdgeSpawnCell before entering (overworld edge rooms; default 0x40)')
    parser.add_argument('--no-enemies', action='store_true', help='start with the monsters hidden')
    parser.add_argument('--focus', metavar='ITEM', action='append',
                        help="canvas:NAME: an item of the map to leave as it is (e.g. dungeon5); repeat for more")
    parser.add_argument('--dim', type=float, default=0.0, help='with --focus: dim the other items toward black, 0-1')
    parser.add_argument('--transparency', type=float, default=0.0, help='with --focus: fade the other items, 0-1')
    parser.add_argument('--frame', type=int, help="the frame to show first (default the replay's first drawn)")
    parser.add_argument('--zoom', type=float, help='the camera zoom to start with: screen pixels per NES pixel')
    parser.add_argument('--camera', default='1920x1080', metavar='WxH',
                        help="the view's size in screen pixels: the camera (default 1920x1080, the video's)")
    parser.add_argument('--screenshot', metavar='PATH', help='save the window after its first paint and exit')
    args = parser.parse_args()
    camera = args.camera.lower().split('x')
    if len(camera) != 2 or not all(c.isdigit() and int(c) > 0 for c in camera):
        parser.error(f'--camera {args.camera} is not WxH')
    spawn = (args.arrival, args.spawn_cycle, args.edge_cell)
    canvas, world = None, args.name is None
    try:
        if world:
            canvas = world_canvas(not args.unlit, *spawn)
            scene = canvas.scene()
        elif args.name.startswith('canvas:'):
            name = args.name.removeprefix('canvas:')
            canvas = map_with_enemies(name, not args.unlit, *spawn)
            if args.focus:
                enemies = {i['name'] for i in canvas.items('enemies')} if len(canvas.items()) > 1 else set()
                paths = [f'map/{p}' for p in args.focus]
                paths += [f'enemies/{e}' for p in args.focus for e in (p, f'{p}-enemies') if e in enemies]
                canvas.focus(paths, dim=args.dim, transparency=args.transparency)
            scene = canvas.scene()
        elif args.focus:
            parser.error('--focus is for a canvas (canvas:NAME)')
        else:
            scene = trivideo.Scene.of_render(trivideo.render(args.name, lit=not args.unlit))
    except ValueError as e:
        parser.error(str(e))
    app = QApplication(sys.argv)
    window = Window(args.name or 'the world', canvas, scene, world)
    window.fps = min(FPS_RANGE[1], max(FPS_RANGE[0], args.fps))
    window.enemies = not args.no_enemies
    if world:
        window.backgrounds = {'overworld': not args.no_overworld, 'dungeons': not args.no_dungeons}
        window.overworld_enemies = not args.no_overworld_enemies
        window.dungeon_enemies = not args.no_dungeon_enemies
        window.replay_enemies, window.clouds = args.replay_enemies, args.clouds
        window.follow = not args.no_follow
        window.replay_path = args.replay
        window.mode = args.mode
        window.skip_menus, window.skip_scrolls = args.skip_menus, args.skip_scrolls
    window.show()
    window.size_camera(int(camera[0]), int(camera[1]))
    app.processEvents()
    window.view.fit()
    if world:
        window.load_replay(args.start)
    else:
        window.rebuild()
    if args.frame is not None:
        window.jump(args.frame)
    if window.follow and world and window.replay is not None:
        window.frame_game(margin=1.0)  # the room played and its neighbours
    if args.zoom:
        window.view.scale = min(MAX_SCALE, max(1e-3, args.zoom))
        window.view.fitted = False
        window.follow_game()
    window.sync()
    if args.screenshot:
        window.playing = False
        if world and window.replay_enemies:
            window.make_replay_enemies(wait=True)
        if world and window.mode == 'overlay':
            window.make_path(wait=True)
            window.follow_game()
        window.sync()

        def grab():
            window.grab().save(args.screenshot)
            app.quit()
        QTimer.singleShot(500, grab)
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
