#!/usr/bin/env python3
"""Look at one of the video's renders or canvases: pan and zoom as in zelda-map.py, animations playing.

    .venv/bin/python video/video-view.py overworld                    # a render
    .venv/bin/python video/video-view.py dungeon5 [--unlit]
    .venv/bin/python video/video-view.py room-1-73
    .venv/bin/python video/video-view.py canvas:overworld             # rooms and their monsters, animated
    .venv/bin/python video/video-view.py canvas:dungeons --focus dungeon5 --dim 0.7 --transparency 0.3
    .venv/bin/python video/video-view.py canvas:dungeon1 --arrival left --spawn-cycle 4

Mouse wheel zooms around the cursor, a left drag pans, the arrow keys pan, + and - zoom around the centre, Home
fits the whole picture, space pauses and plays, . steps one frame while paused, e shows or hides the monsters. The
window's view is a camera, 1920 x 1080 screen pixels by default (the video's frame; --camera WxH, the screen
permitting; the title shows its size): any zoom, resampled by area (sharp zoomed in, averaged zoomed out). The
checkerboard behind the picture is where it is transparent; the status bar names the pixel under the cursor, its
room and the frame.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'py'))

import trivideo  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget  # noqa: E402

FIT_MARGIN = 12         # pixels around the picture when fitted
ZOOM_STEP = 1.15        # per wheel notch or + / -
MAX_SCALE = 32.0        # screen pixels per picture pixel: a picture can be 8192 wide and a tile is 8
PAN_STEP = 0.10         # of the view, per arrow key
DRAG_THRESHOLD = 4      # pixels before a press becomes a drag
CHECKER = 8             # checkerboard square, screen pixels
CHECKER_COLORS = (QColor('#202020'), QColor('#2a2a2a'))
FPS = 60                # frames of the picture's animations a second


class SceneView(QWidget):
    """A scene as a zoomable, pannable picture: a scale (screen px per picture px) and the screen position of the
    picture's top-left corner. Each paint shoots the view through trivideo's camera at the current frame."""

    def __init__(self, scene: trivideo.Scene, on_hover):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(400, 300)
        self.scene = scene
        self.on_hover = on_hover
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

    def fit_scale(self) -> float:
        w, h = self.scene.width, self.scene.height
        return max(1e-3, min((self.width() - 2 * FIT_MARGIN) / w, (self.height() - 2 * FIT_MARGIN) / h))

    def fit(self):
        """Home: the whole picture, centred."""
        self.scale = self.fit_scale()
        self.origin = QPointF((self.width() - self.scene.width * self.scale) / 2,
                              (self.height() - self.scene.height * self.scale) / 2)
        self.fitted = True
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
        if key == Qt.Key.Key_Home:
            self.fit()
        elif key == Qt.Key.Key_Left:
            self.pan(step_x, 0)
        elif key == Qt.Key.Key_Right:
            self.pan(-step_x, 0)
        elif key == Qt.Key.Key_Up:
            self.pan(0, step_y)
        elif key == Qt.Key.Key_Down:
            self.pan(0, -step_y)
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus):
            center = QPointF(self.width() / 2, self.height() / 2)
            self.zoom_at(center, ZOOM_STEP if key != Qt.Key.Key_Minus else 1 / ZOOM_STEP)
        else:
            super().keyPressEvent(event)


class Window(QMainWindow):
    def __init__(self, title: str, canvas: trivideo.Canvas | None, scene: trivideo.Scene):
        super().__init__()
        self.title, self.canvas = title, canvas
        self.view = SceneView(scene, self.show_point)
        self.setCentralWidget(self.view)
        self.statusBar()  # created now, so its height is known when the camera is sized
        self.playing = True
        self.enemies = True
        self.started = time.monotonic()
        self.point: tuple[int, int] | None = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(1000 // FPS)
        self.update_title()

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
        moving = f', loops every {scene.period} frames' if scene.period > 1 else ''
        width, height = self.camera_size()
        self.setWindowTitle(f'video-view: {self.title} ({scene.width} x {scene.height}{moving}); '
                            f'camera {width} x {height}')

    def tick(self):
        """Advance the frame by the clock (60 a second), so a slow paint skips frames instead of slowing time."""
        if self.playing and self.view.scene.period > 1:
            frame = int((time.monotonic() - self.started) * FPS)
            if frame != self.view.frame:
                self.view.frame = frame
                self.view.update()
                self.show_point(self.point)

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Space:
            self.playing = not self.playing
            self.started = time.monotonic() - self.view.frame / FPS
        elif key == Qt.Key.Key_Period and not self.playing:
            self.view.frame += 1
            self.view.update()
        elif key == Qt.Key.Key_E and self.canvas is not None:
            self.enemies = not self.enemies
            self.canvas.enemies(self.enemies)
            self.view.set_scene(self.canvas.scene())
            self.update_title()
        else:
            super().keyPressEvent(event)
        self.show_point(self.point)

    def show_point(self, point: tuple[int, int] | None):
        self.point = point
        text = f'frame {self.view.frame}' + ('' if self.playing else ' (paused)')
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
    parser.add_argument('name', help=f'a render ({", ".join(trivideo.RENDER_NAMES)}, room-<level>-<room hex>) or '
                                     f'canvas:NAME ({", ".join(trivideo.CANVAS_NAMES)})')
    parser.add_argument('--unlit', action='store_true', help='dark dungeon rooms unlit')
    parser.add_argument('--arrival', choices=trivideo.ARRIVALS, default='up',
                        help="canvas: how Link enters each room, which places its monsters (default up)")
    parser.add_argument('--spawn-cycle', type=int, default=0, help='canvas: SpawnCycle before entering, 0-8')
    parser.add_argument('--edge-cell', type=lambda v: int(v, 0), default=0x40,
                        help='canvas: CurEdgeSpawnCell before entering (overworld edge rooms; default 0x40)')
    parser.add_argument('--no-enemies', action='store_true', help='canvas: start with the monsters hidden')
    parser.add_argument('--focus', metavar='ITEM', action='append',
                        help="canvas: an item path to leave as it is (e.g. dungeon5); repeat for more")
    parser.add_argument('--dim', type=float, default=0.0, help='with --focus: dim the other items toward black, 0-1')
    parser.add_argument('--transparency', type=float, default=0.0, help='with --focus: fade the other items, 0-1')
    parser.add_argument('--frame', type=int, default=0, help='the frame to show first (and paused, with --screenshot)')
    parser.add_argument('--camera', default='1920x1080', metavar='WxH',
                        help="the view's size in screen pixels: the camera (default 1920x1080, the video's)")
    parser.add_argument('--screenshot', metavar='PATH', help='save the window after its first paint and exit')
    args = parser.parse_args()
    canvas = None
    try:
        if args.name.startswith('canvas:'):
            canvas = trivideo.canvas(args.name.removeprefix('canvas:'), lit=not args.unlit, arrival=args.arrival,
                                     spawn_cycle=args.spawn_cycle, edge_cell=args.edge_cell)
            if args.no_enemies:
                canvas.enemies(False)
            if args.focus:
                canvas.focus(args.focus, dim=args.dim, transparency=args.transparency)
            scene = canvas.scene()
        elif args.focus:
            parser.error('--focus is for a canvas (canvas:NAME)')
        else:
            scene = trivideo.Scene.of_render(trivideo.render(args.name, lit=not args.unlit))
    except ValueError as e:
        parser.error(str(e))
    app = QApplication(sys.argv)
    window = Window(args.name, canvas, scene)
    window.view.frame = args.frame
    window.started = time.monotonic() - args.frame / FPS
    window.show()
    camera = args.camera.lower().split('x')
    if len(camera) != 2 or not all(c.isdigit() and int(c) > 0 for c in camera):
        parser.error(f'--camera {args.camera} is not WxH')
    window.size_camera(int(camera[0]), int(camera[1]))
    if args.screenshot:
        window.playing = False

        def grab():
            window.grab().save(args.screenshot)
            app.quit()
        QTimer.singleShot(300, grab)
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
