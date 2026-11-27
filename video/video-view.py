#!/usr/bin/env python3
"""Look at one of the video's renders: pan and zoom as in zelda-map.py.

    .venv/bin/python video/video-view.py overworld
    .venv/bin/python video/video-view.py dungeons [--unlit]

Mouse wheel zooms around the cursor, a left drag pans, the arrow keys pan, + and - zoom around the centre, Home
fits the whole render. The checkerboard behind the render is where it is transparent; the status bar names the
render pixel under the cursor and its room.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'py'))

import trivideo  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget  # noqa: E402

FIT_MARGIN = 12         # pixels around the render when fitted
ZOOM_STEP = 1.15        # per wheel notch or + / -
MAX_SCALE = 32.0        # screen pixels per render pixel: a render can be 8192 wide and a tile is 8
PAN_STEP = 0.10         # of the view, per arrow key
DRAG_THRESHOLD = 4      # pixels before a press becomes a drag
CHECKER = 8             # checkerboard square, screen pixels
CHECKER_COLORS = (QColor('#202020'), QColor('#2a2a2a'))


class RenderView(QWidget):
    """One render as a zoomable, pannable picture: a scale (screen px per render px) and the screen position of the
    render's top-left corner. Only the visible part of the render is drawn, nearest-neighbour."""

    def __init__(self, render: trivideo.Render, on_hover):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(400, 300)
        self.render_ = render
        self._rgba = render.rgba        # QImage borrows the bytes
        image = QImage(self._rgba, render.width, render.height, render.width * 4, QImage.Format.Format_RGBA8888)
        self.pixmap = QPixmap.fromImage(image)
        self.on_hover = on_hover
        self.scale = 1.0
        self.origin = QPointF(0, 0)
        self.fitted = True
        self._press: QPoint | None = None
        self._last = QPointF()
        self._dragging = False

    def fit_scale(self) -> float:
        w, h = self.render_.width, self.render_.height
        return max(1e-3, min((self.width() - 2 * FIT_MARGIN) / w, (self.height() - 2 * FIT_MARGIN) / h))

    def fit(self):
        """Home: the whole render, centred."""
        self.scale = self.fit_scale()
        self.origin = QPointF((self.width() - self.render_.width * self.scale) / 2,
                              (self.height() - self.render_.height * self.scale) / 2)
        self.fitted = True
        self.update()

    def zoom_at(self, pos: QPointF, factor: float):
        """Zoom by ``factor`` keeping the render point under ``pos`` in place."""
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

    def render_point(self, pos: QPointF) -> tuple[int, int] | None:
        x = int((pos.x() - self.origin.x()) // self.scale)
        y = int((pos.y() - self.origin.y()) // self.scale)
        if 0 <= x < self.render_.width and 0 <= y < self.render_.height:
            return x, y
        return None

    def paintEvent(self, _event):
        painter = QPainter(self)
        for y in range(0, self.height(), CHECKER):
            for x in range(0, self.width(), CHECKER):
                painter.fillRect(x, y, CHECKER, CHECKER, CHECKER_COLORS[(x // CHECKER + y // CHECKER) % 2])
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        # The visible part of the render, widened to whole render pixels.
        left = max(0, int(-self.origin.x() // self.scale))
        top = max(0, int(-self.origin.y() // self.scale))
        right = min(self.render_.width, int((self.width() - self.origin.x()) // self.scale) + 1)
        bottom = min(self.render_.height, int((self.height() - self.origin.y()) // self.scale) + 1)
        if right > left and bottom > top:
            source = QRectF(left, top, right - left, bottom - top)
            target = QRectF(self.origin.x() + left * self.scale, self.origin.y() + top * self.scale,
                            (right - left) * self.scale, (bottom - top) * self.scale)
            painter.drawPixmap(target, self.pixmap, source)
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
        self.on_hover(self.render_point(event.position()))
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
    def __init__(self, render: trivideo.Render):
        super().__init__()
        self.render_ = render
        self.setWindowTitle(f'video-view: {render.name} ({render.width} x {render.height})')
        self.view = RenderView(render, self.show_point)
        self.setCentralWidget(self.view)
        self.resize(1600, 900)

    def show_point(self, point: tuple[int, int] | None):
        if point is None:
            self.statusBar().clearMessage()
            return
        x, y = point
        text = f'x {x}  y {y}'
        for level, room, rx, ry in self.render_.rooms:
            if rx <= x < rx + 256 and ry <= y < ry + 176:
                text += f'   L{level} 0x{room:02x}'
                break
        self.statusBar().showMessage(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('render', choices=trivideo.RENDER_NAMES)
    parser.add_argument('--unlit', action='store_true', help='dark dungeon rooms unlit (dungeons only)')
    parser.add_argument('--screenshot', metavar='PATH', help='save the window after its first paint and exit')
    args = parser.parse_args()
    app = QApplication(sys.argv)
    window = Window(trivideo.render(args.render, lit=not args.unlit))
    window.show()
    if args.screenshot:
        def grab():
            window.grab().save(args.screenshot)
            app.quit()
        QTimer.singleShot(300, grab)
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
