#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["pyside6-essentials>=6.7", "pygame>=2.6", "numpy>=2", "pyyaml>=6"]
# ///
"""Play a scene of the video (video/scenes/<name>.scene): built whole into memory, picture and narration, then
played at 60 frames a second.

    cd video && uv run view.py introduction
    uv run view.py introduction --scale 0.5 --loop
    uv run view.py path/to/draft.scene --no-voice --no-background-song --no-game-sound
    uv run view.py introduction --screenshot /tmp/intro.png --at 8.1
    uv run view.py full-run --start 36000 --max-frames 7200     # minutes 10 to 12 of the scene

(`uv run` gives it an environment of its own; the checkout's `.venv/bin/python video/view.py ...` works too.)

The scene is read, its canvases made, its narration spoken or read from its recordings (each cue kept on disk under
video/assets/voice/<scene>/ and made again only when the cue changes), and every frame rendered before it plays (from
--start on, --max-frames of them, when given: a long scene watched in parts; the frame numbers stay the scene's).
Saving the scene file builds it again (F5 too): a change to the script alone only redoes the voice. It pauses at the
end.

Keys: space plays and pauses (at the end: from the start), Home or R goes back to the start, Left and Right jump 10
seconds, comma and period step one frame, L loops, F5 builds again.
"""

import argparse
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'py'))
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'

import numpy as np  # noqa: E402
from PySide6.QtCore import QFileSystemWatcher, QRectF, QSignalBlocker, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QShortcut  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QCheckBox, QHBoxLayout, QLabel, QMainWindow, QPushButton, QSlider, QVBoxLayout, QWidget)

import trivideo  # noqa: E402
from trivideo import music, scenes, voice  # noqa: E402

FPS = scenes.FPS
JUMP = 10 * FPS                 # Left / Right
KEEP_FREE = 32 * 2 ** 30        # memory left to everything else on the machine while a scene is in memory
TICK_MS = 4                     # the playing clock's timer
POLL_MS = 50                    # the build thread's progress and result
RELOAD_DELAY_MS = 300           # after the scene file changes (editors write in several steps)


class BuildError(RuntimeError):
    """A scene that parses but can't be built (too big for the memory)."""


@dataclass
class Built:
    key: str
    spec: scenes.Spec
    scene: scenes.Scene
    frames: list
    pcm: bytes | None
    length: int                     # the scene frame play stops at: the picture's (or the narration's) end, or
    #                                 the end of --start and --max-frames
    warnings: list[str] = field(default_factory=list)
    voice_note: str = ''            # why there is no voice
    cue_report: list[str] = field(default_factory=list)
    first: int = 0                  # the scene frame frames[0] is (--start)


def mem_available() -> int:
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024
    return 0


def clock(frame: int) -> str:
    seconds = frame / FPS
    return f'{int(seconds // 60)}:{seconds % 60:05.2f}'


@dataclass
class Sound:
    """A scene's sound made ready (each cue's snippet, the background song captured, each replay's own sound), before
    it is mixed for a length."""
    cues: list
    paths: list
    song: scenes.BackgroundSong | None
    games: list = field(default_factory=list)  # each replay's own sound from the scene's frame 0 (float samples)
    warnings: list[str] = field(default_factory=list)
    voice_note: str = ''
    cue_report: list[str] = field(default_factory=list)

    def mix(self, picture_frames: int) -> tuple[bytes | None, int, list[str]]:
        """(PCM or None, the scene's length in frames, the mix's warnings)."""
        if not self.cues and self.song is None and not self.games:
            return None, picture_frames, []
        song, games = self.song, self.games

        def under(n: int):
            out = music.render(song, n) if song is not None else np.zeros(n, dtype=np.float32)
            for game in games:
                out[:min(n, len(game))] += game[:n]
            return out

        return voice.mix(self.cues, self.paths, picture_frames, under)


def prepare_sound(spec: scenes.Spec, with_voice: bool, with_song: bool, with_game: bool, progress) -> Sound:
    """The scene's narration (each cue's recording or the stand-in voice), its background song and its replays' own
    sound, made or read from disk."""
    made = Sound([], [], spec.background_song if with_song else None)
    cues = spec.cues if with_voice else []
    if cues:
        directory = voice.voice_dir(spec.name)
        before = {p.name for p in directory.iterdir()} if directory.is_dir() else set()
        progress(f'speaking {len(cues)} cues')
        try:
            made.paths, made.warnings = voice.speak(spec.name, cues,
                                                    progress=lambda done, of: progress(f'speaking {done} of {of}'))
            made.cues = cues
            for cue, p in zip(cues, made.paths):
                used = bool(cue.file) and (voice.VIDEO_DIR / cue.file).is_file()
                status = 'file' if used else 'cached' if p.name in before else 'spoken'
                made.cue_report.append(f'cue {cue.stamp} (line {cue.line}): {voice.duration_of(p):.2f} s, {status}')
        except voice.VoiceError as error:
            made.voice_note = f'no voice: {str(error).splitlines()[0]}'
            made.warnings.append(str(error))
    if made.song is not None:
        song = made.song.song
        progress(f'capturing the {song} song' if not music.capture_path(song).is_file() else '')
        music.capture(song)
        made.cue_report.append(f'background song: {song}, volume {made.song.volume}, '
                               f'{"looping" if made.song.loop else "once"}')
    for items in spec.canvases.values() if with_game else []:
        for item in (i for i in items if i.sound is not None):
            progress(f'the sound of {Path(item.replay).stem}')
            made.games.append(scenes.game_sound(spec.path, item))
            s = item.sound
            parts = [name for name, on in (('music', s.music), ('effects', s.effects),
                                           ('low-health beep', s.low_health_beep)) if on]
            made.cue_report.append(f'game sound of {Path(item.replay).stem}: {", ".join(parts) or "nothing"}, '
                                   f'volume {s.volume}')
    progress('')
    return made


def build(path: Path, scale: float, with_voice: bool, with_song: bool, with_game: bool, previous: Built | None,
          progress, cancelled, first: int = 0, end: int | None = None) -> Built | None:
    """The scene at `path` built: its frames from `first` up to `end`, not included (to its end without one;
    those of `previous` when the picture and the range are the same) and, at the same time in a thread of its own, its
    sound. None when cancelled."""
    spec = scenes.parse(path.read_text(encoding='utf-8'), path.stem, str(path))
    notes = {'picture': '', 'sound': ''}

    def note(kind):
        def say(text: str):
            notes[kind] = text
            line = ' · '.join(t for t in notes.values() if t)
            progress(line[:1].upper() + line[1:])
        return say

    made: dict = {}

    def make_sound():
        try:
            made['sound'] = prepare_sound(spec, with_voice, with_song, with_game, note('sound'))
        except BaseException as error:  # noqa: BLE001  (raised where the build waits for it)
            made['error'] = error

    sounding = threading.Thread(target=make_sound, daemon=True)
    sounding.start()
    key = f'{scenes.picture_key(spec, scale)}/{first}/{end}'
    reuse = previous is not None and previous.key == key
    if reuse:
        scene, frames = previous.scene, previous.frames
    else:
        note('picture')('reading the scene')
        scene = scenes.build(spec, scale)
        total = len(scene.frames)
        if first >= total:
            raise BuildError(f'--start {first} is past the picture ({total} frames, the last {total - 1})')
        count = (total if end is None else min(total, end)) - first
        need, free = count * scene.width * scene.height * 3, mem_available()
        if need > free - KEEP_FREE:
            raise BuildError(f'{spec.name} needs {need / 1e9:.1f} GB for {count} frames at {scene.width} '
                             f'x {scene.height} and {free / 1e9:.1f} GB is free ({KEEP_FREE / 2 ** 30:.0f} GB kept '
                             f'back); play it smaller with --scale 0.5, or a part with --start and --max-frames')
        say = note('picture')
        # (time, frames done) of the last 30 seconds: the speed now, not since the start.
        seen: list[tuple[float, int]] = []

        def rendering(done: int, total: int):
            now = time.monotonic()
            seen.append((now, done))
            while len(seen) > 2 and now - seen[1][0] >= 30:
                seen.pop(0)
            speed = ''
            if done > seen[0][1] and now > seen[0][0]:
                fps = (done - seen[0][1]) / (now - seen[0][0])
                left = round((total - done) / fps)
                speed = f', {fps:.1f} frames/s, {left // 3600}:{left // 60 % 60:02}:{left % 60:02} left'
            played, of = trivideo.explode_progress()
            exploding = f' (exploding the run: {100 * played // of}%)' if 0 < played < of else ''
            say(f'rendering {done} of {total} frames{speed}{exploding}')

        rendering(0, count)
        frames = scenes.render(scene, first, count, progress=rendering, cancelled=cancelled)
        if len(frames) < count:
            return None
        note('picture')('')
    sounding.join()
    if 'error' in made:
        raise made['error']
    made_sound = made['sound']
    pcm, length, mixed = made_sound.mix(len(scene.frames))
    length = max(length, len(scene.frames))
    if end is not None:
        length = min(length, end)
    return Built(key, spec, scene, frames, pcm, length, made_sound.warnings + mixed, made_sound.voice_note,
                 made_sound.cue_report, first)


def report(built: Built):
    scene = built.scene
    played = built.length - built.first
    lines = [f'{built.spec.name}: {len(scene.frames)} frames ({len(scene.frames) / FPS:.2f} s) at {scene.width} x '
             f'{scene.height}; plays frames {built.first} to {built.length - 1} ({played / FPS:.2f} s, '
             f'{min(played, len(scene.frames) - built.first) * scene.width * scene.height * 3 / 1e9:.1f} GB)']
    ends = [first for first, _ in scene.shots[1:]] + [len(scene.frames)]
    lines += [f'  shot {name}: frame {first}, {end - first} frames' for (first, name), end in zip(scene.shots, ends)]
    lines += [f'  {line}' for line in built.cue_report]
    lines += [f'  warning: {w}' for w in built.warnings]
    print('\n'.join(lines), file=sys.stderr)


class ScreenView(QWidget):
    """The screen: the current frame, fitted and centred on black; a note over it while the scene builds."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 180)
        self.frame: bytes | None = None
        self.size_ = (1920, 1080)
        self.note = ''

    def show_frame(self, frame: bytes | None, size: tuple[int, int]):
        self.frame, self.size_ = frame, size
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('black'))
        w, h = self.size_
        if self.frame is not None:
            scale = min(self.width() / w, self.height() / h)
            target = QRectF((self.width() - w * scale) / 2, (self.height() - h * scale) / 2, w * scale, h * scale)
            image = QImage(self.frame, w, h, w * 3, QImage.Format.Format_RGB888)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, abs(scale - 1) > 1e-9)
            painter.drawImage(target, image)
        if self.note:
            font = QFont(self.font())
            font.setPointSize(16)
            painter.setFont(font)
            box = painter.boundingRect(self.rect(), Qt.AlignmentFlag.AlignCenter, self.note).adjusted(-16, -10, 16, 10)
            painter.fillRect(box, QColor(0, 0, 0, 200))
            painter.setPen(QColor('#e0e0e0'))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, self.note)
        painter.end()


class Player(QMainWindow):
    def __init__(self, path: Path, scale: float, with_voice: bool, with_song: bool, with_game: bool, loop: bool,
                 first: int = 0, end: int | None = None):
        super().__init__()
        self.path, self.scale, self.with_voice = path, scale, with_voice
        self.with_song, self.with_game = with_song, with_game
        self.first, self.end = first, end
        self.built: Built | None = None
        self.frame = first
        self.playing = False
        self.anchor = (time.perf_counter(), first)
        self.generation = 0
        self.progress_text = ''
        self.result = None                      # (generation, Built | None | Exception) from the build thread
        self.resume: tuple[int, bool] | None = None
        self.sound = None
        self.sound_note = ''
        self.mixer = self.init_mixer()

        self.view = ScreenView()
        self.restart_button = self.button('Restart', self.restart)
        self.back_button = self.button('-10 s', lambda: self.seek(self.frame - JUMP))
        self.play_button = self.button('Play', self.toggle_play)
        self.forward_button = self.button('+10 s', lambda: self.seek(self.frame + JUMP))
        self.loop = QCheckBox('Loop')
        self.loop.setChecked(loop)
        self.loop.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.sliderMoved.connect(self.seek)
        self.time_label = QLabel()
        self.time_label.setMinimumWidth(360)
        row = QHBoxLayout()
        for widget in (self.restart_button, self.back_button, self.play_button, self.forward_button, self.loop):
            row.addWidget(widget)
        row.addWidget(self.slider, 1)
        row.addWidget(self.time_label)
        column = QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 6)
        column.addWidget(self.view, 1)
        column.addLayout(row)
        root = QWidget()
        root.setLayout(column)
        self.setCentralWidget(root)
        self.setWindowTitle(f'view: {path.stem}')
        self.resize(1600, 960)

        for keys, slot in (((Qt.Key.Key_Space,), self.toggle_play), ((Qt.Key.Key_Home, Qt.Key.Key_R), self.restart),
                           ((Qt.Key.Key_Left,), lambda: self.seek(self.frame - JUMP)),
                           ((Qt.Key.Key_Right,), lambda: self.seek(self.frame + JUMP)),
                           ((Qt.Key.Key_Comma,), lambda: self.step(-1)), ((Qt.Key.Key_Period,), lambda: self.step(1)),
                           ((Qt.Key.Key_L,), self.loop.toggle), ((Qt.Key.Key_F5,), self.reload)):
            for key in keys:
                QShortcut(QKeySequence(key), self, slot)

        self.ticker = QTimer(self)
        self.ticker.setTimerType(Qt.TimerType.PreciseTimer)
        self.ticker.timeout.connect(self.tick)
        self.ticker.start(TICK_MS)
        self.poller = QTimer(self)
        self.poller.timeout.connect(self.poll)
        self.poller.start(POLL_MS)
        self.watcher = QFileSystemWatcher([str(path)])
        self.watcher.fileChanged.connect(self.file_changed)
        self.reloader = QTimer(self)
        self.reloader.setSingleShot(True)
        self.reloader.timeout.connect(self.reload)
        self.set_controls(False)
        self.reload()

    # --- building ---

    def init_mixer(self) -> bool:
        try:
            import pygame  # noqa: PLC0415
            pygame.mixer.init(frequency=voice.RATE, size=-16, channels=2, buffer=1024)
            self.pygame = pygame
            return True
        except Exception as error:  # noqa: BLE001  (no sound device: the player is silent)
            self.sound_note = f'no sound ({error})'
            return False

    def button(self, text: str, slot) -> QPushButton:
        button = QPushButton(text)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(slot)
        return button

    def set_controls(self, on: bool):
        for widget in (self.restart_button, self.back_button, self.play_button, self.forward_button, self.slider):
            widget.setEnabled(on)

    def file_changed(self, path: str):
        if path not in self.watcher.files() and Path(path).exists():
            self.watcher.addPath(path)  # an editor replaced the file: watch the new one
        self.reloader.start(RELOAD_DELAY_MS)

    def reload(self):
        """Build the scene again in a thread; the last build plays on until the new one is ready."""
        if self.built is not None and self.resume is None:
            self.resume = (self.frame, self.playing)
        self.pause()
        self.generation += 1
        generation, previous = self.generation, self.built
        self.progress_text = 'Reading the scene'
        self.set_controls(False)

        def run():
            def progress(text: str):
                if generation == self.generation:
                    self.progress_text = text

            try:
                result = build(self.path, self.scale, self.with_voice, self.with_song, self.with_game, previous,
                               progress, lambda: generation != self.generation, self.first, self.end)
            except BaseException as error:  # noqa: BLE001  (handed to the window, which says what failed)
                result = error
            if generation == self.generation:
                self.result = (generation, result)

        threading.Thread(target=run, daemon=True).start()

    def poll(self):
        if self.result is None:
            if self.progress_text != self.view.note:
                self.view.note = self.progress_text
                self.view.update()
            return
        generation, result = self.result
        self.result = None
        if generation != self.generation:
            return
        self.progress_text = ''
        self.view.note = ''
        if isinstance(result, BaseException) or result is None:
            message = str(result) if result is not None else 'cancelled'
            print(f'view: {message}', file=sys.stderr)
            self.statusBar().showMessage(message.splitlines()[0])
            if self.built is None:
                self.view.note = self.progress_text = message
            self.view.update()
            self.set_controls(self.built is not None)
            if self.resume is not None and self.built is not None:
                self.seek(self.resume[0])
                if self.resume[1]:
                    self.play()
            self.resume = None
            return
        self.built = result
        report(result)
        self.slider.setRange(result.first, result.length - 1)
        self.set_controls(True)
        notes = [n for n in (result.voice_note, self.sound_note) if n]
        notes += [f'{len(result.warnings)} warning{"s" if len(result.warnings) != 1 else ""} (on stderr)'] \
            if result.warnings and not result.voice_note else []
        self.statusBar().showMessage('   '.join(notes))
        frame, playing = self.resume if self.resume is not None else (result.first, True)
        self.resume = None
        self.seek(min(frame, result.length - 1))
        if playing:
            self.play()

    # --- playing ---

    def show(self):
        super().show()
        self.view.setFocus()

    def last(self) -> int:
        return self.built.length - 1 if self.built is not None else 0

    def show_frame(self):
        built = self.built
        if built is None:
            return
        at = self.frame - built.first
        picture = built.frames[min(at, len(built.frames) - 1)] if built.frames else None
        self.view.show_frame(picture, (built.scene.width, built.scene.height))
        with QSignalBlocker(self.slider):
            self.slider.setValue(self.frame)
        shot = built.scene.shot_at(min(self.frame, len(built.scene.frames) - 1))
        self.time_label.setText(f'{clock(self.frame)} / {clock(built.length)}   frame {self.frame} / {built.length}'
                                f'   {shot}')

    def start_sound(self):
        self.stop_sound()
        if self.mixer and self.built is not None and self.built.pcm:
            start = self.frame * voice.SAMPLES_PER_FRAME * 4
            if start < len(self.built.pcm):
                self.sound = self.pygame.mixer.Sound(buffer=self.built.pcm[start:])
                self.sound.play()

    def stop_sound(self):
        if self.sound is not None:
            self.sound.stop()
            self.sound = None

    def play(self):
        if self.built is None:
            return
        if self.frame >= self.last():
            self.frame = self.first
        self.playing = True
        self.anchor = (time.perf_counter(), self.frame)
        self.play_button.setText('Pause')
        self.start_sound()
        self.show_frame()

    def pause(self):
        self.playing = False
        self.play_button.setText('Play')
        self.stop_sound()

    def toggle_play(self):
        if self.playing:
            self.pause()
        else:
            self.play()

    def seek(self, frame: int):
        if self.built is None:
            return
        self.frame = max(self.first, min(self.last(), int(frame)))
        if self.playing:
            self.anchor = (time.perf_counter(), self.frame)
            self.start_sound()
        self.show_frame()

    def step(self, frames: int):
        self.pause()
        self.seek(self.frame + frames)

    def restart(self):
        self.seek(self.first)

    def tick(self):
        if not self.playing or self.built is None:
            return
        start, first = self.anchor
        frame = first + int((time.perf_counter() - start) * FPS)
        if frame >= self.last():
            if self.loop.isChecked():
                self.frame = self.first
                self.anchor = (time.perf_counter(), self.first)
                self.start_sound()
            else:
                self.frame = self.last()
                self.pause()
            self.show_frame()
            return
        if frame != self.frame:
            self.frame = frame
            self.show_frame()


def screenshot(path: Path, scale: float, with_voice: bool, with_song: bool, out: Path, at: float) -> int:
    spec = scenes.parse(path.read_text(encoding='utf-8'), path.stem, str(path))
    scene = scenes.build(spec, scale)
    frame = max(0, min(len(scene.frames) - 1, round(at * FPS)))
    made = prepare_sound(spec, with_voice, with_song, False, lambda _text: None)
    pcm, length, mixed = made.mix(len(scene.frames))
    report(Built('', spec, scene, [], pcm, length, made.warnings + mixed, made.voice_note, made.cue_report))
    picture = scenes.render(scene, frame, 1)[0]
    image = QImage(picture, scene.width, scene.height, scene.width * 3, QImage.Format.Format_RGB888)
    if not image.save(str(out)):
        print(f'view: could not save {out}', file=sys.stderr)
        return 1
    print(f'view: frame {frame} ({frame / FPS:.2f} s, shot {scene.shot_at(frame)}) saved to {out}', file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument('scene', help='a scene name (video/scenes/NAME.scene) or a .scene file')
    parser.add_argument('--scale', type=float, default=1.0, help='the frames at this share of 1920 x 1080 (0-1]')
    parser.add_argument('--loop', action='store_true', help='play again from the start at the end')
    parser.add_argument('--no-voice', action='store_true', help='no narration (nothing spoken, nothing deleted)')
    parser.add_argument('--no-background-song', action='store_true',
                        help="no background song (the scene's background-song: line left out)")
    parser.add_argument('--no-game-sound', action='store_true',
                        help="no replay's own sound (its sound: lines left out; a screenshot never makes it)")
    parser.add_argument('--screenshot', type=Path, metavar='PATH', help='save one frame as a PNG and exit')
    parser.add_argument('--at', type=float, default=0.0, metavar='SECONDS', help='the frame --screenshot saves')
    parser.add_argument('--start', type=int, default=0, metavar='N',
                        help='render and play from scene frame N (60 a second); the frames before it are not drawn')
    parser.add_argument('--max-frames', type=int, metavar='M',
                        help='render and play M frames from --start (scene frames N to N + M - 1)')
    args = parser.parse_args()
    if not 0 < args.scale <= 1:
        parser.error('--scale is above 0 and at most 1')
    if args.start < 0:
        parser.error('--start is a scene frame, 0 or more')
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames is how many frames to play, 1 or more')
    end = None if args.max_frames is None else args.start + args.max_frames
    try:
        path = scenes.scene_path(args.scene)
        scenes.parse(path.read_text(encoding='utf-8'), path.stem, str(path))
    except scenes.SceneError as error:
        print(error, file=sys.stderr)
        return 2
    app = QApplication(sys.argv[:1])
    if args.screenshot:
        try:
            return screenshot(path, args.scale, not args.no_voice, not args.no_background_song, args.screenshot,
                              args.at)
        except scenes.SceneError as error:
            print(error, file=sys.stderr)
            return 2
    player = Player(path, args.scale, not args.no_voice, not args.no_background_song, not args.no_game_sound,
                    args.loop, args.start, end)
    player.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
