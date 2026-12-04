#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pyyaml>=6"]
# ///
"""Render scenes of the video (video/scenes/<name>.scene) to movie files, headless: every scene without a name.

    cd video && uv run render.py                          # every scene, into video/movies/
    uv run render.py full-run                             # video/movies/full-run.mp4
    uv run render.py full-run --start 36000 --max-frames 7200       # a part: full-run.36000-43200.mp4
    uv run render.py full-run --range ox77 3x5b#2         # from the start room to D3's 0x5b, entered a second time
    uv run render.py introduction --scale 0.5 --no-voice --encoder x264 --out /tmp/movies

(`uv run` gives it an environment of its own; the checkout's `.venv/bin/python video/render.py ...` works too.)

A scene is written as `view.py` plays it, picture and sound: its narration (the stand-in voice where a cue has no
recording), its background song and each replay's own sound. Frames are rendered by lanes (one a thread; a scene
showing a replay is built again for each, the replay asked for frames forward only) a chunk at a time and handed in
order to ffmpeg, which encodes them as they come (H.264, NVENC on the GPU where it works, else x264; BT.709, 60
frames a second; AAC): memory holds only the chunks in flight (--memory-gb), however long the scene. The movie is
written to a hidden part file beside its name and moved there when it is finished; an interrupted or failed render
leaves nothing behind. Each movie's path is printed on stdout; progress, reports and errors go to stderr.
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'py'))

from trivideo import movie, scenes  # noqa: E402
from trivideo.progress import Rate  # noqa: E402

TERMINAL_EVERY = 0.25           # seconds between progress lines rewritten on a terminal
LOG_EVERY = 30.0                # seconds between progress lines in a log


def clock(seconds: float) -> str:
    """`m:ss` (`h:mm:ss` past an hour)."""
    s = round(seconds)
    return f'{s // 3600}:{s // 60 % 60:02}:{s % 60:02}' if s >= 3600 else f'{s // 60}:{s % 60:02}'


class Progress:
    """The frames written of one scene: a line rewritten on a terminal, else a line now and then."""

    def __init__(self, name: str):
        self.name, self.rate, self.last = name, Rate(), 0.0
        self.terminal = sys.stderr.isatty()
        self.drawn = False

    def __call__(self, done: int, total: int):
        now = time.monotonic()
        speed = self.rate.said(done, total)
        if done < total and now - self.last < (TERMINAL_EVERY if self.terminal else LOG_EVERY):
            return
        self.last = now
        line = f'{self.name}: {done} of {total} frames{speed}'
        if self.terminal:
            sys.stderr.write(f'\r\x1b[K{line}')
            self.drawn = True
        else:
            sys.stderr.write(f'{line}\n')
        sys.stderr.flush()

    def end(self):
        if self.drawn:
            sys.stderr.write('\n')
            self.drawn = False


def render_one(name: str, path: Path, args) -> movie.Movie:
    def note(text: str):
        if text:
            shown.end()
            print(f'render: {name}: {text}', file=sys.stderr, flush=True)

    shown = Progress(name)
    try:
        made = movie.render(path, args.out, scale=args.scale, start=args.start, max_frames=args.max_frames,
                            span=args.range,
                            with_voice=not args.no_voice, with_song=not args.no_background_song,
                            with_game=not args.no_game_sound, encoder=args.encoder, quality=args.quality,
                            jobs=args.jobs, memory_gb=args.memory_gb, note=note, progress=shown)
    finally:
        shown.end()
    lines = [f'  {line}' for line in made.report] + [f'  warning: {w}' for w in made.warnings]
    if lines:
        print('\n'.join(lines), file=sys.stderr)
    size = made.path.stat().st_size
    size_text = f'{size / 1e9:.1f} GB' if size >= 1e9 else f'{size / 1e6:.0f} MB'
    fps = made.frames / made.seconds if made.seconds > 0 else 0.0
    print(f'{name}: {made.frames} frames ({clock(made.frames / scenes.FPS)}) in {clock(made.seconds)}, '
          f'{fps:.1f} frames/s, {made.codec}, {size_text}', file=sys.stderr)
    print(made.path, flush=True)
    return made


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument('scenes', nargs='*', metavar='SCENE',
                        help='a scene name (video/scenes/NAME.scene) or a .scene file; none: every scene')
    parser.add_argument('--out', type=Path, default=movie.MOVIES_DIR, metavar='DIR',
                        help='where the movies go (default video/movies)')
    parser.add_argument('--scale', type=float, default=1.0, help='the frames at this share of 1920 x 1080 (0-1]')
    parser.add_argument('--start', type=int, default=0, metavar='N', help='from scene frame N (60 a second)')
    parser.add_argument('--max-frames', type=int, metavar='M', help='M frames from --start (frames N to N + M - 1)')
    parser.add_argument('--range', nargs=2, metavar=('FROM', 'TO'),
                        help='from moment FROM up to TO (not included): rooms of the run the scene follows '
                             '(ox77 3x5b#2, ox77#2+100), scene frames (5400f), times (1:30.5)')
    parser.add_argument('--no-voice', action='store_true', help='no narration (nothing spoken, nothing deleted)')
    parser.add_argument('--no-background-song', action='store_true',
                        help="no background song (the scene's background-song: line left out)")
    parser.add_argument('--no-game-sound', action='store_true',
                        help="no replay's own sound (its sound: lines left out)")
    parser.add_argument('--encoder', choices=('auto', 'nvenc', 'x264'), default='auto',
                        help='H.264 on the GPU (nvenc), on the CPU (x264), or nvenc where it works (auto)')
    parser.add_argument('--quality', type=int, default=16, metavar='Q',
                        help="NVENC's -cq or x264's -crf, 0-51, lower is better (default 16, near lossless)")
    parser.add_argument('--jobs', type=int, default=min(16, os.cpu_count() or 4), metavar='N',
                        help='lanes rendering side by side (default: the CPUs, at most 16)')
    parser.add_argument('--memory-gb', type=float, default=16.0, metavar='G',
                        help='frames in flight at most, in GB (default 16)')
    args = parser.parse_args()
    if not 0 < args.scale <= 1:
        parser.error('--scale is above 0 and at most 1')
    if args.start < 0:
        parser.error('--start is a scene frame, 0 or more')
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames is how many frames to render, 1 or more')
    if not 0 <= args.quality <= 51:
        parser.error('--quality is 0 to 51')
    if args.jobs < 1:
        parser.error('--jobs is 1 or more')
    if not args.memory_gb > 0:
        parser.error('--memory-gb is above 0')
    names = args.scenes or sorted(p.stem for p in scenes.SCENES_DIR.glob('*.scene'))
    if len(names) > 1 and (args.start or args.max_frames is not None or args.range):
        parser.error('--start, --max-frames and --range take one scene')
    if args.range and (args.start or args.max_frames is not None):
        parser.error('--range takes the place of --start and --max-frames')
    failed = 0
    try:
        for name in names:
            try:
                path = scenes.scene_path(name)
                render_one(path.stem, path, args)
            except (scenes.SceneError, movie.MovieError, ValueError, OSError) as error:
                print(f'render: {name}: {error}', file=sys.stderr, flush=True)
                failed += 1
    except KeyboardInterrupt:
        print('\nrender: interrupted', file=sys.stderr)
        return 130
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
