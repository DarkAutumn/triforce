#!/usr/bin/env python3
"""Film replays of Zelda runs on a grid, as play-zelda.py shows them, into a video file.

    .venv/bin/python create-video.py run.mp4 run.tfreplay                  # one replay, one cell
    .venv/bin/python create-video.py wins.mp4 2x3 runs/wins                # a folder's replays, six at a time
    .venv/bin/python create-video.py best.mp4 3x3 a.tfreplay b.tfreplay … --sound   # with the middle cell's sound
    .venv/bin/python create-video.py run.mkv run.tfreplay --sound --controller --scale 3
    .venv/bin/python create-video.py run.mkv run.tfreplay --sound --split-audio      # music, effects: two tracks
    .venv/bin/python create-video.py calm.mp4 run.tfreplay --sound --no-heart-beep
    .venv/bin/python create-video.py thinking.mp4 run.tfreplay --thoughts --scale 3

OUT is the video file: H.264 (and AAC sound) in the container its name asks for (.mp4, .mkv, .mov), at the NES's
60.1 frames per second.  It needs ffmpeg on the PATH.

Filming is a job of the machine's queue (``jobs.require_job``): ``triforce job run --agent A --task T --subtask S
--desc '...' --timeout 1h -- .venv/bin/python create-video.py OUT ...``; the replays filmed of the total are its
progress.

GRID is COLUMNSxROWS (default 1x1).  The replays (files, or folders: their top-level *.tfreplay files in name
order) must be at least as many as the cells.  The first ones start in the cells in order, top left first.  A
cell whose replay ended shows its result for a few seconds, as play-zelda.py does, then plays the next replay not
yet shown; when none is left it keeps its last picture and result.  The video ends when every replay has played.
A run from console power on is shown from the moment the models take over.  --from FRAME and --frames N film
only input frames FRAME to FRAME+N of each replay (a cut short of a replay's end shows no result).

--sound adds the sound of one cell: the middle one (of 3x3, 5x3, ...), or the top left one when the grid has no
middle (2x4).  That cell has a yellow frame, as the cell heard in play-zelda.py has.  A replay that starts from a
savestate has no sound state to start from, so each voice comes in with its next note.

The sound has two parts, as in play-zelda.py: the music (the songs) and the sound effects (everything else, the
item fanfare and the end-of-level tune among them), and among the effects the low-hearts beep.  --no-music,
--no-sound-effects and --no-heart-beep leave a part out of the one track.  --split-audio writes two audio tracks
instead, the music (track 1, titled "Music", the default) and the sound effects (track 2, "Sound effects"), with
--no-heart-beep the effects without the beep: an editor shows them as two tracks to mix as it likes; a player
plays the default track (the music) until another is chosen.  Both .mkv and .mp4 (.mov) carry the two tracks and
their titles.

--controller draws the controller in the top right of every cell (over -LIFE-), the buttons held on each frame
lit white, and controller 2's under it on a frame that holds one of its buttons (the Up+A trick, a replay's
INPUTS2).

--thoughts draws what each replay says the agent was thinking over the bottom of its cell, as play-zelda.py
--thoughts does (triforce/thoughts.py): the objective and its targets with the rooms they lead to, the actions it
could take (and the rule behind each blocked one), and the network that acted, the action it chose with its
probability and danger estimate, and the next most likely actions.  Only replays recorded since version 2 carry
these; older ones show none.  A larger --scale makes the lines readable.
"""

import argparse
import json
import os
import sys
import time

os.environ['QT_QPA_PLATFORM'] = 'offscreen'     # filming needs no display

# pylint: disable=wrong-import-position
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from triforce import _native, jobs, replay
from triforce.play_grid import Mix
from triforce.play_view import GRID, Window, parse_grid
from triforce.video import SAMPLE_RATE, Encoder, VideoGrid, center_cell, ffmpeg, replay_files

DEFAULT_GRID = '1x1'
DEFAULT_SCALE = 2
PROGRESS_SECONDS = 5.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='create-video.py', description=__doc__.split('\n\n')[0])
    parser.add_argument('out', metavar='OUT', help="the video file to write, e.g. run.mp4 (replaced if it exists)")
    parser.add_argument('what', nargs='+', metavar='GRID | REPLAY',
                        help=f"COLUMNSxROWS of cells (default {DEFAULT_GRID}), and the replays: *{replay.SUFFIX} "
                             "files or folders of them (top level, name order), at least one per cell")
    parser.add_argument('--scale', type=int, default=DEFAULT_SCALE,
                        help=f"integer pixel scale of each cell (default {DEFAULT_SCALE})")
    parser.add_argument('--sound', action='store_true',
                        help="add the sound of the middle cell (the top left one when the grid has no middle); "
                             "that cell gets a yellow frame")
    parser.add_argument('--no-music', dest='music', action='store_false',
                        help="with --sound: leave the music (the songs) out")
    parser.add_argument('--no-sound-effects', dest='effects', action='store_false',
                        help="with --sound: leave the sound effects out (everything but the songs, the item fanfare "
                             "and the end-of-level tune among them)")
    parser.add_argument('--no-heart-beep', dest='heart_beep', action='store_false',
                        help="with --sound: leave the low-hearts beep out")
    parser.add_argument('--split-audio', action='store_true',
                        help="with --sound: two audio tracks, the music and the sound effects, instead of one")
    parser.add_argument('--controller', action='store_true',
                        help="draw the controller in the top right of every cell (over -LIFE-), the buttons held "
                             "on each frame lit white")
    parser.add_argument('--thoughts', action='store_true',
                        help="draw what each replay says the agent was thinking over its cell: the objective and "
                             "targets, the actions it could take, the one chosen with its probability and the "
                             "next most likely (replay version 2 on)")
    parser.add_argument('--states-dir', default=None,
                        help="where replays recorded with --state path find their start states (default the "
                             "states directory)")
    parser.add_argument('--from', dest='first', type=int, default=None, metavar='FRAME',
                        help="film each replay from this input frame (default: where the models take over)")
    parser.add_argument('--frames', type=int, default=None, metavar='N',
                        help="with --from: film N input frames of each replay")
    return parser


def parse_args(argv=None, parser=None) -> argparse.Namespace:
    """The parsed command line, checked: ``grid`` ((columns, rows)), ``replays`` (the files, in order)."""
    parser = parser or build_parser()
    args = parser.parse_args(argv)
    grids = [text for text in args.what if GRID.fullmatch(text)]
    if len(grids) > 1:
        parser.error(f"give at most one grid, got {' '.join(grids)}")
    try:
        args.grid = parse_grid(grids[0] if grids else DEFAULT_GRID)
        args.replays = replay_files(text for text in args.what if not GRID.fullmatch(text))
    except (argparse.ArgumentTypeError, ValueError) as error:
        parser.error(str(error))
    cells = args.grid[0] * args.grid[1]
    if len(args.replays) < cells:
        parser.error(f"a {args.grid[0]}x{args.grid[1]} grid needs at least {cells} replays, got "
                     f"{len(args.replays)}")
    if args.scale < 1:
        parser.error(f"--scale must be at least 1, got {args.scale}")
    if not args.sound and (args.split_audio or not (args.music and args.effects and args.heart_beep)):
        parser.error("--split-audio, --no-music, --no-sound-effects and --no-heart-beep need --sound")
    if args.split_audio and not (args.music and args.effects):
        parser.error("--split-audio makes a music track and an effects track: not with --no-music or "
                     "--no-sound-effects")
    folder = os.path.dirname(os.path.abspath(args.out))
    if not os.path.isdir(folder) or not os.access(folder, os.W_OK):
        parser.error(f"{args.out}: {folder} is not a writable directory")
    return args


def film(window: Window, grid: VideoGrid, encoder: Encoder, progress=None) -> int:
    """Steps ``grid`` to its end, filming ``window`` (its cells, without the title bar) frame by frame.  Returns
    the number of frames.  ``progress(frames)`` is called now and then."""
    widget = window.centralWidget()
    image = QImage(widget.size(), QImage.Format.Format_RGBX8888)
    last = time.monotonic()
    while grid.step():
        window.tick()
        widget.render(image)
        encoder.write(image.constBits(), grid.audio() if encoder.sound else None)
        if progress is not None and time.monotonic() - last >= PROGRESS_SECONDS:
            last = time.monotonic()
            progress(grid.frames)
    return grid.frames


def main(argv=None) -> int:
    parser = build_parser()
    args = parse_args(argv, parser)
    jobs.require_job()
    cols, rows = args.grid
    heard = center_cell(cols, rows) if args.sound else None
    mix = Mix(music=args.music, effects=args.effects, heart_beep=args.heart_beep)
    try:
        ffmpeg()
        span = None if args.first is None else (args.first, args.first + (args.frames or 10 ** 9))
        grid = VideoGrid(cols * rows, args.replays, heard=heard, controller=args.controller,
                         states_dir=args.states_dir, thoughts=args.thoughts, mix=mix, split=args.split_audio,
                         span=span)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = Window(grid, cols, rows, args.scale, sound=args.sound, heard=heard or 0, mix=mix, batch_ms=0)
    window.show()       # offscreen: lays the cells out
    app.processEvents()
    size = window.centralWidget().size()
    encoder = Encoder(args.out, size.width(), size.height(), sound=args.sound, rate=SAMPLE_RATE,
                      split=args.split_audio)
    started = time.monotonic()

    def progress(frames: int) -> None:
        seconds = frames / grid.fps
        print(f"  {int(seconds // 60)}:{seconds % 60:04.1f} filmed, replay {grid.played + 1} of "
              f"{len(args.replays)}", file=sys.stderr, flush=True)
        jobs.progress(grid.played, len(args.replays), 'replays')

    try:
        try:
            frames = film(window, grid, encoder, progress)
        finally:
            encoder.close()
    except (RuntimeError, OSError, _native.ReplayError) as error:
        print(f"create-video.py: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    finally:
        window.close()
    jobs.progress(len(args.replays), len(args.replays), 'replays')
    print(json.dumps({'out': args.out, 'frames': frames, 'seconds': round(frames / grid.fps, 2),
                      'width': size.width() + size.width() % 2, 'height': size.height() + size.height() % 2,
                      'replays': len(args.replays), 'sound': args.sound, 'thoughts': args.thoughts,
                      'mix': mix.text() or 'all', 'split_audio': args.split_audio,
                      'heard': heard, 'took': round(time.monotonic() - started, 1)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
