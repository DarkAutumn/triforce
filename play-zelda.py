#!/usr/bin/env python3
"""Watch replays of Zelda runs on a grid: the promoted models' runs as they are simulated, or replay files.

    .venv/bin/python play-zelda.py                     # 4x3 = 12 cells, 2x scale, the best runs simulated so far
    .venv/bin/python play-zelda.py 8x6 --scale 1       # COLUMNSxROWS
    .venv/bin/python play-zelda.py --show died         # start on another queue: best success stuck died random golden
    .venv/bin/python play-zelda.py 2x2 --show golden --power-on    # golden paths from console power on
    .venv/bin/python play-zelda.py --stop-at step:24 --show success   # a "success" is Dungeon 2's triforce
    .venv/bin/python play-zelda.py run.tfreplay        # one replay, on loop
    .venv/bin/python play-zelda.py 2x3 runs/replays    # a folder's replays (top level), six at a time, round and round
    .venv/bin/python play-zelda.py 3x2 --benchmark 30  # print the frame rate on screen, then quit
    .venv/bin/python play-zelda.py run.tfreplay --perf-log perf.jsonl   # log how every frame reaches the screen
    .venv/bin/python play-zelda.py 2x2 --controller    # draw the controller, its held buttons lit, in every cell
    .venv/bin/python play-zelda.py run.tfreplay --thoughts   # what the agent was steered to, could do and chose
    .venv/bin/python play-zelda.py 3x2 --live          # the top left cell is a live game: c turns its clips off
    .venv/bin/python play-zelda.py --clips off         # every simulated run without clips (c turns them back on)

Every cell plays a replay; only a --live cell is a live game.  Without a path the models play the route (--route, the
main route registry.MAIN_ROUTE by default: d3first since 2.0.0.0; --route d2first for the first route)
in the background, --parallel games at once, without a picture and as fast as they run.  Every finished run is a
replay, filed into queues of --capacity (32) runs each:

    best      the best runs seen and not yet watched: a win first, then the furthest along the route, then the
              fewest cheated items, then the most hearts at the end, then the fewest frames.  A cell takes the top one; for each one taken,
              --parallel more runs are simulated and the best of them kept.
    success   runs that finished the route (or reached --stop-at)
    stuck     runs that ran out of steps, stalled (--stall-steps) or left the route too often
    died      runs that died
    random    any run, whatever its ending: a fair sample
    golden    golden paths: games race to the next triforce, the first to stand outside with it is where every
              game starts the next leg, and the winners are stitched into one run to the route's last triforce

The simulations stop when the queues are full and start again when a cell takes a run.  The stuck queue never
keeps them running: it holds the stuck runs that came by, and once they are watched its cells wait.  A queue
that fills slowly does not keep them running for good either: after --patience (64) finished runs in a row that
no queue took, they wait for the next run to be taken (--patience 0: never wait).  Golden paths are only made
while that source was chosen at some point; they stop at one waiting per cell.

Keys: b best, w success (wins), k stuck, d died, r random, g golden: every cell cuts to that source.  n: every
cell goes on to its next replay.  u uncaps the frame rate (as fast as the replays play) or caps it again at the
NES's 60.1 fps; while capped, + and - raise and lower the cap in steps of 10 (60.1 -> 50 -> 40, 60.1 -> 70, ...).
p pauses and resumes the picture (the simulations go on filling their queues).  c turns the run-time clips switch
off and on: for every run simulated from then on (the runs already in the queues keep theirs) and for the live
cell's run from its next decision.  s turns the sound off and on; m the music, e the sound effects and h the
low-hearts beep (the title says which are off).

Menus: the bar at the top has every key's action (each item names its key) and the options without a key.  Show:
the source, the next replay, the live cell on or off.  Playback: pause and the frame-rate cap.  Options: clips,
and the act mode (a few standing choices and the one given with --act).  View: sound, the music, the sound
effects, the low-hearts beep, the controller drawing and the cells' scale.  Changing the act mode or the live
cell starts the simulations again with empty queues: the
runs in them were played the old way.

Clips (round 22): --clips on|off is the switch the simulations start with (default on).  Off masks the CLIP
action and the route takes its plain way through every stretch (Dungeon 4's island: 0x31 W, 0x30, 0x20, 0x21).
The title says where the switch stands ("clips OFF for new runs (c)") and how many runs of each queue were
played without clips; a cell whose run was played without clips says "no clips" at the right of its strip.
Golden paths always play with clips on.

--live: the top left cell is a live game instead of replays: the models play one run after another in it, paced
at the cells' frame rate (u and +/- apply), while they are watched, so c says "rest of the run no clips" from the
next decision on: the route re-plans from where Link stands (on 0x21's island he goes back S into 0x31 and round
by the plain way) and the strip says "no clips from L4 0x31".  Each finished live run is filed into the queues
like a simulated one (and saved with --replays).  The live cell has no sound and no --controller drawing; the
sound starts on the next cell.  n and the source keys leave it playing.

Sound: one cell is heard, the one with the yellow frame (the top left one at first).  Click a cell to hear that
one instead; s turns sound off and on (--no-sound starts with it off).  A cell's sound is made as its frames
are played, so there is sound only at the NES's own frame rate: at any other cap, or uncapped, it is muted.
A replay that starts from a savestate has no sound state to start from, so each voice comes in with its next
note.  The sound is in two parts that switch off apart, at once and without a break in the other: the music
(the songs: overworld, dungeon, level 9, Ganon, Zelda's song, the ending, the title; key m, --no-music) and the
sound effects (everything else, the item fanfare and the end-of-level tune among them; key e,
--no-sound-effects), and among the effects the low-hearts beep on its own switch (key h, --no-heart-beep).
With the effects off the music keeps every voice, also those an effect would have taken over in the game.

The strip under a cell names the run's seed (a replay file: its name), the room, the specialist acting, and any
cheated items the run used.  When a replay ends its result shows for a few seconds, then the cell takes the next
one.  A run from console power on is shown from the moment the models take over.  --controller draws the
controller in the top right of every cell (over -LIFE-), the buttons held on each frame lit white, and controller
2's under it on a frame that holds one of its buttons (the Up+A trick, a replay's INPUTS2).  --thoughts
draws what each replay says the agent was thinking over the bottom of its cell (triforce/thoughts.py): the
objective and its targets with the rooms they lead to, the actions it could take (and the rule behind each
blocked one), and the network that acted, the action it chose with its probability and danger estimate, and the
next most likely actions.  Only replays recorded since version 2 carry these; older ones show none.
The title shows the queues, the runs simulated and how they ended, how fast the cells play ("36 fps of 60.1
max", ∞ when uncapped) and the sound.  --replays DIR also saves every simulated run.

How the models act, for the simulations and the live cell alike: --act MODE for every model
(default registry.PLAY_ACT, which draws every action at random so every run differs; argmax takes each model's
most likely action, a rule such as floor:0.03 draws but never takes an action under 3%, temperature:0.75+relax:16
draws sharpened and from the whole policy once Link stalls: docs/rust-actor.md "Act modes") or --act model (each
model's registered act mode); the Options menu changes it while watching.  A run whose models don't all draw
(argmax, escape) is decided by the game's random numbers alone,
so those are redrawn from the run's seed whenever a start state is loaded (the game start, --from, and each
checkpoint of a golden path); a run from console power on gets them from its idle delay instead: by default the
run's seed in frame rules of 4 frames (the simulations' seeds FIRST_SEED, FIRST_SEED + 1, ... wait 4 x seed frames;
zelda::power_on::run_delay; the live cell's seeds count down, so it plays the frame rules below FIRST_SEED, none of
the simulations'), and with a fixed --delay the menu offers only the modes that draw.
"""

import argparse
import os
import signal
import sys
from typing import Optional

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from triforce import _native, golden, jobunit, registry, replay
from triforce.play_grid import DEFAULT_CAPACITY, DEFAULT_PATIENCE, NES_FPS, QUEUES, SOURCES, Mix, ReplayGrid
from triforce.play_view import GRID, Window, parse_grid
from triforce.runner import STOP_AT_HELP, RunnerError, add_power_on_arguments, parse_stop, power_on_options

DEFAULT_GRID = '4x3'
DEFAULT_SCALE = 2
DEFAULT_PARALLEL = 8
DEFAULT_STALL_STEPS = 300   # actions in a room without damage either way (round 10 §6)
# The Options menu's act modes beside the one given with --act (docs/experiments/round23.md; round 25: the honest
# planner, registry.PLAN_ACT).
MENU_ACTS = (registry.PLAY_ACT, registry.PLAN_ACT, 'sample', 'temperature:0.75+relax:16', 'escape:16', 'argmax',
             registry.MODEL_ACT)


def build_parser() -> argparse.ArgumentParser:
    keys = next(part for part in __doc__.split('\n\n') if part.startswith('Keys:'))
    parser = argparse.ArgumentParser(prog='play-zelda.py', description=__doc__.split('\n\n')[0], epilog=keys)
    parser.add_argument('what', nargs='*', metavar='GRID | PATH',
                        help=f"COLUMNSxROWS of cells (default {DEFAULT_GRID}; 1x1 for one replay file), and/or a "
                             f"replay file (played on loop) or a folder of *{replay.SUFFIX} files (its top level, "
                             "each cell taking the next one, round and round)")
    parser.add_argument('--show', choices=SOURCES, default=None,
                        help="the source the cells start on (default best; keys b w k d r g switch)")
    parser.add_argument('--scale', type=int, default=DEFAULT_SCALE,
                        help=f"integer pixel scale of each cell (default {DEFAULT_SCALE})")
    parser.add_argument('--fps', type=float, default=NES_FPS,
                        help=f"frame-rate cap per cell (default the NES's {NES_FPS}, which 60 also means; "
                             "0 = uncapped; keys u and +/-)")
    parser.add_argument('--benchmark', type=float, default=None, metavar='SECONDS',
                        help="once every cell is playing, measure the on-screen frame rate this long, print it "
                             "and quit")
    parser.add_argument('--perf-log', metavar='FILE', default=None,
                        help="write how the heard cell's frames reach the screen to FILE, to find stutters (off by "
                             "default): JSON lines, one per frame shown (when its paint began, how long the frame "
                             "before was up, frames played since it: 2 or more means some were never shown, the "
                             "window's ticks, the copy, the wait for the paint, the paint and the window's whole "
                             "repaint, the emulator's step and render of the frame and the sound queued after it, "
                             "Python's garbage collections), and when the window closes a summary (frames shown, "
                             "skipped, doubled, the worst gaps), also on stderr.  triforce/play_view.py PerfLog has "
                             "every field")
    parser.add_argument('--controller', action='store_true',
                        help="draw the controller in the top right of every cell (over -LIFE-), the buttons held "
                             "on each frame lit white")
    parser.add_argument('--thoughts', action='store_true',
                        help="draw what each replay says the agent was thinking over its cell: the objective and "
                             "targets, the actions it could take, the one chosen with its probability and the "
                             "next most likely (replay version 2 on)")
    parser.add_argument('--no-sound', dest='sound', action='store_false',
                        help="start with sound off (key s turns it on; a click on a cell makes it the one heard)")
    parser.add_argument('--no-music', dest='music', action='store_false',
                        help="start with the music off: the songs (key m turns it on)")
    parser.add_argument('--no-sound-effects', dest='effects', action='store_false',
                        help="start with the sound effects off: everything but the songs, the item fanfare and the "
                             "end-of-level tune among them (key e)")
    parser.add_argument('--no-heart-beep', dest='heart_beep', action='store_false',
                        help="start with the low-hearts beep off (key h)")
    sim = parser.add_argument_group('the simulations (not with a PATH)')
    sim.add_argument('--parallel', type=int, default=DEFAULT_PARALLEL, metavar='N',
                     help=f"games simulated at once, and runs tried for each best run taken (default "
                          f"{DEFAULT_PARALLEL})")
    sim.add_argument('--clips', choices=('on', 'off'), default='on',
                     help="the run-time clips switch the runs start with (default on; off: CLIP masked, the plain "
                          "way through every route stretch); key c turns it off and on while watching")
    sim.add_argument('--live', action='store_true',
                     help="the top left cell is a live game: the models play it as it is watched, and key c "
                          "acts on the run in progress from its next decision; its finished runs join the queues")
    sim.add_argument('--capacity', type=int, default=DEFAULT_CAPACITY, metavar='N',
                     help=f"runs each queue holds (default {DEFAULT_CAPACITY})")
    sim.add_argument('--patience', type=int, default=DEFAULT_PATIENCE, metavar='N',
                     help="finished runs in a row that no queue took before the simulations wait for a run to be "
                          f"taken (default {DEFAULT_PATIENCE}; 0: they run until every queue is full)")
    sim.add_argument('--first-seed', type=int, default=0, help="the first simulated run's seed (default 0)")
    sim.add_argument('--models-dir', default=None,
                     help="models root (default $TRIFORCE_TEAM's or $TRIFORCE_MODELS_DIR, this checkout's models/ "
                          "while it has one, else the store's current team)")
    sim.add_argument('--act', type=registry.act_argument(), default=registry.PLAY_ACT,
                     help=f"the {registry.ACT_HELP} of every model (default {registry.PLAY_ACT}: runs differ), or "
                          "model: each model's registered act mode.  Runs that don't draw every action differ by "
                          "the game's random numbers, redrawn from each run's seed when its start state (or a "
                          "golden path's checkpoint) is loaded")
    sim.add_argument('--route', default=registry.MAIN_ROUTE,
                     help=f"the route the models play (default {registry.MAIN_ROUTE}, registry.MAIN_ROUTE: the main "
                          "route; d2first or d3first), by its promoted runs (a family's promoted.<route> over its "
                          "promoted)")
    sim.add_argument('--from', dest='start_from', metavar='STATE',
                     help="start every run from this savestate instead of the game start, e.g. 2_7ds_0 (a bare name "
                          "is the route's: --route d3first --from 3_7cs_0 is d3first_3_7cs_0)")
    add_power_on_arguments(sim)
    sim.add_argument('--stop-at', metavar='ROOM|step:N', help=STOP_AT_HELP + " (golden paths play the whole route)")
    sim.add_argument('--stall-steps', type=int, default=DEFAULT_STALL_STEPS, metavar='N',
                     help="a run 2N actions into a room without damage dealt or taken ends STUCK "
                          f"(default {DEFAULT_STALL_STEPS}, 0 = off)")
    sim.add_argument('--attempts', type=int, default=golden.DEFAULT_ATTEMPTS, metavar='A',
                     help=f"golden paths: runs tried per leg before the path is given up (default "
                          f"{golden.DEFAULT_ATTEMPTS})")
    replay.add_arguments(sim, default_state='embed')
    return parser


def parse_args(argv=None, parser: Optional[argparse.ArgumentParser] = None) -> argparse.Namespace:
    """The parsed command line, checked: ``grid`` ((columns, rows)), ``path`` (a replay file or folder, or None),
    ``show`` (a source; None with a path), ``power_on`` (``Route.load``'s), ``stop`` ((room, step)), ``streams``
    (a tuple)."""
    # pylint: disable=too-many-branches
    parser = parser or build_parser()
    args = parser.parse_args(argv)
    grids = [text for text in args.what if GRID.fullmatch(text)]
    paths = [text for text in args.what if not GRID.fullmatch(text)]
    if len(grids) > 1 or len(paths) > 1:
        parser.error(f"give at most one grid and one path, got {' '.join(args.what)}")
    args.path = paths[0] if paths else None
    if args.path is not None:
        if not os.path.exists(args.path):
            parser.error(f"{args.path} is not a grid (COLUMNSxROWS), a replay file or a folder of replays")
        if args.show is not None:
            parser.error("--show chooses a queue of simulated runs: not with a replay file or folder")
        if args.live:
            parser.error("--live plays the models: not with a replay file or folder")
    else:
        args.show = args.show or QUEUES[0]
    try:
        default = '1x1' if args.path is not None and os.path.isfile(args.path) else DEFAULT_GRID
        args.grid = parse_grid(grids[0] if grids else default)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    if args.scale < 1:
        parser.error(f"--scale must be at least 1, got {args.scale}")
    if args.stall_steps < 0:
        parser.error(f"--stall-steps must be 0 (off) or positive, got {args.stall_steps}")
    for flag, least in (('parallel', 1), ('capacity', 1), ('patience', 0), ('attempts', 1)):
        if getattr(args, flag) < least:
            parser.error(f"--{flag} must be at least {least}, got {getattr(args, flag)}")
    if args.fps == 60:
        args.fps = NES_FPS          # 60 always means the NES's 60.0988
    try:
        args.power_on = power_on_options(args)
        args.streams = replay.parse_streams(args.streams)
        args.stop = parse_stop(args.stop_at)
    except (RunnerError, ValueError) as error:
        parser.error(str(error))
    if (args.act != registry.MODEL_ACT and not registry.draws(args.act) and args.power_on is not None
            and args.power_on['delay'] is not None):
        parser.error(f"--act {args.act} with a fixed --delay can play the same game every time: nothing else is "
                     "random from console power on (leave --delay out: each run's seed is its delay)")
    return args


def menu_acts(act: str, fixed_delay: bool) -> list:
    """The Options menu's act modes as (mode, label): ``MENU_ACTS`` and ``act`` (the one in use).  ``fixed_delay``
    (a run from console power on after a given idle delay): only the modes that draw every action, since nothing
    else is random then."""
    modes = list(dict.fromkeys((*MENU_ACTS, act)))
    if fixed_delay:
        modes = [mode for mode in modes if mode != registry.MODEL_ACT and registry.draws(mode)]
    labels = {registry.PLAY_ACT: f"{registry.PLAY_ACT} (default)", registry.PLAN_ACT: "honest planner (plan:16:1)",
              registry.MODEL_ACT: "each model's own"}
    return [(mode, labels.get(mode, mode)) for mode in modes]


def main(argv=None) -> int:
    parser = build_parser()
    args = parse_args(argv, parser)
    jobunit.stand_out('play-zelda')
    cols, rows = args.grid
    # The models act in Rust; torch only loads them.  One thread: its pool of one per core makes that load take
    # tens of seconds on a machine that is busy training (docs/experiments/backlog.md, Driver).
    import torch  # pylint: disable=import-outside-toplevel
    torch.set_num_threads(1)
    app = QApplication(sys.argv[:1])
    app.setApplicationName('play-zelda')
    # Ctrl-C: quit from the event loop, never from inside a tick (closing the window mid-tick left repaints queued
    # for a destroyed Wayland surface, which segfaults in QtWaylandClient).
    signal.signal(signal.SIGINT, lambda *_: QTimer.singleShot(0, app.quit))
    settings = {'source': args.show, 'fps': args.fps, 'act': args.act, 'clips': args.clips == 'on',
                'live': args.live, 'controller': args.controller, 'thoughts': args.thoughts}

    def make_grid(**changes) -> ReplayGrid:
        """The grid for ``settings`` after ``changes`` (the window's menus: the act mode, the live cell)."""
        settings.update(changes)
        return ReplayGrid(cols * rows, path=args.path, models_dir=args.models_dir, route=args.route,
                          parallel=args.parallel, capacity=args.capacity, patience=args.patience,
                          power_on=args.power_on, start_from=args.start_from, stop_at=args.stop[0],
                          stop_step=args.stop[1], stall_steps=args.stall_steps or None, first_seed=args.first_seed,
                          attempts=args.attempts, replays=args.replays, streams=args.streams, state=args.state,
                          keyframe_frames=args.keyframe_frames, **settings)

    try:
        grid = make_grid()
    except (ValueError, _native.ReplayError) as error:
        parser.error(str(error))
    # A benchmark is a measurement, often run unattended: it stays silent.  A live cell has no sound: the next one
    # is heard.
    try:
        window = Window(grid, cols, rows, args.scale, benchmark=args.benchmark,
                        sound=args.sound and args.benchmark is None, heard=1 if args.live and cols * rows > 1 else 0,
                        mix=Mix(music=args.music, effects=args.effects, heart_beep=args.heart_beep),
                        perf_log=args.perf_log)
    except OSError as error:
        if args.perf_log is None:
            raise
        parser.error(f"--perf-log: {error}")   # its file
    fixed_delay = args.power_on is not None and args.power_on['delay'] is not None
    window.add_menus(remake=None if args.path is not None else make_grid, act=args.act,
                     acts=menu_acts(args.act, fixed_delay), live=args.live)
    app.aboutToQuit.connect(window.shutdown)
    window.start()
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
