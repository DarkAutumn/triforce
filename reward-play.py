#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pyside6-essentials>=6.7", "pygame>=2.1"]
# ///
"""Play The Legend of Zelda yourself and see what training would pay you for it, step by step and added up, while
the take is recorded (docs/reward-play.md).

    uv run reward-play.py                         # d2first from console power on, as LINK
    uv run reward-play.py --name ZORA             # another name (1-8 of A-Z, 0-9, space)
    uv run reward-play.py --route d3first
    uv run reward-play.py --state ~/triforce-review/played/rp_3x59_frame81234_261219-101502.state
    uv run reward-play.py 3 59 --route d3first    # the route's start state for Dungeon 3's 0x59
    uv run reward-play.py --replay ~/triforce-review/played/rp_d2first_LINK_261219-101502.tfreplay
    .venv/bin/python reward-play.py               # the same from the project's environment

Every step you play is cut where the network's action would end and read as the nearest action of its vocabulary
(MOVE nearest of 4/8/16/32 frames, a quick turn a WAIT, A a SWORD or BEAMS, the opposite way mid-swing a SPLIT, B
the selected item, leaning into a wall a WAIT that way), then scored by 2.0.6.0's own training env: its critic, the
heart price, the split price, the look-ahead's bomb and beam credit and its take-back, the swing-step spoil charge.
On d3first each room's family scores with its specialists/d3first task; on d2first with the family's d2first task
and the d3first rules and reward (a hybrid, said so on the panel).  Beside what you were paid, the panel shows what
the network would be paid for the label played its own way from the same start; "exact" when your inputs were
exactly the action's.  The game is yours: the tool writes nothing into it (training's cheated keys and bombs are
only named where training would grant them).

From power on the name (--name, LINK by default) is registered by inputs alone and you take over on the first
screen, paused: any game button starts it.  The replay, its summary (.summary.json, .md) and your marks go to
~/triforce-review/played/ (--out); marks are also appended to marks.md there.

Keys:
{keys}
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))           # `uv run` runs this in its own environment: the checkout's triforce package

from PySide6.QtWidgets import QApplication  # noqa: E402  pylint: disable=wrong-import-position

try:
    from triforce import emu, emu_view, jobunit, reward_play  # noqa: E402  pylint: disable=wrong-import-position
    from triforce import reward_play_view  # noqa: E402  pylint: disable=wrong-import-position
except ImportError as error:              # the compiled module is not built in this checkout
    sys.exit(f"reward-play: cannot load the project's compiled module ({error}); build it with `triforce job build` "
             f"(new checkout: README \"Getting started\") or run `.venv/bin/python reward-play.py`")

__doc__ = __doc__.replace('{keys}', reward_play_view.KEYS_HELP)  # pylint: disable=redefined-builtin


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='reward-play.py', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('level', nargs='?', type=emu.parse_level,
                        help="0 or o: the overworld; 1-9: a dungeon (with ROOM: the route's start state there)")
    parser.add_argument('room', nargs='?', type=emu.parse_room, help="the room id in hex without 0x (59, 0f)")
    parser.add_argument('--route', default=reward_play.DEFAULT_ROUTE, choices=('d2first', 'd3first'),
                        help=f"the route whose objective steers (default {reward_play.DEFAULT_ROUTE})")
    parser.add_argument('--name', default=emu.DEFAULT_NAME,
                        help=f"the name registered from power on (default {emu.DEFAULT_NAME}): 1-8 of A-Z, 0-9 and "
                             "space")
    parser.add_argument('--second-quest', action='store_true', help="allow a name starting with ZELDA")
    parser.add_argument('--state', type=Path, help="start from this state file (a reward-play savestate keeps its "
                                                   "route step beside it)")
    parser.add_argument('--step', type=int, help="the route step a --state starts on (default: its sidecar's, else "
                                                 "the route's first step in Link's room)")
    parser.add_argument('--seed', type=int, default=0, help="LEVEL ROOM: the start's RNG phase seed (default 0)")
    parser.add_argument('--replay', type=Path, help="play a saved reward-play replay back with its panels")
    parser.add_argument('--no-network', dest='network', action='store_false',
                        help="don't play each step's label the network's way (no 'as the network', no 'exact')")
    parser.add_argument('--no-sound', action='store_true', help="no sound")
    parser.add_argument('--no-music', action='store_true',
                        help="start with the music off, the low-hearts beep too (the sound effects stay); M and H "
                             "switch them")
    parser.add_argument('--scale', type=int, default=3, help="the picture's whole-number scale (default 3)")
    parser.add_argument('--out', type=Path, default=reward_play.PLAYED_DIR,
                        help=f"where replays, summaries, marks and states go (default {reward_play.PLAYED_DIR})")
    return parser


def session_of(parser: argparse.ArgumentParser, args: argparse.Namespace):
    """The session the arguments ask for: a ``Recording`` (--replay) or a started ``PlaySession``."""
    if args.replay is not None:
        if args.level is not None or args.state is not None:
            parser.error("--replay plays a recording back: no LEVEL ROOM or --state with it")
        return reward_play.Recording(args.replay)
    if (args.level is None) != (args.room is None):
        parser.error("give LEVEL and ROOM together (or neither)")
    if args.level is not None and args.state is not None:
        parser.error("LEVEL ROOM or --state, not both")
    try:
        name = reward_play.check_name(args.name, args.second_quest)
    except ValueError as error:
        parser.error(str(error))
    session = reward_play.PlaySession(args.route, args.out, network=args.network)
    if args.state is not None:
        session.start_state(args.state, step=args.step)
    elif args.level is not None:
        spec = emu.Spec(args.level, args.room, route=args.route)
        start = emu.find_start(spec)
        path = Path(reward_play._native.paths()['states_dir']) / f"{start.state}.state"  # pylint: disable=protected-access
        session.start_state(path, step=args.step, randomize=True, seed=args.seed,
                            label=f"{args.route}_{spec.name}_{start.entry}")
    else:
        session.start_power_on(name, args.second_quest)
    return session


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.scale < 1:
        parser.error("--scale is a whole number from 1")
    jobunit.stand_out('reward-play')
    try:
        session = session_of(parser, args)
    except (emu.StartError, ValueError, RuntimeError) as error:
        print(f"reward-play: {error}", file=sys.stderr)
        return 2
    app = QApplication.instance() or QApplication(sys.argv[:1])
    niceness = os.nice(0)
    if niceness > 0:
        # The game must not wait behind other work (a frame late is a frame seen late).
        print(f"reward-play: running at nice {niceness}, behind normal-priority work: start it from a terminal at "
              f"normal priority for even frames", file=sys.stderr, flush=True)
    pad = emu_view.Pad()
    print(f"controller: {pad.name}" if pad.name else f"{pad.reason}", flush=True)
    print(reward_play_view.KEYS_HELP, flush=True)
    window = reward_play_view.Window(session, scale=args.scale, sound=not args.no_sound, pad=pad,
                                     music=not args.no_music)
    window.show()
    window.place()
    window.activateWindow()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
