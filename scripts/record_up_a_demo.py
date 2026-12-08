"""Record the Up+A demo replay (replay version 7): power on, the item screen, Up+A on controller 2, CONTINUE.

    .venv/bin/python scripts/record_up_a_demo.py OUT.tfreplay

The whole game from console power on (``emu.GameSession``, LINK in slot 1): Link walks up ox77 for 40 frames and
stands 20; START opens the item screen; 45 frames after it is active (SubmenuState $E1 = 8, the overworld's active
state) Up+A is held on controller 2 until GameMode turns 8, the CONTINUE / SAVE / RETRY screen (asm:
Submenu_UpdateActive), and 12 frames more; 60 frames after that screen takes input, START on CONTINUE; once in play
again Link walks left 60 frames.  The replay holds controller 2 in its INPUTS2 section.  It is
``corpus/replays/v7-up-a-continue.tfreplay`` and ``~/zelda/replays/demo/up-a-continue.tfreplay``; re-record it on a
clean tree of a released version (``tests/test_emu_game.py`` checks this script still plays the corpus file's
inputs).  Prints the frames of each step and the verification as JSON.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from triforce import _native, emu  # noqa: E402  pylint: disable=wrong-import-position

SUBMENU_STATE, OW_ACTIVE = 0xE1, 8          # SubmenuState; 8: active in the overworld (asm:Submenu_UpdateOW_JumpTable)


def record() -> tuple:
    """The demo's replay bytes and the frames of its steps (input frames from power on)."""
    game = emu.GameSession(emu.GameSpec())
    live = game.game
    steps = {'hand_over': game.frames}
    for _ in range(40):
        game.step(emu.UP)
    for _ in range(20):
        game.step(0)
    steps['start_pressed'] = game.frames
    game.step(emu.START)
    emu.run_until(live, lambda ram: ram[SUBMENU_STATE] == OW_ACTIVE, 'the item screen active')
    steps['item_screen_active'] = game.frames
    for _ in range(45):
        game.step(0)
    steps['up_a_from'] = game.frames
    while live.state.ram[emu.GAME_MODE] != emu.CONTINUE_MODE:
        if game.frames - steps['up_a_from'] >= 5:
            raise RuntimeError("Up+A on controller 2 did not leave the item screen")
        game.step(0, emu.UP_A)
    for _ in range(12):
        game.step(0, emu.UP_A)
    steps['up_a_until'] = game.frames
    emu.run_until(live, emu.takes_input(emu.CONTINUE_MODE), 'the continue screen taking START')
    for _ in range(60):
        game.step(0)
    steps['continue_pressed'] = game.frames
    game.step(emu.START)
    emu.run_until(live, lambda ram: ram[emu.GAME_MODE] == emu.PLAY_MODE, 'play again')
    steps['play_again'] = game.frames
    for _ in range(60):
        game.step(emu.LEFT)
    steps['frames'] = game.frames
    return game.replay(), steps


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    parser.add_argument('out', type=Path)
    args = parser.parse_args(argv)
    data, steps = record()
    args.out.write_bytes(data)
    print(json.dumps({**steps, 'out': str(args.out), 'verify': _native.replay_verify(data)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
