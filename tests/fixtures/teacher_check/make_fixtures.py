"""Writes the visits `tests/test_teacher_check.py` scans for stalls waiting on an event: each the start room's visit of
one evaluation episode, cut with `tf replay clip` (it starts from the machine at the visit's first frame).

- gen5-overworld/r1's exit-check replays (`~/zelda/slices/gen5-overworld-reversals/play`, Stage1Run205 Dec 15, the
  clips the owner watched: ox05 E, ox42 S, ox6d N), and its 0x38 W WAIT look replay (`ow-r1-g4/look` of
  `~/git/triforce-gen53/target/s1run205/exit`);
- gen5-walkers/r1's gibdo episodes (`walkers-gzl-r1-g4/new/replays` there, since pruned by that check: the committed
  clip stays): 5x65 E, its W wall bombed open.

    python tests/fixtures/teacher_check/make_fixtures.py        (cuts the cases whose source is still on disk)
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TF = HERE.parents[2] / 'target' / 'release' / 'tf'
PLAY = Path.home() / 'zelda/slices/gen5-overworld-reversals/play'
EXIT = Path.home() / 'git/triforce-gen53/target/s1run205/exit'
# name: (source replay, room, what the visit holds)
CASES = {
    'ox6dN-burn': (PLAY / 'g3/new/replays/ow-moblin-full/00002104-win.tfreplay', '0:6d',
                   "16 reversals, every one while the fire burns the tree"),
    'ox6dN-burn-overshoot': (PLAY / 'g3/new/replays/ow-moblin-half/00002106-win.tfreplay', '0:6d',
                             "23 reversals: 15 while the tree burns, then 8 overshooting Level 8's stairs"),
    'ox05E-rock-wall': (PLAY / 'g4/new/replays/ow-lynel-full/00002089-win.tfreplay', '0:05',
                        "5 WAITs while a kill's drop appears, then 6 reversals while the bomb opens the rock wall"),
    'ox05E-kill-drop': (PLAY / 'g4/new/replays/ow-lynel-half/00002017-win.tfreplay', '0:05',
                        "15 WAITs (frames 90-104) while a sword kill's sparkle turns into its drop"),
    'ox05E-kill-no-drop': (PLAY / 'g4/new/replays/ow-lynel-half/00002072-win.tfreplay', '0:05',
                           "9 WAITs (frames 90-98) after a sword kill that drops nothing"),
    'ox42S-pond': (PLAY / 'g4/new/replays/ow-moblin-half/00002144-win.tfreplay', '0:42',
                   "8 reversals: 6 while the pond drains, 2 at the stairs after it"),
    '5x65E-bomb-wall': (EXIT / 'walkers-gzl-r1-g4/new/replays/gibdo-full/00002317-win.tfreplay', '5:65',
                        "11 stalls while the bomb opens the W wall"),
    '0x38W-waits': (EXIT / 'ow-r1-g4/look/0x38w-ow-zora-half/wait-1-00002430-win.tfreplay', '0:38',
                    "19 WAITs, no bomb, fire, recorder or drop"),
}


def main() -> None:
    for name, (source, room, _) in CASES.items():
        if not source.is_file():
            print(name, 'kept: its source is gone', source)
            continue
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([str(TF), 'replay', 'clip', '--room', room, '--visit', '1', '--out', tmp, str(source)],
                           check=True, capture_output=True)
            clip, = Path(tmp).glob('*.tfreplay')
            shutil.copyfile(clip, HERE / f'{name}.tfreplay')
        print(name, room, source)


if __name__ == '__main__':
    main()
