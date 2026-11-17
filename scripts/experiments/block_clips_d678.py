"""The block clips of Dungeons 6, 7 and 8: where the engine offers CLIP on the route's rooms, what stops a clip from
replacing the fights of the shut-in rooms, and the one clip the route plays, walked (docs/routes/block-clips.md).

    python scripts/experiments/block_clips_d678.py scan     # CLIP offered, every route room of levels 6-8
    python scripts/experiments/block_clips_d678.py doors    # a closed shutter with the monsters alive, 20 seeds a door
    python scripts/experiments/block_clips_d678.py push     # the push block with the monsters alive, 20 seeds a room
    python scripts/experiments/block_clips_d678.py walk     # 7:0x1a's clip by the agent's CLIP action, 20 seeds a way

`scan` is `r29_clips.py scan` for the installed start states of every step of Dungeon 6 (`d6`), Dungeon 7 (`d2first`)
and Dungeon 8 (`d8`): on the state's first frame Link is set on every 8-pixel grid point of the floor (X `$20`-`$D0`,
Y `$5D`-`$BD`) with `DoorwayDir` cleared (a start state stands in its doorway, and no skip is offered in one), one
frame passes with the monster slots emptied, and `Game.skip_available` (`zelda::clips::skip_target`, what a
`clips: true` family's mask reads) is asked in the four directions.  The three chains' states of a step are scanned
and must agree.

`doors` and `push` are the two things a clip would have to get round in a shut-in room.  Link is put on the spot by a
RAM write (the test is the door's and the block's, not the way there), his hearts are filled every frame, the monsters
are alive, and he is put back when one knocks him off the line or more than 8 pixels along it (Link walks half a
square into a block before it stops him).  `doors`: the door's direction held for 90 frames at the door spot; a pass
is `DoorwayDir` taking the door's bit or the room change.  `push`: the direction toward the block held for 90 frames
in line with it (the game asks 16 in a row); a push is the block object leaving its square.  Each has a control with
the monster slots emptied every frame: the shutter of a kill-all room opens and lets Link through, the block moves
(and its stairs appear).

`walk` is 7:0x1a's clip from its three installed W-entry states (Goriyas alive), as `r29_clips.py walk` did level 9:
the walk to the clip's grid point by buttons (`r29_clips.follow`), the agent's own `CLIP` action, then `MOVE` along
the half row the clip ends on to the stairs' column and onto the stairs; in the candle cellar or not, hearts lost,
frames from the room's first frame to the cellar's."""

import argparse
import sys
from pathlib import Path

from r26_walks import PLAY
from r27_walks import StagingWalk

DOORWAY_DIR, CUR_OPENED_DOORS, ALL_DEAD, BLOCK_PUSH_COMPLETE = 0x53, 0xEE, 0x34D, 0x4CF
HEARTS, HEART_PARTIAL = 0x66F, 0x670
TILE_OBJ = 0x0B                                                # the push block's object slot (type $68)
DOOR = {'N': ((0x78, 0x5D), 'UP'), 'S': ((0x78, 0xBD), 'DOWN'), 'W': ((0x20, 0x8D), 'LEFT'), 'E': ((0xD0, 0x8D), 'RIGHT')}

# level -> [(room, state stem)] in the route's order (triforce/routes.yaml: d2first's Dungeon 7, d6, d8).
ROUTE = {
    6: [('0x79', '6_79s'), ('0x78', '6_78e'), ('0x68', '6_68s'), ('0x58', '6_58s'), ('0x48', '6_48s'),
        ('0x38', '6_38s'), ('0x28', '6_28s'), ('0x29', '6_29w'), ('0x39', '6_39n'), ('0x3a', '6_3aw'),
        ('0x08 (tunnel)', '6_08cave'), ('0x1d', '6_1dc'), ('0x2d', '6_2dn'), ('0x2c', '6_2ce'), ('0x1c', '6_1cs'),
        ('0x0c', '6_0cs')],
    7: [('0x79', '7_79s'), ('0x69', '7_69s'), ('0x59', '7_59s'), ('0x49', '7_49s'), ('0x39', '7_39s'),
        ('0x38', '7_38e'), ('0x28', '7_28s'), ('0x18', '7_18s'), ('0x19', '7_19w'), ('0x1a', '7_1aw'),
        ('0x4a (cellar)', '7_4acave'), ('0x1a', '7_1ac'), ('0x1b', '7_1bw'), ('0x1c', '7_1cw'), ('0x0c', '7_0cs'),
        ('0x0d', '7_0dw'), ('0x7b (tunnel)', '7_7bcave'), ('0x29', '7_29c'), ('0x2a', '7_2aw'), ('0x2b', '7_2bw')],
    8: [('0x7e', '8_7es'), ('0x6e', '8_6es'), ('0x5e', '8_5es'), ('0x4e', '8_4es'), ('0x3e', '8_3es'),
        ('0x3f', '8_3fw'), ('0x2f (tunnel)', '8_2fcave'), ('0x4c', '8_4cc'), ('0x3c', '8_3cs'), ('0x2c', '8_2cs')],
}
# (room, state stem, door side, how the control opens it: 'kill' = the room emptied, 'push' = emptied and the block
# pushed from `spot` by `button`)
DOORS = [
    ('6:0x38', '6_38s', 'N', ('push', (0x60, 0x9D), 'UP')),
    ('6:0x58', '6_58s', 'N', ('kill',)),
    ('6:0x39', '6_39n', 'E', ('kill',)),
    ('7:0x49', '7_49s', 'N', ('kill',)),
    ('7:0x1c', '7_1cw', 'N', ('kill',)),
    ('8:0x5e', '8_5es', 'N', ('kill',)),
    ('8:0x3e', '8_3es', 'E', ('kill',)),
]
# (room, state stem, the spot in line with the block, the button toward it, the stairs' tile (column, row) or None)
PUSHES = [
    ('6:0x38', '6_38s', (0x60, 0x9D), 'UP', None),
    ('6:0x3a', '6_3aw', (0x70, 0x9D), 'UP', (26, 4)),
    ('7:0x0d', '7_0dw', (0xD0, 0x8D), 'LEFT', (26, 4)),
]
# 7:0x1a from W: (name of the way, points to the clip's grid point, CLIP direction)
WAYS_1A = [('under the W block', [(0x20, 0x9D), (0x60, 0x9D)], 'N'), ('over the W block', [(0x20, 0x7D), (0x60, 0x7D)], 'S')]


def load(name: str, seed: int) -> StagingWalk:
    w = StagingWalk(seed=seed)
    w.game.load(name, randomize_rng=True, seed=seed)
    w.game.set_clips(True)
    w.game.set_clips_allowed(True)
    return w


def offered(name: str) -> list:
    w = load(name, 0)
    w.staging = True
    snap, out = w.game.snapshot(), []
    for y in range(0x5D, 0xBE, 8):
        for x in range(0x20, 0xD1, 8):
            w.game.restore(snap)
            w.game.apply_ram({'link_x': x, 'link_y': y})
            w.game.write(DOORWAY_DIR, 0)
            w.press('NONE', 1)
            if (w.x, w.y) == (x, y) and w.mode == PLAY:
                dirs = ''.join(d for d in 'NSWE' if w.game.skip_available(d))
                if dirs:
                    out.append(f'(${x:02X},${y:02X}){dirs}')
    return out


def scan(_args):
    for level, rooms in ROUTE.items():
        for room, stem in rooms:
            sets = [offered(f'{stem}_{chain}') for chain in range(3)]
            same = '' if sets[0] == sets[1] == sets[2] else '  (THE CHAINS DIFFER)'
            print(f'{level}:{room} ({stem}): CLIP offered on {len(sets[0])} grid points'
                  f'{": " + " ".join(sets[0]) if sets[0] else ""}{same}')


def fill_hearts(w):
    containers = w.r(HEARTS) >> 4
    w.game.write(HEARTS, (containers << 4) | containers)
    w.game.write(HEART_PARTIAL, 0xFF)


def hold(w, spot, button: str, frames: int, done, put_back: bool = True) -> tuple:
    """`button` held from `spot` for `frames` frames; (done or not, the longest run of frames Link pushed without
    being put back, times he was put back)."""
    w.game.apply_ram({'link_x': spot[0], 'link_y': spot[1]})
    w.game.write(DOORWAY_DIR, 0)
    along_y = button in ('UP', 'DOWN')
    run = best = back = 0
    for _ in range(frames):
        if done(w):
            return True, max(best, run), back
        dx, dy = abs(w.x - spot[0]), abs(w.y - spot[1])
        if put_back and w.mode == PLAY and not w.r(DOORWAY_DIR) and ((dx or dy > 8) if along_y else (dy or dx > 8)):
            w.game.apply_ram({'link_x': spot[0], 'link_y': spot[1]})
            best, run, back = max(best, run), 0, back + 1
        fill_hearts(w)
        w.press(button, 1)
        run += 1
    return done(w), max(best, run), back


def block_at(w) -> tuple:
    return w.r(0x70 + TILE_OBJ), w.r(0x84 + TILE_OBJ)


def push_control(w, spot, button: str) -> int:
    """The monster slots emptied every frame: the frames of pushing until the block leaves its square (-1: never),
    then the frames its slide and trigger take."""
    w.staging = True
    w.press('NONE', 1)
    home = block_at(w)
    ok, run, _back = hold(w, spot, button, 120, lambda w: block_at(w) != home, put_back=False)
    w.until(lambda w: w.r(BLOCK_PUSH_COMPLETE) != 0, button, 80)
    w.press('NONE', 40)
    return run if ok else -1


def doors(args):
    for room, stem, side, control in DOORS:
        spot, button = DOOR[side]
        bit = {'E': 1, 'W': 2, 'S': 4, 'N': 8}[side]
        passed, runs, backs = 0, [], 0
        for seed in range(args.seeds):
            w = load(f'{stem}_{seed % 3}', seed)
            w.press('NONE', 1)
            room_id = w.room
            ok, run, back = hold(w, spot, button, 90, lambda w: w.r(DOORWAY_DIR) == bit or w.room != room_id)
            passed += ok
            runs.append(run)
            backs += back
        # The control: the monster slots emptied every frame, the block pushed where the trigger is the block's.
        w = load(f'{stem}_0', 0)
        if control[0] == 'push':
            assert push_control(w, control[1], control[2]) >= 0, f'{room}: the control did not push the block'
        w.staging = True
        w.press('NONE', 1)
        room_id = w.room
        opened, _run, _back = hold(w, spot, button, 300, lambda w: w.r(DOORWAY_DIR) == bit or w.room != room_id)
        print(f'{room} {side} shutter, monsters alive: passed {passed} of {args.seeds} '
              f'(pushed into it {min(runs)}-{max(runs)} frames in a row, put back {backs} times); '
              f'control ({"emptied and the block pushed" if control[0] == "push" else "emptied"}): '
              f'{"passed" if opened else "NOT passed"}')


def push(args):
    for room, stem, spot, button, stairs in PUSHES:
        moved, runs, backs, with_stairs = 0, [], 0, 0
        for seed in range(args.seeds):
            w = load(f'{stem}_{seed % 3}', seed)
            w.press('NONE', 1)
            home = block_at(w)
            if stairs and 0x70 <= w.tile(*stairs) <= 0x73:
                with_stairs += 1
            ok, run, back = hold(w, spot, button, 90, lambda w: block_at(w) != home)
            moved += ok
            runs.append(run)
            backs += back
        w = load(f'{stem}_0', 0)
        home = block_at(w)
        run = push_control(w, spot, button)
        after = f', stairs tile there after it: {"yes" if 0x70 <= w.tile(*stairs) <= 0x73 else "no"}' if stairs else ''
        print(f'{room} block at (${home[0]:02X},${home[1]:02X}), monsters alive: moved {moved} of {args.seeds} '
              f'(pushed {min(runs)}-{max(runs)} frames in a row, put back {backs} times)'
              + (f'; stairs tile on entry {with_stairs} of {args.seeds}' if stairs else '')
              + f'; control (emptied): {"moved after " + str(run) + " frames of pushing" if run >= 0 else "NOT moved"}'
              + after)


def clip_trial(name: str, points, direction: str, seed: int):
    """(what happened, hearts lost, frames)."""
    from r29_clips import CELLAR, STAIRS, alive, follow
    from r29_route_walks import precise_hearts
    w = load(name, seed)
    w.press('NONE', 1)
    h0, f0 = precise_hearts(w), w.game.frame
    what = 'knocked off three times'
    for _attempt in range(3):
        if not follow(w, points):
            what = 'died' if not alive(w) else 'left the room or stopped on the way'
            break
        waited = 0
        while (w.x, w.y) == points[-1] and not w.game.skip_available(direction) and waited < 30:
            w.press('NONE', 1)
            waited += 1
        if (w.x, w.y) != points[-1]:
            continue                                             # knocked off the point: walk back
        if not w.game.skip_available(direction):
            what = 'CLIP not offered'
            break
        w.game.act(f'CLIP {direction}')
        for _ in range(16):
            if w.mode != PLAY or not alive(w):
                break
            dx, dy = STAIRS[0] - w.x, STAIRS[1] - w.y
            if dx:
                w.game.act('MOVE E' if dx > 0 else 'MOVE W')
            elif dy:
                w.game.act('MOVE S' if dy > 0 else 'MOVE N')
            else:
                w.press('NONE', 1)
        if not alive(w):
            what = 'died'
            break
        if w.mode != PLAY:
            w.until(lambda w: w.mode == CELLAR, 'NONE', 300)
            what = 'cellar' if w.mode == CELLAR else 'left the room'
            break
    return what, h0 - precise_hearts(w), w.game.frame - f0


def walk(args):
    from r29_clips import report
    for label, points, direction in WAYS_1A:
        rows = [clip_trial(f'7_1aw_{seed % 3}', points, direction, seed) for seed in range(args.seeds)]
        report(f'7:0x1a {label}: {" ".join(f"(${x:02X},${y:02X})" for x, y in points)} CLIP {direction}',
               rows, 'cellar')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('what', choices=['scan', 'doors', 'push', 'walk'])
    parser.add_argument('--seeds', type=int, default=20)
    args = parser.parse_args()
    {'scan': scan, 'doors': doors, 'push': push, 'walk': walk}[args.what](args)


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
