"""The vertical screen wrap of the owner's 100% route (docs/routes/hundred.md, steps 218-227): 0x6b's bottom edge
S -> the top of the screen, E along the HUD through 0x6c into 0x6d, and back onto the playfield.  Frame by frame from
d3first's route states, monsters emptied while staging.  A queue job:

    triforce job run --priority 1 -- .venv/bin/python scripts/experiments/vwrap_probe.py [grids|...]
"""

import argparse
import sys
from pathlib import Path

from triforce.jobs import require_job

sys.path.insert(0, str(Path(__file__).parent))
from hundred_walks import staged, leave, grid, go  # noqa: E402
from r26_walks import OBJ_X, OBJ_Y, OBJ_DIR  # noqa: E402

GRID_OFFSET, POS_FRAC, INPUT_DIR, MODE, ROOM = 0x394, 0x3A8, 0x3F8, 0x12, 0xEB


def row(w, label=''):
    print(f'  {label:>10} room {w.room:#04x} mode {w.mode:#x} X {w.x:#04x} Y {w.y:#04x} '
          f'off {w.r(GRID_OFFSET):#04x} frac {w.r(POS_FRAC):#04x} dir {w.r(OBJ_DIR)} in {w.r(INPUT_DIR)}')


def into(room_below: int):
    """0x6d's state, Link on its N bound at (C0,3D): RoomId set to `room_below` (SETUP), Up scrolls into the room
    above it at (C0,DD)."""
    w = staged('d3first_0_6dn_0.state', {})
    w.game.write(ROOM, room_below)
    w.staging = True
    w.until(lambda w: w.mode != 5, 'UP', 60)
    w.until(lambda w: w.mode == 5, 'NONE', 200)
    w.staging = False
    row(w, 'arrived')
    return w


def to_6b():
    return into(0x7B)


def dump(w):
    print(f'  room {w.room:#04x}: tiles by row (hex), then the grid')
    for r in range(22):
        print(f'    r{r:2d} ' + ' '.join(f'{w.tile(c, r):02x}' for c in range(32)))
    print('\n'.join(f'    {line}' for line in grid(w)))


def grids():
    for below in (0x7B, 0x7C, 0x7D):
        dump(into(below))


def trace(w, buttons, frames, label='', every=False):
    """Holds `buttons` up to `frames` frames, printing each frame (or only changes of room/mode and the end);
    stops after 12 frames without Link moving in play."""
    still, last = 0, None
    for i in range(frames):
        w.press(buttons, 1)
        now = (w.room, w.mode, w.x, w.y)
        if every or now[:2] != (last or now)[:2]:
            row(w, f'{label}{i + 1}')
        still = still + 1 if now == last and w.mode == 5 else 0
        last = now
        if still >= 12:
            break
    row(w, f'{label}end')
    return w


def to_d8(w, x):
    """From anywhere in 0x6b: Link put at (x, $C5) (exploration only), Down until on $D5 with offset 0."""
    w.game.write(OBJ_X, x)
    w.game.write(OBJ_Y, 0xC5)
    w.game.write(GRID_OFFSET, 0)
    w.press('NONE', 1)
    w.until(lambda w: w.y == 0xD5 and w.r(GRID_OFFSET) == 0, 'DOWN', 30)
    w.press('DOWN', 2)


def swrap():
    """0x6b's bottom: on each column the S wrap (Down to $D8 offset 3, Right one frame, then Down), where it ends."""
    w = to_6b()
    w.staging = True
    base = w.game.snapshot()
    for x in range(0x00, 0xF1, 0x08):
        w.game.restore(base)
        to_d8(w, x)
        if (w.y, w.r(GRID_OFFSET), w.r(POS_FRAC)) != (0xD8, 3, 0):
            row(w, f'X {x:#04x} no')
            continue
        w.press('RIGHT', 1)
        trace(w, 'DOWN', 160, f'X{x:02x} ')


def hud():
    """The first column whose S wrap leaves Link in the HUD of 0x6b: every frame of the wrap, then E along the top
    (0x6c, 0x6d), each grid stop, then S into the playfield from each X of 0x6d's top."""
    w = to_6b()
    w.staging = True
    base = w.game.snapshot()
    for x in range(0x00, 0xF1, 0x08):
        w.game.restore(base)
        to_d8(w, x)
        if (w.y, w.r(GRID_OFFSET), w.r(POS_FRAC)) != (0xD8, 3, 0):
            continue
        w.press('RIGHT', 1)
        trace(w, 'DOWN', 160, '', every=False)
        if w.room == 0x6B and w.mode == 5 and w.y < 0x3D:
            break
    print(f'# in the HUD from X {x:#04x}')
    w.game.restore(base)
    to_d8(w, x)
    row(w, 'trick')
    w.press('RIGHT', 1)
    row(w, 'press')
    trace(w, 'DOWN', 160, 'S', every=True)
    hud_y = w.y
    print('# E along the top')
    trace(w, 'RIGHT', 1200, 'E', every=True)
    print('# from where he stopped: up, down, left')
    stop = w.game.snapshot()
    for b in ('UP', 'DOWN', 'LEFT'):
        w.game.restore(stop)
        trace(w, b, 200, b[0])
    print(f'# HUD Y {hud_y:#04x}')


BUTTON = {'N': 'UP', 'S': 'DOWN', 'W': 'LEFT', 'E': 'RIGHT'}
PERP = {'N': 'RIGHT', 'S': 'RIGHT', 'W': 'UP', 'E': 'UP'}
SIGN = {'N': -1, 'S': 1, 'W': -1, 'E': 1}


def key(w):
    return (w.room, w.x, w.y)


def settle(w, d):
    """After a room change heading d: hold d until play and on the grid."""
    w.until(lambda w: w.mode == 5, BUTTON[d], 400)
    axis = (lambda w: w.x % 8 == 0) if d in 'WE' else (lambda w: (w.y - 5) % 8 == 0)
    w.until(lambda w: axis(w) and w.r(GRID_OFFSET) == 0, BUTTON[d], 16)


def step(w, d):
    """One grid step heading d from rest on a grid point (offset 0): the new key, or None (no move in 16 frames)."""
    start = key(w)
    for _ in range(16):
        w.press(BUTTON[d], 1)
        if w.mode != 5:
            settle(w, d)
            return key(w)
        if key(w) != start and w.r(GRID_OFFSET) == 0:
            return key(w)
    return None


def explore(w, rooms, limit=1500):
    """BFS over Link's grid points by real steps (snapshots), within `rooms`: {key: (prev key, dir)}."""
    snaps = {key(w): w.game.snapshot()}
    prev = {key(w): None}
    queue = [key(w)]
    for here in queue:
        if len(prev) > limit:
            break
        for d in 'NSWE':
            w.game.restore(snaps[here])
            n = step(w, d)
            if n is None or n in prev or n[0] not in rooms:
                continue
            prev[n] = (here, d)
            snaps[n] = w.game.snapshot()
            queue.append(n)
    return prev, snaps


def show(prev, room):
    pts = {(x, y) for (r, x, y) in prev if r == room}
    ys = [0xE5, 0xED, 0xF5, 0xFD] + list(range(0x05, 0xDE, 8))
    print(f'  room {room:#04x}: X ' + ''.join(f'{x:02x}'[0] for x in range(0, 0x100, 8)))
    print('            ' + ''.join(f'{x:02x}'[1] for x in range(0, 0x100, 8)))
    for y in ys:
        line = ''.join('o' if (x, y) in pts else '.' for x in range(0, 0x100, 8))
        if 'o' in line:
            print(f'    Y {y:02x}  {line}')


def skip(w, d, t):
    """The grid-point skip heading d across T = t (Link's X for W/E, Y for N/S), from rest on G' (16 before T) with
    offset 0: walk 8 to G, 2 frames to the trick state, one perpendicular frame, then hold d (up to 40 frames, or
    a room change).  Prints the trick state and every frame after it."""
    coord = (lambda w: w.x) if d in 'WE' else (lambda w: w.y)
    row(w, "G'")
    w.until(lambda w: (coord(w) - t) & 0xFF == (-8 * SIGN[d]) & 0xFF and w.r(GRID_OFFSET) == 0, BUTTON[d], 12)
    row(w, 'G')
    w.press(BUTTON[d], 2)
    row(w, 'trick')
    w.press(PERP[d], 1)
    row(w, 'press')
    still, last = 0, None
    for i in range(60):
        w.press(BUTTON[d], 1)
        row(w, f'{d}{i + 1}')
        if w.mode != 5:
            settle(w, d)
            row(w, 'settled')
            return
        still = still + 1 if key(w) == last else 0
        last = key(w)
        if still >= 6:
            return


def hud_6b():
    """0x6b's S wrap at X $B8 by buttons: Link in the HUD at (B8,2D), the monsters emptied while staging."""
    w = to_6b()
    w.staging = True
    to_d8(w, 0xB8)
    w.press('RIGHT', 1)
    w.until(lambda w: w.y == 0x2D and w.r(GRID_OFFSET) == 0, 'DOWN', 120)
    row(w, 'in HUD')
    return w


def beyond():
    w = to_6b()
    data = [w.r(0x67F0 + i) for i in range(0x8E)]
    print('  $67F0..: ' + ' '.join(f'{v:02x}' for v in data))


def oob():
    """Real steps from the HUD of 0x6b over 0x6b-0x6d, no skips: what is reachable."""
    w = hud_6b()
    prev, _ = explore(w, {0x6B, 0x6C, 0x6D}, limit=2500)
    for room in (0x6B, 0x6C, 0x6D):
        show(prev, room)


def wrap6c():
    """In 0x6c's HUD: the W wrap at X 0 on Y $25 and $2D (G' = $10), then real steps from where it lands."""
    w = hud_6b()
    w.until(lambda w: w.room == 0x6C and w.mode == 5, 'RIGHT', 400)
    settle(w, 'E')
    w.until(lambda w: w.x == 0x10 and w.r(GRID_OFFSET) == 0, 'RIGHT', 30)
    row(w, '6c')
    base = w.game.snapshot()
    for y in (0x2D, 0x25):
        w.game.restore(base)
        if y == 0x25:
            w.until(lambda w: w.y == 0x25 and w.r(GRID_OFFSET) == 0, 'UP', 30)
        skip(w, 'W', 0x00)
        print(f'  # landed from Y {y:#04x}')
        landed = w.game.snapshot()
        for d in 'NSWE':
            w.game.restore(landed)
            print(f'    {d}:', step(w, d))
        w.game.restore(landed)
        prev, _ = explore(w, {0x6C, 0x6D, 0x6E}, limit=1500)
        for room in (0x6C, 0x6D):
            show(prev, room)


def to_6d(band=0x0D):
    """0x6b's S wrap, E into 0x6c's HUD, its W wrap from X $10, N to `band`, W to $F0, E into 0x6d at (00, band)."""
    w = hud_6b()
    w.until(lambda w: w.room == 0x6C and w.mode == 5, 'RIGHT', 400)
    settle(w, 'E')
    w.until(lambda w: w.x == 0x10 and w.r(GRID_OFFSET) == 0, 'RIGHT', 30)
    skip(w, 'W', 0x00)
    w.until(lambda w: w.y == band and w.r(GRID_OFFSET) == 0, 'UP', 60)
    w.until(lambda w: w.x == 0xF0 and w.r(GRID_OFFSET) == 0, 'LEFT', 30)
    row(w, '6c at F0')
    w.until(lambda w: w.mode != 5, 'RIGHT', 30)
    settle(w, 'E')
    row(w, 'into 6d')
    return w


def barrier():
    """0x6d from the HUD: walking S is stopped at Y $2D on every column; the block clip S at the HUD's edge (T = $2D)
    and the clip E at X $28, then on S into the playfield."""
    for band in (0x05, 0x0D):
        w = to_6d(band)
        print(f'  # arrived on band {band:#04x}')
    w.until(lambda w: w.x == 0x28 and w.r(GRID_OFFSET) == 0, 'RIGHT', 60)
    row(w, 'at 28')
    w.until(lambda w: w.y == 0x2D and w.r(GRID_OFFSET) == 0, 'DOWN', 60)
    row(w, 'at 28,2d')
    base = w.game.snapshot()
    print('  # plain S, 120 frames, from each column')
    for x in (0x18, 0x20, 0x28):
        w.game.restore(base)
        w.until(lambda w: w.x == x and w.r(GRID_OFFSET) == 0, 'LEFT', 30)
        w.press('DOWN', 120)
        row(w, f'X{x:02x} S120')
    for x in (0x18, 0x20, 0x28):
        print(f'  # S clip at X {x:#04x}')
        w.game.restore(base)
        w.until(lambda w: w.x == x and w.r(GRID_OFFSET) == 0, 'LEFT', 30)
        w.until(lambda w: w.y == 0x1D and w.r(GRID_OFFSET) == 0, 'UP', 30)
        skip(w, 'S', 0x2D)
        clipped = w.game.snapshot()
        for d in 'NSWE':
            w.game.restore(clipped)
            print(f'    then {d}:', step(w, d))
        w.game.restore(clipped)
        trace(w, 'RIGHT', 30, 'E')
        trace(w, 'DOWN', 60, 'S')
    print('  # E clip at Y $2D across X $28 (G\' = $18)')
    w.game.restore(base)
    w.until(lambda w: w.x == 0x18 and w.r(GRID_OFFSET) == 0, 'LEFT', 30)
    skip(w, 'E', 0x28)
    trace(w, 'DOWN', 60, 'S')
    print('  # the playfield after the S clip at X $28: real steps')
    w.game.restore(base)
    w.until(lambda w: w.y == 0x1D and w.r(GRID_OFFSET) == 0, 'UP', 30)
    skip(w, 'S', 0x2D)
    w.until(lambda w: w.x == 0x30 and w.r(GRID_OFFSET) == 0, 'RIGHT', 30)
    w.until(lambda w: w.y == 0x55 and w.r(GRID_OFFSET) == 0, 'DOWN', 60)
    row(w, 'on row 4?')
    prev, _ = explore(w, {0x6D}, limit=800)
    show(prev, 0x6D)


SWORD_SLOTS = range(0x0D, 0x13)


def objs(w):
    return ' '.join(f'{s:02x}:t{w.r(0x34F + s):02x} x{w.r(0x70 + s):02x} y{w.r(0x84 + s):02x} '
                    f'st{w.r(0xAC + s):02x}' for s in SWORD_SLOTS)


def hud_actions():
    """In 0x6b's HUD at (B8,2D): the screen, the sword and the B item (the candle) facing each way, Link's state."""
    w = hud_6b()
    w.game.render = True
    w.press('NONE', 2)
    try:
        import numpy as np
        img = np.asarray(w.game.screen())
        np.save('/tmp/vw_hud_screen.npy', img)
        print('  screen saved', img.shape)
    except Exception as error:                          # pylint: disable=broad-except
        print('  no screen:', error)
    w.game.render = False
    base = w.game.snapshot()
    for face_b, d in (('UP', 'N'), ('RIGHT', 'E'), ('DOWN', 'S'), ('LEFT', 'W')):
        for button in ('A', 'B'):
            w.game.restore(base)
            w.game.write(0x65B, 1)                      # InvCandle: the blue candle (SETUP)
            w.game.write(0x656, 4)                      # SelectedItemSlot: the candle
            w.game.write(OBJ_DIR, {'N': 8, 'S': 4, 'W': 2, 'E': 1}[d])
            w.press('NONE', 1)
            w.press(button, 1)
            states = []
            for i in range(12):
                w.press('NONE', 1)
                states.append(w.r(0xAC))
            print(f'  {d} {button}: Link state {states[:6]} at ({w.x:#04x},{w.y:#04x}) | {objs(w)}')


def hits():
    """Monsters left alive while Link stands in the HUD: 0x6c's Red Moblins (they walk in from the edges and shoot)
    with Link at (20,2D) and (38,2D), then 0x6b's from (B8,2D) after walking back W; hearts each frame."""
    w = hud_6b()
    w.until(lambda w: w.room == 0x6C and w.mode == 5, 'RIGHT', 400)
    settle(w, 'E')
    w.staging = False
    w.until(lambda w: w.x == 0x20 and w.r(GRID_OFFSET) == 0, 'RIGHT', 30)
    for where, buttons in (('6c (20,2d) still', 'NONE'), ('6c E to (38,2d) and pressing', 'RIGHT')):
        start, lowest, hits = w.hearts(), w.hearts(), 0
        for _ in range(1200):
            before = w.hearts()
            w.press(buttons, 1)
            hits += w.hearts() < before
            lowest = min(lowest, w.hearts())
        print(f'  {where}: hearts {start} -> {w.hearts()}, lowest {lowest}, hits {hits};',
              'objects', [hex(w.r(0x34F + s)) for s in range(1, 0x0C)], end=' ')
        row(w, '')
    w.until(lambda w: w.room == 0x6B and w.mode == 5, 'LEFT', 400)
    w.until(lambda w: w.x == 0xB8 and w.r(GRID_OFFSET) == 0, 'LEFT', 60)
    start, lowest, hits = w.hearts(), w.hearts(), 0
    for _ in range(1200):
        before = w.hearts()
        w.press('NONE', 1)
        hits += w.hearts() < before
        lowest = min(lowest, w.hearts())
    print(f'  6b (b8,2d): hearts {start} -> {w.hearts()}, lowest {lowest}, hits {hits};',
          'objects', [hex(w.r(0x34F + s)) for s in range(1, 0x0C)], end=' ')
    row(w, '')

def tree6d():
    """0x6d's tree from the W after the band: its tile object, the candle's fire from (80,5D) facing E frame by frame;
    beside it the same room entered from N (d3first's state) for its objects."""
    ref = staged('d3first_0_6dn_0.state', {})
    print('  0x6d entered from N, objects:', ref.objects(), 'flags', hex(ref.ow_flags(0x6D)))
    w = to_6d(0x0D)
    w.staging = True
    w.until(lambda w: w.x == 0x28 and w.r(GRID_OFFSET) == 0, 'RIGHT', 60)
    w.until(lambda w: w.y == 0x1D and w.r(GRID_OFFSET) == 0, 'DOWN', 60)
    w.until(lambda w: w.y == 0x25 and w.r(GRID_OFFSET) == 0, 'DOWN', 12)
    w.press('DOWN', 2)
    w.press('RIGHT', 1)
    w.until(lambda w: w.y == 0x35 and w.r(GRID_OFFSET) == 0, 'DOWN', 30)
    w.until(lambda w: w.x == 0x30 and w.r(GRID_OFFSET) == 0, 'RIGHT', 30)
    w.until(lambda w: w.y == 0x5D and w.r(GRID_OFFSET) == 0, 'DOWN', 60)
    w.until(lambda w: w.x == 0x80 and w.r(GRID_OFFSET) == 0, 'RIGHT', 120)
    w.staging = False
    row(w, 'at 80,5d')
    print('  objects after the band:', w.objects(), 'flags', hex(w.ow_flags(0x6D)))
    for candle in (1, 2):
        snap = w.game.snapshot()
        w.game.write(0x65B, candle)
        w.select_b(4)
        w.press('RIGHT', 1)
        w.press('NONE', 1)
        row(w, f'candle {candle} facing E')
        w.press('B', 1)
        for i in range(0, 130, 10):
            print(f'    +{i}: fire slots', [(hex(w.r(0x34F + s)), hex(w.r(0x70 + s)), hex(w.r(0x84 + s)), hex(w.r(0xAC + s)))
                                         for s in (0x10, 0x11)], 'objects', w.objects(), 'flags', hex(w.ow_flags(0x6D)),
                  'tile (20,4)', hex(w.tile(20, 4)))
            w.press('NONE', 10)
        w.game.restore(snap)



def main():
    require_job()
    walks = {'grids': grids, 'swrap': swrap, 'hud': hud, 'beyond': beyond, 'oob': oob, 'wrap6c': wrap6c, 'barrier': barrier, 'hud_actions': hud_actions, 'hits': hits, 'tree6d': tree6d}
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('walk', nargs='*', default=list(walks), choices=list(walks))
    for name in parser.parse_args().walk:
        print(f'\n# {name}', flush=True)
        walks[name]()


if __name__ == '__main__':
    main()
