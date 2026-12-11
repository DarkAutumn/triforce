"""The `hundred` draft's risky steps walked in the emulator (docs/routes/hundred.md "Walked"): the recorder chain
after Dungeon 8 (the index the route leaves differs from d3first's), the bracelet and the shortcut stairs, the white
sword and the Lost Hills back to Level 5, the two bomb-capacity men, the blue candle's leg out of Level 4.

Each walk starts from a d3first route state (``triforce/states/d3first_*``) or the dungeon probe (``triforce.probe``),
with what the hundred route holds there written by RAM; monsters are emptied every frame (staging) unless a walk
says otherwise, so nothing here says what the fights or the crossings cost.  Positions and rooms are read back from
the game.  It is a job of the machine's queue:

    triforce job run --express -- .venv/bin/python scripts/experiments/hundred_walks.py [recorder|bracelet|...]
"""

import argparse
import sys
import traceback
from pathlib import Path

from triforce.jobs import require_job

sys.path.insert(0, str(Path(__file__).parent))
from triforce.probe import D5_INVENTORY  # noqa: E402
from r26_walks import (STATES, D7_INVENTORY, stage_dungeon, OBJ_TYPE, OBJ_X, OBJ_Y, RUPEES, BOMBS,  # noqa: E402
                       KEYS, TRIFORCE, HEARTS, HEART_PARTIAL)
from r36_recorder_search import Staged, search, play_sequence, to_water_55, INDEX, KEEP  # noqa: E402

CANDLE, BRACELET, LETTER, MAX_BOMBS, SHIELD, RING, POTION = 0x65B, 0x665, 0x666, 0x67C, 0x676, 0x662, 0x65E
SWORD, FACING = 0x657, 0x98
SLOT = {'bombs': 1, 'candle': 4, 'recorder': 5}
# The overworld's tile objects are objects of the monster slots too (levelblock-ow.md `tileobj`): the dock, a rock,
# a rock wall, a tree, a gravestone.  Staging keeps them, or no secret of the room could open.
TILE_OBJECTS = {0x61, 0x62, 0x63, 0x64, 0x65}


class Kept(Staged):
    """Staging that keeps the whirlwind, the dock and the tile objects."""

    def clear_monsters(self):
        for s in range(1, 0x0C):
            if self.r(OBJ_TYPE + s) not in KEEP | TILE_OBJECTS:
                self.game.write(OBJ_TYPE + s, 0)


def staged(name: str, ram: dict) -> Staged:
    w = Kept(seed=0)
    w.game.load(str(STATES / name))
    w.wait_play()
    for addr, value in ram.items():
        w.game.write(addr, value)
    return w


def report(w, what: str):
    print(f'  {what}: {w.where()} rupees {w.r(RUPEES)} bombs {w.r(BOMBS)}/{w.r(MAX_BOMBS)} keys {w.r(KEYS)} '
          f'hearts {(w.r(HEARTS) >> 4) + 1} sword {w.r(SWORD)} candle {w.r(CANDLE)} bracelet {w.r(BRACELET)} '
          f'letter {w.r(LETTER)} shield {w.r(SHIELD)} ring {w.r(RING)} potion {w.r(POTION)} '
          f'index {w.r(INDEX)} flags {w.ow_flags(w.room):#04x}')


# ---- the overworld walker: a BFS over the room's tile grid (`GameState.render_grid`, 8-pixel tiles, '#' blocked)
# for Link's 2x2-tile body, the path driven by `Walk.goto` one axis at a time.  Link's (x, y) is cell
# (x / 8, (y - $3D) / 8) in the overworld.
OW_TOP = 0x3D
BUTTON = {'N': 'UP', 'S': 'DOWN', 'W': 'LEFT', 'E': 'RIGHT'}
STEP = {'N': (0, -1), 'S': (0, 1), 'W': (-1, 0), 'E': (1, 0)}


def grid(w) -> list[str]:
    rows = w.game.state.render_grid().splitlines()[1:]
    return [line[4:36] for line in rows]


def free(g, c: int, r: int, feet: bool) -> bool:
    if not (0 <= c <= 30 and 0 <= r <= len(g) - 2):
        return False
    rows = (r + 1,) if feet else (r, r + 1)
    return all(g[y][x] != '#' for y in rows for x in (c, c + 1))


def cell(w) -> tuple[int, int]:
    return w.x // 8, (w.y - OW_TOP) // 8


def bfs(w, goal, feet: bool = False):
    """Cells from Link to the first cell `goal(c, r)` accepts, or None."""
    g, start = grid(w), cell(w)
    prev, queue = {start: None}, [start]
    for here in queue:
        if goal(*here):
            path = []
            while here:
                path.append(here)
                here = prev[here]
            return path[::-1]
        for dc, dr in STEP.values():
            nxt = (here[0] + dc, here[1] + dr)
            if nxt not in prev and free(g, *nxt, feet):
                prev[nxt] = here
                queue.append(nxt)
    return None


def travel(w, goal, what: str) -> bool:
    path = bfs(w, goal) or bfs(w, goal, feet=True)
    if path is None:
        print(f'  no path for {what} from {w.where()}')
        return False
    legs, axis = [], None
    for (c0, r0), (c1, r1) in zip(path, path[1:]):
        now = 'x' if c1 != c0 else 'y'
        if now != axis:
            legs.append([now, None])
            axis = now
        legs[-1][1] = c1 * 8 if now == 'x' else OW_TOP + r1 * 8
    staging, w.staging = w.staging, True
    ok = w.path(*[tuple(leg) for leg in legs], limit=400) >= 0 if legs else True
    w.staging = staging
    if not ok:
        print(f'  stopped short going to {what}: {w.where()}')
    return ok


def go(w, x: int, y: int) -> bool:
    return travel(w, lambda c, r: (c, r) == (x // 8, (y - OW_TOP) // 8), f'({x:#04x},{y:#04x})')


def aligned(w, side: str) -> bool:
    return (w.y - OW_TOP) % 8 == 0 if side in 'NS' else w.x % 8 == 0


def leave(w, side: str, expect: int, at: int = None) -> bool:
    """Walks to the room's `side` edge (at X or Y `at` when given: a room with two openings on that side) and over
    it (the scroll: mode 7, then play again, so a maze room that loops into itself counts too), then on until Link
    stands on the 8-pixel grid; True when he plays in `expect`."""
    edge = {'N': lambda c, r: r == 0, 'S': lambda c, r: r == 20, 'W': lambda c, r: c == 0,
            'E': lambda c, r: c == 30}[side]
    if at is not None:
        line = at // 8 if side in 'NS' else (at - OW_TOP) // 8
        edge = (lambda c, r, edge=edge: edge(c, r) and c == line) if side in 'NS' else \
            (lambda c, r, edge=edge: edge(c, r) and r == line)
    if not travel(w, edge, f'the {side} edge'):
        print('\n'.join(f'    {row}' for row in grid(w)))
        return False
    w.staging = True
    w.until(lambda w: w.mode != 5, BUTTON[side], 300)
    w.until(lambda w: w.mode == 5, BUTTON[side], 400)
    w.until(lambda w: aligned(w, side), BUTTON[side], 16)
    w.staging = False
    ok = w.room == expect
    print(f'  {side} -> {w.where()}' + ('' if ok else f'  (expected 0x{expect:02x})'))
    return ok


def face(w, side: str):
    w.game.write(FACING, {'N': 8, 'S': 4, 'W': 2, 'E': 1}[side])
    w.press('NONE', 1)


def use_b(w, slot: str, side: str, wait: int):
    w.select_b(SLOT[slot])
    face(w, side)
    w.press('B', 1)
    w.press('NONE', wait)


def into_cave(w, x: int, y: int) -> bool:
    """Into a cave mouth or onto stairs at (x, y) (tile-object coordinates): from below pressing Up, else from above,
    the left or the right pressing toward it."""
    snap = w.game.snapshot()
    for (gx, gy), push in (((x, y + 0x0D), 'UP'), ((x, y - 0x13), 'DOWN'), ((x - 0x10, y - 3), 'RIGHT'),
                           ((x + 0x10, y - 3), 'LEFT')):
        w.game.restore(snap)
        if not go(w, gx, gy) and w.mode == 5:
            continue
        w.staging = True
        w.until(lambda w: w.mode != 5, push, 120)
        w.staging = False
        if w.mode != 5:
            break
    w.until(lambda w: w.mode in (0x0B, 0x0C) and w.y == 0xD5, 'NONE', 600)
    print(f'  into the cave: mode {w.mode:#x} at ({w.x:#04x},{w.y:#04x})')
    return w.mode in (0x0B, 0x0C)


def take_ware(w, x: int, after: int = 260):
    """The ware at X `x` ($58, $78, $98): up to $A5, across, up to $9D (r26_leg_walks' paths).  No staging: the
    person and the wares are objects of the monster slots."""
    w.path(('y', 0xA5), ('x', x), ('y', 0x9D), limit=300)
    w.press('NONE', after)


def out_of_cave(w):
    w.staging = True
    w.path(('y', 0xBD), ('x', 0x70), limit=300)
    w.until(lambda w: w.mode == 5, 'DOWN', 400)
    w.press('NONE', 30)
    w.staging = False


def spots(x: int, y: int, reach: int):
    """Where Link stands to put an item `reach` pixels ahead onto the tile object at (x, y), and the way he faces
    (Link's Y is the object's - 3 on the same row)."""
    return [((x, y - 3 + reach), 'N'), ((x, y - 3 - reach), 'S'), ((x - reach, y - 3), 'E'), ((x + reach, y - 3), 'W')]


def secret(w, x: int, y: int, item: str, reaches, wait: int) -> bool:
    """Tries each spot and reach (from a snapshot) until the item opens the secret at (x, y): Link then walks up into
    it (a cave mouth or stairs).  Leaves Link where he used the item that opened it; True when one did."""
    snap = w.game.snapshot()
    for reach in reaches:
        for (sx, sy), side in spots(x, y, reach):
            w.game.restore(snap)
            if not (0 <= sx <= 0xF0 and OW_TOP <= sy <= 0xDD) or not go(w, sx, sy):
                continue
            before = (w.r(BOMBS), w.r(CANDLE))
            use_b(w, item, side, wait)
            used = w.game.snapshot()
            entered = into_cave(w, x, y)
            print(f'    {item} from ({sx:#04x},{sy:#04x}) facing {side}: bombs/candle {before} -> '
                  f'{(w.r(BOMBS), w.r(CANDLE))}, flags {w.ow_flags(w.room):#04x}, {"in" if entered else "not in"}')
            w.game.restore(used)
            if entered:
                return True
    w.game.restore(snap)
    return False


def bomb_wall(w, x: int, y: int) -> bool:
    """A rock wall at (x, y): a bomb laid $10 ahead of Link ($20 from his spot)."""
    return secret(w, x, y, 'bombs', (0x10, 0x18, 0x20), 90)


def burn_tree(w, x: int, y: int) -> bool:
    """A tree at (x, y): the candle's fire, which stops $20 ahead of Link."""
    return secret(w, x, y, 'candle', (0x20, 0x18, 0x10), 110)


def place(w, x: int, y: int):
    """Link moved by RAM inside the room (the walks of Nov 13 did the same)."""
    w.game.write(OBJ_X, x)
    w.game.write(OBJ_Y, y)
    w.press('NONE', 1)


def recorder():
    """Out of Level 8 (0x6d) with every piece and the index on Level 7 (the hundred route skips d3first's two plays
    at 0x22): which plays land at 0x45 (the ring trip) and at 0x37 (straight to Level 9); then 0x55's dock warp
    from the index 0x45 leaves, and the plays out of 0x34 to 0x37."""
    ram = {INDEX: 6, TRIFORCE: 0xFF}
    w = staged('d3first_0_6dc_0.state', ram)
    w.select_b(SLOT['recorder'])
    print('## 0x6d, out of Level 8, index on Level 7 (value 6), all pieces')
    hits45 = search(w, '0x6d -> 0x45', 0x45, most=3)
    hits37 = search(w, '0x6d -> 0x37', 0x37, most=3)
    print('hits 0x45:', hits45)
    print('hits 0x37:', hits37)
    best = min(hits45, key=lambda h: (len(h[0]), h[1])) if hits45 else None
    if not best:
        return
    play_sequence(w, w.room, best[0])
    report(w, f'landed after {best[0]}')
    to_water_55(w)
    report(w, 'in the water W of 0x55\'s dock')
    hits34 = search(w, '0x55 dock warp -> 0x34', 0x34, facings='NW', most=3)
    print('hits 0x34:', hits34)
    if not hits34:
        return
    play_sequence(w, w.room, min(hits34, key=lambda h: (h[1][1], len(h[0])))[0])
    report(w, 'landed by the dock warp')
    hits = search(w, '0x34 -> 0x37', 0x37, most=3)
    print('hits 0x37 from 0x34:', hits)


def cave_visit(w, mouth: tuple[int, int], ware: int, what: str):
    if into_cave(w, *mouth):
        take_ware(w, ware)
        report(w, what)
        out_of_cave(w)


def candle():
    """Out of Level 4 (0x45) with 30 rupees and 4 bombs: the raft to 0x55, S, 0x66, 0x67's rock wall (30), the blue
    candle in 0x66 (60), then 0x56 (10), 0x46, 0x47 (heart container) and 0x48 (30) burned on the way to Level 1."""
    w = staged('d3first_0_45c_0.state', {RUPEES: 30, BOMBS: 4, MAX_BOMBS: 8})
    report(w, 'start')
    w.staging = True
    w.until(lambda w: w.room == 0x55 and w.mode == 5 and w.r(0xAC + 0x0B) == 0 and w.r(0xAC) == 0
            and w.y > 0x60, 'DOWN', 900)
    w.staging = False
    report(w, 'off the raft')
    if not (leave(w, 'S', 0x65) and leave(w, 'E', 0x66) and leave(w, 'E', 0x67)):
        return
    print('  0x67 wall opened:', bomb_wall(w, 0x70, 0x50))
    cave_visit(w, (0x70, 0x50), 0x78, '0x67 cave (30)')
    if not leave(w, 'W', 0x66):
        return
    if w.r(RUPEES) < 60:
        print(f'  ({w.r(RUPEES)} rupees: 60 written for the shop)')
        w.game.write(RUPEES, 60)
    cave_visit(w, (0x70, 0x40), 0x98, '0x66 shop, right ware (blue candle)')
    if not w.r(CANDLE):
        w.game.write(CANDLE, 1)
        print('  (the candle not bought: InvCandle 1 written to walk the trees)')
    if not (leave(w, 'W', 0x65) and leave(w, 'N', 0x55) and leave(w, 'E', 0x56)):
        return
    print('  0x56 tree burned:', burn_tree(w, 0xA0, 0xA0))
    cave_visit(w, (0xA0, 0xA0), 0x78, '0x56 cave (10)')
    if not (leave(w, 'N', 0x46) and leave(w, 'E', 0x47)):
        return
    print('  0x47 tree burned:', burn_tree(w, 0xB0, 0xB0))
    cave_visit(w, (0xB0, 0xB0), 0x98, '0x47 take-any, right ware (heart container)')
    if not leave(w, 'E', 0x48):
        return
    print('  0x48 tree burned:', burn_tree(w, 0xD0, 0x60))
    cave_visit(w, (0xD0, 0x60), 0x78, '0x48 cave (30)')
    if leave(w, 'N', 0x38) and leave(w, 'W', 0x37):
        report(w, 'at Level 1')


def sword():
    """Level 5's mouth (0x0b) with 9 heart containers: S into the Lost Hills, W, N to 0x0a's white sword, back E
    and N N N N out of the Lost Hills into 0x0b."""
    w = staged('d3first_0_0be_0.state', {HEARTS: 0x88, HEART_PARTIAL: 0xFF, SWORD: 1})
    report(w, 'start')
    if not (leave(w, 'S', 0x1B) and leave(w, 'W', 0x1A) and leave(w, 'N', 0x0A)):
        return
    cave_visit(w, (0x20, 0x40), 0x78, '0x0a cave, middle ware (white sword)')
    if not (leave(w, 'S', 0x1A) and leave(w, 'E', 0x1B)):
        return
    for expect in (0x1B, 0x1B, 0x1B, 0x0B):
        if not leave(w, 'N', expect):
            return
    report(w, 'back at Level 5')


def bracelet():
    """Out of Level 6 (0x22): S, E (0x33's rock wall: the potion, the letter shown), N by 0x33's right opening into
    0x23's E part, E to 0x24's Armos (the bracelet); 0x13's rock wall (30) by 0x14; back W into 0x23's E part, S to
    0x33, N by the left opening into 0x23's W part (the two parts of 0x23 do not join): the rock pushed, the shortcut
    cave's three stairs; on from 0x79: 0x7b's rock wall (heart container), 0x6b's tree (100), 0x6c, 0x6d."""
    w = staged('d3first_0_22c_0.state', {CANDLE: 2, BOMBS: 16, MAX_BOMBS: 16, RUPEES: 60, TRIFORCE: 0x7F,
                                         LETTER: 1})
    report(w, 'start')
    if not (leave(w, 'S', 0x32) and leave(w, 'E', 0x33)):
        return
    print('  0x33 wall opened:', bomb_wall(w, 0xA0, 0x50))
    if into_cave(w, 0xA0, 0x50):
        w.select_b(0x0F)                                        # the letter (SelectedItemSlot $0F), shown with B
        w.press('B', 1)
        w.press('NONE', 120)
        report(w, '0x33 medicine shop, the letter shown')
        take_ware(w, 0x58)
        report(w, '0x33 medicine shop, left ware (blue potion)')
        out_of_cave(w)
    if not (leave(w, 'N', 0x23, at=0xD0) and leave(w, 'E', 0x24)):
        return
    if not go(w, 0xD0, 0x7D):
        return
    w.press('RIGHT', 12)                                        # touch the Armos at (E0, 80)
    w.press('NONE', 70)
    w.staging = True
    w.press('NONE', 1)
    place(w, 0xE0, 0x7D)
    w.press('NONE', 160)
    w.staging = False
    report(w, '0x24, the Armos at (E0,80) woken and its spot walked on')
    if not w.r(BRACELET):
        w.game.write(BRACELET, 1)
        print('  (no bracelet taken: InvBracelet 1 written to walk the rock)')
    if not (leave(w, 'N', 0x14) and leave(w, 'W', 0x13)):
        return
    print('  0x13 wall opened:', bomb_wall(w, 0x20, 0x50))
    cave_visit(w, (0x20, 0x50), 0x78, '0x13 cave (30)')
    if not (leave(w, 'E', 0x14) and leave(w, 'S', 0x24) and leave(w, 'W', 0x23) and leave(w, 'S', 0x33, at=0xD0)
            and leave(w, 'N', 0x23, at=0x60)):
        return
    if not go(w, 0x30, 0x9D):
        return
    w.staging = True
    w.press('UP', 50)
    w.press('NONE', 10)
    w.staging = False
    print(f'  0x23 rock pushed: flags {w.ow_flags(0x23):#04x}; Link {w.where()}')
    into_cave(w, 0x40, 0x90)
    w.until(lambda w: w.mode == 0x0C and w.y > 0x80, 'NONE', 400)
    print(f'  the shortcut cave: mode {w.mode:#x} at ({w.x:#04x},{w.y:#04x})')
    w.staging = True
    snap = w.game.snapshot()
    landings = {}
    for x in (0x50, 0x80, 0xB0):
        w.game.restore(snap)
        if w.path(('y', 0xAD), ('x', x), ('y', 0x9D), limit=300) < 0:
            w.path(('x', x), ('y', 0x9D), limit=300)
        w.until(lambda w: w.mode == 5 and w.level == 0, 'NONE', 600)
        w.press('NONE', 30)
        landings[x] = (w.room, w.x, w.y)
        print(f'  stairs at X {x:#04x} -> 0:{w.room:#04x} at ({w.x:#04x},{w.y:#04x})')
    w.staging = False
    x79 = next((x for x, landing in landings.items() if landing[0] == 0x79), None)
    if x79 is None:
        return
    w.game.restore(snap)
    w.staging = True
    if w.path(('y', 0xAD), ('x', x79), ('y', 0x9D), limit=300) < 0:
        w.path(('x', x79), ('y', 0x9D), limit=300)
    w.until(lambda w: w.mode == 5 and w.level == 0, 'NONE', 600)
    w.press('NONE', 30)
    w.staging = False
    if not (leave(w, 'E', 0x7A) and leave(w, 'E', 0x7B)):
        return
    print('  0x7b wall opened:', bomb_wall(w, 0x90, 0x50))
    cave_visit(w, (0x90, 0x50), 0x98, '0x7b take-any, right ware (heart container)')
    if not leave(w, 'N', 0x6B):
        return
    print('  0x6b tree burned:', burn_tree(w, 0x80, 0xA0))
    cave_visit(w, (0x80, 0xA0), 0x78, '0x6b cave (100)')
    if leave(w, 'E', 0x6C) and leave(w, 'E', 0x6D):
        report(w, 'at Level 8')


def bombmen():
    """The bomb-capacity men: 5:0x17 through 0x16's E bomb wall, 7:0x48 through 0x58's N key door."""
    inv = dict(D5_INVENTORY, bombs=4, rupees=150, keys=1)
    w, side, _ = stage_dungeon(5, 0x16, 'N', inventory=inv)
    report(w, f'5:0x16 from {side}')
    w.staging = True
    place(w, 0xC0, 0x8D)
    use_b(w, 'bombs', 'E', 100)
    w.staging = False                                           # the old man is an object of the monster slots
    w.until(lambda w: w.room == 0x17 and w.mode == 5, 'RIGHT', 300)
    w.press('RIGHT', 20)
    w.path(('x', 0x78), ('y', 0x98), limit=300)
    w.press('NONE', 300)
    report(w, '5:0x17 at (78,98)')
    inv = dict(D7_INVENTORY, bombs=2, rupees=150, bomb_max=12)
    w, side, _ = stage_dungeon(7, 0x48, 'S', inventory=inv)
    report(w, f'7:0x48 from {side}')
    w.path(('x', 0x78), ('y', 0x98), limit=300)
    w.press('NONE', 300)
    report(w, '7:0x48 at (78,98)')


FOOD, WHISTLE = 0x65D, 0x65C


def owner_recorder():
    """The owner's route (Dec 11): the plays out of Level 5 with Levels 2-5's pieces ("whistle to d4"); out of 0x4d
    after Level 8 with every piece but Level 7's and the index on Level 4 ("whistle to d3"); from 0x52 after Level 7
    with all eight and the index on Level 3 ("warp whistle to d1")."""
    for name, ram, target, what in (
            ('d3first_0_0bc_0.state', {INDEX: 0, TRIFORCE: 0x1E}, 0x45, '0x0b out of Level 5 -> 0x45'),
            ('d3first_0_4dw_v2_0.state', {INDEX: 3, TRIFORCE: 0xBF, WHISTLE: 1}, 0x74, '0x4d after Level 8 -> 0x74'),
            ('d3first_0_52n_0.state', {INDEX: 2, TRIFORCE: 0xFF, WHISTLE: 1}, 0x37, '0x52 after Level 7 -> 0x37')):
        w = staged(name, ram)
        w.select_b(SLOT['recorder'])
        print('hits:', search(w, what, target, most=3))


def owner_meat():
    """0x4d's shop under the bottom right tree (D0,A0): the blue candle's fire, the stairs, the food (100)."""
    w = staged('d3first_0_4dw_v2_0.state', {CANDLE: 1, RUPEES: 101, FOOD: 0})
    report(w, 'start')
    print('  0x4d tree burned:', burn_tree(w, 0xD0, 0xA0))
    if into_cave(w, 0xD0, 0xA0):
        print('  wares (slots, types):', w.objects())
        take_ware(w, 0x78)
        report(w, f'0x4d shop, middle ware: food {w.r(FOOD)}')


def owner_wraps():
    """What the engine offers for the owner's wraps: 0x26 entered from E (no W exit in game.yaml: "screen wrap 0x27 ->
    0x26 -> 0x25"), 0x6b's bottom edge ("screen wrap S to N"), and 0x6d entered from W (the barrier before the
    burn spot of d3first's tree)."""
    w = staged('d3first_0_27e_0.state', {})
    if leave(w, 'W', 0x26):
        w.game.set_clips(True)
        print('  0x26: CLIP offered', {d: w.game.skip_available(d) for d in 'NSWE'}, 'at', w.where())
        try:
            print('  act CLIP E:', w.game.act('CLIP E'))
        except Exception as error:                      # pylint: disable=broad-except
            print('  act CLIP E refused:', error)
        w.until(lambda w: w.room != 0x26, 'LEFT', 120)
        report(w, 'after CLIP E and Left')
    w = staged('d3first_0_6dn_0.state', {CANDLE: 1})
    if leave(w, 'W', 0x6C) and leave(w, 'W', 0x6B):
        w.game.set_clips(True)
        for x in range(0x10, 0xF0, 0x10):
            if travel(w, lambda c, r, x=x: (c, r) == (x // 8, 20), f'({x:#04x},$DD)'):
                print(f'  0x6b at ({w.x:#04x},{w.y:#04x}): CLIP offered',
                      {d: w.game.skip_available(d) for d in 'NSWE'})
                break
        if leave(w, 'E', 0x6C) and leave(w, 'E', 0x6D):
            spot = lambda c, r: r == 4 and 0x17 <= c <= 0x19      # noqa: E731  (B8-CF, 5D): d3first's burn spot
            found = bfs(w, spot) or bfs(w, spot, feet=True)
            print('  0x6d from W: a walk to the burn spot (B8-CF, 5D):', 'found' if found else 'none (the barrier)')
            print('\n'.join(f'    {row}' for row in grid(w)))


def main():
    require_job()
    walks = {'recorder': recorder, 'candle': candle, 'sword': sword, 'bracelet': bracelet, 'bombmen': bombmen,
             'owner_recorder': owner_recorder, 'owner_meat': owner_meat, 'owner_wraps': owner_wraps}
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('walk', nargs='*', default=list(walks), choices=list(walks))
    args = parser.parse_args()
    for name in args.walk:
        print(f'\n# {name}', flush=True)
        try:
            walks[name]()
        except Exception:                                   # pylint: disable=broad-except
            traceback.print_exc()
        sys.stdout.flush()


if __name__ == '__main__':
    main()
