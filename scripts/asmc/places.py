"""Start states for the C proof made by putting Link where the rare code runs: in any overworld cave, or any dungeon
room, walking up to a ware or the person.

    .venv/bin/python scripts/asmc/places.py --caves all --out "$TRIFORCE_SHARED/asmc-states/caves" \
        [--setup '' --setup 'InvRupees=200 InvLetter=1 SelectedItemSlot=15'] [--room 3x4d ...]

Cave and person code runs only inside a cave after Link touches a ware, pays or shows the letter; the routes
visit few caves. Nothing here is how the game is played: as `triforce/probe.py` does for dungeon rooms, RAM is
written to get there.

- **Caves** (`--caves all` or cave values `0x40,0x6C`): the overworld's cave of a room is its LevelBlockAttrsB
  byte (bits 7-2, `$40` and up, asm:Warp_HandleOW). From the game start (start.state, Link in overworld 0x77
  under its cave mouth) 0x77's byte is set to the cave's, and Link walks up into it.
- **Dungeon rooms** (`--room 3x4d`): `Probe.enter_room` (doorways, shutters and bomb walls as probe.py says).
- **Overworld rooms** (`--ow-room 24`): the room id is set to a neighbour and Link walks off the start screen
  into it. `--place X,Y` puts him somewhere in the room before he walks to the `--target`s (next to an Armos).

Each `--setup` (RAM names of zelda-asm/c/ram.h, `Name=value` separated by spaces; default: as the game start
has it, and 200 rupees with the letter selected) is written before Link walks. In the place Link walks to each
target in turn (the three wares at X $58/$78/$98, Y $98 and the person at $78/$80, asm:Cave_WareXs; `--target
X,Y` for a room): from `--near` pixels away, a state every `--every` frames that moved him, at most `--most`,
until he is on it or can go no closer. From each the recorder's random input goes on (touching, paying, pressing
B to show the letter). Writes OUT/<place>_<setup>_<target>_<n>.state and OUT/index.tsv.
"""

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
RAM_H = ROOT / "zelda-asm/c/ram.h"
STATES = ROOT / "triforce/states"

GAME_MODE, ROOM_ID, LINK_X, LINK_Y = 0x12, 0xEB, 0x70, 0x84
ATTRS_B = 0x68FE                         # LevelBlockAttrsB; on the overworld bits 7-2 are the room's cave
START_ROOM, CAVE_MOUTH = 0x77, (0x40, 0x5D)
MODE_PLAY, MODE_CAVE = 5, 0x0B
CAVE_TARGETS = {"ware0": (0x58, 0x98), "ware1": (0x78, 0x98), "ware2": (0x98, 0x98), "person": (0x78, 0x80)}
DEFAULT_SETUPS = ["", "InvRupees=200 InvLetter=1 SelectedItemSlot=15"]
ENTER_FRAMES, WALK_FRAMES, STUCK_FRAMES = 600, 900, 300


def ram_addresses():
    return {m[1]: int(m[2], 16) for m in re.finditer(r"^#define (\w+)\s+MEM\[0x([0-9A-Fa-f]+)\]",
                                                     RAM_H.read_text(), re.M)}


def parse_setup(text, addresses):
    writes = []
    for item in text.split():
        name, _, value = item.partition("=")
        if name not in addresses or not value:
            sys.exit(f"--setup {item!r}: want Name=value with a one-byte variable of zelda-asm/c/ram.h")
        writes.append((addresses[name], int(value, 0) & 0xFF))
    return writes


def setup_label(text):
    return "-".join(f"{n.lower()}{v}" for n, _, v in (i.partition("=") for i in text.split())) or "start"


def enter_cave(game, cave):
    """Link in the cave whose LevelBlockAttrsB value is `cave`, under control. False when he did not get in."""
    game.load(str(STATES / "start.state"), randomize_rng=False)
    game.write(ATTRS_B + START_ROOM, (game.read(ATTRS_B + START_ROOM) & 0x03) | cave)
    game.apply_ram({"link_x": CAVE_MOUTH[0], "link_y": CAVE_MOUTH[1]})
    left = False
    for _ in range(ENTER_FRAMES):
        game.press("UP", 1)
        mode = game.read(GAME_MODE)
        left = left or mode != MODE_PLAY
        if left and mode in (MODE_CAVE, MODE_CAVE + 1) and game.read(0x11):     # IsUpdatingMode: playing in it
            return True
    return False


def enter_ow_room(game, room):
    """Link playing in overworld room `room`: from the game start, the room id is set to the room's west
    neighbour (or its east one) and Link walks off that side of the start screen, so the game scrolls into `room`
    and draws it from its own data (he may stand in its edge's terrain: `--place` moves him). False when neither
    side got him there."""
    for west in (True, False):
        if (room & 0x0F == 0) if west else (room & 0x0F == 0x0F):
            continue
        game.load(str(STATES / "start.state"), randomize_rng=False)
        game.write(ROOM_ID, room - 1 if west else room + 1)
        game.apply_ram({"link_x": 0xE8 if west else 0x10, "link_y": 0x8D})
        scrolled = False
        for _ in range(ENTER_FRAMES):
            game.press("RIGHT" if west else "LEFT", 1)
            scrolled = scrolled or game.read(GAME_MODE) != MODE_PLAY
            if scrolled and game.read(GAME_MODE) == MODE_PLAY:
                break
        if game.read(ROOM_ID) == room and game.read(GAME_MODE) == MODE_PLAY:
            return True
    return False


def walk(game, target, near, every, most, until=None):
    """Walks Link to `target` (x, y): up into the room's open floor (to 16 pixels below the target's row), across,
    then to it, until he is on it, stands still (the person's text holds him at first: `STUCK_FRAMES`; once near,
    20 frames: he can go no closer) or `until(game)` holds (the event has happened). Returns the last `most` of
    the states taken from `near` pixels away, once every `every` frames that moved him: [(state bytes, x, y)]."""
    tx, ty = target
    still, last, n, kept = 0, None, 0, []
    for _ in range(WALK_FRAMES):
        x, y = game.read(LINK_X), game.read(LINK_Y)
        is_near = abs(x - tx) + abs(y - ty) <= near
        if (x, y) == (tx, ty) or still > (20 if is_near else STUCK_FRAMES) or (until and until(game)):
            break
        if is_near and (x, y) != last:
            if n % every == 0:
                kept = (kept + [(game.save_state(), x, y)])[-most:]
            n += 1
        if y > ty + 0x10 and abs(x - tx) > 1:
            button = "UP"
        elif abs(x - tx) > 1:
            button = "LEFT" if x > tx else "RIGHT"
        else:
            button = "UP" if y > ty else "DOWN"
        game.press(button, 1)
        still = still + 1 if (x, y) == last else 0
        last = (x, y)
    return kept


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--caves", help="`all`, or cave values (LevelBlockAttrsB & $FC, $40 and up) separated by commas")
    ap.add_argument("--room", action="append", default=[], help="a dungeon room LxRR (3x4d); repeatable")
    ap.add_argument("--ow-room", action="append", default=[], help="an overworld room RR (24); repeatable")
    ap.add_argument("--target", action="append", default=[], help="X,Y to walk to in a room; repeatable")
    ap.add_argument("--place", help="X,Y to put Link at in the room before he walks (default: where he came in)")
    ap.add_argument("--setup", action="append", help="RAM writes before the walk (Name=value ...); repeatable")
    ap.add_argument("--near", type=int, default=24, help="pixels from the target where states start (24)")
    ap.add_argument("--every", type=int, default=2, help="a state every this many moving frames near it (2)")
    ap.add_argument("--most", type=int, default=6, help="states per target at most (6)")
    ap.add_argument("--until", help="a RAM condition (as moments.py's --when) that ends the walk: the event happened")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    from triforce._native import Game                        # pylint: disable=import-outside-toplevel
    from triforce.probe import Probe                         # pylint: disable=import-outside-toplevel
    sys.path.insert(0, str(HERE))
    import moments                                           # pylint: disable=import-outside-toplevel

    until = None
    if args.until:
        code, names = compile(args.until, "--until", "eval"), moments.ram_names()
        until = lambda game: moments.holds(code, names, game.ram())

    addresses = ram_addresses()
    setups = args.setup if args.setup is not None else DEFAULT_SETUPS
    args.out.mkdir(parents=True, exist_ok=True)
    index = args.out / "index.tsv"
    rows = index.read_text().rstrip("\n").split("\n") if index.is_file() else [
        "state\tplace\tsetup\ttarget\tlink_x\tlink_y"]
    added = len(rows)
    places = []
    if args.caves:
        game = Game(render=False, states_dir=str(STATES))
        game.load(str(STATES / "start.state"), randomize_rng=False)
        caves = (sorted({game.read(ATTRS_B + r) & 0xFC for r in range(0x80)} - set(range(0x40)))
                 if args.caves == "all" else [int(c, 0) for c in args.caves.split(",")])
        places += [(f"cave{c:02x}", ("cave", c), CAVE_TARGETS) for c in caves]
    targets = {f"t{i}": tuple(int(v, 0) for v in t.split(",")) for i, t in enumerate(args.target)}
    for room in args.room:
        level, _, rid = room.partition("x")
        places.append((f"room{level}x{rid}", ("room", int(level), int(rid, 16)), targets))
    places += [(f"ow{int(r, 16):02x}", ("ow", int(r, 16)), targets) for r in args.ow_room]
    start = tuple(int(v, 0) for v in args.place.split(",")) if args.place else None

    for place, where, place_targets in places:
        for setup in setups:
            writes = parse_setup(setup, addresses)
            for tname, target in place_targets.items():
                if where[0] == "cave":
                    game = Game(render=False, states_dir=str(STATES))
                    if not enter_cave(game, where[1]):
                        print(f"{place}: Link did not get in", file=sys.stderr)
                        break
                elif where[0] == "ow":
                    game = Game(render=False, states_dir=str(STATES))
                    if not enter_ow_room(game, where[1]):
                        print(f"{place}: Link did not get in", file=sys.stderr)
                        break
                else:
                    probe = Probe(STATES)
                    probe.enter_room(where[1], where[2])
                    game = probe.game
                if start:
                    game.apply_ram({"link_x": start[0], "link_y": start[1]})
                for addr, value in writes:
                    game.write(addr, value)
                states = walk(game, target, args.near, args.every, args.most, until)
                for count, (state, x, y) in enumerate(states):
                    at = f"_at{start[0]:02x}{start[1]:02x}" if start else ""
                    name = f"{place}{at}_{setup_label(setup)}_{tname}_{count}.state"
                    (args.out / name).write_bytes(state)
                    rows.append(f"{name}\t{place}\t{setup}\t{tname}\t{x}\t{y}")
                print(f"{place} [{setup_label(setup)}] {tname}: {len(states)} state(s)", flush=True)
    index.write_text("\n".join(rows) + "\n")
    print(f"{len(rows) - added} state(s) added to {args.out}")
    return 0 if len(rows) > added else 1


if __name__ == "__main__":
    sys.exit(main())
