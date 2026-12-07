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

GAME_MODE, LINK_X, LINK_Y = 0x12, 0x70, 0x84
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


def walk(game, target, near, every, most):
    """Walks Link to `target` (x, y): up into the room's open floor (to 16 pixels below the target's row), across,
    then to it, until he is on it or stands still (the person's text holds him at first: `STUCK_FRAMES`; once near,
    20 frames: he can go no closer). Returns the last `most` of the states taken from `near` pixels away, once
    every `every` frames that moved him: [(state bytes, x, y)]."""
    tx, ty = target
    still, last, n, kept = 0, None, 0, []
    for _ in range(WALK_FRAMES):
        x, y = game.read(LINK_X), game.read(LINK_Y)
        is_near = abs(x - tx) + abs(y - ty) <= near
        if (x, y) == (tx, ty) or still > (20 if is_near else STUCK_FRAMES):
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
    ap.add_argument("--target", action="append", default=[], help="X,Y to walk to in a --room; repeatable")
    ap.add_argument("--setup", action="append", help="RAM writes before the walk (Name=value ...); repeatable")
    ap.add_argument("--near", type=int, default=24, help="pixels from the target where states start (24)")
    ap.add_argument("--every", type=int, default=2, help="a state every this many moving frames near it (2)")
    ap.add_argument("--most", type=int, default=6, help="states per target at most (6)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    from triforce._native import Game                        # pylint: disable=import-outside-toplevel
    from triforce.probe import Probe                         # pylint: disable=import-outside-toplevel

    addresses = ram_addresses()
    setups = args.setup if args.setup is not None else DEFAULT_SETUPS
    args.out.mkdir(parents=True, exist_ok=True)
    rows = ["state\tplace\tsetup\ttarget\tlink_x\tlink_y"]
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

    for place, where, place_targets in places:
        for setup in setups:
            writes = parse_setup(setup, addresses)
            for tname, target in place_targets.items():
                if where[0] == "cave":
                    game = Game(render=False, states_dir=str(STATES))
                    if not enter_cave(game, where[1]):
                        print(f"{place}: Link did not get in", file=sys.stderr)
                        break
                else:
                    probe = Probe(STATES)
                    probe.enter_room(where[1], where[2])
                    game = probe.game
                for addr, value in writes:
                    game.write(addr, value)
                states = walk(game, target, args.near, args.every, args.most)
                for count, (state, x, y) in enumerate(states):
                    name = f"{place}_{setup_label(setup)}_{tname}_{count}.state"
                    (args.out / name).write_bytes(state)
                    rows.append(f"{name}\t{place}\t{setup}\t{tname}\t{x}\t{y}")
                print(f"{place} [{setup_label(setup)}] {tname}: {len(states)} state(s)", flush=True)
    (args.out / "index.tsv").write_text("\n".join(rows) + "\n")
    print(f"{len(rows) - 1} state(s) in {args.out}")
    return 0 if len(rows) > 1 else 1


if __name__ == "__main__":
    sys.exit(main())
