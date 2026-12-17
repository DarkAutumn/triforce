"""Is 71 the floor? From real 9x42 arrivals, every two-leg walk with the swing pressed after t frames.

Paths: UP to row R then LEFT on (facing left at the swing once the second leg starts), or LEFT to column C then UP on
(facing up); the first leg's button is held through the scene too (the game reads the pad a couple of frames before
the fight's phase 2, measure's control). The swing (A) is pressed on frame t after control for t in T; the first
hit's frame after control is recorded. search.py OUT.json STATE...
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure import B, Line, Tracker  # noqa: E402

ROWS = [0x5D, 0x65, 0x6D, 0x75, 0x7D, 0x85, 0x8D, 0x95, 0xA5]
COLS = [0x40, 0x48, 0x50, 0x58, 0x60, 0x68, 0x70, 0x78]
T = range(40, 80)


def control_state(state, scene):
    g = Line(state)
    while not g.v.control():
        g.step(scene)
    return bytes(g.lg.state_file())


def path_buttons(v, kind, target):
    x, y, _ = v.link()
    if kind == "up-left":
        return "UP" if y > target else "LEFT"
    return "LEFT" if x > target else "UP"


def trial(cstate, kind, target, t):
    g = Line(cstate)
    g.t = Tracker(g.v)
    for _ in range(t):
        g.step("NONE" if g.v.r("ObjShoveDir") else path_buttons(g.v, kind, target))
        if g.t.died or g.t.hurts:
            return None, g.t.hurts
    g.step("A")
    for _ in range(16):
        if g.t.hit is not None:
            break
        g.step("NONE")
    return g.t.hit, g.t.hurts


def main():
    out = {}
    for s in sys.argv[2:]:
        best = []
        for kind, targets in (("up-left", ROWS), ("left-up", COLS)):
            cs = control_state(Path(s).read_bytes(), "UP" if kind == "up-left" else "LEFT")
            for target in targets:
                hits = [(hit, kind, hex(target), t, hurts) for t in T
                        for hit, hurts in [trial(cs, kind, target, t)] if hit is not None]
                if hits:
                    best.append(min(hits))
        best.sort()
        out[Path(s).name] = best
        print(Path(s).name, best[:6], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
