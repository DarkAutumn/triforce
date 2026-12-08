"""Start states for the C proof cut from real games: a few frames before a moment found by a RAM condition.

    .venv/bin/python scripts/asmc/moments.py REPLAYS... --when 'CurLevel == 3 and ObjType[5] == 0x5D' \
        --before 1-6 --out scripts/asmc/states/manhandla-last-hand [--per-replay 1] [--limit 8]

Random play, sweeps and forced calls do not reach live but rare code: a boss's death, an item pickup, the ending.
The team's replays (`replays/`, TFREPLAY) do. Each replay (a folder stands for its *.tfreplay files, in name
order) is played on the emulator (`_native.ReplayPlayer`); a moment is a frame where the condition becomes true
(false on the frame before). For each moment, the machine `--before` frames earlier (each value of the list or
range) is written as a TFZSTATE file the recorder's spec can list (`prove.py --extra-states DIR`); with the
event a frame or two away (a sword already swung), the recorder's random input still meets it. `--per-replay`
moments per replay, `--limit` in all; a replay stops playing once it has given its share.

The condition is a Python expression over RAM by the names of zelda-asm/c/ram.h: a one-byte variable is its
value (`CurLevel`, `RoomId`), an array its bytes from its first address (`ObjType[5]`), `MEM[addr]` any byte
(RAM $0000-$07FF, battery RAM $6000-$7FFF). Writes OUT/index.tsv: state file, replay, moment frame, frames
before, condition.
"""

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAM_H = ROOT / "zelda-asm/c/ram.h"


def ram_names():
    """{name: (address, is_array)} of zelda-asm/c/ram.h."""
    names = {}
    for m in re.finditer(r"^#define (\w+)\s+(\(&)?MEM\[0x([0-9A-Fa-f]+)\]", RAM_H.read_text(), re.M):
        names[m[1]] = (int(m[3], 16), bool(m[2]))
    return names


def index(addr):
    """The offset of a RAM or battery RAM address in `ReplayPlayer.ram()` (RAM, then PRG-RAM from $6000)."""
    if addr < 0x800:
        return addr
    if 0x6000 <= addr < 0x8000:
        return addr - 0x6000 + 0x800
    raise IndexError(f"${addr:04X} is not RAM or battery RAM")


class Bytes:
    """RAM from `base` on, indexed as the C indexes MEM or an array."""

    def __init__(self, ram, base=0):
        self.ram, self.base = ram, base

    def __getitem__(self, i):
        return int(self.ram[index(self.base + i)])


BUILTINS = {"range": range, "sum": sum, "any": any, "all": all, "len": len, "min": min, "max": max}


def used_names(code):
    """The names a compiled condition reads, in it and in its generator expressions."""
    names = set(code.co_names)
    for const in code.co_consts:
        if hasattr(const, "co_names"):
            names |= used_names(const)
    return names


def scope(code, names, ram):
    """The globals a condition sees: the ram.h variables it uses, read from `ram` (a one-byte variable is its
    value, an array its bytes from its first address), `MEM`, and a few builtins."""
    out = {"__builtins__": BUILTINS, "MEM": Bytes(ram)}
    for name in used_names(code):
        if name in names:
            addr, is_array = names[name]
            out[name] = Bytes(ram, addr) if is_array else int(ram[index(addr)])
        elif name not in BUILTINS and name != "MEM":
            raise NameError(f"{name}: not a variable of zelda-asm/c/ram.h")
    return out


def frames_before(text):
    """`1-6` or `1,2,4`: the frames before a moment to cut states at."""
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    if not out or min(out) < 0:
        sys.exit("--before: frame counts of 0 or more (1-6, or 1,2,4)")
    return sorted(set(out))


def replay_files(paths):
    files = []
    for p in map(Path, paths):
        files += sorted(p.glob("*.tfreplay")) if p.is_dir() else [p]
    return files


def holds(code, names, ram):
    """Whether the compiled condition holds on `ram` (RAM, then PRG-RAM, as ReplayPlayer.ram() and Game.ram())."""
    return bool(eval(code, scope(code, names, ram)))


def find_moments(player, names, code, want):
    """Frames (inputs run so far) at which the condition became true, at most `want`."""
    moments, was = [], None
    while len(moments) < want and player.step(1):
        now = holds(code, names, player.ram())
        if now and was is False:
            moments.append(player.frame)
        was = now
    return moments


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("replays", nargs="+", help="TFREPLAY files or folders of them")
    ap.add_argument("--when", required=True, help="the condition (a Python expression over ram.h names)")
    ap.add_argument("--before", default="1-6", help="frames before each moment to cut a state at (default 1-6)")
    ap.add_argument("--out", type=Path, required=True, help="folder for the states and index.tsv")
    ap.add_argument("--per-replay", type=int, default=1, help="moments taken from one replay (default 1)")
    ap.add_argument("--limit", type=int, default=8, help="moments in all (default 8)")
    ap.add_argument("--states-dir", type=Path, help="where a replay recorded from a named state finds it")
    args = ap.parse_args(argv)
    from triforce import _native  # pylint: disable=import-outside-toplevel

    names = ram_names()
    code = compile(args.when, "--when", "eval")
    before = frames_before(args.before)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, taken = ["state\treplay\tmoment_frame\tframes_before\tcondition"], 0
    for path in replay_files(args.replays):
        if taken >= args.limit:
            break
        data = path.read_bytes()
        player = _native.ReplayPlayer(data, args.states_dir)
        moments = find_moments(player, names, code, min(args.per_replay, args.limit - taken))
        cuts = sorted({m - b for m in moments for b in before if m - b >= 0})
        states = _native.replay_cut_states(data, cuts, args.states_dir) if cuts else {}
        for m in moments:
            for b in before:
                if m - b in states:
                    name = f"{path.stem}_f{m}_b{b}.state"
                    (args.out / name).write_bytes(states[m - b][0])
                    rows.append(f"{name}\t{path.name}\t{m}\t{b}\t{args.when}")
        taken += len(moments)
        print(f"{path.name}: {len(moments)} moment(s) {moments}", flush=True)
    (args.out / "index.tsv").write_text("\n".join(rows) + "\n")
    print(f"{taken} moment(s), {len(rows) - 1} state(s) in {args.out}")
    return 0 if taken else 1


if __name__ == "__main__":
    sys.exit(main())
