"""Addresses of every label of zelda-asm: assembles the tree with cc65 and writes scripts/asmc/labels.tsv.

    python scripts/asmc/labels.py --cc65 ~/.cache/asmc/cc65/bin

The tree is copied to a temporary folder, the `.INCBIN` blobs are cut from the ROM (zelda-asm/src/bins.xml), the
eight banks are assembled with `ca65 -g` and linked with `ld65 -C Z.cfg --dbgfile`; the linked PRG must equal the
ROM's byte for byte. The debug file gives every label's value and segment: `labels.tsv` has one row per label,
`name  bank  address  offset  parent`: bank 0-7 for $8000-$BFFF, 7 for $C000-$FFFF, 1 for the bank 1 code run
from RAM at $6C90; offset = the label's byte in the PRG image; parent = the global label of a cheap `@` label.
Regenerate it after a rename or a label change in the tree.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "labels.tsv"


def rom_path():
    env = os.environ.get("TRIFORCE_ROM")
    if env:
        return Path(env)
    shared = Path(os.environ.get("TRIFORCE_SHARED") or Path.home() / "triforce-shared")
    for p in (shared / "rom/zelda.nes", ROOT / "roms/zelda.nes"):
        if p.is_file():
            return p
    sys.exit("ROM not found (set TRIFORCE_ROM)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc65", required=True, help="folder holding ca65 and ld65")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    rom = rom_path().read_bytes()[16:]
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        shutil.copytree(ROOT / "zelda-asm/src", src)
        for m in re.finditer(r"Offset='(\d+)' Length='(\d+)' FileName='([^']+)'", (src / "bins.xml").read_text()):
            off, n, name = int(m[1]), int(m[2]), m[3]
            (src / name).parent.mkdir(parents=True, exist_ok=True)
            (src / name).write_bytes(rom[off:off + n])
        objs = []
        for b in range(8):
            subprocess.run([f"{args.cc65}/ca65", "-g", "-I", ".", f"bank{b}.asm", "-o", f"bank{b}.o"], cwd=src, check=True)
            objs.append(f"bank{b}.o")
        subprocess.run([f"{args.cc65}/ld65", "-C", "Z.cfg", "--dbgfile", "z.dbg", "-o", "prg.bin", *objs], cwd=src,
                       check=True)
        if (src / "prg.bin").read_bytes() != rom[:0x20000]:
            sys.exit("the assembled PRG differs from the ROM")
        dbg = (src / "z.dbg").read_text().split("\n")
    segs, syms = {}, {}
    for line in dbg:
        kind, _, rest = line.partition("\t")
        fields = dict(f.split("=", 1) for f in rest.split(",") if "=" in f)
        if kind == "seg":
            segs[fields["id"]] = (fields["name"].strip('"'), int(fields["start"], 16), int(fields.get("ooffs", "0")))
        elif kind == "sym" and fields.get("type") == "lab" and "val" in fields and "seg" in fields:
            syms[fields["id"]] = fields
    rows = set()
    for f in syms.values():
        seg, start, ooffs = segs[f["seg"]]
        bank = int(seg[5:7])
        addr = int(f["val"], 16)
        parent = syms[f["parent"]]["name"].strip('"') if "parent" in f else ""
        rows.add((f["name"].strip('"'), bank, addr, ooffs + addr - start, parent))
    with open(args.out, "w") as out:
        out.write("name\tbank\taddress\toffset\tparent\n")
        for name, bank, addr, offset, parent in sorted(rows, key=lambda r: (r[1], r[2], r[4], r[0])):
            out.write(f"{name}\t{bank}\t${addr:04X}\t{offset}\t{parent}\n")
    print(f"{args.out}: {len(rows)} labels")


if __name__ == "__main__":
    main()
