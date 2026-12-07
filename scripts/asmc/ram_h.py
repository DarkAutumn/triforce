"""Writes zelda-asm/c/ram.h from the RAM symbols of zelda-asm/src/*.inc.

    python scripts/asmc/ram_h.py

Every `Name := $addr  ; meaning` becomes `#define Name RAM[0xADDR]` (one byte) or `#define Name (&RAM[0xADDR])`
(an array: the meaning starts with `[N]` or says "per slot"), with the meaning's first line as its comment, in
the files' order and under their section rules. The PPU and APU/controller registers ($2000-$401F) become an
enum of register numbers for hw_read / hw_write. Run it after a rename or a new symbol.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "zelda-asm/src"
OUT = ROOT / "zelda-asm/c/ram.h"
FILES = ("Variables.inc", "CommonVars.inc", "ObjVars.inc", "CaveVars.inc", "BeginEndVars.inc")
DEF = re.compile(r"^([A-Za-z_]\w*)\s*:=\s*\$([0-9A-Fa-f]+)\s*(?:;\s*(.*))?$")
SECTION = re.compile(r"^;\s*-{2,}\s*(.*?)\s*-{2,}\s*$")

HEAD = """\
/* ram.h: the game's RAM by name. Same names and addresses as the .inc files in src (index/ram.md lists them by
 * address).
 *
 * RAM[] is the console's memory as the code sees it: $0000-$07FF CPU RAM, $6000-$7FFF cartridge RAM.
 * A one-byte variable is a name for its byte:        GameMode = 5;        is   LDA #$05 / STA GameMode
 * An array is a name for its first byte:             ObjX[x] += 1;        is   INC ObjX, X
 *   Object slot arrays are parallel arrays indexed by the object slot (x), exactly as in RAM: ObjX[slot],
 *   ObjY[slot], ObjDir[slot] ... A struct per object would read better but would not be the game's layout:
 *   the arrays differ in length ([20], [19], [13] slots), the per-type aliases in ObjVars.inc rename one array
 *   for one object type, and the code reads neighbours (ObjType+1, X is ObjType[x + 1]).
 * Several names on one address are aliases (the same byte used differently by different object types).
 * Zero page $00-$0F has no names in the source: it is Tmp[0x00]..Tmp[0x0F] here (zelda.h).
 * Hardware registers are not RAM: they are the enum at the end, used with hw_read() / hw_write().
 */
#ifndef ZELDA_RAM_H
#define ZELDA_RAM_H

typedef unsigned char u8;
typedef signed char s8;
typedef unsigned short u16;

extern u8 RAM[0x8000];
"""


def render():
    """The text of ram.h."""
    lines = [HEAD]
    hw = []
    for name in FILES:
        lines.append(f"\n/* ======== {name} ======== */\n")
        for raw in (SRC / name).read_text().split("\n"):
            m = SECTION.match(raw)
            if m:
                lines.append(f"\n/* ---- {m[1]} ---- */\n")
                continue
            m = DEF.match(raw)
            if not m:
                continue
            sym, addr, meaning = m[1], int(m[2], 16), (m[3] or "").strip()
            if 0x2000 <= addr < 0x4020:
                hw.append((sym, addr, meaning))
                continue
            if addr >= 0x8000:
                continue
            array = meaning.startswith("[") or "per slot" in meaning or "per object slot" in meaning
            value = f"(&RAM[0x{addr:04X}])" if array else f"RAM[0x{addr:04X}]"
            comment = meaning.replace("*/", "* /")
            lines.append(f"#define {sym:<34} {value:<16} /* {comment} */\n")
    lines.append("\n/* ======== Hardware registers (Variables.inc): hw_write(PpuAddr, v), hw_read(Ctrl1) ======== */\n")
    lines.append("enum HwReg {\n")
    for sym, addr, meaning in hw:
        lines.append(f"    {sym:<16} = 0x{addr:04X},  /* {meaning} */\n")
    lines.append("};\n\n#endif\n")
    return "".join(lines)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render())
    print(f"{OUT}: written")


if __name__ == "__main__":
    main()
