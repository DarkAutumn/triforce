"""The annotated disassembly must stay equivalent to the code it was imported as.

`tools/asm.py check` compares every statement with a frozen canonical form; these tests prove the
check passes on the tree and fails when a label is redirected, half-renamed or an operand changes, and
that gen, check and rename keep the pseudo-C in c/ and tools/index/addresses.tsv in step with the source.

They need only the standard library and pytest, and live inside this tree beside the tool (not under the
repository's `tests/`, whose conftest loads the emulator module), so `pytest zelda-asm/tools` runs anywhere.
"""

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_LABEL = "CheckScreenEdge"      # upstream name, bank 7; found through the baseline


def run(root, *args):
    result = subprocess.run([sys.executable, str(root / "tools" / "asm.py"), *args],
                            capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr


def load_tool(root):
    spec = importlib.util.spec_from_file_location("zelda_asm_tool", root / "tools" / "asm.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def find_label(tool, root):
    """The current label that upstream called CheckScreenEdge, with its module and program."""
    prog = tool.Program(str(root))
    base = tool.load_baseline(str(root))
    row = next(b for b in base["labels"] if b["mod"] == 7 and b["name"] == UPSTREAM_LABEL)
    mod = prog.mods[7]
    label = next(l for l in prog.labels_at(mod)[row["pos"]] if l.kind == "global")
    return prog, mod, label


@pytest.fixture
def tree(tmp_path):
    copy = tmp_path / "zelda-asm"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("work", "__pycache__", ".pytest_cache"))
    return copy


def edit_line(path, line_no, old, new):
    lines = path.read_text().split("\n")
    assert old in lines[line_no - 1], lines[line_no - 1]
    lines[line_no - 1] = lines[line_no - 1].replace(old, new, 1)
    path.write_text("\n".join(lines))


def test_tree_passes_check():
    code, out = run(ROOT, "check")
    assert code == 0, out


def test_redirected_branch_is_caught(tree):
    tool = load_tool(tree)
    prog, mod, label = find_label(tool, tree)
    branches = ("BCC", "BCS", "BEQ", "BMI", "BNE", "BPL", "BVC", "BVS")
    stmt = next(s for s in mod.stmts[label.pos:] if s.head in branches)
    edit_line(Path(prog.src) / stmt.file, stmt.no, stmt.operand, label.name)      # branch to the routine's start
    code, out = run(tree, "check", "--quick")
    assert code == 1
    assert "%s:%d:" % (prog.rel(stmt.file), stmt.no) in out, out


def test_half_rename_is_caught(tree):
    tool = load_tool(tree)
    prog, mod, label = find_label(tool, tree)
    edit_line(Path(prog.src) / label.file, label.no, label.name + ":", label.name + "Renamed:")
    code, out = run(tree, "check", "--quick")
    assert code == 1
    assert label.name in out, out


def test_changed_operand_value_is_caught(tree):
    tool = load_tool(tree)
    prog, mod, label = find_label(tool, tree)
    stmt = next(s for s in mod.stmts[label.pos:] if s.operand.startswith("#$"))
    value = int(stmt.operand[2:], 16)
    edit_line(Path(prog.src) / stmt.file, stmt.no, stmt.operand, "#$%02X" % ((value + 1) & 0xFF))
    code, out = run(tree, "check", "--quick")
    assert code == 1
    assert "%s:%d:" % (prog.rel(stmt.file), stmt.no) in out, out


def test_where_translates_an_upstream_line():
    tool = load_tool(ROOT)
    _, _, label = find_label(tool, ROOT)
    code, out = run(ROOT, "where", "Z_%02d:3025" % 7)      # upstream bank 7 file, line 3025
    assert code == 0, out
    assert label.name in out, out


def first_c_citation(tool, root):
    """(path, line, match) of the first `Name  bank B $ADDR` citation in c/."""
    for path in tool.c_files(str(root)):
        for no, line in enumerate(Path(path).read_text().split("\n"), 1):
            m = tool.RE_CCITE.search(line)
            if m:
                return Path(path), no, m
    raise AssertionError("no citation in c/")


def test_gen_writes_ram_h(tree):
    ram_h = tree / "c" / "ram.h"
    ram_h.write_text("stale\n")
    code, out = run(tree, "gen")
    assert code == 0, out
    text = ram_h.read_text()
    assert "extern u8 MEM[0x10000];" in text, text[:2000]
    assert re.search(r"^#define GameMode +MEM\[0x0012\] ", text, re.M), text[:4000]
    assert "RAM[" not in text


def test_wrong_cited_address_in_c_is_caught(tree):
    tool = load_tool(tree)
    path, no, m = first_c_citation(tool, tree)
    wrong = "%04X" % ((int(m.group(3), 16) + 1) & 0xFFFF)
    edit_line(path, no, m.group(0), m.group(0)[:-4] + wrong)
    code, out = run(tree, "check")
    assert code == 1
    assert "%s:%d: `%s" % (path.relative_to(tree), no, m.group(1)) in out, out
    assert "%s is bank %s $%s" % (m.group(1), m.group(2), m.group(3)) in out, out


def test_rename_rewrites_c_and_addresses(tree):
    tool = load_tool(tree)
    path, _, m = first_c_citation(tool, tree)
    old = m.group(1)
    new = old + "Renamed"
    rows_before = (tree / "tools" / "index" / "addresses.tsv").read_text()
    cheap_rows = rows_before.count("\t%s\n" % old)
    assert ("\n%s\t" % old) in rows_before
    (tree.parent / "map.tsv").write_text("%s\t%s\n" % (old, new))
    code, out = run(tree, "rename", str(tree.parent / "map.tsv"))
    assert code == 0, out
    text = path.read_text()
    assert re.search(r"\b%s\b" % new, text) and not re.search(r"\b%s\b" % old, text), text[:2000]
    assert "asm:%s" % new in text or "%s  bank" % new in text
    rows = (tree / "tools" / "index" / "addresses.tsv").read_text()
    assert ("\n%s\t%s\t$%s\t" % (new, m.group(2), m.group(3))) in rows
    assert ("\n%s\t" % old) not in rows and rows.count("\t%s\n" % new) == cheap_rows
    code, out = run(tree, "check")
    assert code == 0, out


def test_c_locations_map_labels_to_their_c():
    tool = load_tool(ROOT)
    cloc = tool.c_locations(str(ROOT))

    def view(name, asm):
        return tool.c_view(str(ROOT), cloc, str(ROOT / "asm" / asm), name)

    def line(path, no):
        return Path(path).read_text().split("\n")[no - 1]

    path, no = view("Zora_TrySpawn", "bank4/zora-ow-inits.asm")         # a routine: its definition
    assert Path(path) == ROOT / "c" / "bank4" / "zora-ow-inits.c"
    assert line(path, no).startswith("void Zora_TrySpawn(")
    path, no = view("Dock_Update@Draw", "bank4/dock-raft.asm")           # a cheap label the C marks
    assert Path(path) == ROOT / "c" / "bank4" / "dock-raft.c"
    assert "asm:Dock_Update@Draw" in line(path, no)
    assert view("Zora_Update@DestroyIfDived", "bank4/zora-ow-inits.asm") is None    # not marked in the C
    assert view("Dodongo_BloatedWaitTimes", "bank4/dodongo.asm") is None          # a table
    assert view("Zora_TrySpawn", "bank4/dodongo.asm") is None                       # only the C beside its asm


def test_document_links_carry_the_c_view(tree):
    doc = tree / "docs" / "enemies.md"
    text = doc.read_text()
    m = re.search(r"`Zora_TrySpawn` \[\[asm\]\((\S+?#L\d+)\) · \[c\]\((\S+?)#L(\d+)\)\]", text)
    assert m, "no two-view link to Zora_TrySpawn"
    no = text[:m.start()].count("\n") + 1
    wrong = text[m.start():m.start(3)] + str(int(m.group(3)) + 1) + text[m.end(3):m.end()]
    doc.write_text(text.replace(m.group(0), wrong, 1))
    code, out = run(tree, "check")
    assert code == 1
    assert "docs/enemies.md:%d: c link of Zora_TrySpawn points to c/bank4/zora-ow-inits.c:%d" % (
        no, int(m.group(3)) + 1) in out, out
    doc.write_text(text.replace(m.group(0), "[`Zora_TrySpawn`](%s)" % m.group(1), 1))    # asm only
    code, out = run(tree, "check")
    assert code == 1
    assert "docs/enemies.md:%d: link to Zora_TrySpawn lacks its c view" % no in out, out
    code, out = run(tree, "gen")
    assert code == 0, out
    assert doc.read_text() == text
    code, out = run(tree, "gen")
    assert "gen: 0 file(s) written" in out, out
