"""The pseudo-C of zelda-asm/c and its proof (scripts/asmc).

Without the ROM: the prover finds the translated routines and the external prototypes; mutants are made of a
C file; the generated prototypes are current (protos.py --check). With the ROM: the C compiles into the harness
and a C change that alters behaviour fails a recorded case. With the ROM and target/release/tf: a small proof
of every tier (played, swept, forced) agrees on every case.

A test that depends on which routines are translated runs on a pinned C tree (`pilot`: the live headers and
the pilot's C files kept in tests/asmc_pilot), never on the live zelda-asm/c/, which grows as slices translate.
"""

import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from .conftest import require_rom

ROOT = Path(__file__).resolve().parents[1]
ASMC = ROOT / "scripts/asmc"
TF = ROOT / "target/release/tf"
PILOT = Path(__file__).resolve().parent / "asmc_pilot"


def load(name):
    spec = importlib.util.spec_from_file_location(f"asmc_{name}", ASMC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def pilot(tmp_path):
    """prove.py on a pinned C tree: the live headers (zelda.h, ram.h, ...) and the pilot's C files as of Dec 8
    (tests/asmc_pilot: Walker_Move, Goriya_Update, Mode_Update, the controller reads, the transfers, the
    shooters), so what is translated does not move as the slices translate more."""
    prove = load("prove")
    cdir = tmp_path / "pilot-c"
    shutil.copytree(prove.CDIR, cdir, ignore=shutil.ignore_patterns("*.c", "bank*"))
    shutil.copytree(PILOT, cdir, dirs_exist_ok=True)
    prove.CDIR = cdir
    return prove


def test_the_prover_reads_the_c(tmp_path):
    prove = pilot(tmp_path)
    translated, inlined, externals = prove.read_c()
    assert set(translated) == {
        "Goriya_Update", "Input_ReadControllers", "Input_ReadOneController", "Mode_Update", "Obj_MoveByQSpeed",
        "Shooter_Shoot", "Shooter_ShootIfWanted", "Shooter_ShootLimited", "Transfer_SendCurBuf", "Transfer_WriteBuf",
        "Transfer_WriteRecord", "Walker_Move", "Walker_SetInputDirAndTryThrowBoomerang"}
    assert "Shooter_ReturnDidNotShoot" in inlined
    assert "Walker_CheckTileCollision" in externals
    assert prove.params("u8 goriya_index /*X*/, bool carry_in /*C*/, u8 *slot /*Y*/, u8 *y /*Y in-out*/") == [
        ("X", False, False), ("C", False, False), ("Y", True, False), ("Y", True, True)]


def test_a_register_handed_back_unchanged_on_some_path_is_also_an_input():
    """Collision_CheckMonsterVsWeaponsAndLink's invincibility exit leaves the caller's X and Y; the early exits of
    Link_CheckMonsterTouch_NoReset return the entry Y. The prototypes take those entry values."""
    protos = load("protos")
    lines = {p[0]: (line, p) for line in (protos.OUT_H.read_text().split("\n")) if (p := protos.parse_proto(line))}
    line, (_, ins, outs) = lines["Collision_CheckMonsterVsWeaponsAndLink"]
    assert "/*X in-out*/" in line and "/*Y in-out*/" in line and {"X", "Y"} <= ins & outs
    line, (_, ins, outs) = lines["Link_CheckMonsterTouch_NoReset"]
    assert "returns Y" in line and "/*Y*/" in line and "Y" in ins and "Y" in outs
    # A write the analysis misses on a path (a loop that runs at least once) is named in names.tsv: no in-out.
    line, _ = lines["Obj_FindEmptyMonsterSlot"]
    assert "in-out" not in line


def test_an_in_out_parameter_starts_at_the_entry_value(tmp_path):
    require_rom()
    prove = pilot(tmp_path)
    labels = prove.Labels()
    translated, _, externals = prove.read_c()
    ps = prove.params("u8 *x /*X in-out*/, u8 *y /*Y in-out*/")
    externals["Collision_CheckMonsterVsWeaponsAndLink"] = ("void", ps, "")
    translated["Collision_CheckMonsterVsWeaponsAndLink"] = ("void", ps, "", prove.CDIR / "none.c")
    prove.write_generated(tmp_path, labels, translated, externals, ["Collision_CheckMonsterVsWeaponsAndLink"])
    stubs, targets = (tmp_path / "stubs.c").read_text(), (tmp_path / "targets.c").read_text()
    assert "{-1, (int)*p0, (int)*p1, -1, -1, -1, -1}" in stubs     # the C's X and Y are checked at the call
    assert "u8 out0 = in[1];" in targets and "u8 out1 = in[2];" in targets


def test_a_handed_back_input_is_compared_only_where_the_caller_reads_it(tmp_path):
    """Dec 7 (AsmC7): Mode5Play_UpdateWorld calls Collision_CheckMonsterVsWeaponsAndLink with a left-over Y. The
    caller does not read Y after the call, so the value does not matter there and is not compared; only the calls
    whose caller reads it after count (the liveness: a register handed back is live before a call only when it is
    live after it). (Link_DrawBetweenRooms' X, the other example, was an artefact of opaque Item_DrawObject.)"""
    require_rom()
    prove = pilot(tmp_path)
    sites = prove.passthrough_sites()
    assert "Link_DrawBetweenRooms" not in sites
    only, table = sites["Collision_CheckMonsterVsWeaponsAndLink"]
    y = 1 << prove.REGS.index("Y")
    assert only == y and len(table) > 10 and [site for site, live in table.items() if live] == [(4, 0xAB8B)]
    labels = prove.Labels()
    translated, _, externals = prove.read_c()
    prove.write_generated(tmp_path, labels, translated, externals, [], sites=sites)
    stubs = (tmp_path / "stubs.c").read_text()
    assert f"sites_Collision_CheckMonsterVsWeaponsAndLink[] = {{{{0xAB8B, 4, {y}}}}};" in stubs
    assert f", {y}, sites_Collision_CheckMonsterVsWeaponsAndLink, 1, r);" in stubs


def test_mutants_swap_comparisons_and_step_numbers(tmp_path):
    prove = pilot(tmp_path)
    ids = [mid for mid, _ in prove.mutants(prove.CDIR / "bank4/goriya.c")]
    assert any("< -> <=" in mid for mid in ids) and any(">= -> >" in mid for mid in ids)
    assert any("0x51 -> 0x52" in mid for mid in ids)
    assert not any("ASL" in mid for mid in ids)        # comments are not mutated
    # Named by the line's text, not its number: unique, and the same after lines are added above.
    assert len(set(ids)) == len(ids) and all(mid.startswith("bank4/goriya.c: `") for mid in ids)
    path = prove.CDIR / "bank4/goriya.c"
    assert [mid for mid, _ in prove.mutants(path, "/* a line added */\n\n" + path.read_text())] == ids


def test_a_mutant_is_never_killed_by_the_clock_alone():
    """Dec 25 (credits.c): two mutants that cannot change a result were scored killed on a loaded machine (job
    #11555) and survived on a quiet one (#11563): a run past its time limit counted as a kill. A mutant that reaches
    the limit beside the others is late and runs again alone with ten times the limit; its cases then decide, and
    only one that still does not end is named `loops`."""
    prove = load("prove")
    done = lambda code: subprocess.CompletedProcess([], code, "", "")
    calls = []

    def runs(*codes):
        """A mutant's `run`: the given return codes in order, each call's (timeout, cases) noted."""
        left = list(codes)
        calls.clear()
        return lambda timeout, only: (calls.append((timeout, only)), done(left.pop(0)))[1]

    late, fail, ok = prove.TIMED_OUT, 1, 0
    assert late not in (fail, ok)
    # Beside the others: a failing case kills, the killers of the latest mutants first; passing every case survives.
    assert prove.mutant_verdict(runs(fail), 10.0, first=[7, 9])[0] == "killed" and calls == [(10.0, [7, 9])]
    assert prove.mutant_verdict(runs(ok, fail), 10.0, first=[7])[0] == "killed"
    assert calls == [(10.0, [7]), (10.0, None)]
    assert prove.mutant_verdict(runs(ok, ok), 10.0, first=[7])[0] == "survives"
    assert prove.mutant_verdict(runs(ok), 10.0)[0] == "survives" and calls == [(10.0, None)]
    # The limit reached, on the killers or on all the cases: late, never killed.
    assert prove.mutant_verdict(runs(late), 10.0, first=[7])[0] == "late" and len(calls) == 1
    assert prove.mutant_verdict(runs(ok, late), 10.0, first=[7])[0] == "late"
    assert prove.mutant_verdict(runs(late), 10.0)[0] == "late"
    # Alone, with ten times the limit, on every case: the cases decide; still not ended, it loops.
    assert prove.late_verdict(runs(ok), 10.0) == "survives" and calls == [(prove.LOOP_TIMES * 10.0, None)]
    assert prove.LOOP_TIMES == 10
    assert prove.late_verdict(runs(fail), 10.0) == "killed"
    assert prove.late_verdict(runs(late), 10.0) == "loops"


def test_a_harness_past_its_time_limit_is_told_from_a_failing_case(tmp_path):
    """run_harness: a run stopped at its limit returns TIMED_OUT, a failing case 1 (a stand-in harness that
    sleeps, and one that fails at once)."""
    prove = load("prove")
    (tmp_path / "prg.bin").write_bytes(b"")
    harness = tmp_path / "harness"
    harness.write_text("#!/bin/sh\nsleep 5\n")
    harness.chmod(0o755)
    assert prove.run_harness(tmp_path, tmp_path / "cases.bin", timeout=0.2).returncode == prove.TIMED_OUT
    harness.write_text("#!/bin/sh\necho 'case 0 X 0 0 0 FAIL 0 no'\nexit 1\n")
    run = prove.run_harness(tmp_path, tmp_path / "cases.bin", timeout=5)
    assert run.returncode == 1 and "FAIL" in run.stdout


def test_generated_prototypes_are_current():
    result = subprocess.run([sys.executable, str(ASMC / "protos.py"), "--check"], capture_output=True, text=True)
    if "ROM not found" in result.stdout + result.stderr:
        require_rom()
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_routine_running_into_a_label_with_its_own_push_owns_that_code():
    """Dec 7 (AsmC1): Item_DrawObject does `PHA ... BCC Item_DrawObject_PopAndReturn` (PLA / RTS): a branch into
    another label with a byte of its own on the stack, which made it opaque (inputs A X Y). The made-up Y input put
    Y live before its calls, so Cave_DrawWares, calling it in a loop without setting Y, took Y as an input and
    compared it (`Item_DrawObject: Y = $02 in C, $01 in the game`, about 20k cases). Running into the label
    makes that code Item_DrawObject's own: not opaque, inputs A and X, no caller hands it a Y."""
    require_rom()
    prove = load("prove")
    prog, _ = prove.analysis()
    by = {r.name: r for r in prog.routines.values() if r.is_global}
    draw = by["Item_DrawObject"]
    assert not draw.opaque and [prog.labels.at[k] for k in draw.through] == ["Item_DrawObject_PopAndReturn"]
    h = (prove.CDIR / "zelda.h").read_text()
    assert "void Item_DrawObject(u8 item_id /*A*/, u8 x_in /*X*/);" in h
    assert "void Cave_DrawWares(void);" in h and "void Person_DrawLifeOrMoneyItems(void);" in h


def test_a_label_only_passed_over_is_part_of_its_routine():
    """Dec 8 (AsmC1): Save_FileBChecksums ($6D9C) lies inside ModeBCave_Init_Sub7_EnterCave, after its PHA and
    before the PLA; nothing calls or jumps to it (its bytes are also save file B's checksums). The proof gave it
    ModeBCave's 612 played calls, as if passing over its label were a call, and an (A, X, Y) prototype from its
    opaque bytes. A label no call, jump or table reaches that another routine's flow runs through is part of that
    routine: `void Save_FileBChecksums(void)`, noted, and no target of the proof."""
    require_rom()
    prove = load("prove")
    prog, _ = prove.analysis()
    owned = {prog.labels.at[k]: owner for k, owner in prog.owned().items()}
    assert owned["Save_FileBChecksums"] == "ModeBCave_Init_Sub7_EnterCave"
    assert owned["Item_DrawObject_PopAndReturn"] == "Item_DrawObject"
    assert "ModeBCave_Init_Sub7_EnterCave" not in owned and "Save_FileBChecksums" in prove.owned_labels()
    h = (prove.CDIR / "zelda.h").read_text()
    assert "void Save_FileBChecksums(void);  /* part of ModeBCave_Init_Sub7_EnterCave: never called */" in h


def build_harness(prove, out):
    labels = prove.Labels()
    translated, _, externals = prove.read_c()
    prove.write_generated(out, labels, translated, externals, sorted(translated))
    prove.build(out, os.environ.get("CC", "cc"))


def test_a_routines_instructions_are_what_control_flow_reaches():
    """Dec 7: Obj_DecreaseOrbitAngle, bank 4's last label, counted 2,908 instructions (its label's bytes run over
    the reset stub, the padding and the vectors); the $FF filler after Dodongo_Draw_Return's RTS and after
    World_UpdateHeartsAndRupees' JMP was decoded as code. Only what control flow reaches counts, and a routine's
    range ends at its last instruction."""
    require_rom()
    prove = load("prove")
    labels, prg = prove.Labels(), prove.prg_image()
    counts = {n: len(prove.instructions(labels, n, prg)) for n in
              ("Obj_DecreaseOrbitAngle", "Dodongo_Draw_Return", "World_UpdateHeartsAndRupees", "Walker_Move")}
    assert counts == {"Obj_DecreaseOrbitAngle": 10, "Dodongo_Draw_Return": 1, "World_UpdateHeartsAndRupees": 4,
                      "Walker_Move": 85}
    assert labels.ranges_of("Obj_DecreaseOrbitAngle") == [[4, 0xB459, 0xB46E]]
    assert labels.ranges_of("Dodongo_Draw_Return") == [[4, 0x9B00, 0x9B00]]


def test_code_without_a_label_of_its_own_belongs_to_every_routine_that_reaches_it():
    """Dec 7: ranges cut at the next global label made code reached past it nobody's, and a branch into it was
    recorded as a call. AsmC5: Link_ModifyDirOnGridLine branches (`BNE :++`) to the code after Link_SetInputDir's
    RTS ($B3AF) and back to its neighbour's RTS ($B38C): `C returns, the game calls $B3AF`, 15,528 calls. AsmC4a:
    Wanderer_MoveAndTurn's `BEQ :+` jumps past the lone RTS labelled Wanderer_Return ($80A3) to the rest of its body
    ($80A4): `C returns, the game calls $80A4` in every wanderer. That code is each reaching routine's (the C
    inlines it); a routine that never reaches it keeps its own range."""
    require_rom()
    prove = load("prove")
    labels, prg = prove.Labels(), prove.prg_image()
    assert labels.ranges_of("Link_ModifyDirOnGridLine") == [[5, 0xB38D, 0xB3A8], [5, 0xB38C, 0xB38C],
                                                            [5, 0xB3AF, 0xB3F3]]
    assert labels.ranges_of("Link_SetInputDir") == [[5, 0xB3AB, 0xB3AE]]
    assert {0xB38C, 0xB3AF, 0xB3F3} <= {pc for pc, _ in prove.instructions(labels, "Link_ModifyDirOnGridLine", prg)}
    move, ret = labels.ranges_of("Wanderer_MoveAndTurn"), labels.ranges_of("Wanderer_Return")
    assert move[0][1:] == [0x8094, 0x80A2] and any(f <= 0x80A4 <= l for _, f, l in move[1:]), move
    assert ret == [[4, 0x80A3, 0x80A3]], ret


def test_a_run_judges_the_inlined_labels_of_its_own_files(tmp_path):
    """A run restricted to walker-move.c judges Flute_Wield_Return (written inline there), not other files' shared
    returns (Shooter_ReturnDidNotShoot), which no call of it runs."""
    prove = pilot(tmp_path)
    translated, inlined, _ = prove.read_c()
    assert prove.inlined_in_scope(["Walker_Move"], translated, inlined) == ["Flute_Wield_Return"]
    assert "Shooter_ReturnDidNotShoot" in prove.inlined_in_scope(["Shooter_Shoot"], translated, inlined)


def test_a_poke_names_its_bytes():
    prove = load("prove")
    assert prove.poke_writes("SelectedItemSlot=15 InvLetter=1 MEM[0x0700]=0xA9") == [
        [0x0656, 15], [0x0666, 1], [0x0700, 0xA9]]


def test_the_c_builds_into_the_harness(tmp_path):
    require_rom()
    prove = pilot(tmp_path)
    build_harness(prove, tmp_path)
    assert (tmp_path / "harness").is_file()


def tf_newer_source():
    """A source of target/release/tf changed since tf was built (cargo's dep-info, tf.d, lists them), or None."""
    dep_info = TF.with_suffix(".d")
    if not dep_info.is_file():
        return None
    built = TF.stat().st_mtime
    sources = dep_info.read_text().split(":", 1)[1].replace("\\ ", "\0").split()
    for source in (Path(s.replace("\0", " ")) for s in sources):
        if not source.is_file() or source.stat().st_mtime > built:
            return source
    return None


def test_a_small_proof_agrees_and_catches_a_change(tmp_path, monkeypatch):
    require_rom()
    if not TF.is_file():
        pytest.skip("target/release/tf is not built: run triforce job build")
    newer = tf_newer_source()
    assert newer is None, f"tf is older than its sources ({newer}): run triforce job build"
    prove = pilot(tmp_path)
    out = tmp_path / "out"
    assert prove.main(["--only", "walker-move.c", "--cases", "20", "--states", "60", "--sweep", "1",
                       "--forced", "10", "--out", str(out), "--tf", str(TF)]) in (0, 1)
    summary = json.loads((out / "summary.json").read_text())
    moves = summary["Walker_Move"]
    assert moves["mismatch"] == 0 and moves["played"] >= 20 and moves["swept"] > 0 and moves["forced"] > 0
    assert set(moves["unswept"]) == {"long", "budget", "random", "cut_short", "callee_reads", "no_own_reads"}

    # The same cases fail a C whose grid cell for Link is off by one.
    cdir = tmp_path / "c"
    shutil.copytree(prove.CDIR, cdir)
    path = cdir / "bank7/walker-move.c"
    path.write_text(path.read_text().replace("#define LinkGridCell    0x08", "#define LinkGridCell    0x07"))
    monkeypatch.setattr(prove, "CDIR", cdir)
    prove.build(out, os.environ.get("CC", "cc"), cdir)
    assert prove.run_harness(out, out / "cases.bin", first_fail=True).returncode == 1


def test_a_moment_condition_reads_ram_by_its_names():
    moments = load("moments")
    ram = bytearray(0x2800)
    ram[0x10], ram[0xEB], ram[0x034F + 5] = 3, 0x4D, 0x5D
    ram[0x800 + 0x6A7E - 0x6000] = 0x80                             # battery RAM $6000- follows RAM at $800
    names = moments.ram_names()
    holds = lambda text: moments.holds(compile(text, "test", "eval"), names, ram)
    assert holds("CurLevel == 3 and RoomId == 0x4D and ObjType[5] == 0x5D")
    assert holds("MEM[0x6A7E] == 0x80")
    assert holds("sum(ObjType[s] == 0x5D for s in range(1, 12)) == 1")       # names inside a generator
    assert moments.frames_before("1-3,6") == [1, 2, 3, 6]
    with pytest.raises(NameError):
        holds("NoSuchVariable")


def test_places_walks_link_up_to_a_caves_ware():
    """Link is put in cave $6C (the game start's room 0x77 given that cave) and walks up to its left ware: the states
    kept are near it, the last the closest."""
    require_rom()
    places = load("places")
    from triforce._native import Game
    game = Game(render=False, states_dir=str(places.STATES))
    assert places.enter_cave(game, 0x6C)
    target = places.CAVE_TARGETS["ware0"]
    states = places.walk(game, target, 24, 2, 4)
    assert len(states) == 4
    distance = [abs(x - target[0]) + abs(y - target[1]) for _, x, y in states]
    assert max(distance) <= 24 and distance[-1] == min(distance)


def diff_record(items):
    """A recorder diff: count, then (address, value) triples."""
    return struct.pack("<I", len(items)) + b"".join(struct.pack("<HB", a, v) for a, v in items)


def mode_update_case(labels, prg, mode, tier=0, bank=None, absorbed=None, listed=True):
    """A hand-made recorded case of Mode_Update (GameMode = `mode`, entry bank 7): an absorbed stretch writing
    `absorbed` to $00 on, if given; the call of the mode's handler with `bank` mapped (the handler's own by default),
    its diff listing TableJump's bytes [00]-[03] when `listed`; the return."""
    table = labels.get("Mode_Update_JumpTable")[2]
    entry = prg[7 * 0x4000 + table + 2 * mode - 0xC000:][:2]           # the handler's entry, as TableJump reads it
    handler = entry[0] | entry[1] << 8
    if bank is None:
        bank = 7 if handler >= 0xC000 else next(b for b in range(7) if labels.name_at(handler, b)[0] != "$")
    jump = {0x00: (table - 1) & 0xFF, 0x01: (table - 1) >> 8, 0x02: entry[0], 0x03: entry[1]}
    regs = bytes([0x00, 0x03, 0x00, 0x04, 0xF0])                        # A X Y P SP
    rec = bytes([0xCA, tier]) + struct.pack("<HHII", 0, 0, 0, 0) + bytes([7]) + regs + diff_record([(0x12, mode)])
    if absorbed is not None:
        rec += bytes([5, 7]) + diff_record(list(enumerate(absorbed)))
    rec += bytes([1]) + struct.pack("<HB", handler, bank) + regs + diff_record(sorted(jump.items()) if listed else [])
    rec += bytes([2]) + regs + bytes([bank]) + struct.pack("<I", 100) + diff_record([])
    rec += bytes([7]) + struct.pack("<HH", 0, 0)
    rec += bytes([6]) + regs[:4] + bytes([0xF0, bank]) + diff_record([])
    return rec


def run_mode_update_cases(tmp_path, cases):
    """The harness's lines for hand-made Mode_Update cases (`mode_update_case`), over a zeroed base."""
    prove = pilot(tmp_path)
    labels = prove.Labels()
    translated, _, externals = prove.read_c()
    prove.write_generated(tmp_path, labels, translated, externals, ["Mode_Update"])
    prove.build(tmp_path, os.environ.get("CC", "cc"))
    path = tmp_path / "cases.bin"
    path.write_bytes(bytes([0xFB]) + struct.pack("<I", 0) + bytes(0x2800) + b"".join(cases))
    return prove.run_harness(tmp_path, path).stdout.split("\n")


def test_an_absorbed_write_gives_way_to_the_cs_later_write(tmp_path):
    """Dec 7 (AsmC5: an NMI writes $00-$03 before Link_HandleInput writes [01]; AsmC4b: Wizzrobe_Red_Update's table
    jump writes [00]=$C0 [01]=$9F, its handler stores [00]=$59, then calls Obj_FindEmptyMonsterSlot, whose diff lists
    $00): an absorbed stretch is applied when the C reaches its next event, after the C's writes that followed it.
    A byte the next diff lists was written after the stretch: the C's value stands. Hand-made Mode_Update cases:
    the stretch writes [00]-[04] ($11, or $C0 $9F ...), TableJump then writes [00]-[03] (listed in the call's
    diff), and the absorbed values land only on bytes not listed ($04)."""
    require_rom()
    prove = load("prove")
    labels, prg = prove.Labels(), prove.prg_image()
    elevens, wizzrobe = [0x11] * 5, [0xC0, 0x9F, 0x11, 0x11, 0x22]
    lines = run_mode_update_cases(tmp_path, [mode_update_case(labels, prg, 5, absorbed=elevens),
                                             mode_update_case(labels, prg, 5, absorbed=elevens, listed=False),
                                             mode_update_case(labels, prg, 5, absorbed=wizzrobe)])
    # Listed: the C's TableJump values stand (the stretch's overwrote them before: "RAM $0000 is $11 in C", the
    # Wizzrobe's `RAM $0000 ... at the call of Obj_FindEmptyMonsterSlot`); $04 is the stretch's on both sides.
    # Not listed (the game's [00]-[03] stayed the stretch's): the stretch's values go to both.
    assert all(" ok " in line for line in lines[:3]), lines[:3]


def test_a_call_made_with_another_bank_mapped_is_outside_the_domain_unless_played(tmp_path):
    """Dec 7 (AsmC7, object-update-table.c): Obj_UpdateMetastate (fixed bank) forced with bank 0 mapped, then a
    dying metastate swept in: the game calls Drop_SetUpItem's address $B06A with bank 0 in place, running bank 0's
    bytes, which no game does; the C calls Drop_SetUpItem (bank 4). Hand-made: Mode_Update with GameMode 0 calls
    Mode0Demo_Update (bank 2 $9020); the game's call has bank 3 mapped. Swept or forced: outside the domain (it
    was `C calls Mode0Demo_Update ..., the game calls $9020`); played: a failure; with bank 2: agreement."""
    require_rom()
    prove = load("prove")
    labels, prg = prove.Labels(), prove.prg_image()
    lines = run_mode_update_cases(tmp_path, [mode_update_case(labels, prg, 0, tier=1, bank=3),
                                             mode_update_case(labels, prg, 0, tier=2, bank=3),
                                             mode_update_case(labels, prg, 0, tier=0, bank=3),
                                             mode_update_case(labels, prg, 0, tier=1)])
    assert [line.split()[6] for line in lines[:4]] == ["skip", "skip", "FAIL", "ok"], lines[:4]
    assert "outside the domain: C calls Mode0Demo_Update" in lines[0], lines[0]


def test_a_call_returning_into_another_bank_is_outside_the_domain_unless_played(tmp_path):
    """Dec 7 (AsmC4a, ghini-armos.c): Armos_InitOrFlyingGhiniFadeIn (bank 4) with ReturnToBank4 swept to $FF
    does INC ReturnToBank4 (0), so Tile_ChangeTileObjTiles leaves bank 5 mapped and the game goes on in bank 5's
    bytes at the return address (`after the return: RAM $00FC is $04 in C, $00 in the game`). Hand-made: a C
    Moldorm_Init (bank 4) calling Sprite_HideOverLink (bank 4), which returns with bank 5 mapped: swept and forced
    outside the domain, played a failure; bank 4 back, or a tail call (at the entry stack pointer, returning to
    the routine's caller), agrees."""
    require_rom()
    prove = load("prove")
    labels = prove.Labels()
    cdir = tmp_path / "c"
    shutil.copytree(prove.CDIR, cdir, ignore=shutil.ignore_patterns("*.c", "bank*"))
    (cdir / "test.c").write_text('#include "zelda.h"\n\nvoid Moldorm_Init(void)\n{\n    Sprite_HideOverLink();\n}\n')
    prove.CDIR = cdir
    translated, _, externals = prove.read_c()
    out = tmp_path / "out"
    out.mkdir()
    prove.write_generated(out, labels, translated, externals, ["Moldorm_Init"])
    prove.build(out, os.environ.get("CC", "cc"), cdir)
    hide = labels.get("Sprite_HideOverLink")[2]
    regs = bytes([0, 0, 0, 0x04])                                       # A X Y P

    def case(tier, back_bank, sp):
        rec = bytes([0xCA, tier]) + struct.pack("<HHII", 0, 0, 0, 0) + bytes([4]) + regs + bytes([0xF0])
        rec += diff_record([])
        ret = [(0x100 + sp + 1, 0x12), (0x100 + sp + 2, 0x8F)] if sp < 0xF0 else []   # back to $8F13
        rec += bytes([1]) + struct.pack("<HB", hide, 4) + regs + bytes([sp]) + diff_record(ret)
        rec += bytes([2]) + regs + bytes([sp + 2, back_bank]) + struct.pack("<I", 10) + diff_record([])
        rec += bytes([7]) + struct.pack("<HH", 0, 0)
        rec += bytes([6]) + regs + bytes([sp, back_bank]) + diff_record([])         # the lowest SP, then the bank
        return rec

    path = out / "cases.bin"
    path.write_bytes(bytes([0xFB]) + struct.pack("<I", 0) + bytes(0x2800) + case(1, 5, 0xEE) + case(2, 5, 0xEE)
                     + case(0, 5, 0xEE) + case(1, 4, 0xEE) + case(0, 5, 0xF0))
    lines = prove.run_harness(out, path).stdout.split("\n")
    assert [line.split()[6] for line in lines[:5]] == ["skip", "skip", "FAIL", "ok", "ok"], lines[:5]
    assert "Sprite_HideOverLink returns to $8F13 with bank 5 mapped" in lines[0], lines[0]


def test_a_file_using_tablejump_records_util_tablejump_as_its_own(tmp_path):
    """With `TableJump()` the C makes Util_TableJump's scratch writes itself: a run of such a file records
    Util_TableJump as translated (no absorbed stretch, no fold), other runs absorb it."""
    prove = pilot(tmp_path)
    labels = prove.Labels()
    translated, _, _ = prove.read_c()
    absorbed, own = prove.absorbed_and_own(labels, translated, ["Mode_Update"])
    assert own == ["Util_TableJump"] and "Util_TableJump" not in absorbed
    absorbed, own = prove.absorbed_and_own(labels, translated, ["Walker_Move"])
    assert own == [] and "Util_TableJump" in absorbed and any(n.startswith("Mmc1_SwitchBank") for n in absorbed)


def events_of(cases_bin):
    """The event kinds and ENTER addresses of each case in a recorder output: [[(kind, pc or None), ...], ...]."""
    out, p, cases = cases_bin, 0, []
    u16 = lambda at: out[at] | out[at + 1] << 8

    def skip_diff(at):
        return at + 4 + 3 * struct.unpack_from("<I", out, at)[0]

    while p < len(out):
        if out[p] == 0xFB:
            p += 5 + 0x2800
            continue
        p, events = skip_diff(p + 20), []
        while True:
            kind = out[p]
            p += 1
            events.append((kind, u16(p) if kind == 1 else None))
            if kind == 7:
                p += 2 + 3 * u16(p)
                p += 2 + 4 * u16(p)
                continue
            p = {1: lambda: skip_diff(p + 8), 2: lambda: skip_diff(p + 10), 3: lambda: p + 3, 4: lambda: p + 3,
                 5: lambda: skip_diff(p + 1), 6: lambda: skip_diff(p + 6)}[kind]()
            if kind == 6:
                break
        cases.append(events)
    return cases


def test_a_bank_switch_copy_is_absorbed_in_every_bank_that_holds_it(tmp_path):
    """Dec 7 (AsmC1, take-item.c): Item_Take_GoPowerTriforce runs in RAM and calls Mmc1_SwitchBank_Bank5 at $BFAC
    with whichever bank is mapped; every switched bank holds the same helper there, labelled in banks 1, 2 and 5
    only. A forced call of R ($0700: LDA #$04; JSR $FFAC; LDA #$01; JSR $BFAC; RTS) maps bank 4 and calls its
    copy: two absorbed stretches, no call of $BFAC (it was `C returns, the game calls $BFAC`)."""
    require_rom()
    if not TF.is_file():
        pytest.skip("target/release/tf is not built: run triforce job build")
    prove = load("prove")
    labels = prove.Labels()
    prg = prove.prg_image()
    absorbed = prove.absorbed_ranges(labels, ["Mmc1_SwitchBank", "Mmc1_SwitchBank_Bank5"], prg)
    assert absorbed[0] == [255, 0xFFAC, 0xFFBF]
    assert {b for b, first, _ in absorbed[1:] if first == 0xBFAC} >= set(range(7))
    program = [0xA9, 0x04, 0x20, 0xAC, 0xFF, 0xA9, 0x01, 0x20, 0xAC, 0xBF, 0x60]
    spec = {
        "states": [{"state": str(ROOT / "triforce/states/0_05e_0.state"),
                    "poke": [[0x0700 + i, b] for i, b in enumerate(program)]}],
        "frames": 0, "step_every": 1, "seed": 1, "anchor": labels.get(prove.ANCHOR)[2],
        "translated": [[255, 0x0700, 0x0700 + len(program) - 1]], "absorbed": absorbed,
        "targets": [{"bank": 7, "addr": 0x0700, "max_cases": 0, "max_per_state": 1, "code": [], "sweep": 0,
                     "forced": 1}],
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    subprocess.run([str(TF), "asmc-record", str(tmp_path / "spec.json"), "--out", str(tmp_path / "cases.bin")],
                   check=True, capture_output=True)
    [events] = events_of((tmp_path / "cases.bin").read_bytes())
    assert 5 in [k for k, _ in events] and not [pc for k, pc in events if k == 1], events


def test_a_switchable_bank_routine_reads_its_own_banks_rom(tmp_path):
    """Dec 8 (AsmC5): Walker_Move (fixed bank) does `LDA #$05 / JSR Mmc1_SwitchBank / JSR Doorway_CheckLink`; the C
    leaves the switch out, so Doorway_CheckLink, translated too, read its bank-5 tables with Walker_Move's entry
    bank in MEM (no doorway found, about 3,000 mismatches). A translated routine of a switchable bank runs with its
    bank in MEM, the caller's back after it. Hand-made: a C RoomFlags_MarkVisited (fixed bank) calls Moldorm_Init
    (bank 4), which copies ROM $8000 to [00]; the case starts with bank 5 mapped, the game switches to bank 4 and
    back (two absorbed switches, the C has neither), and the game's [00] is bank 4's byte ($BD; bank 5's is $20).
    Then the caller reads $8000 again into [01]: bank 5's, its own mapping back."""
    require_rom()
    prove = load("prove")
    labels, prg = prove.Labels(), prove.prg_image()
    assert (prg[4 * 0x4000], prg[5 * 0x4000]) == (0xBD, 0x20)
    cdir = tmp_path / "c"
    shutil.copytree(prove.CDIR, cdir, ignore=shutil.ignore_patterns("*.c", "bank*"))
    (cdir / "fixed.c").write_text('#include "zelda.h"\n\nvoid RoomFlags_MarkVisited(void)\n{\n    Moldorm_Init();\n'
                                  "    MEM[0x01] = MEM[0x8000];\n}\n")
    (cdir / "bank4.c").write_text('#include "zelda.h"\n\nvoid Moldorm_Init(void)\n{\n    MEM[0x00] = MEM[0x8000];\n}\n')
    prove.CDIR = cdir
    translated, _, externals = prove.read_c()
    out = tmp_path / "out"
    out.mkdir()
    prove.write_generated(out, labels, translated, externals, ["RoomFlags_MarkVisited"])
    assert (out / "wraps.txt").read_text().split() == ["Moldorm_Init"]
    prove.build(out, os.environ.get("CC", "cc"), cdir)
    regs = bytes([0, 0, 0, 0x04])
    rec = bytes([0xCA, 0]) + struct.pack("<HHII", 0, 0, 0, 0) + bytes([5]) + regs + bytes([0xF0]) + diff_record([])
    rec += bytes([7]) + struct.pack("<HH", 0, 0) + bytes([5, 4]) + diff_record([]) + bytes([5, 5]) + diff_record([])
    rec += bytes([6]) + regs + bytes([0xF0, 5]) + diff_record([(0x00, 0xBD), (0x01, 0x20)])
    path = out / "cases.bin"
    path.write_bytes(bytes([0xFB]) + struct.pack("<I", 0) + bytes(0x2800) + rec)
    lines = prove.run_harness(out, path).stdout.split("\n")
    assert " ok " in lines[0], lines[0]


def test_a_c_write_to_the_ram_mirror_lands_on_ram(tmp_path):
    """Dec 8 (AsmModes, save-ram-clear-ram.c): the mutant ClearLastPage $07 -> $08 made the C clear $0800-$08FE,
    which the console mirrors onto $0000-$00FE; the harness neither folded nor compared it, so the mutant lived.
    A C write to $0800-$1FFF lands on $0000-$07FF. Hand-made: a C RoomFlags_MarkVisited writes $42 to $0805;
    the game writing $42 to $0005 agrees, the game writing nothing does not."""
    require_rom()
    prove = load("prove")
    labels = prove.Labels()
    cdir = tmp_path / "c"
    shutil.copytree(prove.CDIR, cdir, ignore=shutil.ignore_patterns("*.c", "bank*"))
    (cdir / "fixed.c").write_text('#include "zelda.h"\n\nvoid RoomFlags_MarkVisited(void)\n{\n'
                                  "    MEM[0x0805] = 0x42;\n}\n")
    prove.CDIR = cdir
    translated, _, externals = prove.read_c()
    out = tmp_path / "out"
    out.mkdir()
    prove.write_generated(out, labels, translated, externals, ["RoomFlags_MarkVisited"])
    prove.build(out, os.environ.get("CC", "cc"), cdir)
    regs = bytes([0, 0, 0, 0x04])

    def case(writes):
        rec = bytes([0xCA, 0]) + struct.pack("<HHII", 0, 0, 0, 0) + bytes([7]) + regs + bytes([0xF0])
        rec += diff_record([]) + bytes([7]) + struct.pack("<HH", 0, 0)
        return rec + bytes([6]) + regs + bytes([0xF0, 7]) + diff_record(writes)

    path = out / "cases.bin"
    path.write_bytes(bytes([0xFB]) + struct.pack("<I", 0) + bytes(0x2800) + case([(0x0005, 0x42)]) + case([]))
    lines = prove.run_harness(out, path).stdout.split("\n")
    assert " ok " in lines[0], lines[0]
    assert lines[1].endswith("after the return: RAM $0005 is $42 in C, $00 in the game"), lines[1]


def one_routine_harness(tmp_path, body):
    """A built harness whose one target, RoomFlags_MarkVisited (fixed bank), has the C `body`."""
    prove = load("prove")
    labels = prove.Labels()
    cdir = tmp_path / "c"
    shutil.copytree(prove.CDIR, cdir, ignore=shutil.ignore_patterns("*.c", "bank*"))
    (cdir / "fixed.c").write_text('#include "zelda.h"\n\nvoid RoomFlags_MarkVisited(void)\n{\n' + body + "}\n")
    prove.CDIR = cdir
    translated, _, externals = prove.read_c()
    out = tmp_path / "out"
    out.mkdir()
    prove.write_generated(out, labels, translated, externals, ["RoomFlags_MarkVisited"])
    prove.build(out, os.environ.get("CC", "cc"), cdir)
    return prove, labels, out


def test_a_c_read_through_the_ram_mirror_sees_its_own_stores(tmp_path):
    """Dec 8 (the sweep's transfer-buf-dispatch.c): Transfer_WriteRecord wrote records on past $07FF and read at
    $0800 the pointer [00] it had just moved; the C read the mirror as the case began ($00), the game $CC. The
    mirrors follow the C's stores at every harness call. Hand-made: a C RoomFlags_MarkVisited stores $42 at $0005,
    writes the PPU address, then writes $0805 (the mirror) to $2007; the game writes $42."""
    require_rom()
    prove, _, out = one_routine_harness(tmp_path, "    MEM[0x0005] = 0x42;\n    hw_write(0x2006, 0x00);\n"
                                                  "    hw_write(0x2007, MEM[0x0805]);\n")
    regs = bytes([0, 0, 0, 0x04])
    rec = bytes([0xCA, 0]) + struct.pack("<HHII", 0, 0, 0, 0) + bytes([7]) + regs + bytes([0xF0]) + diff_record([])
    rec += bytes([7]) + struct.pack("<HH", 0, 0)
    rec += bytes([3]) + struct.pack("<H", 0x2006) + bytes([0x00]) + bytes([3]) + struct.pack("<H", 0x2007) + b"\x42"
    rec += bytes([6]) + regs + bytes([0xF0, 7]) + diff_record([(0x0005, 0x42)])
    path = out / "cases.bin"
    path.write_bytes(bytes([0xFB]) + struct.pack("<I", 0) + bytes(0x2800) + rec)
    lines = prove.run_harness(out, path).stdout.split("\n")
    assert " ok " in lines[0], lines[0]


def ram_code_cases(tmp_path):
    """For the tests of bank 1's code in RAM: a harness with an empty C RoomFlags_MarkVisited, the first
    instruction of that code (`LDA #imm` at $6C90, the next at $6C92) as the ROM has it, and `run(*cases)`, the
    harness's verdicts and lines for hand-made cases `case(tier, entry, ran, end)`: the entry diff, the RAM-code
    instructions the COVER record lists (None: no COVER record), the diff at the return."""
    prove, labels, out = one_routine_harness(tmp_path, "")
    ranges, rom = prove.ram_code(labels)
    addr = ranges[0][0]
    assert addr == 0x6C90 and ranges[0][1] >= addr + 2
    opcode, operand = prove.prg_image()[addr + rom:][:2]
    assert prove.oplen(opcode) == 2
    regs = bytes([0, 0, 0, 0x04])

    def case(tier, entry, ran=(), end=()):
        rec = bytes([0xCA, tier]) + struct.pack("<HHII", 0, 0, 0, 0) + bytes([7]) + regs + bytes([0xF0])
        rec += diff_record(entry)
        if ran is not None:
            rec += bytes([7]) + struct.pack("<H", len(ran)) + b"".join(struct.pack("<BH", 1, pc) for pc in ran)
            rec += struct.pack("<H", 0)
        return rec + bytes([6]) + regs + bytes([0xF0, 7]) + diff_record(end)

    def run(*cases):
        path = out / "cases.bin"
        path.write_bytes(bytes([0xFB]) + struct.pack("<I", 0) + bytes(0x2800) + b"".join(cases))
        lines = prove.run_harness(out, path).stdout.split("\n")[:len(cases)]
        return [line.split()[6] for line in lines], lines

    return addr, opcode, operand, case, run


def test_an_entry_that_changes_bank_1_code_in_ram_is_outside_when_swept_or_forced(tmp_path):
    """Dec 8 (the sweep's boomerang-arrow-food.c): Arrow_Draw with ObjDir 0 read a frame table $FF past its start,
    onto Anim_WriteMirroredSpritePair's STA $03 operand in RAM; the sweep changed that byte and the game ran STA $01.
    A swept or forced entry whose bank-1 code in RAM differs from the ROM is outside, whatever it ran; one that
    writes the ROM's own byte is not."""
    require_rom()
    addr, opcode, _, case, run = ram_code_cases(tmp_path)
    verdicts, lines = run(case(1, [(addr, opcode ^ 0xFF)]), case(2, [(addr, opcode ^ 0xFF)]),
                          case(1, [(addr, opcode)]))
    assert verdicts == ["skip", "skip", "ok"], lines
    assert lines[0].endswith(f"$6C90, bank 1's code in RAM, is ${opcode ^ 0xFF:02X}, not the ROM's ${opcode:02X}")


def test_a_played_call_fails_on_changed_ram_code_only_when_it_runs_it(tmp_path):
    """Dec 24 (mode1-init-save-files.c): the game writes its save file B ($6880-$6DA1) over bank 1's code in RAM
    from $6C90 on (Save_FormatFileB, a registration, a save) and copies the code again at the next level load; the
    calls in between run none of it, and every recorded one failed. A played case with a changed byte of that code
    at its entry fails when the byte is the opcode or an operand of an instruction its COVER record lists, and when
    it has no COVER record; otherwise it runs and is compared as any other."""
    require_rom()
    addr, opcode, operand, case, run = ram_code_cases(tmp_path)
    intact = [(addr, opcode), (addr + 1, operand)]
    verdicts, lines = run(
        case(0, [(addr, opcode ^ 0xFF), (addr + 1, operand)], ran=[addr]),         # runs the changed opcode
        case(0, [(addr, opcode), (addr + 1, operand ^ 0xFF)], ran=[addr]),         # runs the changed operand
        case(0, [(addr, opcode ^ 0xFF), (addr + 1, operand ^ 0xFF)], ran=[addr + 2]),  # runs the next instruction
        case(0, [(addr, opcode ^ 0xFF)], ran=[]),                                  # runs no code in RAM
        case(0, [(addr, opcode ^ 0xFF)], ran=[], end=[(0x0005, 0x42)]),            # ... and is still compared
        case(0, [(addr, opcode ^ 0xFF)], ran=None),                                # no record of what it ran
        case(0, intact, ran=[addr]))                                               # the ROM's bytes, run
    assert verdicts == ["FAIL", "FAIL", "ok", "ok", "FAIL", "FAIL", "ok"], lines
    assert lines[0].endswith(f"$6C90, bank 1's code in RAM, is ${opcode ^ 0xFF:02X}, not the ROM's ${opcode:02X}, "
                             "and the call runs it (the instruction at $6C90)"), lines[0]
    assert lines[1].endswith(f"$6C91, bank 1's code in RAM, is ${operand ^ 0xFF:02X}, not the ROM's ${operand:02X}, "
                             "and the call runs it (the instruction at $6C90)"), lines[1]
    assert lines[4].endswith("after the return: RAM $0005 is $00 in C, $42 in the game"), lines[4]
    assert lines[5].endswith(f"$6C90, bank 1's code in RAM, is ${opcode ^ 0xFF:02X}, not the ROM's ${opcode:02X} "
                             "(the case does not say what it ran)"), lines[5]


def test_a_routine_leaving_another_bank_selected_leaves_it_in_mem(tmp_path):
    """Dec 8 (AsmC1, underworld-person-update.c): Link_EndMoveAndDraw_ReturnToBank1 (fixed bank) ends `LDA #$01 /
    JMP Mmc1_SwitchBank`, which the C leaves out; its bank-1 caller then read Person_TextAddrs with the bank its
    stub callee had left in MEM (`RAM $0000 is $01 in C, $68 in the game`). After a translated routine with an
    exit bank, MEM has that bank. Hand-made: a C RoomFlags_MarkVisited calls Link_EndMoveAndDraw_ReturnToBank1
    (empty), then copies ROM $8000 to [00]; the case starts with bank 5 mapped, and the game's [00] is bank 1's."""
    require_rom()
    prove = load("prove")
    labels, prg = prove.Labels(), prove.prg_image()
    assert prg[1 * 0x4000] != prg[5 * 0x4000]
    cdir = tmp_path / "c"
    shutil.copytree(prove.CDIR, cdir, ignore=shutil.ignore_patterns("*.c", "bank*"))
    (cdir / "fixed.c").write_text('#include "zelda.h"\n\nvoid RoomFlags_MarkVisited(void)\n{\n'
                                  "    Link_EndMoveAndDraw_ReturnToBank1();\n    MEM[0x00] = MEM[0x8000];\n}\n")
    (cdir / "ladder.c").write_text('#include "zelda.h"\n\nvoid Link_EndMoveAndDraw_ReturnToBank1(void)\n{\n}\n')
    prove.CDIR = cdir
    translated, _, externals = prove.read_c()
    out = tmp_path / "out"
    out.mkdir()
    prove.write_generated(out, labels, translated, externals, ["RoomFlags_MarkVisited"])
    assert (out / "wraps.txt").read_text().split() == ["Link_EndMoveAndDraw_ReturnToBank1"]
    prove.build(out, os.environ.get("CC", "cc"), cdir)
    regs = bytes([0, 0, 0, 0x04])
    rec = bytes([0xCA, 0]) + struct.pack("<HHII", 0, 0, 0, 0) + bytes([5]) + regs + bytes([0xF0]) + diff_record([])
    rec += bytes([7]) + struct.pack("<HH", 0, 0)
    rec += bytes([6]) + regs + bytes([0xF0, 1]) + diff_record([(0x00, prg[1 * 0x4000])])
    path = out / "cases.bin"
    path.write_bytes(bytes([0xFB]) + struct.pack("<I", 0) + bytes(0x2800) + rec)
    lines = prove.run_harness(out, path).stdout.split("\n")
    assert " ok " in lines[0], lines[0]


def test_a_callee_entered_outside_its_domain_or_bank_is_outside_unless_played(tmp_path):
    """Dec 8 (AsmC7b): Mode5Play_Update's edge sweeps put translated callees outside their own domains (Vire
    ObjState $80, Moblin ObjShootTimer $FF): 9 of 72,747 swept calls failed. A case that enters a translated
    callee outside its domain (its accepted.tsv rows) is outside if swept or forced, a failure if played.
    Likewise a switchable-bank callee the game reaches with another bank mapped (no `JSR Mmc1_SwitchBank`, an
    absorbed switch, before it): weapon-damage-death.c's swept ObjType made Damage_HandleWeaponHit (bank-1 RAM
    code) call Gohma_HandleWeaponCollision ($A440, bank 4) with another bank mapped; C ran the C Gohma code.
    For a mutant (--agreed: only the cases the clean C agreed on) such an exit is the C's doing and fails:
    save-ram-clear-ram.c's ClearLastPage $07 -> $08 entered Util_ClearRam0300UpTo outside its domain and lived.
    Hand-made: a C RoomFlags_MarkVisited (fixed bank) calls Moldorm_Init (bank 4, empty), whose domain is
    MEM[0x0700] == 0."""
    require_rom()
    prove = load("prove")
    labels = prove.Labels()
    cdir = tmp_path / "c"
    shutil.copytree(prove.CDIR, cdir, ignore=shutil.ignore_patterns("*.c", "bank*", "accepted.tsv"))
    (cdir / "fixed.c").write_text('#include "zelda.h"\n\nvoid RoomFlags_MarkVisited(void)\n{\n    Moldorm_Init();\n}\n')
    (cdir / "bank4.c").write_text('#include "zelda.h"\n\nvoid Moldorm_Init(void)\n{\n}\n')
    (cdir / "accepted.tsv").write_text("routine\tkind\titem\treason\nMoldorm_Init\tdomain\tMEM[0x0700] == 0\ttest\n")
    prove.CDIR, prove.ACCEPTED = cdir, cdir / "accepted.tsv"
    translated, _, externals = prove.read_c()
    _, domains = prove.load_accepted()
    out = tmp_path / "out"
    out.mkdir()
    prove.write_generated(out, labels, translated, externals, ["RoomFlags_MarkVisited"], domains)
    prove.build(out, os.environ.get("CC", "cc"), cdir)
    regs = bytes([0, 0, 0, 0x04])

    def case(tier, value, switch=True):
        rec = bytes([0xCA, tier]) + struct.pack("<HHII", 0, 0, 0, 0) + bytes([7]) + regs + bytes([0xF0])
        rec += diff_record([(0x0700, value)]) + bytes([7]) + struct.pack("<HH", 0, 0)
        rec += bytes([5, 4]) + diff_record([]) if switch else b""      # the absorbed switch to bank 4
        return rec + bytes([6]) + regs + bytes([0xF0, 7]) + diff_record([])

    path = out / "cases.bin"
    path.write_bytes(bytes([0xFB]) + struct.pack("<I", 0) + bytes(0x2800) + case(1, 1) + case(2, 1) + case(0, 1)
                     + case(1, 0) + case(1, 0, switch=False) + case(0, 0, switch=False))
    lines = prove.run_harness(out, path).stdout.split("\n")
    assert [line.split()[6] for line in lines[:6]] == ["skip", "skip", "FAIL", "ok", "skip", "FAIL"], lines[:6]
    assert lines[0].endswith("outside the domain: enters Moldorm_Init outside its domain"), lines[0]
    assert lines[4].endswith("outside the domain: enters Moldorm_Init (bank 4) with bank 7 mapped"), lines[4]
    (out / "agreed.bin").write_bytes(bytes([1, 0, 0, 1, 1]))
    lines = prove.run_harness(out, path, agreed=out / "agreed.bin").stdout.split("\n")
    assert [line.split()[1] + " " + line.split()[6] for line in lines[:3]] == ["0 FAIL", "3 ok", "4 FAIL"], lines


def test_a_callee_domain_reads_the_callees_bank(tmp_path):
    """Dec 9 (the sweep's run-game-nmi.c): 35 played calls of Nmi_Isr failed `enters Transfer_SendCurBuf outside
    its domain`: its rows read Transfer_BufAddrs in bank 6, which Nmi_Isr selects just before the call, and the
    check ran before the wrapper mapped bank 6. Hand-made: a C RoomFlags_MarkVisited (fixed bank) calls
    Moldorm_Init (bank 4, empty) after an absorbed switch to bank 4; Moldorm_Init's domain is its bank's first ROM
    byte ($BD at $8000)."""
    require_rom()
    prove = load("prove")
    labels = prove.Labels()
    cdir = tmp_path / "c"
    shutil.copytree(prove.CDIR, cdir, ignore=shutil.ignore_patterns("*.c", "bank*", "accepted.tsv"))
    (cdir / "fixed.c").write_text('#include "zelda.h"\n\nvoid RoomFlags_MarkVisited(void)\n{\n    Moldorm_Init();\n}\n')
    (cdir / "bank4.c").write_text('#include "zelda.h"\n\nvoid Moldorm_Init(void)\n{\n}\n')
    (cdir / "accepted.tsv").write_text("routine\tkind\titem\treason\nMoldorm_Init\tdomain\tMEM[0x8000] == 0xBD\ttest\n")
    prove.CDIR, prove.ACCEPTED = cdir, cdir / "accepted.tsv"
    translated, _, externals = prove.read_c()
    _, domains = prove.load_accepted()
    out = tmp_path / "out"
    out.mkdir()
    prove.write_generated(out, labels, translated, externals, ["RoomFlags_MarkVisited"], domains)
    prove.build(out, os.environ.get("CC", "cc"), cdir)
    regs = bytes([0, 0, 0, 0x04])
    rec = bytes([0xCA, 0]) + struct.pack("<HHII", 0, 0, 0, 0) + bytes([7]) + regs + bytes([0xF0]) + diff_record([])
    rec += bytes([7]) + struct.pack("<HH", 0, 0) + bytes([5, 4]) + diff_record([])
    rec += bytes([6]) + regs + bytes([0xF0, 7]) + diff_record([])
    path = out / "cases.bin"
    path.write_bytes(bytes([0xFB]) + struct.pack("<I", 0) + bytes(0x2800) + rec)
    lines = prove.run_harness(out, path).stdout.split("\n")
    assert " ok " in lines[0], lines[0]


def test_a_flipped_return_sense_lists_the_callers_in_other_files():
    """Dec 8 (AsmC7b): slice 1 turned Collision_TestPoints from "returns Z" to "returns !Z"; a caller in another
    file, proven before, still compiled and returned the old sense. protodiff.py lists such callers: a change the
    compiler cannot see (a flipped flag, a pointer made in-out) is silent, a changed C type is not, and a caller
    in the defining file is not listed."""
    pd = load("protodiff")
    old = pd.signatures("bool Collision_TestPoints(u8 threshold /*A*/, u8 *weapon_index /*Y*/);  /* returns Z */\n"
                        "void Fireball_Shoot(u8 kind /*A*/, u8 *slot /*X*/);\n"
                        "void Sprite_HideAll(void);")
    new = pd.signatures("bool Collision_TestPoints(u8 threshold /*A*/, u8 *weapon_index /*Y*/);  /* returns !Z */\n"
                        "void Fireball_Shoot(u8 kind /*A*/, u8 *slot /*X in-out*/);\n"
                        "u8   Sprite_HideAll(void);  /* returns Y */")
    diff = {n: (old[n], new[n]) for n in old if old[n] != new[n]}
    assert [n for n in diff if pd.silent(*diff[n])] == ["Collision_TestPoints", "Fireball_Shoot"]
    assert pd.describe(new["Collision_TestPoints"]) == "bool(A, *Y) returns !Z"
    files = {"bank1/overlap.c": "bool Collision_TestPoints(u8 threshold /*A*/, u8 *weapon_index /*Y*/)\n{\n"
                                "    return 0;\n}\n\nbool Collision_Other(void)\n{\n"
                                "    u8 y;\n    return Collision_TestPoints(4, &y);\n}\n",
             "bank4/secrets.c": "bool Collision_CheckTileObjWeapon(void)  /* returns Z */\n{\n    u8 y;\n"
                                "    /* Collision_TestPoints(...) in a comment is no call */\n"
                                "    return Collision_TestPoints(8, &y);\n}\n"}
    assert pd.stale_callers(diff, files)["Collision_TestPoints"] == [("Collision_CheckTileObjWeapon",
                                                                       "bank4/secrets.c")]
