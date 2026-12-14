"""Dungeon 1's wooden boomerang taken out of saved states (the owner, Dec 13).

Every route crosses 1:0x44 without the kills that make the boomerang appear (routes.yaml's `dungeon-1` block), so a
state saved after that room on the route as it was (a track's points, a harvested arrival) holds a boomerang no game
of today's route holds. The owner allowed fixing those states: "you can edit the boomerang out of the memory state.
That doesn't matter in training teachers. But every room should not have it selected on entry, you'd have to remove
the boomerang and set the bombs as selected. That doesn't count as memory editing to cheat, that's only fixing the
savestates"; B "on entry bombs -> recorder -> whatever|nothing". The walked seeds are walked again instead (a walked
file is never edited: `entry_states audit`).

``fix(read, write, repair)``: asm:InvBoomerang ($674) to 0. Where B was on the boomerang (asm:SelectedItemSlot $656 =
0, the boomerangs' pseudo-slot) and no boomerang is left (asm:InvMagicBoomerang $675 0; no d3first state holds it), B
goes to the bombs (slot 1) if Link holds any (asm:InvBombs $658), else to the recorder (slot 5, asm:InvFlute $65C) if
he has it, else to the game's own pick: what its repair of an empty selection (asm:StatusBar_EnsureSelectedItem, every
frame of play: `zelda::submenu::search` back from slot 0, ``GameState.b_slot_repair``) moves it to on the next frame,
written now so that no state shows B empty on its first decision (the lead, Dec 13); 0 stays where Link holds no B
item. Never the bombs with none held: that repair would move B off them on the next frame. A boomerang in flight
(slot $0F's state, asm:ObjState + $0F = $BB, nonzero with bit 7 clear: bit 7 is food) is refused: no edit makes that
machine one of a game without it.

What the fix leaves as the old route's play made it (the owner's allowance covers the boomerang alone; the lead
judged the rest unable to change the trained model beyond chance, NoPickup's report): 1:0x44's item-taken flag and
kills (asm:WorldFlags $6FF + $44, asm:LevelKillCounts while still in Level 1), the kill streak and drop cycle three
kills on, and what the Goriyas' fight cost or dropped (hearts, rupees, bombs). States inside 1:0x44 itself (a track
of its fight) are fixed like any other but listed in the manifest (``in_0x44``): their tracks were explored to the old
objective and are to be explored again, not used.

    python -m triforce.boomerang_fix tree SRC OUT [--prefix d3first_] [--jobs 8] [--drop-in-flight]
    python -m triforce.boomerang_fix check DIR [--prefix d3first_] [--jobs 8]

copies the folder SRC (a trajectories or harvested snapshot) to the new folder OUT, every ``*.state`` file under a
path component starting with ``--prefix`` fixed where it holds the wooden boomerang and copied byte for byte otherwise
(the other files too). A fixed file holds what its source holds but those RAM bytes: putting the old values back
gives the source's decoded content (machine, flags and watch: ``Snapshot.state_file``), else the command fails. Its
compressed bytes are today's encoder's (many store files were written by an older one, same content). A state with a
boomerang in flight fails the command, or with ``--drop-in-flight`` (a harvest: each arrival stands alone) is left out
of OUT and listed; a track holding one was played with the boomerang and is explored again instead, never cut.
``OUT/boomerang_fix.json`` says what was done, with the counts by family.
"""

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from typing import Callable, Optional

from . import jobs
from .events import write_json_atomic

SELECTED_ITEM = 0x656       # asm:SelectedItemSlot: the B item's slot; 0 the boomerangs' pseudo-slot
INV_BOMBS = 0x658           # asm:InvBombs
INV_FLUTE = 0x65C           # asm:InvFlute: the recorder (item slot 5)
INV_BOOMERANG = 0x674       # asm:InvBoomerang: the wooden boomerang
INV_MAGIC_BOOMERANG = 0x675  # asm:InvMagicBoomerang
BOMB_SLOT, RECORDER_SLOT = 1, 5
BOOMERANG_SLOT_STATE = 0xBB  # asm:ObjState + $0F: the boomerang's (or food's, bit 7) object slot
NOTE = 'fixed: boomerang removed, B by preference (bombs, else recorder, else the game\'s own pick)'


class InFlight(ValueError):
    """The machine has a boomerang in flight: no edit makes it a machine of a game without one."""


def fix(read: Callable[[int], int], write: Callable[[int, int], None], repair: Callable[[], int]) -> Optional[str]:
    """Takes the wooden boomerang out of the machine ``read``/``write`` reach (RAM by CPU address); ``repair`` reads
    the slot the game's repair of an empty selection would choose in that machine as it stands. Returns None where Link
    holds no wooden boomerang (nothing written), else what became of B: ``bombs``, ``recorder``, ``game`` (B on the
    boomerang, set to the game's own pick), ``none`` (B on the boomerang and Link holds no B item: 0, as the game
    leaves it), ``kept`` (B on another item, or on a magic boomerang Link still holds)."""
    if not read(INV_BOOMERANG):
        return None
    if read(BOOMERANG_SLOT_STATE) and not read(BOOMERANG_SLOT_STATE) & 0x80:
        raise InFlight("a boomerang is in flight")
    write(INV_BOOMERANG, 0)
    if read(SELECTED_ITEM) != 0 or read(INV_MAGIC_BOOMERANG):
        return 'kept'
    if read(INV_BOMBS):
        write(SELECTED_ITEM, BOMB_SLOT)
        return 'bombs'
    if read(INV_FLUTE):
        write(SELECTED_ITEM, RECORDER_SLOT)
        return 'recorder'
    slot = repair()
    if slot == 0:
        return 'none'
    write(SELECTED_ITEM, slot)
    return 'game'


_GAME = None


def _game():
    global _GAME  # pylint: disable=global-statement
    if _GAME is None:
        from ._native import Game  # pylint: disable=import-outside-toplevel
        _GAME = Game(seed=0)
    return _GAME


def fix_state_bytes(data: bytes) -> tuple[Optional[str], bytes]:
    """``fix`` on a ``TFZSTATE`` file's machine: (what became of B or None, the file's bytes, unchanged where None).
    Raises ValueError where the fixed file holds anything else than the source's content with the written bytes."""
    from ._native import Snapshot  # pylint: disable=import-outside-toplevel
    game = _game()
    source = Snapshot.from_state_file(data)
    game.restore(source)
    old = {}

    def write(addr: int, value: int):
        old.setdefault(addr, game.read(addr))
        game.write(addr, value)

    what = fix(game.read, write, lambda: game.state.b_slot_repair)
    if what is None:
        return None, data
    out = bytes(game.save_state())
    game.restore(Snapshot.from_state_file(out))
    held = {addr: game.read(addr) for addr in old}
    for addr, value in old.items():
        game.write(addr, value)
    if bytes(Snapshot.from_state_file(bytes(game.save_state())).state_file()) != bytes(source.state_file()) or \
            any(held[a] == old[a] for a in old):
        raise ValueError("the fixed file differs from its source beyond the written bytes")
    return what, out


def _fix_file(item: tuple) -> tuple:
    src, dst, drop_in_flight = item
    try:
        what, out = fix_state_bytes(Path(src).read_bytes())
    except InFlight as error:
        return (src, 'dropped', None) if drop_in_flight else (src, None, str(error))
    except ValueError as error:
        return src, None, str(error)
    if what is None:
        shutil.copy2(src, dst)
    else:
        Path(dst).write_bytes(out)
        shutil.copystat(src, dst)
    return src, what, None


def _family(rel: Path) -> str:
    return rel.parts[0] if len(rel.parts) > 1 else '.'


def _in_0x44(rel: Path, prefix: str) -> Optional[str]:
    """The path component naming a state of 1:0x44 itself (a track of its fight), if any."""
    return next((p for p in rel.parts if p.startswith(f'{prefix}1_44w')), None)


def fix_tree(src: Path, out: Path, prefix: str = 'd3first_', processes: int = 8, drop_in_flight: bool = False) -> dict:
    """Copies ``src`` to the new folder ``out``, every state file under a ``prefix`` path component fixed (one with a
    boomerang in flight left out with ``drop_in_flight``); writes and returns the manifest (``out/boomerang_fix.json``).
    Raises ValueError (``out`` left for inspection) where a file cannot be fixed faithfully."""
    src, out = Path(src).resolve(), Path(out)
    if out.exists():
        raise ValueError(f"{out} exists")
    work, copied = [], 0
    for dirpath, dirnames, filenames in os.walk(src):
        here = Path(dirpath)
        rel = here.relative_to(src)
        (out / rel).mkdir(parents=True, exist_ok=True)
        for name in dirnames:
            if (here / name).is_symlink():
                raise ValueError(f"{here / name} is a symbolic link")
        dirnames.sort()
        for name in sorted(filenames):
            if (here / name).is_symlink():
                raise ValueError(f"{here / name} is a symbolic link")
            ours = name.endswith('.state') and any(p.startswith(prefix) for p in (*rel.parts, name))
            if ours:
                work.append((str(here / name), str(out / rel / name), drop_in_flight))
            else:
                shutil.copy2(here / name, out / rel / name)
                copied += 1
    results = []
    if processes > 1 and len(work) > 1:
        with get_context('spawn').Pool(processes) as pool:
            for done, row in enumerate(pool.imap_unordered(_fix_file, work, chunksize=64), 1):
                results.append(row)
                jobs.progress(done, len(work), 'states')
    else:
        for done, item in enumerate(work, 1):
            results.append(_fix_file(item))
            jobs.progress(done, len(work), 'states')
    failed = sorted((Path(s).relative_to(src).as_posix(), e) for s, _, e in results if e is not None)
    if failed:
        raise ValueError(f"{len(failed)} state files not fixed, e.g. {failed[:3]}")
    by_family: dict = {}
    total = Counter()
    files, in_0x44, dropped = {}, set(), []
    for path, what, _ in results:
        rel = Path(path).relative_to(src)
        counts = by_family.setdefault(_family(rel), Counter())
        counts['states'] += 1
        total['states'] += 1
        if what == 'dropped':
            counts['dropped_in_flight'] += 1
            total['dropped_in_flight'] += 1
            dropped.append(rel.as_posix())
        elif what is not None:
            counts['fixed'] += 1
            counts[f'b_{what}'] += 1
            total['fixed'] += 1
            total[f'b_{what}'] += 1
            files[rel.as_posix()] = what
            if (room := _in_0x44(rel, prefix)) is not None:
                in_0x44.add(Path(*rel.parts[:rel.parts.index(room) + 1]).as_posix())
    manifest = {'note': NOTE, 'source': str(src), 'prefix': prefix, 'other_files': copied, 'total': dict(total),
                'by_family': {f: dict(c) for f, c in sorted(by_family.items())}, 'in_0x44': sorted(in_0x44),
                'dropped_in_flight': sorted(dropped), 'files': dict(sorted(files.items())),
                'command': ' '.join(sys.argv)}
    write_json_atomic(out / 'boomerang_fix.json', manifest, indent=1)
    return manifest


def _holds(path: str) -> tuple:
    from ._native import Snapshot  # pylint: disable=import-outside-toplevel
    game = _game()
    game.restore(Snapshot.from_state_file(Path(path).read_bytes()))
    return path, bool(game.read(INV_BOOMERANG))


def check_tree(root: Path, prefix: str = 'd3first_', processes: int = 8) -> dict:
    """Every state file under a ``prefix`` path component of ``root`` read: (``states``, ``holding``: the files, by
    path under ``root``, whose machine holds the wooden boomerang). A fixed snapshot holds none."""
    root = Path(root).resolve()
    paths = sorted(str(p) for p in root.rglob('*.state')
                   if any(part.startswith(prefix) for part in p.relative_to(root).parts))
    if processes > 1 and len(paths) > 1:
        with get_context('spawn').Pool(processes) as pool:
            rows = []
            for done, row in enumerate(pool.imap_unordered(_holds, paths, chunksize=64), 1):
                rows.append(row)
                jobs.progress(done, len(paths), 'states')
    else:
        rows = [_holds(p) for p in paths]
    return {'states': len(rows), 'holding': sorted(Path(p).relative_to(root).as_posix() for p, held in rows if held)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m triforce.boomerang_fix', description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    tree = sub.add_parser('tree', help="copy a snapshot folder with its states fixed")
    tree.add_argument('src', type=Path)
    tree.add_argument('out', type=Path)
    tree.add_argument('--prefix', default='d3first_')
    tree.add_argument('--jobs', type=int, default=8)
    tree.add_argument('--drop-in-flight', action='store_true',
                      help="leave out (and list) a state with a boomerang in flight instead of failing")
    check = sub.add_parser('check', help="read every state of a snapshot folder: exit 1 if any holds the boomerang")
    check.add_argument('dir', type=Path)
    check.add_argument('--prefix', default='d3first_')
    check.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args(argv)
    jobs.require_job()
    if args.command == 'check':
        found = check_tree(args.dir, args.prefix, args.jobs)
        print(json.dumps({'states': found['states'], 'holding': len(found['holding']),
                          'first': found['holding'][:10]}, indent=1))
        return 1 if found['holding'] else 0
    try:
        manifest = fix_tree(args.src, args.out, args.prefix, args.jobs, args.drop_in_flight)
    except ValueError as error:
        print(f"boomerang_fix: {error}", file=sys.stderr)
        return 1
    print(json.dumps({k: manifest[k] for k in ('note', 'total')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
