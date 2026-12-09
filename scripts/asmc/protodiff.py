"""Prototypes that changed between two trees, and the translated callers in other files to prove again.

    .venv/bin/python scripts/asmc/protodiff.py BASE [HEAD]          # revisions; HEAD default: the work tree
    .venv/bin/python scripts/asmc/protodiff.py --per-file [HEAD]    # each file against its last commit's zelda.h

A caller's proof holds only for the prototypes it was proven against: slice 1 turned Collision_TestPoints from
"returns Z" to "returns !Z" (touching), and Collision_CheckTileObjWeapon in another file, proven earlier, still
returned its value unchanged; the C compiles either way. A prototype (zelda-asm/c/zelda.h) is compared on its
return type, its parameters' registers (pointer, in-out) and its note (the register or flag returned, `clobbers
X`); parameter names and comments are not. A change is silent when the C types stay the same (return type,
each parameter's type and pointer): a flipped flag, another register, a pointer made in-out; the compiler
catches the rest, and those callers were edited by hand. For each changed routine every translated routine of
HEAD that calls it from another file than the one defining it is listed (all callers when it is external), and
the files to prove again (`prove.py --only FILE`), the silent changes' callers first. At a merge: BASE the merge
base, HEAD the merged result. --per-file: each C file of HEAD is checked against the zelda.h of the last commit
that changed its code, comments aside (where it was proven). Exit status 1 when a caller is listed.
"""

import argparse
import collections
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import prove  # noqa: E402  pylint: disable=wrong-import-position

ZELDA_H = "zelda-asm/c/zelda.h"


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def tree_file(rev, path):
    """A file's text at a revision (None: the work tree); "" where it does not exist."""
    if rev is None:
        p = ROOT / path
        return p.read_text() if p.exists() else ""
    try:
        return git("show", f"{rev}:{path}")
    except subprocess.CalledProcessError:
        return ""


def signatures(text):
    """{routine: (return type, ((register, pointer, in-out), ...), (register returned, inverted), clobbers X)} of a
    zelda.h."""
    out = {}
    for line in text.split("\n"):
        p = prove.PROTO.match(line)
        if p and p[2] not in ("hw_read", "hw_write"):
            try:
                ps = tuple(prove.params(p[3]))
            except SystemExit:      # a zelda.h from before the parameters named their registers
                continue
            out[p[2]] = (p[1], ps, prove.returns(p[1], p[4]), bool(prove.CLOBBERS_X.search(p[4])))
    return out


def describe(sig):
    rtype, ps, ret, clobbers = sig
    regs = ", ".join(f"{'*' if ptr else ''}{reg}{' in-out' if io else ''}" for reg, ptr, io in ps) or "void"
    back = f" returns {'!' if ret[1] else ''}{ret[0]}" if ret else ""
    return f"{rtype}({regs}){back}{' clobbers X' if clobbers else ''}"


def c_types(sig):
    """What the compiler checks of a prototype: the return type, each parameter's type and pointer."""
    rtype, ps, _, _ = sig
    return rtype, tuple((reg in "AXY", ptr) for reg, ptr, _ in ps)


def silent(old, new):
    """Whether a change leaves the C types and the C meaning apart from `clobbers X` (which no C caller sees)."""
    return c_types(old) == c_types(new) and old[1:3] != new[1:3]


def changed(base, head):
    """{routine: (old, new)} of the prototypes in both trees that differ."""
    old, new = signatures(tree_file(base, ZELDA_H)), signatures(tree_file(head, ZELDA_H))
    return {n: (old[n], new[n]) for n in sorted(old.keys() & new.keys()) if old[n] != new[n]}


def c_files(rev):
    """{path: text} of zelda-asm/c/**/*.c at a revision (None: the work tree)."""
    if rev is None:
        return {str(p.relative_to(ROOT)): p.read_text() for p in sorted((ROOT / "zelda-asm/c").rglob("*.c"))}
    paths = git("ls-tree", "-r", "--name-only", rev, "--", "zelda-asm/c").split()
    return {p: tree_file(rev, p) for p in paths if p.endswith(".c")}


def calls(files):
    """(definitions {routine: file}, callers {callee: [(caller, file)]}) of the C: a call is `Name(` inside a
    definition's body (from its line to the next definition)."""
    defs, callers = {}, collections.defaultdict(list)
    for path, text in files.items():
        current = None
        for line in prove.blank_comments(text).split("\n"):
            d = prove.DEF.match(line)
            if d:
                current = d[2]
                defs[current] = path
                continue
            if current:
                for m in re.finditer(r"\b([A-Z]\w*)\s*\(", line):
                    if (current, path) not in callers[m[1]]:
                        callers[m[1]].append((current, path))
    return defs, callers


def stale_callers(diff, files):
    """{routine: [(caller, file)]}: the callers of each changed routine outside the file defining it."""
    defs, callers = calls(files)
    return {n: [(c, f) for c, f in callers.get(n, []) if f != defs.get(n)] for n in diff}


def last_code_change(head, path):
    """The last commit that changed the file's code (its text without comments: zelda-asm's restructure rewrote
    every file's `asm:` header, a proof's commit is the one before)."""
    code = lambda rev: prove.blank_comments(tree_file(rev, path))
    revs = git("log", "--format=%H", head or "HEAD", "--", path).split()
    for rev in revs:
        if code(rev) != code(f"{rev}^"):
            return rev
    return revs[-1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base", nargs="?", help="the tree the callers were proven against (a revision)")
    ap.add_argument("head", nargs="?", help="the tree to check (a revision; default the work tree)")
    ap.add_argument("--per-file", action="store_true",
                    help="no BASE: each C file of HEAD against the zelda.h of the last commit that changed its "
                         "code (comments aside)")
    args = ap.parse_args(argv)
    head = args.base if args.per_file else args.head
    if (args.per_file and args.head) or not (args.per_file or args.base):
        ap.error("give BASE [HEAD] or --per-file [HEAD]")
    files = c_files(head)
    if args.per_file:
        bases = {f: last_code_change(head, f) for f in files}
    else:
        bases = dict.fromkeys(files, args.base)
    entries = collections.defaultdict(list)     # (routine, old, new): [(caller, file)]
    for base in sorted(set(bases.values())):
        diff = changed(base, head)
        for n, cs in stale_callers(diff, files).items():
            entries[(n, *diff[n])] += [(c, f) for c, f in cs if bases[f] == base]
    rows, to_prove = [], {True: set(), False: set()}
    for (n, old, new), cs in sorted(entries.items(), key=lambda e: e[0][0]):
        if not cs and args.per_file:
            continue
        kind = ("silent: the C compiles either way" if silent(old, new)
                else "clobbers X only" if c_types(old) == c_types(new) else "the C types changed")
        rows.append(f"{n}: {describe(old)} -> {describe(new)}  ({kind})")
        rows += [f"    caller {c}  {f}" for c, f in cs] or ["    no caller in another file"]
        to_prove[silent(old, new)] |= {f for _, f in cs}
    to_prove[False] -= to_prove[True]
    for quiet, title in ((True, "callers of silent changes"), (False, "other callers")):
        rows.append(f"\n{len(to_prove[quiet])} file(s) to prove again, {title}:")
        rows += [f"    {f}" for f in sorted(to_prove[quiet])]
    print("\n".join(rows))
    return 1 if to_prove[True] or to_prove[False] else 0


if __name__ == "__main__":
    sys.exit(main())
