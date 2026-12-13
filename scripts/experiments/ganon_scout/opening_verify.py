"""Ganon 9x42 opening "walk-stab" check from real arrivals, controller input only (nothing written to RAM).

From control (Ganon_ScenePhase 2): hold UP until Link Y == $6D, hold LEFT until X <= $70, press A; the hit is
looked for over the 14 frames after the press. Then two follow-ups from the hit:
  A: Link stands still 60 frames (hurts logged);
  B: Link walks (input only) down the stab column to row $BD, along it to the predicted corner's nearest camp column
     ($B0 right, $40 left), turns up, and presses A when Ganon's timer reads 6 (or at once if he arrives later); the re-hit,
     its d (frames after his first invisible frame, hit + 64), hurts and fireballs between the hits are logged.
Secondary (replay sets): 2.0.3.0's own play of the room (its buttons, ReplayPlayer) from arrival to room exit.

  opening_verify.py [--sets po-fresh,po,gen3t2,gen3t] [--limit N]
Writes target/ganon-scout/opening/<set>.jsonl and prints a summary table.
"""
import argparse
import json
import multiprocessing
import statistics
import sys
from collections import Counter
from pathlib import Path

WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT / "scripts/asmc"))
import moments                                   # noqa: E402
from triforce import _native as n, jobs          # noqa: E402

NAMES = moments.ram_names()
SHARED = Path.home() / "triforce-shared"
REPLAYS = SHARED / "replays/2.0.3.0/1000"
HARVEST = SHARED / "data/harvested"
OUT = WT / "target/ganon-scout/opening"
B = {"NONE": 0, "A": 1, "UP": 0x10, "DOWN": 0x20, "LEFT": 0x40, "RIGHT": 0x80}
G = 1
LINE_WINDOW = 80
BOOMERANG_SLOT = 0x0F


def A(name, i=0):
    return NAMES[name][0] + i


class Fight:
    """LiveGame driven by input; RAM read from the GameState each step returns."""

    def __init__(self, state_bytes):
        self.lg = n.LiveGame()
        self.lg.power_on("VERIFY")
        self.lg.load_savestate(state_bytes)
        self.lg.hand_over()
        self.s = self.lg.state
        self.t = 0                                 # frames stepped since the load
        self.hurts = []                            # (t, kind)
        self.fb_slots = set()
        self.fireballs = []                        # t of each fireball birth

    def r(self, name, i=0):
        return self.s.read(A(name, i))

    def L(self):
        return self.r("ObjX"), self.r("ObjY"), self.r("ObjDir")

    def gan(self):
        return self.r("ObjX", G), self.r("ObjY", G), self.r("ObjTimer", G), self.r("ObjState", G)

    def hearts(self):
        return (self.r("HeartValues") & 0x0F) * 256 + self.r("HeartPartial")

    def step(self, b="NONE", k=1):
        for _ in range(k):
            lx, ly, _ = self.L()
            gx, gy, _, _ = self.gan()
            h0 = self.hearts()
            fb0 = {s: (self.r("ObjX", s), self.r("ObjY", s)) for s in self.fb_slots}
            self.s = self.lg.step(B[b], 0)
            self.t += 1
            if self.hearts() < h0:
                touch = abs(lx + 8 - (gx + 16)) < 9 and abs(ly + 8 - (gy + 16)) < 9
                self.hurts.append((self.t, "touch" if touch else "fireball"))
            now = {s for s in range(1, 12) if self.r("ObjType", s) == 0x56}
            gx, gy = self.r("ObjX", G), self.r("ObjY", G)
            for s in now:
                pos = (self.r("ObjX", s), self.r("ObjY", s))
                if s not in self.fb_slots or (pos == (gx + 4, gy) and fb0.get(s) != pos):
                    self.fireballs.append(self.t)
            self.fb_slots = now

    def hold(self, d, idx, value, limit=200, until_le=False):
        last, stuck = None, 0
        for _ in range(limit):
            cur = self.L()[idx]
            if cur == value or (until_le and ((d in ("UP", "LEFT") and cur <= value)
                                              or (d in ("DOWN", "RIGHT") and cur >= value))):
                return True
            if self.r("ObjShoveDir") != 0:
                self.step("NONE")
                continue
            self.step(d)
            v = self.L()[idx]
            stuck = stuck + 1 if v == last else 0
            last = v
            if stuck > 10:
                return False
        return False

    def to_row(self, row):
        x, y, d = self.L()
        if y == row:
            return True
        if d in (1, 2) and x % 8:
            self.hold("LEFT" if d == 2 else "RIGHT", 0, (x // 8 + (d == 1)) * 8)
        return self.hold("UP" if self.L()[1] > row else "DOWN", 1, row)

    def to_col(self, col):
        x, y, d = self.L()
        if x == col:
            return True
        if d in (4, 8) and (y - 5) % 8:
            self.hold("UP" if d == 8 else "DOWN", 1, ((y - 5) // 8 + (d == 4)) * 8 + 5)
        return self.hold("LEFT" if self.L()[0] > col else "RIGHT", 0, col)


def to_control(t):
    for _ in range(2000):
        if t.r("GameMode") == 5 and t.r("ObjType", G) == 0x3E and t.r("Ganon_ScenePhase") == 2:
            return True
        t.step("NONE")
    return False


def rel(hs, t0):
    return [(t - t0, k) for t, k in hs]


def play(state):
    """The line from the arrival state, then follow-ups A and B from a snapshot at the hit (replayed by input)."""
    t = Fight(state)
    if not to_control(t):
        return {"control": False}
    c = t.t
    gx, gy, _, _ = t.gan()
    lx, ly, _ = t.L()
    row = dict(control=True, frames_to_control=c, ganon_at_control=[gx, gy], link_at_control=[lx, ly],
               fc_at_control=t.r("FrameCounter"), random_at_control=t.r("Random"))
    hp0 = t.r("ObjHP", G)
    t.hold("UP", 1, 0x6D)
    t.hold("LEFT", 0, 0x70, until_le=True)
    row["reach"] = t.t - c
    row["link_at_stab"] = list(t.L()[:2])
    row["ganon_at_stab"] = list(t.gan()[:2])
    t.step("A")
    hit = None
    while t.t - c < LINE_WINDOW + 14 and t.t - row["reach"] - c <= 14:
        if t.r("ObjHP", G) != hp0 or t.gan()[2] == 0x40:
            hit = t.t
            break
        t.step("NONE")
    row["hurts_line"] = rel(t.hurts, c)
    row["hit"] = hit is not None
    row["hit_frames"] = None if hit is None else hit - c
    if hit is None:
        row["ganon_after_press"] = list(t.gan())
        return row
    fc = t.r("FrameCounter")
    row["hit_fc"] = fc
    row["L"] = fc & 63
    row["parity"] = "even" if fc % 2 == 0 else "odd"
    row["corner"] = 0xB0 if fc % 2 == 0 else 0x30
    row["ganon_at_hit"] = list(t.gan()[:2])
    row["fireballs_line"] = [f - c for f in t.fireballs]
    snap = bytes(t.lg.state_file())

    # A: stand still 60 frames
    n0 = len(t.hurts)
    t.step("NONE", 60)
    row["hurts_after_hit_still"] = rel(t.hurts[n0:], hit)

    # B: from the hit, walk to the camp and re-hit
    b = Fight(snap)
    b.fb_slots = {s for s in range(1, 12) if b.r("ObjType", s) == 0x56}
    corner = row["corner"]
    camp = 0xB0 if corner == 0xB0 else 0x40
    b.to_row(0xBD)                               # down the stab column (right of him), along the bottom row
    b.to_col(camp)
    if b.L()[2] != 8 and b.r("ObjShoveDir") == 0:
        b.step("UP")
    arrive = b.t
    vanish = 64                                  # b.t counts from the hit frame (t = 0 is the hit)
    rb = dict(camp=[camp, b.L()[1]], link_at_camp=list(b.L()), arrive=arrive, timer_at_arrive=b.gan()[2])
    while b.gan()[2] > 6 and b.t < 64:
        b.step("NONE")
    rb["press"] = b.t
    b.step("A")
    re = None
    for _ in range(30):
        if b.gan()[2] == 0x40:
            re = b.t
            break
        b.step("NONE")
    rb["rehit"] = re is not None
    rb["d"] = None if re is None else re - vanish
    rb["hurts"] = list(b.hurts)
    rb["fireballs_between"] = [f for f in b.fireballs if re is None or f <= re]
    if re is None:
        rb["ganon_after"] = list(b.gan())
        rb["link_after"] = list(b.L())
    row["B"] = rb
    return row


def own_play(data, arr):
    """2.0.3.0's own buttons through the room: first hit, fireball hurts before it, boomerang throws, submenus."""
    p = n.ReplayPlayer(data, None)
    p.seek(arr["captured"])
    ram = p.ram()
    room = ram[A("RoomId")]
    end = arr["frame"] + arr["record"].get("frames", 3000) + 120
    rd = lambda name, i=0: int(ram[A(name, i)])     # noqa: E731
    hearts = lambda: (rd("HeartValues") & 0x0F) * 256 + rd("HeartPartial")    # noqa: E731
    control = hit = None
    hurts, booms, menus, btypes = [], 0, 0, Counter()
    prev_boom = rd("ObjState", BOOMERANG_SLOT)
    prev_menu = rd("SubmenuState")
    f = arr["captured"]
    exited = False
    while f < end:
        lx, ly, gx, gy, h0 = rd("ObjX"), rd("ObjY"), rd("ObjX", G), rd("ObjY", G), hearts()
        tm0 = rd("ObjTimer", G)
        p.step(1, False)
        f += 1
        ram = p.ram()
        if rd("RoomId") != room:
            exited = True
            break
        if control is None and rd("GameMode") == 5 and rd("ObjType", G) == 0x3E and rd("Ganon_ScenePhase") == 2:
            control = f
        if control is not None and hit is None and rd("ObjTimer", G) == 0x40 and tm0 != 0x40 \
                and rd("ObjType", G) == 0x3E:
            hit = f
        if hearts() < h0 and hit is None:
            touch = abs(lx + 8 - (gx + 16)) < 9 and abs(ly + 8 - (gy + 16)) < 9
            hurts.append((f - (control or f), "touch" if touch else "fireball"))
        bs = rd("ObjState", BOOMERANG_SLOT)
        if bs and not prev_boom:
            booms += 1
            btypes[rd("ObjType", BOOMERANG_SLOT)] += 1
        prev_boom = bs
        m = rd("SubmenuState")
        if m and not prev_menu:
            menus += 1
        prev_menu = m
    return dict(own_control=None if control is None else control - arr["captured"],
                own_first_hit=None if hit is None or control is None else hit - control,
                own_hurts_before_hit=hurts, own_boomerang_throws=booms, own_slot0f_types=dict(btypes),
                own_submenus=menus, own_exited=exited, own_frames=f - arr["captured"])


def replay_sources(dset):
    for line in open(REPLAYS / "chains" / f"{dset}.jsonl"):
        r = json.loads(line)
        if not any(x["level"] == 9 and x["room"] == "0x42" for x in r["rooms"]):
            continue
        rep = next((REPLAYS / dset).glob(f"{r['seed']:08d}-*.tfreplay"))
        yield rep


def harvest_sources(name):
    base = HARVEST / f"261207-{name}"
    pat = "ganon/*9_42*.state" if name == "gen3t2" else "**/*9_42*.state"
    return sorted(base.glob(pat))


def summarize(name, rows):
    ok = [r for r in rows if r.get("control")]
    hits = [r for r in ok if r["hit"] and r["hit_frames"] <= LINE_WINDOW]
    hf = [r["hit_frames"] for r in hits]
    pct = lambda a, b: f"{a}/{b} ({100 * a / b:.1f}%)" if b else f"{a}/0"    # noqa: E731
    out = [f"== {name}: arrivals {len(rows)} (control reached {len(ok)})",
           f"  hit within {LINE_WINDOW} f of control: {pct(len(hits), len(ok))}"]
    if hf:
        out.append(f"  frames to hit: median {statistics.median(hf)} min {min(hf)} max {max(hf)}; "
                   f"dist {dict(sorted(Counter(hf).items()))}")
    out.append(f"  reach frames: {dict(sorted(Counter(r['reach'] for r in ok).items()))}")
    hl = [h for r in ok for h in r["hurts_line"]]
    out.append(f"  hurts during line: {len(hl)} in {sum(1 for r in ok if r['hurts_line'])} arrivals "
               f"{dict(Counter(k for _, k in hl))}")
    ha = [h for r in hits for h in r["hurts_after_hit_still"]]
    out.append(f"  hurts within 60 f after hit (still): {len(ha)} in "
               f"{sum(1 for r in hits if r['hurts_after_hit_still'])} arrivals {dict(Counter(k for _, k in ha))}")
    out.append(f"  spawn positions: {dict(Counter('(%02X,%02X)' % tuple(r['ganon_at_control']) for r in ok))}")
    if hits:
        Ls = [r["L"] for r in hits]
        out.append(f"  L: median {statistics.median(Ls)} min {min(Ls)} max {max(Ls)}; parity "
                   f"{dict(Counter(r['parity'] for r in hits))}; L dist {dict(sorted(Counter(Ls).items()))}")
        bb = [r["B"] for r in hits]
        rh = [x for x in bb if x["rehit"]]
        out.append(f"  variant B re-hit: {pct(len(rh), len(bb))}; d {dict(sorted(Counter(x['d'] for x in rh).items()))}; "
                   f"arrive (f after hit) min {min(x['arrive'] for x in bb)} max {max(x['arrive'] for x in bb)}; "
                   f"hurts {sum(len(x['hurts']) for x in bb)} {dict(Counter(k for x in bb for _, k in x['hurts']))}; "
                   f"fireballs between hits {sum(len(x['fireballs_between']) for x in rh)}")
    miss = [r for r in rows if not r.get("control") or not r["hit"] or r["hit_frames"] > LINE_WINDOW]
    for r in miss:
        out.append(f"  MISS {r['source']}: {json.dumps({k: r.get(k) for k in ('control', 'ganon_at_control', 'reach', 'link_at_stab', 'ganon_at_stab', 'ganon_after_press', 'hurts_line', 'hit_frames')})}")
    own = [r for r in rows if "own_first_hit" in r]
    if own:
        fh = [r["own_first_hit"] for r in own if r["own_first_hit"] is not None]
        out.append(f"  2.0.3.0 own play: first hit in {len(fh)}/{len(own)}"
                   + (f", frames median {statistics.median(fh)} min {min(fh)} max {max(fh)}" if fh else "")
                   + f"; fireball hurts before hit {sum(sum(1 for _, k in r['own_hurts_before_hit'] if k == 'fireball') for r in own)}"
                   f" (touch {sum(sum(1 for _, k in r['own_hurts_before_hit'] if k == 'touch') for r in own)})"
                   f"; boomerang throws {sum(r['own_boomerang_throws'] for r in own)} in "
                   f"{sum(1 for r in own if r['own_boomerang_throws'])} arrivals; submenu openings "
                   f"{sum(r['own_submenus'] for r in own)} in {sum(1 for r in own if r['own_submenus'])} arrivals; "
                   f"slot $0F types {dict(sum((Counter(r['own_slot0f_types']) for r in own), Counter()))}")
    return "\n".join(out)


def measure(job):
    """All 9x42 arrivals of one source (a whole-game replay or a harvested state) -> rows."""
    s, kind, p = job
    if kind == "replay":
        data = p.read_bytes()
        arrs = [x for x in n.replay_arrivals(data)
                if x["record"].get("level") == 9 and x["record"].get("room") == "0x42"]
        items = [(f"{p.name}@{x['captured']}", bytes(x["state"]), x) for x in arrs]
    else:
        data = None
        items = [(str(p.relative_to(HARVEST)), p.read_bytes(), None)]
    rows = []
    for src, st, arr in items:
        row = {"set": s, "source": src}
        try:
            row.update(play(st))
        except Exception as e:                  # noqa: BLE001  (recorded, the run goes on)
            row.update(control=False, error=repr(e))
        if arr is not None:
            try:
                row.update(own_play(data, arr))
            except Exception as e:              # noqa: BLE001
                row["own_error"] = repr(e)
        rows.append(row)
    return s, rows


def main():
    jobs.require_job()
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="po-fresh,po,gen3t2,gen3t")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--resume", action="store_true", help="keep the rows already written, measure the rest")
    a = ap.parse_args()
    sets = a.sets.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {s: [] for s in sets}
    if a.resume:
        for s in sets:
            if (OUT / f"{s}.jsonl").exists():
                rows[s] = [json.loads(line) for line in open(OUT / f"{s}.jsonl")]
    seen = {(s, r["source"].split("@")[0]) for s, rs in rows.items() for r in rs}
    work = []
    for s in sets:
        if s in ("po-fresh", "po"):
            srcs = [(s, "replay", p) for p in replay_sources("route-" + s)]
            key = lambda p: p.name                                  # noqa: E731
        else:
            srcs = [(s, "state", p) for p in harvest_sources(s)]
            key = lambda p: str(p.relative_to(HARVEST))             # noqa: E731
        srcs = srcs[:a.limit] if a.limit else srcs
        work += [x for x in srcs if (s, key(x[2])) not in seen]
    total = len(work)
    files = {s: open(OUT / f"{s}.jsonl", "a" if a.resume else "w") for s in sets}
    with multiprocessing.Pool(a.procs) as pool:
        for done, (s, rs) in enumerate(pool.imap_unordered(measure, work), 1):
            rows[s] += rs
            for row in rs:
                files[s].write(json.dumps(row) + "\n")
                print(s, row["source"], row.get("hit_frames"), row.get("L"), row.get("B", {}).get("d"), flush=True)
            files[s].flush()
            jobs.progress(done, total, "arrivals")
    for fh in files.values():
        fh.close()
    report = []
    for s in sets:
        rows[s].sort(key=lambda r: r["source"])
        with open(OUT / f"{s}.jsonl", "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows[s])
        report.append(summarize(s, rows[s]))
    print("\n\n".join(report))
    print("written:", ", ".join(str(OUT / f"{s}.jsonl") for s in sets))


if __name__ == "__main__":
    main()
