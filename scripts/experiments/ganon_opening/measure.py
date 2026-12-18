"""Ganon 9x42's opening walk-stab (C115) on real arrivals, against the network that played them.

For every 9x42 arrival in the given chain replays (`_native.replay_arrivals`: the machine before the room's monsters
are made, nothing written after the cut) two plays from the same machine:
  - `net`: the replay's own frames (`ReplayPlayer`), i.e. the network that played the game;
  - `line`: controller input only: nothing until control, Up until Link's Y is $6D, Left until X <= $70, A.
Control = the first frame with GameMode 5, slot 1 Ganon ($3E) and Ganon_ScenePhase 2. Frames are counted from
there (frames run after it) to the first frame whose ObjHP[1] differs (the first sword hit).

measure.py OUT.jsonl REPLAY_DIR=CHAIN.jsonl... [--jobs 8] [--states-dir DIR] [--no-net]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "asmc"))
import moments  # noqa: E402
from triforce import _native as n  # noqa: E402

N = moments.ram_names()
B = {"NONE": 0, "A": 1, "B": 2, "UP": 0x10, "DOWN": 0x20, "LEFT": 0x40, "RIGHT": 0x80}
LIMIT = 1500  # frames after control the network's play is followed for its first hit


def a(name, i=0):
    return N[name][0] + i


class View:
    """RAM reads off RAM-then-PRG-RAM bytes (GameState.ram, ReplayPlayer.ram())."""

    def __init__(self, ram):
        self.ram = ram if isinstance(ram, bytes) else bytes(ram)

    def r(self, name, i=0):
        addr = a(name, i)
        return self.ram[addr - 0x6000 + 0x800] if addr >= 0x6000 else self.ram[addr]

    def control(self):
        return self.r("GameMode") == 5 and self.r("ObjType", 1) == 0x3E and self.r("Ganon_ScenePhase") == 2

    def hearts(self):
        return (self.r("HeartValues") & 0x0F) * 256 + self.r("HeartPartial")

    def link(self):
        return self.r("ObjX"), self.r("ObjY"), self.r("ObjDir")

    def ganon(self):
        return self.r("ObjX", 1), self.r("ObjY", 1)

    def room(self):
        return self.r("CurLevel"), self.r("RoomId")


def hurt_kind(prev, cur):
    """'touch' when Link's middle was within 9 px of Ganon's on the frame before, else 'fireball'."""
    lx, ly, _ = prev.link()
    gx, gy = prev.ganon()
    return "touch" if abs(lx + 8 - (gx + 16)) < 9 and abs(ly + 8 - (gy + 16)) < 9 else "fireball"


class Tracker:
    """Per frame after control: the first hit, the hurts, death, leaving."""

    def __init__(self, v):
        self.hp0 = v.r("ObjHP", 1)
        self.room0 = v.room()
        self.k = 0
        self.hit = None
        self.hurts = []
        self.died = False
        self.left = False
        self.prev = v
        self.start = dict(fc=v.r("FrameCounter"), rnd=v.r("Random"), ganon=v.ganon(), link=v.link()[:2],
                          hearts=v.hearts(), sword=v.r("InvSword"), ring=v.r("InvRing"))

    def see(self, v):
        self.k += 1
        if v.hearts() < self.prev.hearts():
            self.hurts.append((self.k, hurt_kind(self.prev, v)))
        if v.hearts() == 0 or v.r("GameMode") == 0x11:
            self.died = True
        if v.room() != self.room0:
            self.left = True
        if self.hit is None and v.r("ObjHP", 1) != self.hp0:
            self.hit = self.k
            self.hit_at = dict(ganon=v.ganon(), link=v.link(), fc=v.r("FrameCounter"))
        self.prev = v

    def result(self):
        before = [h for h in self.hurts if self.hit is None or h[0] <= self.hit]
        return dict(hit=self.hit, hurts_before=before, hurts=self.hurts, died=self.died, left=self.left,
                    start=self.start, hit_at=getattr(self, "hit_at", None), followed=self.k)


def play_net(data, captured, frames):
    p = n.ReplayPlayer(data)
    p.seek(captured)
    v = View(p.ram())
    while not v.control():
        if p.step(1) == 0:
            return None
        v = View(p.ram())
    t = Tracker(v)
    while t.k < LIMIT and t.hit is None and not t.died and not t.left:
        if p.step(1) == 0:
            break
        t.see(View(p.ram()))
    out = t.result()
    out["control_frame"] = p.frame - t.k
    return out

def one_fast(job):
    """One pass over the replay: seek to each 9x42 room event (the machine there is the line's start: the door's
    walk-in and the scene take no input), step the network's frames to control and follow it from there."""
    path, states_dir, _ = job
    data = Path(path).read_bytes()
    ev = n.Replay(data).events()
    rooms = [e for e in ev if e["type"] == "room"]
    records = [e["record"] for e in ev if e["type"] == "visit"]
    rows = []
    p = n.ReplayPlayer(data)
    for index, e in enumerate(rooms):
        if index == 0 or (e["level"], e["room"]) != (9, 0x42) or index >= len(records):
            continue
        rec = records[index]
        p.seek(e["frame"])
        before = p.save_state()
        v = View(p.ram())
        while not v.control() and p.step(1):
            v = View(p.ram())
        if not v.control():
            continue
        name = f"{Path(path).parent.name}_{Path(path).stem}_{index}.state"
        if states_dir:
            (Path(states_dir) / name).write_bytes(before)
        t = Tracker(v)
        while t.k < LIMIT and t.hit is None and not t.died and not t.left:
            if p.step(1) == 0:
                break
            t.see(View(p.ram()))
        net = t.result()
        net["control_frame"] = p.frame - t.k
        rows.append(dict(replay=path, state=name, index=index, room_frame=e["frame"], entry=None,
                         family=rec.get("specialist"), outcome=rec.get("outcome"), visit_frames=rec.get("frames"),
                         health_in=rec.get("health_in"), line=play_line(before), net=net))
    return rows


class Line:
    def __init__(self, state):
        self.lg = n.LiveGame()
        self.lg.power_on("VERIFY")
        self.lg.load_savestate(state)
        self.lg.hand_over()
        self.v = View(self.lg.state.ram)
        self.t = None

    def step(self, b="NONE"):
        self.v = View(self.lg.step(B[b]).ram)
        if self.t:
            self.t.see(self.v)

    def hold(self, d, idx, value, le=False, limit=200):
        for _ in range(limit):
            cur = self.v.link()[idx]
            if cur == value or (le and cur <= value):
                return True
            if self.v.r("ObjShoveDir"):
                self.step("NONE")
            else:
                self.step(d)
            if self.t.died or self.t.left:
                return False
        return False


def play_line(state, wait=0, row=0x6D, col=0x70, tail=30, scene="NONE"):
    """scene: the button held on the scene's frames before control ('UP': Link takes his first step on the first
    frame the game reads the pad)."""
    g = Line(state)
    for _ in range(2000):
        if g.v.control():
            break
        g.step(scene)
    else:
        return None
    g.t = Tracker(g.v)
    for _ in range(wait):
        g.step("NONE")
    g.hold("UP", 1, row)
    g.hold("LEFT", 0, col, le=True)
    swing = g.t.k
    g.step("A")
    for _ in range(14 + tail):
        if g.t.died or g.t.left or (g.t.hit is not None and g.t.k >= g.t.hit + tail):
            break
        g.step("NONE")
    out = g.t.result()
    out["swing"] = swing
    out["link_at_control"] = g.t.start["link"]
    return out


def reached(chain_jsonl):
    """Seeds of a chain whose run entered 9x42."""
    return {r["seed"] for r in map(json.loads, open(chain_jsonl))
            if any(x["level"] == 9 and x["room"] == "0x42" for x in r["rooms"])}


def one(job):
    path, states_dir, net = job
    data = Path(path).read_bytes()
    try:
        arrs = n.replay_arrivals(data)
    except Exception as e:  # noqa: BLE001  (an unreadable replay is reported, not fatal)
        return [dict(replay=path, error=str(e))]
    rows = []
    for arr in arrs:
        rec = arr["record"]
        if rec.get("level") != 9 or rec.get("room") != "0x42":
            continue
        state = bytes(arr["state"])
        name = f"{Path(path).parent.name}_{Path(path).stem}_{arr['index']}.state"
        if states_dir:
            (Path(states_dir) / name).write_bytes(state)
        row = dict(replay=path, state=name, index=arr["index"], captured=arr["captured"], entry=arr["entry"],
                   family=arr["family"], outcome=rec.get("outcome"), visit_frames=rec.get("frames"),
                   health_in=rec.get("health_in"))
        row["line"] = play_line(state)
        if net:
            row["net"] = play_net(data, arr["captured"], rec.get("frames"))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("replay_dirs", nargs="+", help="DIR=CHAIN.jsonl: a chain's replays and its records")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--states-dir")
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--fast", action="store_true", help="one pass a replay (one_fast), for whole games")
    ap.add_argument("--limit", type=int, help="the first N seeds of each chain")
    ap.add_argument("--exclude", help="a jsonl of rows whose replays are measured already")
    args = ap.parse_args()
    done_paths = {json.loads(l)["replay"] for l in open(args.exclude)} if args.exclude else set()
    jobs = []
    for spec in args.replay_dirs:
        d, chain = spec.split("=")
        for seed in sorted(reached(chain))[: args.limit]:
            path = str(next(Path(d).glob(f"{seed:08d}-*.tfreplay")))
            if path not in done_paths:
                jobs.append((path, args.states_dir, not args.no_net))
    if args.states_dir:
        Path(args.states_dir).mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} replays", flush=True)
    import multiprocessing as mp
    with open(args.out, "w") as f, mp.Pool(args.jobs) as pool:
        for done, rows in enumerate(pool.imap_unordered(one_fast if args.fast else one, jobs), 1):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
            if done % 50 == 0:
                print(f"{done}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
