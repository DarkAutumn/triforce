"""2.0.3.0 (D9x86, Dec 7): every hit Link takes in Level 9, from a chain's replays (eval-chain --replays DIR): per
room visit the frame of entry, Link's bombs and hearts on entry, and each heart drop (frames since entry, hearts
lost, Link's position, the nearest object's type, position and distance). Stage85's killers reading
(r26_replay_damage.py), every replay, not only the deaths. The room byte changes during the scroll into a room, so a
visit can show as two (the scroll's, without hits, and the room's); the hits are right. A queue job (8 processes),
run from a worktree (scripts/experiments on the path):
    python scripts/experiments/r42_d9_hits.py OUT.json REPLAY_DIR..."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / 'scripts/experiments'))
from r26_replay_damage import BOMBS, LEVEL, OBJ_TYPE, OBJ_X, OBJ_Y, ROOM, hearts, peek  # noqa: E402
from triforce._native import Replay, ReplayPlayer  # noqa: E402
from triforce.jobs import require_job  # noqa: E402

NAMES = {0x13: 'zol', 0x14: 'gel', 0x15: 'gel', 0x17: 'like-like', 0x1B: 'blue-keese', 0x1C: 'red-keese',
         0x23: 'blue-wizzrobe', 0x24: 'red-wizzrobe', 0x25: 'patra-child', 0x26: 'patra-child', 0x2A: 'stalfos',
         0x2B: 'bubble', 0x2C: 'blue-bubble', 0x2D: 'red-bubble', 0x3A: 'red-lanmola', 0x3B: 'blue-lanmola',
         0x3E: 'ganon', 0x40: 'fire', 0x47: 'patra', 0x48: 'patra', 0x49: 'trap', 0x55: 'fireball'}


def nearest(ram):
    lx, ly = peek(ram, OBJ_X), peek(ram, OBJ_Y)
    best = None
    for s in range(1, 0x0C):
        t = peek(ram, OBJ_TYPE + s)
        if t:
            ox, oy = peek(ram, OBJ_X + s), peek(ram, OBJ_Y + s)
            d = max(abs(ox - lx), abs(oy - ly))
            if best is None or d < best[3]:
                best = (NAMES.get(t, f'${t:02X}'), ox, oy, d)
    return best or ('?', None, None, None), (lx, ly)


def analyse(path):
    data = path.read_bytes()
    replay = Replay(data)
    player = ReplayPlayer(data)
    ram = player.ram()
    prev, room, visits = hearts(ram), None, []
    for frame in range(replay.frames):
        player.step(1)
        ram = player.ram()
        here = (peek(ram, LEVEL), peek(ram, ROOM))
        if here != room:
            room = here
            visits.append({'room': f'{here[0]}x{here[1]:02x}', 'frame': frame, 'hearts': hearts(ram),
                           'bombs': peek(ram, BOMBS), 'hits': []})
        h = hearts(ram)
        if h < prev and here[0] == 9:
            (who, ox, oy, d), (lx, ly) = nearest(ram)
            visits[-1]['hits'].append({'t': frame - visits[-1]['frame'], 'lost': prev - h, 'who': who,
                                       'link': [lx, ly], 'obj': [ox, oy], 'dist': d})
        prev = h
    return {'replay': str(path), 'end': path.stem.split('-')[-1], 'visits': [v for v in visits if v['room'][0] == '9']}


def main():
    require_job()
    paths = [p for d in sys.argv[2:] for p in sorted(Path(d).glob('*.tfreplay'))]
    with Pool(8) as pool:
        rows = pool.map(analyse, paths, chunksize=4)
    Path(sys.argv[1]).write_text(json.dumps(rows))
    print(f"{len(rows)} replays -> {sys.argv[1]}")


if __name__ == '__main__':
    main()
