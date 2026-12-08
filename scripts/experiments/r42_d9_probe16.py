"""2.0.3.0 (D9x86, Dec 7): Link's walk through 9x16 (Patra 1, W -> N) in a few chain replays: every 8 frames Link's
position, the Patra body's and the nearest child's, Link's hearts; the frames his hearts drop marked (the backlog's
"9x16 Patra 1's one hit"). The scroll's frames into the room are skipped. A queue job, run from a worktree:
    python scripts/experiments/r42_d9_probe16.py REPLAY..."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'scripts/experiments'))
from r26_replay_damage import LEVEL, OBJ_TYPE, OBJ_X, OBJ_Y, ROOM, hearts, peek  # noqa: E402
from triforce._native import Replay, ReplayPlayer  # noqa: E402
from triforce.jobs import require_job  # noqa: E402

require_job()
for path in sys.argv[1:]:
    data = Path(path).read_bytes()
    player, frames = ReplayPlayer(data), Replay(data).frames
    t, prev, lines = None, None, []
    for f in range(frames):
        player.step(1)
        ram = player.ram()
        here = (peek(ram, LEVEL), peek(ram, ROOM))
        if here == (9, 0x16):
            t = 0 if t is None else t + 1
            h = hearts(ram)
            lx, ly = peek(ram, OBJ_X), peek(ram, OBJ_Y)
            body = next(((peek(ram, OBJ_X + s), peek(ram, OBJ_Y + s)) for s in range(1, 12)
                         if peek(ram, OBJ_TYPE + s) in (0x47, 0x48)), None)
            kids = [(max(abs(peek(ram, OBJ_X + s) - lx), abs(peek(ram, OBJ_Y + s) - ly)), peek(ram, OBJ_X + s),
                     peek(ram, OBJ_Y + s)) for s in range(1, 12) if peek(ram, OBJ_TYPE + s) in (0x25, 0x26)]
            hit = prev is not None and h < prev
            if t % 8 == 0 or hit:
                lines.append(f"  t={t:4} link ({lx:3},{ly:3}) ♥{h:4.1f} patra {body} nearest child {min(kids) if kids else None}"
                             + ("  <== HIT" if hit else ''))
            prev = h
        elif t is not None and t > 30:
            break
        else:
            t, prev, lines = None, None, []
    print(f"== {Path(path).name}: {t} frames in 9x16")
    print('\n'.join(lines))
