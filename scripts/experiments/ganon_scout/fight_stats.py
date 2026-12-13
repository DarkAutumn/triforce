"""The 9x42 fight of every replay in some folders, read frame by frame from RAM (GanonScout, Dec 8): one table per
folder (an arm's evaluation, 2.0.3.0's teacher on the same starts) with the scout's columns.

Per episode (a replay from a 9x42 arrival): won (Ganon's death began: the silver arrow hit), hearts lost in 9x42,
frames from control (his fight begins: asm:Ganon_ScenePhase 2) to the kill, to the first sword hit (and whether it
came within 80 frames: the opening walk-stab), the hits Link took (fireball or touch: Link's middle within 9 px of
Ganon's on both axes the frame before), stunlock re-hits (a sword hit within 16 frames of his reappearing, no
fireball made since the hit before, at the corner he reappeared at last time), his reappearances with Link at a
corner camp tile (bottom row Y $BD, X $30/$38/$40 or $B0/$B8, within 4 px), BOOMERANG and ARROW decisions (the
replay's decision stream) and silver-arrow misses (arrows shot without the kill following).

    fight_stats.py DIR [DIR...] [--out JSON]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from triforce import _native as n, jobs

OBJ_TYPE, OBJ_X, OBJ_Y, OBJ_TIMER, OBJ_STATE = 0x34F, 0x70, 0x84, 0x28, 0xAC
FRAME_COUNTER, ROOM_ID, CUR_LEVEL, SUBMENU = 0x15, 0xEB, 0x10, 0xE1
HEARTS, PARTIAL = 0x66F, 0x670
GANON_SCENE_PHASE, GANON_DYING = 0x445, 0x42C
GANON, FIREBALL, SLOT = 0x3E, 0x56, 1
LOCK_WINDOW = 16
CAMP_XS, CAMP_Y = (0x30, 0x38, 0x40, 0xB0, 0xB8), 0xBD
OPENING_FRAMES = 80


def hearts(ram):
    return (ram[HEARTS] & 0x0F) + ram[PARTIAL] / 256.0


def kinds(replay):
    """The decision stream's kind index of BOOMERANG and ARROW (META `actions`)."""
    names = [str(k).upper() for k in replay.meta['actions']['kinds']]
    return names.index('BOOMERANG'), names.index('ARROW')


def episode(path):
    data = path.read_bytes()
    replay = n.Replay(data)
    player = n.ReplayPlayer(data, None)
    f = {'replay': path.name, 'ending': replay.ending}
    control = first_hit = kill = None
    start_hearts = end_hearts = None
    hits_taken = {'fireball': 0, 'touch': 0}
    sword_hits, lock, lock_chain, best_chain = [], 0, 0, 0
    fired_since_hit = False
    reappear_frame, reappear_x, last_reappear_x = None, None, None
    reappears = camped = 0
    menus, prev = 0, None
    frame = 0
    in_room_frames = []
    while player.step(1, False):
        frame += 1
        ram = np.asarray(player.ram())
        here = ram[CUR_LEVEL] == 9 and (ram[ROOM_ID] & 0x7F) == 0x42 and ram[OBJ_TYPE + SLOT] == GANON
        if not here:
            if control is not None:
                break
            prev = ram.copy()
            continue
        in_room_frames.append(frame)
        if control is None and ram[GANON_SCENE_PHASE] >= 2:
            control, start_hearts = frame, hearts(ram)
            f['spawn'] = [int(ram[OBJ_X + SLOT]), int(ram[OBJ_Y + SLOT])]
        if control is None:
            prev = ram.copy()
            continue
        end_hearts = hearts(ram)
        timer, state = int(ram[OBJ_TIMER + SLOT]), int(ram[OBJ_STATE + SLOT])
        if prev is not None and prev[OBJ_TYPE + SLOT] == GANON:
            if hearts(ram) < hearts(prev):
                lx, ly = int(prev[OBJ_X]) + 8, int(prev[OBJ_Y]) + 8
                gx, gy = int(prev[OBJ_X + SLOT]) + 16, int(prev[OBJ_Y + SLOT]) + 16
                hits_taken['touch' if abs(lx - gx) < 9 and abs(ly - gy) < 9 else 'fireball'] += 1
            if any(ram[OBJ_TYPE + s] == FIREBALL and prev[OBJ_TYPE + s] != FIREBALL for s in range(2, 12)):
                fired_since_hit = True
            if ram[SUBMENU] and not prev[SUBMENU]:
                menus += 1
            if timer == 1 and prev[OBJ_TIMER + SLOT] != 1:
                reappear_frame, last_reappear_x, reappear_x = frame, reappear_x, int(ram[OBJ_X + SLOT])
                reappears += 1
                lx, ly = int(ram[OBJ_X]), int(ram[OBJ_Y])
                camped += abs(ly - CAMP_Y) <= 4 and min(abs(lx - x) for x in CAMP_XS) <= 4
            if timer == 0x40 and prev[OBJ_TIMER + SLOT] != 0x40:
                rel = frame - control
                if first_hit is None:
                    first_hit = rel
                    fc = int(ram[FRAME_COUNTER])
                    f['L'] = fc & 0x3F
                    f['first_hit_parity'] = fc & 1
                elif (reappear_frame is not None and frame - reappear_frame <= LOCK_WINDOW and not fired_since_hit
                      and (last_reappear_x is None or reappear_x == last_reappear_x)):
                    lock += 1
                    lock_chain += 1
                    best_chain = max(best_chain, lock_chain)
                else:
                    lock_chain = 0
                sword_hits.append(rel)
                fired_since_hit = False
            if ram[GANON_DYING + SLOT] and not prev[GANON_DYING + SLOT] and kill is None:
                kill = frame - control
        prev = ram.copy()
    boomerang, arrow = kinds(replay)
    d = replay.decisions()
    acts = np.asarray(d['action']).reshape(-1, 3)
    frames = np.asarray(d['frame'])
    lo, hi = (in_room_frames[0], in_room_frames[-1]) if in_room_frames else (0, -1)
    in_room = (frames >= lo) & (frames <= hi)
    arrows = int(((acts[:, 0] == arrow) & in_room).sum()) if len(acts) else 0
    f.update({
        'control': control, 'won': kill is not None, 'kill': kill, 'first_hit': first_hit,
        'opening': first_hit is not None and first_hit <= OPENING_FRAMES,
        'hearts_lost': None if start_hearts is None else round(start_hearts - end_hearts, 3),
        'fireball_hits': hits_taken['fireball'], 'touch_hits': hits_taken['touch'], 'sword_hits': len(sword_hits),
        'lock_rehits': lock, 'lock_chain': best_chain, 'reappears': reappears, 'camped_reappears': camped,
        'boomerang': int(((acts[:, 0] == boomerang) & in_room).sum()) if len(acts) else 0,
        'arrows': arrows, 'arrow_misses': arrows - int(kill is not None and arrows > 0), 'menus': menus,
    })
    return f


def table(rows):
    def mean(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return statistics.fmean(vals) if vals else None

    def se_rate(p, k):
        return (p * (1 - p) / k) ** 0.5 if k else None

    k = len(rows)
    won = sum(r['won'] for r in rows)
    wins = [r for r in rows if r['won']]
    hit = [r['first_hit'] for r in rows if r['first_hit'] is not None]
    return {
        'episodes': k, 'won': won, 'win_rate': won / k if k else None, 'win_rate_se': se_rate(won / k, k) if k else None,
        'hearts_lost_mean': mean('hearts_lost'),
        'hearts_lost_se': (statistics.stdev([r['hearts_lost'] for r in rows if r['hearts_lost'] is not None]) / k ** 0.5
                           if k > 1 else None),
        'kill_frames_median': statistics.median([r['kill'] for r in wins]) if wins else None,
        'first_hit_median': statistics.median(hit) if hit else None,
        'opening_share': sum(r['opening'] for r in rows) / k if k else None,
        'route_spawn': sum(r.get('spawn') == [0x50, 0x5D] for r in rows),
        'opening_share_route_spawn': (sum(r['opening'] for r in rows if r.get('spawn') == [0x50, 0x5D])
                                      / max(1, sum(r.get('spawn') == [0x50, 0x5D] for r in rows))),
        'fireball_hits_mean': mean('fireball_hits'), 'touch_hits_mean': mean('touch_hits'),
        'lock_rehits_mean': mean('lock_rehits'), 'lock_chain_mean': mean('lock_chain'),
        'camped_share': (sum(r['camped_reappears'] for r in rows) / max(1, sum(r['reappears'] for r in rows))),
        'boomerang_total': sum(r['boomerang'] for r in rows), 'arrow_misses_mean': mean('arrow_misses'),
        'menus_mean': mean('menus'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    jobs.require_job()
    out = {}
    for d in a.dirs:
        files = sorted(Path(d).glob('*.tfreplay'))
        rows, other = [], 0
        for i, p in enumerate(files):
            row = episode(p)
            if row['control'] is None:
                other += 1        # no fight of his in it (an episode of 9x32, Zelda's room)
            else:
                rows.append(row)
            jobs.progress(i + 1, len(files), 'replays', label=Path(d).name)
        out[str(d)] = {'summary': {**table(rows), 'replays_without_his_fight': other}, 'episodes': rows}
        print(d, json.dumps(out[str(d)]['summary'], indent=1), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    sys.exit(main())
