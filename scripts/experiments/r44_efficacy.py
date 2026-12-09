"""2.0.4.0's efficacy mask (O4) and W7's BEAMS mask, measured on recorded play before they train: what they would
have saved 2.0.3.0's whole games (docs/retrospectives/2.0.4.md).

    triforce job run --item 73 --agent A --task R44 --subtask efficacy --express --timeout 1h -- \\
        .venv/bin/python scripts/experiments/r44_efficacy.py DIR... --out target/r44/efficacy.json [--limit N]

DIR holds whole-game replays (`triforce replays 2.0.3.0`: `1000/route-po-fresh`). Every decision is read at its
frame (`_native.ReplayPlayer`); each BOMB, BOOMERANG and BEAMS is judged by the masks themselves
(`_native.efficacy_probe`: `zelda::efficacy::bomb_offered`, `boomerang_useful`, `zelda::beams::shot_dropped`). A BOMB
chosen with an empty bag (a cheated bomb, offered on demand only where the wall needs it) counts as offered.

Counted per game: BOMBs and BOOMERANGs the mask would have taken away (each BOMB a bomb laid), BEAMS swings that
made no shot, and the item-screen trips: today's (a B item chosen while another is selected, `$656`) against the
same decisions with the masked ones left out: a kept decision after masked ones is judged against the selection
held before them (the trip back they caused is saved, or a trip they spared it is added). The counterfactual
assumes the rest of the game unchanged: the network's next choice after a masked one is not known.
"""

import argparse
import glob
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from triforce import _native, jobs

# zelda::submenu::slot: the value of `$656` (SelectedItemSlot) for each B item.
SLOT = {'BOOMERANG': 0, 'BOMB': 1, 'ARROW': 2, 'CANDLE': 4, 'RECORDER': 5, 'FOOD': 6}
PROBED = ('BOMB', 'BOOMERANG', 'BEAMS')
SELECTED, BOMBS, LEVEL, ROOM, GAME_MODE = 0x656, 0x658, 0x10, 0xEB, 0x12
TRIP_FRAMES = 124


def scan(path):
    data = open(path, 'rb').read()
    replay = _native.Replay(data)
    meta = replay.meta
    kinds, directions = meta['actions']['kinds'], meta['actions']['directions']
    dec = replay.decisions()
    player = _native.ReplayPlayer(data)
    rows, labels = [], []
    for frame, action in zip(dec['frame'], dec['action']):
        kind = kinds[int(action[0])]
        if kind not in SLOT and kind != 'BEAMS':
            continue
        frame = int(frame)
        if frame > player.frame:
            player.step(frame - player.frame, False)
        ram = np.asarray(player.ram(), dtype=np.uint8)
        rows.append(ram.copy())
        labels.append((kind, directions[int(action[1])], int(ram[SELECTED]), int(ram[BOMBS]),
                       f'{int(ram[LEVEL])}x{int(ram[ROOM]):02x}'))
    c, rooms = Counter(), Counter()
    if not rows:
        return c, rooms
    offered = _native.efficacy_probe(np.stack(rows), [k for k, *_ in labels], [d for _, d, *_ in labels])
    # The selection the game would hold without the masked decisions since the last kept one (None: as recorded).
    held = None
    for (kind, _, selected, bombs, room), ok in zip(labels, offered):
        ok = bool(ok) or (kind == 'BOMB' and bombs == 0)
        if kind in PROBED:
            c[f'{kind} chosen'] += 1
            if not ok:
                c[f'{kind} masked'] += 1
                rooms[f'{kind} {room}'] += 1
        if kind not in SLOT:
            continue
        today = selected != SLOT[kind]
        c['trips today'] += today
        if not ok:
            c['trips of masked decisions'] += today
            held = selected if held is None else held
            continue
        with_mask = (held if held is not None else selected) != SLOT[kind]
        c['trips with the mask'] += with_mask
        c['trips back saved'] += today and not with_mask and held is not None
        held = None
    return c, rooms


def main():
    jobs.require_job()
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('dirs', nargs='+')
    parser.add_argument('--out', required=True)
    parser.add_argument('--offset', type=int, default=0, help='skip the first N replays (a share of the set per job)')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    files = [p for d in args.dirs for p in sorted(glob.glob(os.path.join(d, '*.tfreplay')))][args.offset:]
    if args.limit:
        files = files[:args.limit]
    total, rooms, games = Counter(), Counter(), 0
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (path, result) in enumerate(zip(files, pool.map(scan, files, chunksize=1))):
            c, r = result
            total.update(c)
            rooms.update(r)
            games += 1
            jobs.progress(i + 1, len(files), 'replays')
    saved = total['trips today'] - total['trips with the mask']
    out = {'games': games, 'counts': dict(total), 'rooms': dict(rooms.most_common()),
           'per_game': {k: v / max(games, 1) for k, v in total.items()},
           'trips_saved_per_game': saved / max(games, 1),
           'seconds_saved_per_game': saved * TRIP_FRAMES / 60.0988 / max(games, 1)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)
    print(f'{games} games')
    print('| Per game | Today | With the mask | Saved |')
    print('|---|---:|---:|---:|')
    g = max(games, 1)
    for kind in PROBED:
        chosen, masked = total[f'{kind} chosen'], total[f'{kind} masked']
        print(f'| {kind} | {chosen / g:.2f} | {(chosen - masked) / g:.2f} | {masked / g:.2f} |')
    print(f"| item-screen trips | {total['trips today'] / g:.2f} | {total['trips with the mask'] / g:.2f} | "
          f'{saved / g:.2f} ({saved * TRIP_FRAMES / 60.0988 / g:.1f} s) |')
    print(f"\nTrips of the masked decisions {total['trips of masked decisions'] / g:.2f} a game, trips back saved "
          f"{total['trips back saved'] / g:.2f} a game.")
    print('\nMasked decisions by room (top 25):')
    for key, n in rooms.most_common(25):
        print(f'  {key}: {n} ({n / g:.3f} a game)')


if __name__ == '__main__':
    sys.exit(main())
