"""The demonstration rewrite's one-replay proof (the owner, Dec 17; docs/demo-rewrite.md "The proof"): a real visit of
2.0.4.0's games where Link's sword spoiled his own bomb (a Darknut room by preference, with a wrong swing or a missed
bomb beside it if one exists), rewritten by the full search with the student, and written for watching:

- `before.tfreplay`: the original visit (cut from its game's replay: its entry state to its VISIT event);
- `after.tfreplay`: the chosen rewritten visit (its rows played again in today's env with every frame's controller
  bytes logged, `Env.record_inputs`, then pressed into a `LiveGame` loaded with the same machine; the replay's last
  machine is checked against the env's);
- `trace.json`: every branch's end and the chosen line's decisions (`demo_rewrite --trace`);
- `README.md`: what was corrected, decision by decision; every branch's end; the finishing times against the
  original's; how to watch.

    python scripts/experiments/demo_rewrite_proof.py OUT [--student gen5-teachers] [--jobs 8] [--key SET/SEED/INDEX]
        [--sample FILE --scan WORK/NAME/scan.jsonl]

Run once (an express job). The source is 2.0.4.0's no-pickup N=150 sample (`../triforce-gen55`), version-2 criteria
(a Darknut room is no refuse step, so version 3 judges its visits alike), scanned here; or a sample a `demo_rewrite
scan` already judged (`--sample` and its `--scan` ledger: the smoke's, every visit of 50 games), its candidates read
from the ledger.
"""

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from triforce import _native, demo_rewrite as S, jobs, replay as R, visit_index as V

SAMPLE = Path.home() / 'git/triforce-gen55/target/nopickup/sets/route-po+fresh.sample-150.jsonl'
ROOMS = ('5x05', '3x59', '8x5e', '8x3e', '3x5b', '3x69', '5x06', '5x64', '3x5c', '5x37', '8x4e', '8x3f')


def scan_game(task):
    """A game's Darknut-room visits scanned: [(row, record)]."""
    set_dir, rows = task
    out = []
    replay, game = V.game_replay(set_dir, rows[0]['replay'])
    aids = S.Aids()
    with tempfile.TemporaryDirectory() as links:
        for row in rows:
            try:
                record, _ = S.scan_visit(row, 'd3first', replay, game, Path(links), aids)
            except Exception as error:                       # noqa: BLE001  a visit that doesn't play is no case
                record = {'status': f'{type(error).__name__}: {error}', 'defects': []}
            out.append((row, record))
    return out


def find(header, rows, jobs_n: int) -> list:
    """The Darknut-room visits whose sword spoiled a bomb, the best first: with a wrong swing or a missed bomb too,
    then the most defects."""
    dirs = S.set_dirs(header)
    games = {}
    for r in rows:
        if r['room'] in ROOMS:
            games.setdefault((r['set'], r['seed']), []).append(r)
    tasks = [(dirs[s], sorted(rs, key=lambda r: r['frame_in'])) for (s, _), rs in sorted(games.items())]
    found = []
    for i, result in enumerate(S.run_pool(scan_game, tasks, jobs_n)):
        jobs.progress(i + 1, len(tasks), 'replays', label='find')
        for row, record in result:
            kinds = Counter(d['kind'] for d in record.get('defects', []))
            spoils = [d for d in record.get('defects', []) if d['kind'] == 'spoiled-bomb']
            if record.get('status') == 'ok' and spoils:
                found.append({'key': S.visit_key(row), 'room': row['room'], 'kinds': dict(kinds),
                              'defects': record['defects'], 'baseline': record['baseline']})
    return rank(found)


def rank(found: list) -> list:
    found.sort(key=lambda f: (-(f['kinds'].get('wrong-swing', 0) + f['kinds'].get('missed-bomb', 0) > 0),
                              -sum(f['kinds'].values()), f['key']))
    return found


def from_scan(path: Path) -> list:
    """The candidates `find` would name, read from a scan's ledger."""
    found = []
    for key, (_, v) in S.latest_visits(S.Ledger(path).lines()).items():
        kinds = Counter(d['kind'] for d in v['defects'])
        if v['status'] == 'ok' and v['room'] in ROOMS and kinds.get('spoiled-bomb'):
            found.append({'key': key, 'room': v['room'], 'kinds': dict(kinds), 'defects': v['defects'],
                          'baseline': v.get('baseline')})
    return rank(found)


def before_replay(row: dict, set_dir: str) -> bytes:
    """The original visit as a replay: its entry state to its VISIT event (every stream kept)."""
    data = (Path(set_dir) / row['replay']).read_bytes()
    lo, hi = row['state']['frame'], row['frame_out'] + 1
    start, _ = _native.replay_cut_states(data, [lo])[lo]
    return bytes(_native.replay_rewrite(data, windows=[{'from': lo, 'to': hi, 'start': start}]))


def after_replay(row: dict, replay: dict, game, actions: list, frames: int) -> bytes:
    """The rewritten visit as a replay: its rows played from the visit's entry state with every frame's controller
    bytes logged, pressed into a LiveGame loaded with the env's machine at the first decision; refused unless the
    LiveGame ends on the env's machine."""
    with tempfile.TemporaryDirectory() as links:
        lo = int(np.searchsorted(replay['frames'], row['frame_in']))
        link = V.visit_start(row, 'd3first', int(replay['frames'][lo]), game, Path(links), replay['set_dir'])
        env, _ = V.reset_visit(row, 'd3first', link, bool(replay['visits'][row['index']].get('clips_allowed', True)),
                                 replay['timing'])
        start = bytes(env.snapshot().state_file())
        env.record_inputs(True)
        info = {}
        for action in actions:
            *_, info = env.step(list(int(x) for x in action))
        inputs = env.take_inputs()
        env.record_inputs(False)
        end = bytes(env.state.ram)
    if int(info['total_frames']) != frames:
        raise RuntimeError(f"the rows play {info['total_frames']} frames, the rewalk saw {frames}")
    live = _native.LiveGame()
    live.load(start, 0)
    live.load_savestate(start)
    for i in range(0, len(inputs), 2):
        live.step(inputs[i], inputs[i + 1])
    if bytes(live.state.ram) != end:
        raise RuntimeError("the LiveGame's last machine is not the env's: the replay would not show the visit")
    meta = R.meta('demo-rewrite', [], route='d3first', demo_rewrite={'visit': S.visit_key(row)})
    return bytes(live.replay(json.dumps(meta), 'unknown', 'demo-rewrite', 'the rewritten visit'))


def readme(out: Path, key: str, row: dict, scanned: dict, line: dict, trace: dict, student: str) -> str:
    branches = trace['branches']
    ends = Counter(b['how'] for b in branches)
    finishers = trace['finishers']
    base = line['baseline']
    lines = [f"# The demonstration rewrite's proof: {row['room']} ({key})", '',
             f"2.0.4.0's game `{row['set']}` seed {row['seed']}, route step {row['step']} ({row['room']}, "
             f"{row['specialist']}), its visit index {row['index']}: {row['decisions']} decisions, "
             f"{base} frames in today's env with its recorded actions. Rewritten by `demo_rewrite.rewalk_visit` with "
             f"the student `{student}` ({line.get('student', {}).get('slot')}, act mode "
             f"`{line.get('student', {}).get('act')}`), knobs {line['knobs']}.", '',
             '## What the original did wrong (the scan)', '']
    for d in scanned['defects']:
        lines.append(f"- decision {d['k']}: **{d['kind']}** "
                     + {'wrong-swing': lambda: f"{d['taken']}, the right swing {d['right']} ({d['why']})",
                        'missed-bomb': lambda: f"the BOMB laid there hit nothing (its look-ahead predicted "
                                               f"{'a hit' if d.get('predicted') else 'nothing'})",
                        'spoiled-bomb': lambda: f"the swing there spoiled the bomb laid at decision {d['laid']}"}
                     [d['kind']]())
    lines += ['', f"The rewrite starts at the first defect, decision {line['first']['k']} ({line['first']['kind']}): "
              "the decisions before it are the original's.", '',
              '## What the chosen line changed, decision by decision', '',
              '| decision | the student drew | masked (why) | put right | played |', '|---|---|---|---|---|']
    for d in trace['decisions']:
        if not (d.get('masked') or d.get('put_right')):
            continue
        masked = '; '.join(f"{m[0]} ({m[1]}{', with ' + ', '.join(m[2][1:]) + ' untested' if len(m) > 2 and len(m[2]) > 1 else ''})"
                           for m in d.get('masked', []))
        right = ' → '.join(d['put_right']) if d.get('put_right') else ''
        lines.append(f"| {d['k']} | {', '.join(d.get('drawn', []))} | {masked} | {right} | {d['played']} |")
    changed = sum(1 for d in trace['decisions'] if d.get('masked') or d.get('put_right'))
    lines += ['', f"{len(trace['decisions'])} decisions from the first defect to the exit, {changed} of them changed "
              "by the aids; every other decision is the student's own draw (or the recorded tail's).", '',
              '## Every branch of the search', '',
              f"{len(branches) - ends.get('restart', 0)} branch ends over {line['search'].get('passes', 0)} passes "
              f"and {line['search'].get('rounds', 0)} segments, {line['search'].get('restarts', 0)} restarts, "
              f"{line['search'].get('frames_spent', 0)} frames emulated ({line['search'].get('aid_frames', 0)} by the "
              f"aids' checks), {line['seconds']} s. The search ended "
              + ('on its wall clock' if line['search'].get('over_wall') else 'on its frame budget'
                 if line['search'].get('over_budget') else 'on patience (no faster finisher in '
                 f"{line['knobs']['patience']} passes)" if finishers else 'with no branch surviving') + '.', '',
              '| how it ended | branches |', '|---|---|']
    for how, n in sorted(ends.items(), key=lambda kv: -kv[1]):
        lines.append(f'| {how} | {n} |')
    lines += ['', '- **finish** (verified): reached the exit, then the whole visit replayed and checked (the criteria, '
              'no defect); a **finish** with a reason in its detail failed that check and bounds nothing;',
              '- **hit**: Link lost health, discarded; **failed**: the episode ended elsewhere;',
              '- **bomb-missed** / **bomb-spoiled**: a bomb of the branch hit nothing / was spoiled by a swing, '
              'discarded; **refused-taken**: the room\'s refused treasure taken, discarded;',
              '- **pruned**: cut as slower than the best verified finisher so far (the frame it passed the bound);',
              '- **out-of-time**: stopped by the wall clock mid-branch; **running-at-end**: alive on the frontier when '
              'the search stopped (budget, wall or patience);',
              '- **restart**: every branch of a segment discarded (the counts in its detail), the segment drawn again;',
              '- **tail:...**: the recorded tail\'s one branch.', '', '### Each branch, in order', '',
              '| pass | segment | how | frames | detail |', '|---|---|---|---|---|']
    for b in branches:
        lines.append(f"| {b.get('pass')} | {b.get('round', '')} | {b['how']}{' (verified)' if b.get('verified') else ''}"
                     f" | {b.get('frames') or ''} | {str(b.get('detail') or '')[:90]} |")
    lines += ['', '## The finishing times against the original', '',
              f"The original: **{base} frames**. Verified finishers ({len(finishers)}): "
              f"{', '.join(str(f) for f in finishers) or 'none'}.", '']
    if finishers:
        under = [f for f in finishers if f <= base]
        lines += [f"- at or under the original: {len(under)}; over: {len(finishers) - len(under)};",
                  f"- fastest {min(finishers)} ({min(finishers) - base:+d} frames), slowest {max(finishers)} "
                  f"({max(finishers) - base:+d});",
                  f"- **chosen: {trace['chosen']} frames** ({trace['chosen'] - base:+d} against the original), the "
                  "fewest-frames verified finisher.", '',
                  "Why the list is what it is: a finisher bounds the search, so every later branch slower than the "
                  "best so far is cut (`pruned`) rather than finished; the list holds each new best and the "
                  "finishers found in the same segment before the bound tightened."]
    lines += ['', '## Watch them', '', 'From the worktree that built them (`~/git/triforce-demo-rewrite`):', '',
              '```bash', f'.venv/bin/python play-zelda.py 3x2 {out} --thoughts', '```', '',
              '`before.tfreplay` carries the original network\'s decisions (`--thoughts` shows them); '
              '`after.tfreplay` is pressed frame by frame (no thoughts: the rows are the student\'s draws through '
              'the aids, listed above).']
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('out')
    parser.add_argument('--student', default='gen5-teachers')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--key', default=None, help='the visit (set/seed/index); default the best one found')
    parser.add_argument('--sample', type=Path, default=SAMPLE)
    parser.add_argument('--scan', type=Path, default=None, help="a scan ledger of --sample: the candidates from it")
    args = parser.parse_args(argv)
    jobs.require_job()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    header, rows = V.read_sample(args.sample)
    by_key = {S.visit_key(r): r for r in rows}
    if args.key is None:
        found = from_scan(args.scan) if args.scan else find(header, rows, args.jobs)
        (out / 'candidates.json').write_text(json.dumps(found, indent=1))
        print(f"{len(found)} Darknut-room visits whose sword spoiled a bomb; the first ones: "
              f"{[(f['key'], f['room'], f['kinds']) for f in found[:8]]}", flush=True)
        if not found:
            return 1
        candidates = found
    else:
        candidates = [{'key': args.key}]
    dirs = S.set_dirs(header)
    for cand in candidates[:6]:
        row = by_key[cand['key']]
        replay, game = V.game_replay(dirs[row['set']], row['replay'])
        with tempfile.TemporaryDirectory() as links:
            scanned, _ = S.scan_visit(row, 'd3first', replay, game, Path(links), S.Aids())
        if not scanned.get('defects'):
            continue
        rows_dir, trace_dir = out / 'rows', out / 'trace'
        line = S.rewalk_visit(('d3first', dirs[row['set']], row, scanned['defects'], scanned['baseline'], args.student,
                               dict(S.DEFAULTS), str(rows_dir), str(trace_dir)))
        print(f"{cand['key']} {row['room']}: {line['status']} {line.get('frames')} against {line['baseline']}; "
              f"finishers {line.get('finishers')}; {line['seconds']} s", flush=True)
        if line['status'] != 'fixed':
            continue
        trace = json.loads((trace_dir / f"{cand['key'].replace('/', '-')}.json").read_text())
        with np.load(rows_dir / S.rows_name(cand['key'])) as fixed:
            actions = list(fixed['actions'])
        (out / 'before.tfreplay').write_bytes(before_replay(row, dirs[row['set']]))
        (out / 'after.tfreplay').write_bytes(after_replay(row, replay, game, actions, line['frames']))
        (out / 'trace.json').write_text(json.dumps(trace, indent=1))
        (out / 'README.md').write_text(readme(out, cand['key'], row, scanned, line, trace, args.student))
        print(f"written: {out}", flush=True)
        return 0
    print("no candidate was rewritten", file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main())
