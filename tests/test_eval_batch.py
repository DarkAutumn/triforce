"""``triforce eval-batch`` (``triforce.eval_batch``): the plan, order, statuses, failures, side-by-side jobs, SIGTERM
and resume on fake evaluation processes; entry building; the wrapper's dry call and which entry points announce a
job (``triforce.jobs``)."""

import ast
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from triforce import eval_batch, jobs
from triforce.cli import CHAIN_GAMES
from triforce.eval_batch import Entry

ROOT = Path(__file__).resolve().parents[1]

# A fake evaluation: argv[1] is its spec (JSON), then `--events STREAM` (added by the batch).
FAKE = r'''
import json, sys, time
spec = json.loads(sys.argv[1])
events = sys.argv[sys.argv.index('--events') + 1]
def emit(kind, **fields):
    with open(events, 'a') as file:
        file.write(json.dumps({'event': kind, 'ts': time.time(), **fields}) + '\n')
def note(what):
    if spec.get('order'):
        with open(spec['order'], 'a') as file:
            file.write(f"{what} {spec['name']} {time.time()}\n")
note('start')
emit('eval_start', episodes=4)
time.sleep(spec.get('sleep', 0))
emit('eval_progress', done=4, episodes=4, success_rate=0.75)
emit('eval', success_rate=0.75, episodes=4, deterministic=False, health_change=-0.5,
     by_room_failures={'1:0x22': {'episodes': 4, 'failures': {'death': 1}}})
note('end')
print('fake evaluation done', flush=True)
sys.exit(spec.get('code', 0))
'''


def fake(name: str, kind: str = 'eval', parallel: int = 1, **spec) -> Entry:
    """An entry running FAKE; its headline comes from the fake 'eval' event."""
    return Entry(name, kind, [[sys.executable, '-c', FAKE, json.dumps({'name': name, **spec})]], parallel=parallel,
                 total=4, complete=lambda events: eval_batch.eval_headline(eval_batch._last(events, 'eval')))


def plan_of(logs: Path) -> tuple[Path, dict]:
    folder = next(p for p in logs.iterdir() if p.is_dir())
    return folder, json.loads((folder / 'training.json').read_text())


def stream(folder: Path, name: str) -> list[dict]:
    return [json.loads(line) for line in (folder / f'{name}.jsonl').read_text().splitlines() if line.strip()]


def order(path: Path) -> list[tuple[str, str, float]]:
    return [(what, name, float(ts)) for what, name, ts in (line.split() for line in path.read_text().splitlines())]


def test_batch_runs_in_order_with_one_plan_and_a_stream_each(tmp_path):
    log = tmp_path / 'order.txt'
    entries = [fake('a', order=str(log)), fake('b', order=str(log)), fake('c', order=str(log))]
    lines = []
    assert eval_batch.run_batch('my-batch', entries, logs_dir=tmp_path / 'logs', cores=4,
                                say=lines.append) == 0
    folder, plan = plan_of(tmp_path / 'logs')
    assert folder.name.endswith('_my-batch') and plan['kind'] == 'eval-batch' and plan['name'] == 'my-batch'
    assert plan['status'] == 'completed'
    assert [run['name'] for run in plan['runs']] == ['a', 'b', 'c']
    assert all(run['status'] == 'ok' and run['eval_success_rate'] == 0.75 and run['eval_episodes'] == 4
               and run['started'] and run['finished'] and run['wall_seconds'] is not None for run in plan['runs'])
    assert [(what, name) for what, name, _ in order(log)] == [
        ('start', 'a'), ('end', 'a'), ('start', 'b'), ('end', 'b'), ('start', 'c'), ('end', 'c')]
    for name in 'abc':
        events = stream(folder, name)
        assert [e['event'] for e in events] == ['eval_start', 'eval_progress', 'eval', 'end']
        assert events[-1]['status'] == 'ok' and events[-1]['eval_success_rate'] == 0.75
        assert 'fake evaluation done' in (folder / f'{name}.log').read_text()
    kinds = [e['event'] for e in stream(folder, 'round')]
    assert kinds[0] == 'start' and kinds[-1] == 'end' and kinds.count('entry_start') == kinds.count('entry_end') == 3
    assert any('a: ok' in line and 'success 75.0% of 4 episodes' in line for line in lines)


def test_a_failure_in_the_middle_is_marked_and_the_batch_goes_on(tmp_path):
    entries = [fake('a'), fake('b', code=3), fake('c')]
    assert eval_batch.run_batch('b', entries, logs_dir=tmp_path, say=lambda _: None) == 1
    folder, plan = plan_of(tmp_path)
    assert [run['status'] for run in plan['runs']] == ['ok', 'failed', 'ok']
    assert plan['status'] == 'failed' and 'b' in plan['error'] and 'exit code 3' in plan['runs'][1]['error']
    events = stream(folder, 'b')
    assert [e['event'] for e in events][-2:] == ['error', 'end'] and events[-1]['status'] == 'failed'
    assert 'fake evaluation done' in events[-2]['log_tail']


def test_an_entry_without_its_result_event_fails(tmp_path):
    def complete(events):
        if eval_batch._last(events, 'eval') is None:
            raise RuntimeError("no 'eval' event")
        return {}
    entry = Entry('silent', 'eval', [[sys.executable, '-c', 'import sys']], complete=complete)
    assert eval_batch.run_batch('x', [entry], logs_dir=tmp_path, say=lambda _: None) == 1
    _, plan = plan_of(tmp_path)
    assert plan['runs'][0]['status'] == 'failed' and "no 'eval' event" in plan['runs'][0]['error']


def test_family_evaluations_share_the_cores_and_chains_run_alone(tmp_path):
    log = tmp_path / 'order.txt'
    entries = [fake('e1', parallel=2, sleep=1.0, order=str(log)), fake('e2', parallel=2, sleep=1.0, order=str(log)),
               fake('e3', parallel=2, sleep=0.2, order=str(log)), fake('ch', kind='chain', order=str(log))]
    assert eval_batch.run_batch('side', entries, logs_dir=tmp_path / 'logs', cores=4, jobs=3,
                                say=lambda _: None) == 0
    times = {(what, name): ts for what, name, ts in order(log)}
    assert times[('start', 'e2')] < times[('end', 'e1')]          # e1 and e2 side by side (4 cores)
    assert times[('start', 'e3')] > min(times[('end', 'e1')], times[('end', 'e2')])   # a third doesn't fit
    assert times[('start', 'ch')] > max(times[('end', name)] for name in ('e1', 'e2', 'e3'))   # the chain alone


def test_fits_packs_only_family_evaluations():
    ev = Entry('e', 'eval', [], parallel=4)
    chain = Entry('c', 'chain', [], parallel=20)
    assert eval_batch._fits(chain, [], 20, 1)
    assert not eval_batch._fits(ev, [chain], 20, 4)
    assert not eval_batch._fits(chain, [ev], 20, 4)
    assert eval_batch._fits(ev, [ev], 20, 2) and not eval_batch._fits(ev, [ev], 20, 1)
    assert not eval_batch._fits(ev, [ev] * 4, 16, 8)            # 16 + 4 envs > 16 cores


DRIVER = r'''
import json, sys
sys.path.insert(0, sys.argv[2])
from test_eval_batch import fake
from triforce import eval_batch
sys.exit(eval_batch.run_batch('stopped', [fake('a'), fake('b', sleep=60, order=sys.argv[3]), fake('c')],
                              logs_dir=sys.argv[1], say=lambda _: None))
'''


def test_sigterm_stops_the_running_evaluation_and_marks_the_rest_interrupted(tmp_path):
    logs, order_file = tmp_path / 'logs', tmp_path / 'order.txt'
    process = subprocess.Popen([sys.executable, '-c', DRIVER, str(logs), str(Path(__file__).parent),  # noqa: S603
                                str(order_file)])
    deadline = time.time() + 60
    while time.time() < deadline:
        if order_file.exists() and 'start b' in order_file.read_text():
            break
        time.sleep(0.1)
    else:
        process.kill()
        pytest.fail("the second evaluation never started")
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=60) == eval_batch.EXIT_INTERRUPTED
    folder, plan = plan_of(logs)
    assert plan['status'] == 'interrupted'
    assert [run['status'] for run in plan['runs']] == ['ok', 'interrupted', 'interrupted']
    for name in 'bc':
        assert stream(folder, name)[-1]['event'] == 'end' and stream(folder, name)[-1]['status'] == 'interrupted'
    assert 'end b' not in order_file.read_text()                # the fake evaluation was stopped, not waited for
    assert stream(folder, 'round')[-1] == {**stream(folder, 'round')[-1], 'event': 'end', 'status': 'interrupted'}


def _chain_output(path: Path, results: list[str]):
    from triforce.runner import RunResult, write_jsonl
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, [RunResult('d2first', seed, result) for seed, result in enumerate(results)])


def test_a_chain_whose_output_exists_is_done_and_the_rest_runs(tmp_path):
    options = eval_batch.Options('again', cores=4, eval_parallel=2)
    out = tmp_path / 'chains'
    _chain_output(out / 't-d4.jsonl', ['success', 'failure', 'success'])
    done = eval_batch.chain_entry('d4', ['--from', '4_71s_0', '--runs', '3'], options, output=out / 't-d4.jsonl')
    assert done.resume() is not None and done.resume()[0]['chain_successes'] == 2
    entries = [done, fake('family')]
    assert eval_batch.run_batch('again', entries, logs_dir=tmp_path / 'logs', say=lambda _: None) == 0
    folder, plan = plan_of(tmp_path / 'logs')
    assert plan['runs'][0]['status'] == 'ok' and plan['runs'][0]['resumed'] is True
    assert plan['runs'][0]['chain_runs'] == 3 and plan['runs'][0]['chain_success_rate'] == pytest.approx(2 / 3)
    assert [e['event'] for e in stream(folder, 'd4')] == ['chain', 'end']
    assert not (folder / 'd4.log').exists()                       # it never ran
    assert plan['runs'][1]['status'] == 'ok'
    assert eval_batch.chain_entry('d4', ['--from', '4_71s_0'], eval_batch.Options('again', 4, 2, redo=True),
                                  output=out / 't-d4.jsonl').resume() is None


def test_a_finished_chain_moves_its_output_into_place_and_counts_arrivals(tmp_path):
    options = eval_batch.Options('b', cores=4, eval_parallel=2)
    out = tmp_path / 'seg.jsonl'
    entry = eval_batch.chain_entry('d3', ['--route', 'd2first', '--from', '3_7cs_0', '--runs', '2'], options,
                                   output=out)
    assert entry.fields['target'] == '0:0x74'                     # the next segment's start room
    assert entry.commands[0][-2:] == ['--output', f'{out}.tmp'] and '--parallel' in entry.commands[0]
    tmp = Path(f'{out}.tmp')
    room = {'level': 0, 'room': '0x74', 'in_cave': False}
    tmp.write_text(json.dumps({'route': 'd2first', 'seed': 0, 'result': 'failure', 'rooms': [room, room]}) + '\n'
                   + json.dumps({'route': 'd2first', 'seed': 1, 'result': 'failure', 'rooms': [room]}) + '\n')
    Path(f'{tmp}.meta.json').write_text('{}')
    fields = entry.complete([{'event': 'chain', 'runs': 2, 'successes': 0, 'success_rate': 0.0}])
    assert out.is_file() and Path(f'{out}.meta.json').is_file() and not tmp.exists()
    assert fields == {'chain_runs': 2, 'chain_successes': 0, 'chain_success_rate': 0.0, 'chain_target': '0:0x74',
                      'chain_arrived': 1, 'chain_arrival_rate': 0.5}
    with pytest.raises(RuntimeError, match='summary'):
        entry.complete([])


def test_chain_entries_check_their_arguments(tmp_path):
    options = eval_batch.Options('my batch', cores=20, eval_parallel=4)
    entry = eval_batch.chain_entry(None, ['--from', '0_74c_0', '--runs', '5', '--parallel', '8',
                                          '--output=x.jsonl'], options)
    assert entry.name == 'chain-from-0_74c_0' and entry.parallel == 8 and entry.total == 5
    assert entry.output == Path('x.jsonl') and '--output=x.jsonl' not in entry.commands[0]
    assert entry.fields['target'] == '4:0x71'
    plain = eval_batch.chain_entry(None, ['--stop-at', '1:0x73'], options)
    assert plain.output == Path('runs') / 'my-batch' / 'chain-to-1:0x73.jsonl'.replace(':', '-')
    assert plain.fields['target'] is None
    assert plain.parallel == CHAIN_GAMES and plain.commands[0][-2:] == ['--output', f'{plain.output}.tmp']
    assert plain.commands[0][plain.commands[0].index('--parallel') + 1] == str(CHAIN_GAMES)
    asked = eval_batch.Options('b', cores=8, eval_parallel=4, chain_games=8)       # the batch's own --parallel 8
    assert eval_batch.chain_entry(None, ['--stop-at', '1:0x73'], asked).parallel == 8
    assert eval_batch.chain_entry(None, ['--stop-at', '1:0x73', '--parallel', '3'], asked).parallel == 3
    for reserved in ('--append', '--no-log', '--events=x', '--logs-dir'):
        with pytest.raises(eval_batch.BatchError, match="can't be used in a batch"):
            eval_batch.chain_entry('x', [reserved] + (['y'] if reserved == '--logs-dir' else []), options)


def test_split_entry_and_option_helpers():
    assert eval_batch.split_entry('d3: --from 3_7cs_0 --runs 100') == ('d3', ['--from', '3_7cs_0', '--runs', '100'])
    assert eval_batch.split_entry('--from 3_7cs_0') == (None, ['--from', '3_7cs_0'])
    assert eval_batch._drop_option(['--output', 'a', '--runs', '2', '--output=b'], '--output') == ['--runs', '2']
    assert eval_batch._has_option(['--parallel=3'], '--parallel') and not eval_batch._has_option(['--par'], '--parallel')


def test_chains_tag_is_the_eighteen_segments_then_the_report(tmp_path):
    options = eval_batch.Options('r71', cores=20, eval_parallel=4)
    entries = eval_batch.chains_entries('r71', options, act='sample', runs=120, segments=eval_batch.SEGMENTS,
                                        chains_dir=tmp_path, chain_args=['--first-seed', '0'], report=True,
                                        only_report=False, route='d2first')
    assert [e.name for e in entries] == ['game-start', 'd2', 'post-d2', 'd1', 'post-d1', 'd3', 'post-d3', 'd4',
                                         'post-d4', 'd5', 'post-d5', 'd7', 'post-d7', 'd6', 'post-d6', 'd8', 'post-d8',
                                         'd9', 'report']
    game, d2 = entries[0], entries[1]
    assert game.output == tmp_path / 'r71-game-start.jsonl' and game.log == tmp_path / 'r71-game-start.log'
    assert '--from' not in game.commands[0] and d2.commands[0][d2.commands[0].index('--from') + 1] == '2_7ds_0'
    assert d2.fields['target'] == '0:0x3c' and game.fields['target'] is None and entries[17].fields['target'] is None
    assert [e.fields['target'] for e in entries[7:9]] == ['0:0x45', '5:0x76']      # round 24: the leg, Dungeon 5
    # Round 26: Dungeon 5 arrives out on 0x0b with its triforce (0x0b after 5:0x14), the leg at Dungeon 7's entrance.
    assert [e.fields['target'] for e in entries[9:11]] == ['5:0x14,0:0x0b', '7:0x79']
    # Round 27: Dungeon 7 arrives out on 0x42 with its triforce (0x42, the pond, is entered before it), the leg from
    # there at Dungeon 6's entrance.
    assert [e.fields['target'] for e in entries[11:13]] == ['7:0x2b,0:0x42', '6:0x79']
    assert entries[12].commands[0][entries[12].commands[0].index('--from') + 1] == '0_42c_0'
    assert eval_batch.segment_starts()['0_42c_0'] == 'post-d7' and eval_batch.segment_starts()['6_79s_0'] == 'd6'
    # Rounds 28-29 (merged at 1.9.0.0): Dungeon 6 arrives out on 0x22 and Dungeon 8 on 0x6d with their triforces (both
    # rooms are entered before), the legs from there at Dungeons 8's and 9's entrances.
    assert [e.fields['target'] for e in entries[13:17]] == ['6:0x0c,0:0x22', '8:0x7e', '8:0x2c,0:0x6d', '9:0x76']
    assert [eval_batch.segment_starts()[start] for start in ('0_22c_0', '8_7es_0', '0_6dc_0', '9_76s_0')] == [
        'post-d6', 'd8', 'post-d8', 'd9']
    assert all('--first-seed' in e.commands[0] and 'sample' in e.commands[0] for e in entries[:18])
    only = eval_batch.chains_entries('r71', options, act='sample', runs=1, segments='d2:2_7ds_0',
                                     chains_dir=tmp_path, chain_args=[], report=False, only_report=True)
    assert [e.name for e in only] == ['report']
    _chain_output(tmp_path / 'r71-game-start.jsonl', ['success'])
    yardstick, room_stats = eval_batch.report_commands('r71', ['game-start', 'd2'], tmp_path, None,
                                                       eval_batch.route_segments('d2first'))
    chains = [yardstick[i + 1] for i, arg in enumerate(yardstick) if arg == '--chain']
    assert chains[0] == f"game-start={tmp_path / 'r71-game-start.jsonl'}"          # d2 has no output yet: left out
    assert chains[-1].startswith('game-start→d9=') and chains[-1].endswith(
        '@2:0x7d,0:0x3c,1:0x73,step:64,3:0x7c,0:0x74,4:0x71,0:0x45,5:0x76,5:0x14,0:0x0b,7:0x79,7:0x2b,0:0x42,6:0x79,'
        '6:0x0c,0:0x22,8:0x7e,8:0x2c,0:0x6d,9:0x76')
    assert room_stats[-4:] == ['room-stats', 'r71', '--chains-dir', str(tmp_path)]


def test_a_scouting_route_plays_its_segments_with_route(tmp_path):
    """Round 27: a scouting route (`{extends: d2first, ...}`) plays its segments with `--route` (r56_chains.sh
    `ROUTE=<route> SEGMENTS=...`); the segments' targets are the batch's."""
    options = eval_batch.Options('r79', cores=20, eval_parallel=4)
    entries = eval_batch.chains_entries('r79', options, act='model', runs=100, segments='post-d8:0_6dc_0 d9:9_76s_0',
                                        chains_dir=tmp_path, chain_args=['--route', 'd2first'], report=False,
                                        only_report=False)
    assert [e.name for e in entries] == ['post-d8', 'd9']
    assert [e.fields['target'] for e in entries] == ['9:0x76', None]
    assert [e.fields['route'] for e in entries] == ['d2first', 'd2first']
    script = (ROOT / 'scripts' / 'experiments' / 'r56_chains.sh').read_text()
    assert '[ -n "${ROUTE:-}" ] && route=(--route "$ROUTE")' in script


def test_segments_are_keyed_by_route(tmp_path, monkeypatch):
    """Phase X: `--route` picks the route's segment table (the main route's by default: d3first's since 2.0.0.0),
    passes the route to every segment, and a route without a table needs --segments."""
    options = eval_batch.Options('x', cores=20, eval_parallel=4)
    assert eval_batch.route_segments() == eval_batch.ROUTE_SEGMENTS['d3first']
    default = eval_batch.chains_entries('x', options, act='model', runs=10, segments=None, chains_dir=tmp_path,
                                        chain_args=[], report=False, only_report=False)
    assert [e.name for e in default] == [item.split(':')[0] for item in eval_batch.D3FIRST_SEGMENTS.split()]
    d2first = eval_batch.chains_entries('x', options, act='model', runs=10, segments=None, chains_dir=tmp_path,
                                        chain_args=[], report=False, only_report=False, route='d2first')
    assert [e.name for e in d2first] == [item.split(':')[0] for item in eval_batch.SEGMENTS.split()]
    with pytest.raises(eval_batch.BatchError, match='no segment table'):
        eval_batch.chains_entries('x', options, act='model', runs=10, segments=None, chains_dir=tmp_path,
                                  chain_args=[], report=False, only_report=False, route='clips-gauntlet')
    table = eval_batch.RouteSegments('game-start:start d2:2_7ds_0', {'d2': '0:0x77'}, ())
    monkeypatch.setitem(eval_batch.ROUTE_SEGMENTS, 'clips-gauntlet', table)
    entries = eval_batch.chains_entries('x', options, act='model', runs=10, segments=None, chains_dir=tmp_path,
                                        chain_args=[], report=False, only_report=False, route='clips-gauntlet')
    assert [(e.name, e.fields['target'], e.fields['route']) for e in entries] == [
        ('game-start', None, 'clips-gauntlet'), ('d2', '0:0x77', 'clips-gauntlet')]


def test_room_stats_cuts_the_last_legs_at_the_dungeon_exits():
    """Rounds 28-29 (merged at 1.9.0.0): Dungeon 6 and the leg to it are cut at 0:0x22, Dungeon 8 and its leg at
    0:0x6d; the last leg and Dungeon 9 run to the end of the game."""
    from triforce import room_stats                              # pylint: disable=import-outside-toplevel
    scopes = {scope.name: (scope.file, scope.start, scope.cut) for scope in room_stats.SCOPES}
    assert [scopes[name] for name in ('to-d6', 'd6', 'to-d8', 'd8', 'to-d9', 'd9')] == [
        ('post-d7', '0_42c_0', '0_22c_0'), ('d6', '6_79s_0', '0_22c_0'), ('post-d6', '0_22c_0', '0_6dc_0'),
        ('d8', '8_7es_0', '0_6dc_0'), ('post-d8', '0_6dc_0', None), ('d9', '9_76s_0', None)]


def test_chains_act_by_each_models_act_file_by_default():
    """Round 23: ``--chains`` and r56_chains.sh measure the team as registered (``model``), not in one forced mode."""
    assert eval_batch.build_parser().parse_args(['b', '--chains', 't']).act == 'model'
    assert 'ACT=${ACT:-model}\n' in (ROOT / 'scripts' / 'experiments' / 'r56_chains.sh').read_text()


def test_same_measurement_needs_every_field():
    expected = {'specialist': 'goriya', 'act': 'sample', 'episodes_per_state': 100, 'seed': 0,
                'checkpoint_sha1': 'abc', 'code': 'v1', 'data': 'd1'}
    result = {**expected, 'act': 'sample', 'deterministic': False}
    assert eval_batch.same_measurement(result, expected)
    for key, other in (('checkpoint_sha1', 'def'), ('code', 'v2'), ('seed', 1), ('episodes_per_state', 50)):
        assert not eval_batch.same_measurement({**result, key: other}, expected)
    assert not eval_batch.same_measurement({**result, 'act': 'argmax', 'deterministic': True}, expected)


def test_duplicate_entry_names_are_refused(tmp_path):
    with pytest.raises(eval_batch.BatchError, match='twice'):
        eval_batch.run_batch('dup', [fake('a'), fake('a')], logs_dir=tmp_path, say=lambda _: None)


def test_arrival_and_headline_text():
    room = lambda level, number, cave=False: {'level': level, 'room': number, 'in_cave': cave}  # noqa: E731
    run = {'result': 'failure', 'rooms': [room(0, '0x3c'), room(0, '0x3c', True), room(2, '0x7d'), room(0, '0x3c')]}
    assert eval_batch.arrival(run, '0:0x3c') is run['rooms'][3]
    assert eval_batch.arrival(run, '2:0x7d,0:0x3c') is run['rooms'][3]
    with pytest.raises(ValueError, match='not L:0xRR'):
        eval_batch.parse_target('0:3c')
    text = eval_batch.headline_text({'chain_runs': 1000, 'chain_successes': 220, 'chain_success_rate': 0.22,
                                     'chain_target': '0:0x74', 'chain_arrived': 388, 'chain_arrival_rate': 0.388,
                                     'wall_seconds': 259})
    assert text == 'arrivals 388/1000 = 38.8% at 0:0x74 · success 220/1000 = 22.0% · 4m 19s'


def test_a_step_target_is_the_entry_into_that_route_step():
    """Round 31: Dungeon 1 is left by its entrance before its triforce, so `d1` arrives at the step out of the
    triforce (`step:64`), not at the first 0:0x37; a run stopped there (`--stop-at step:64`) ends on a milestone record,
    which has no step of its own."""
    def room(level, number, step, outcome='exit-correct'):
        return {'level': level, 'room': number, 'in_cave': False, 'step': step, 'outcome': outcome}
    trip = [room(1, '0x73', 46), room(0, '0x37', 47), room(1, '0x73', 48), room(1, '0x36', 63)]
    played_on = {'result': 'failure', 'rooms': trip + [room(0, '0x37', 64), room(0, '0x38', 65)]}
    assert eval_batch.arrival(played_on, 'step:64') is played_on['rooms'][4]
    assert eval_batch.arrival(played_on, '0:0x37') is played_on['rooms'][1], "the trip's own 0:0x37"
    stopped = {'result': 'success', 'reason': 'reached route step 64 (level 0, room 0x37)',
               'rooms': trip + [room(0, '0x37', None, 'milestone')]}
    assert eval_batch.arrival(stopped, 'step:64') is stopped['rooms'][4]
    assert eval_batch.arrival({**stopped, 'reason': 'reached route step 640 (level 0, room 0x37)'}, 'step:64') is None
    assert eval_batch.arrival(played_on, '1:0x73,step:64,0:0x38') is played_on['rooms'][5]
    assert eval_batch.parse_target('1:0x73,step:64') == [(1, 0x73), ('step', 64)]
    assert eval_batch.TARGETS['d1'] == 'step:64' and dict(eval_batch.MILESTONES)['post-d1'] == 'step:64'
    from triforce import _native
    steps = _native.route_steps('d2first')
    out, before = steps[eval_batch.D1_EXIT_STEP], steps[eval_batch.D1_EXIT_STEP - 1]
    assert (out['level'], out['room'], out['entry'], before['exit']) == (0, 0x37, 'cave', 'triforce')


# ------------------------------------------------------------------------------------------------------- the queue

def test_the_wrapper_dry_call_writes_the_batch_work_and_creates_nothing(tmp_path):
    """``triforce job run`` asks the batch its work first (``$TRIFORCE_JOB_ESTIMATE``, no job id yet): it checks its
    entries, writes ``{kind, work, name}`` and exits 0 before any log folder or evaluation."""
    chain = ['--route', 'd2first', '--from', '4_71s_0', '--runs', '3']
    estimate = tmp_path / 'estimate.json'
    environ = {**{k: v for k, v in os.environ.items() if k != jobs.JOB_ID_ENV}, jobs.JOB_ESTIMATE_ENV: str(estimate),
               'PYTHONPATH': str(ROOT)}
    out = subprocess.run([sys.executable, '-m', 'triforce.eval_batch', 'dry', '--chain', f"d4: {' '.join(chain)}",
                          '--logs-dir', str(tmp_path / 'logs')], env=environ, cwd=tmp_path, capture_output=True,
                         text=True, timeout=120, check=False)
    assert out.returncode == 0, out.stderr
    expected = eval_batch.batch_work([eval_batch.chain_entry('d4', chain, eval_batch.Options('dry', 1, 1))])
    assert expected['chain_steps'] > 0
    answer = json.loads(estimate.read_text())
    (played,), (asked,) = answer['work'].pop('chains'), expected.pop('chains')
    assert played['parallel'] == CHAIN_GAMES and played == asked
    assert played['name'] == 'd4' and played['shape'].startswith('d2first:')
    assert answer.pop('card')['key'].startswith('batch #')
    assert answer == {'kind': 'batch', 'work': expected, 'name': 'dry'}
    assert sorted(p.name for p in tmp_path.iterdir()) == ['estimate.json']


# Only the queued tools announce their work (``jobs.announce``), never library code that play and replay tools share
# (play-zelda, zelda-headless without --golden, create-video, zelda-map, tf replay, explore, entry_states); other
# heavy scripts only require a job (``jobs.require_job``, which announces a ``script`` in the dry call).
ANNOUNCERS = {('triforce/train.py', 'main'), ('triforce/evaluate.py', 'main'), ('triforce/cli.py', '_cmd_eval_chain'),
              ('triforce/eval_batch.py', 'main'), ('triforce/select_checkpoint.py', 'main'),
              ('scripts/train_round.py', 'main'), ('scripts/full_runs.py', 'announce_chain'),
              ('triforce/lab/train.py', 'main'), ('triforce/lab/bench.py', 'main'), ('triforce/lab/record.py', 'main'),
              ('zelda-headless.py', 'main'), ('triforce/jobs.py', 'require_job')}


def test_only_the_queued_tools_announce_a_job():
    calls = set()
    files = [*ROOT.glob('triforce/**/*.py'), *ROOT.glob('scripts/**/*.py'), *ROOT.glob('*.py')]
    for path in files:
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(function):
                name = getattr(node.func, 'id', getattr(node.func, 'attr', None)) if isinstance(node, ast.Call) else None
                if name == 'announce':
                    calls.add((str(path.relative_to(ROOT)), function.name))
    assert calls == ANNOUNCERS
