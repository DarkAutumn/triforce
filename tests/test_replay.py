"""Recordings (``triforce.replay``, TFREPLAY files) of chain runs and evaluation episodes: one file per run that
replays on the emulator alone, its optional streams, its start (state file, embedded state, power on), and
cutting, continuing and stitching.  The file format itself is tested in ``crates/replay``."""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from triforce import _native, cli, registry, replay
from triforce.evaluate import evaluate_specialist
from triforce.runner import Route, Runner

from .conftest import REPO_STATES_DIR, SEGMENT_START_STEP, SEGMENT_STATE, SEGMENT_STOP_STEP, require_state

STREAMS = ('rewards', 'keyframes')
KINDS, DIRECTIONS, DURATIONS = 11, 8, 4
DISTRIBUTION = KINDS + KINDS * DIRECTIONS + KINDS * DURATIONS


def record(runner, route, seed, **options):
    """(the run's result, its recording) of one chain run recorded with ``replay.record_options(**options)``."""
    events = []
    with runner.pool(route, [seed], record=replay.record_options(runner.record_meta(route), **options)) as chain:
        chain.play()
        idle = False
        while not idle:
            idle = chain.pool.wait_idle(timeout=0.1)
            events += chain.poll_events()
    (_, result), = chain.results(events)
    recording, = [_native.Replay(event['data']) for event in events if event['type'] == 'replay']
    return result, recording


def _script(name):
    """``scripts/<name>.py`` as a module."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / 'scripts'
                                                  / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _full_runs():
    """``scripts/full_runs.py`` as a module."""
    return _script('full_runs')


def end_of(recording, states_dir=None):
    """RAM after playing ``recording`` to its last frame on the emulator alone."""
    player = _native.ReplayPlayer(recording.data, states_dir=None if states_dir is None else str(states_dir))
    player.seek(player.frames)
    assert player.frame == recording.frames
    return player.ram()


@pytest.fixture(scope='module')
def chain_replays(states_dir, scripted_models, tmp_path_factory):
    """(folder, results, runner) of three runs from the game start (the untrained ow-start, 40 steps each), every
    stream recorded, a keyframe every 60 frames."""
    folder = tmp_path_factory.mktemp('chain-replays')
    runner = Runner(models_dir=scripted_models, max_steps=40, parallel=3, states_dir=states_dir)
    route = Route.load('d2first')
    options = replay.record_options(runner.record_meta(route), STREAMS, keyframe_frames=60)
    results = runner.run_many(route, [0, 1, 2], record=options, replays=replay.ReplayDir(folder))
    return folder, results, runner


def test_every_run_is_one_replay_file_that_replays_on_the_emulator_alone(chain_replays, states_dir):
    folder, results, _ = chain_replays
    files = sorted(folder.iterdir())
    assert len(files) == len(results) == 3
    for path, result in zip(files, results):
        recording = _native.Replay(path.read_bytes())
        assert path.name == f'{result.seed:08d}-{recording.ending}.tfreplay' and recording.ending in replay.ENDINGS
        meta = recording.meta
        assert (meta['seed'], meta['kind'], meta['route'], meta['stop_at']) == (result.seed, 'chain', 'd2first', None)
        assert (meta['ending']['result'], meta['ending']['reason']) == (result.result, result.reason)
        assert meta['ending']['outcome'] == result.rooms[-1].outcome
        assert [model['name'] for model in meta['models']] == sorted(model['name'] for model in meta['models'])
        assert (recording.version, recording.source) == (_native.REPLAY_VERSION, {'kind': 'state', 'name': 'start'})
        # The start state is embedded: the file replays without the states dir, to the state it recorded.
        report = _native.replay_verify(recording.data)
        assert (report['frames'], report['states']) == (recording.frames, len(recording.states()))
        assert np.array_equal(end_of(recording), recording.end_ram())
        rooms = [event for event in recording.events() if event['type'] == 'room']
        assert (rooms[0]['level'], rooms[0]['room'], rooms[0]['step']) == (0, 0x77, 0)
        assert len(rooms) == len(result.rooms)


def test_every_replay_keeps_its_decisions_and_the_optional_streams_rewards_and_keyframes(chain_replays):
    folder, results, _ = chain_replays
    for path, result in zip(sorted(folder.iterdir()), results):
        recording = _native.Replay(path.read_bytes())
        rewards = recording.rewards()
        assert rewards and {name for _, name, _ in rewards} <= set(_native.REWARD_TERMS)
        assert set(recording.meta['reward_terms']) == {name for _, name, _ in rewards}

        decisions = recording.decisions()
        dist, action = decisions['dist'], decisions['action']
        assert dist.shape == (result.steps, DISTRIBUTION) and recording.meta['actions']['distribution'] == DISTRIBUTION
        # A byte per entry (1/16 nat steps): the kind probabilities sum to 1 within the rounding.
        assert np.allclose(np.exp(dist[:, :KINDS]).sum(axis=1), 1, atol=0.05)
        rows = np.arange(result.steps)
        kind, direction, duration = action.T
        taken = np.stack([dist[rows, kind], dist[rows, KINDS + kind * DIRECTIONS + direction],
                          dist[rows, KINDS + KINDS * DIRECTIONS + kind * DURATIONS + duration]])
        assert np.isfinite(taken).all() and (taken <= 1e-6).all(), "the taken action has a probability"
        assert np.isfinite(decisions['value']).all() and (np.diff(decisions['frame']) > 0).all()

        states = recording.states()
        keyframes = [state for state in states if state['kind'] == 'keyframe']
        assert [state['kind'] for state in states] == ['start'] + ['keyframe'] * len(keyframes) + ['end']
        assert keyframes and all(b['frame'] - a['frame'] >= 60 for a, b in zip(keyframes, keyframes[1:]))
        # Seeking past a keyframe starts from it; the machine is the one stepping there from the start reaches.
        target = min(keyframes[-1]['frame'] + 7, recording.frames)
        seeked, stepped = _native.ReplayPlayer(recording.data), _native.ReplayPlayer(recording.data)
        seeked.seek(target)
        assert stepped.step(target) == target and seeked.frame == stepped.frame == target
        assert np.array_equal(seeked.ram(), stepped.ram())


def test_a_replay_that_names_its_state_needs_that_state_file(scripted_models, states_dir, tmp_path):
    runner = Runner(models_dir=scripted_models, max_steps=8, states_dir=states_dir)
    _, recording = record(runner, Route.load('d2first'), 5, state='path')
    assert recording.source == {'kind': 'state', 'name': 'start'}
    assert [state['kind'] for state in recording.states()] == ['end']
    assert _native.replay_verify(recording.data, states_dir=str(states_dir))['frames'] == recording.frames
    _, embedded = record(runner, Route.load('d2first'), 5)
    assert embedded.inputs().tobytes() == recording.inputs().tobytes() and len(embedded.data) > len(recording.data)
    # Another machine under the same name: the replay names the file it was recorded from and refuses this one.
    other = tmp_path / 'states'
    other.mkdir()
    shutil.copy(REPO_STATES_DIR / '0_77c_0.state', other / 'start.state')
    with pytest.raises(_native.ReplayError, match='start'):
        _native.replay_verify(recording.data, states_dir=str(other))
    with pytest.raises(_native.ReplayError):
        _native.replay_verify(recording.data, states_dir=str(tmp_path / 'nowhere'))


def test_eval_chain_records_the_scripted_segment_as_wins(scripted_models, tmp_path, capsys):
    folder, output = tmp_path / 'replays', tmp_path / 'chain.jsonl'
    chain = ['--models-dir', str(scripted_models), 'eval-chain', '--no-log', '--route', 'd2first', '--from',
             str(require_state(SEGMENT_STATE)), '--stop-at', f'step:{SEGMENT_STOP_STEP}']
    assert cli.main([*chain, '--runs', '2', '--parallel', '2', '--replays', str(folder), '--streams',
                     'rewards', '--output', str(output)]) == 0
    assert f'replays in {folder}' in capsys.readouterr().out
    assert sorted(p.name for p in folder.iterdir()) == ['00000000-win.tfreplay', '00000001-win.tfreplay']
    runs = [json.loads(line) for line in output.read_text().splitlines()]
    for path, run in zip(sorted(folder.iterdir()), runs):
        recording = _native.Replay(path.read_bytes())
        assert recording.meta['stop_at'] == f'step:{SEGMENT_STOP_STEP}' and recording.meta['seed'] == run['seed']
        assert recording.meta['ending'] == {'kind': 'win', 'result': 'success', 'outcome': 'milestone',
                                            'reason': run['reason']}
        assert len(recording.decisions()['frame']) == run['steps'] and recording.rewards()
        assert not [state for state in recording.states() if state['kind'] == 'keyframe']
        end = recording.states()[-1]
        assert (end['kind'], end['step']) == ('end', SEGMENT_STOP_STEP)
        assert _native.replay_verify(recording.data)['frames'] == recording.frames
    # The chain's records and its full_runs report come from the replays alone, as from the chain's output.
    records, provenance = replay.chain_records(sorted(folder.iterdir()))
    assert records == runs and provenance['batches'][0]['first_seed'] == 0
    assert provenance['provenance']['route'] == 'd2first'
    full_runs = _full_runs()
    route = full_runs.route_facts(_native.route_steps('d2first'))
    assert replay.chain_route(sorted(folder.iterdir())) == route
    assert full_runs.replay_report(sorted(folder.iterdir())) == full_runs.summary(runs, route)
    live = json.loads(Path(f'{output}.meta.json').read_text())
    assert (full_runs.summarize(records, provenance, replay.chain_route(sorted(folder.iterdir())))
            == full_runs.summarize(runs, live, route)), "the runs-250 record from the replays alone"
    for bad, message in ((['--replays', str(folder), '--streams', 'sound'], "unknown replay stream(s) ['sound']"),
                         (['--streams', 'rewards'], '--streams needs --replays')):
        assert cli.main([*chain, '--runs', '1', '--output', str(tmp_path / 'bad.jsonl'), *bad]) == 2
        assert message in capsys.readouterr().err
    assert not (tmp_path / 'bad.jsonl').exists()


def _strings(value):
    """Every string (keys too) of a JSON value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def assert_no_path(recording):
    """No text of the replay (META, the source, the events) holds a '/' or '\\': no path of any kind."""
    texts = [*_strings(recording.meta), *_strings(recording.source),
             *_strings([{k: v for k, v in event.items() if k != 'frame'} for event in recording.events()])]
    paths = sorted({text for text in texts if '/' in text or '\\' in text})
    assert not paths, f"paths in a replay: {paths}"


def test_a_replay_holds_no_filesystem_path(scripted_models, states_dir, tmp_path, capsys):
    """The owner, Nov 23: passed around, a path is useless; a replay names no file or directory, not even a relative
    one.  A chain run from a state file given by its path, an evaluation episode from a states folder: META, the
    source and the events carry none, and each network is known by its family, run id and checkpoint SHA-1."""
    folder = tmp_path / 'chain'
    assert cli.main(['--models-dir', str(scripted_models), 'eval-chain', '--no-log', '--route', 'd2first', '--from',
                     str(require_state(SEGMENT_STATE)), '--stop-at', f'step:{SEGMENT_STOP_STEP}', '--runs', '1',
                     '--replays', str(folder), '--output', str(tmp_path / 'chain.jsonl')]) == 0
    capsys.readouterr()
    checkpoint = registry.promoted_checkpoint('ow-start', scripted_models)
    config = _native.SpecialistConfig.load('ow-start').replace(start_states=['0_77c_0'], max_steps=8)
    evaluate_specialist(config, checkpoint, episodes_per_state=1, seed=0, states_dir=REPO_STATES_DIR,
                        replays=tmp_path / 'eval')
    episodes = sorted((tmp_path / 'eval').iterdir())
    files = [*folder.iterdir(), *episodes]
    assert len(files) > len(episodes) > 0
    for path in files:
        recording = _native.Replay(path.read_bytes())
        assert_no_path(recording)
        acted = set(recording.decisions()['policy'].tolist())
        for model in recording.meta['models']:
            assert 'checkpoint' not in model and model['run'] and len(model['checkpoint_sha1']) == 40
            if model['index'] in acted:
                assert {'distribution', 'value'} <= set(model['outputs']) <= set(recording.meta['outputs'])
            else:       # a network that made no decision here is named, not described
                assert set(model) <= set(replay.BRIEF_MODEL_KEYS)
    played = _native.Replay(episodes[0].read_bytes()).meta['models']
    assert [(m['index'], m['family'], m['run']) for m in played] == [
        (0, 'ow-start', registry.promoted_run('ow-start', scripted_models))]


def test_a_power_on_replay_is_inputs_alone(scripted_models, states_dir):
    runner = Runner(models_dir=scripted_models, max_steps=12, states_dir=states_dir)
    result, recording = record(runner, Route.load('d2first', power_on={'delay': 7}), 3, streams=STREAMS)
    assert recording.source == {'kind': 'power-on', 'name': 'LINK', 'delay': 7}
    assert [state['kind'] for state in recording.states()][0] != 'start'
    inputs = recording.inputs()
    assert not inputs[:120].any() and inputs[120] == recording.meta['buttons']['START']
    assert not inputs[121:121 + 30 + 7].any() and inputs[121 + 30 + 7] == recording.meta['buttons']['START']
    control, room = recording.events()[:2]
    assert control['type'] == 'control' and control['frame'] > 121 + 30 + 7
    assert (room['type'], room['frame'], room['room'], room['step']) == ('room', control['frame'], 0x77, 0)
    edits = recording.edits()
    assert not (edits[:, 0] < control['frame']).any(), "nothing is written before the models take over"
    assert not ((edits[:, 1] >= 0x18) & (edits[:, 1] <= 0x24)).any(), "the game's random numbers are never written"
    assert len(recording.decisions()['frame']) == result.steps
    assert _native.replay_verify(recording.data)['frames'] == recording.frames
    # The same delay and seed: the same file, byte for byte.  Another delay: another game.
    assert record(runner, Route.load('d2first', power_on={'delay': 7}), 3, streams=STREAMS)[1].data == recording.data
    other = record(runner, Route.load('d2first', power_on={'delay': 8}), 3, streams=STREAMS)[1]
    assert other.end_ram()[0x18:0x25].tobytes() != recording.end_ram()[0x18:0x25].tobytes()


def test_a_replay_cut_at_a_keyframe_continues_and_stitches(chain_replays, tmp_path):
    folder, _, runner = chain_replays
    recording = _native.Replay(sorted(folder.iterdir())[0].read_bytes())
    states = recording.states()
    index = next(i for i, state in enumerate(states) if state['kind'] == 'keyframe')
    keyframe = states[index]
    cut = _native.Replay(_native.replay_truncate(recording.data, index))
    assert (cut.frames, cut.ending, cut.meta['ending']['result']) == (keyframe['frame'], 'unknown', 'truncated')
    assert cut.states()[-1]['state'] == keyframe['state'] and cut.inputs().tobytes() == recording.inputs()[
        :cut.frames].tobytes()
    assert _native.replay_verify(cut.data)['frames'] == cut.frames
    with pytest.raises(_native.ReplayError):
        _native.replay_truncate(recording.data, 0)          # the start state is no cut point

    onward = Route.load('d2first', checkpoint=keyframe)
    result, continued = record(runner, onward, 77, streams=STREAMS, keyframe_frames=60)
    assert continued.source == {'kind': 'checkpoint'} and continued.states()[0]['state'] == keyframe['state']
    assert result.rooms[0].room == '0x77' and result.steps <= 40

    joined = _native.Replay(_native.replay_stitch(cut.data, continued.data))
    assert joined.frames == cut.frames + continued.frames
    assert _native.replay_verify(joined.data)['frames'] == joined.frames
    assert np.array_equal(joined.end_ram(), continued.end_ram())
    kinds = [state['kind'] for state in joined.states()]
    assert (kinds[0], kinds[-1], kinds.count('checkpoint')) == ('start', 'end', 1)
    checkpoint = next(state for state in joined.states() if state['kind'] == 'checkpoint')
    assert (checkpoint['frame'], checkpoint['state']) == (cut.frames, keyframe['state'])
    assert [event['frame'] for event in joined.events() if event['type'] == 'segment'] == [cut.frames]
    assert len(joined.decisions()['frame']) == len(cut.decisions()['frame']) + len(continued.decisions()['frame'])
    # The slicer reads the joined run's visits as the continued run's, its first going on from the cut's start: the
    # room the cut ends in and the continuation starts in is one visit, not a second entry.
    slicer = _script('replay_slicer')
    for name, part in (('joined', joined), ('continued', continued)):
        (tmp_path / f'{name}.tfreplay').write_bytes(part.data)
    both, rest = (slicer.read_visits(str(tmp_path / f'{name}.tfreplay')) for name in ('joined', 'continued'))
    assert [v.key for v in both['visits']] == [v.key for v in rest['visits']] and not both['warnings']
    first, entered = both['visits'][0], slicer.read_visits(str(sorted(folder.iterdir())[0]))['visits'][0].entry
    assert (first.key, first.entry, first.exit) == (('ox77', 1), entered, rest['visits'][0].exit + cut.frames)
    assert [(v.entry, v.exit) for v in both['visits'][1:]] == [(v.entry + cut.frames, v.exit + cut.frames)
                                                             for v in rest['visits'][1:]]
    # Two runs that don't meet don't join.
    with pytest.raises(_native.ReplayError):
        _native.replay_stitch(recording.data, continued.data)


def test_a_chain_started_on_the_segment_state_continues_from_its_win(scripted_models, states_dir):
    """The scripted segment's end state is a checkpoint on route step ``SEGMENT_STOP_STEP``."""
    runner = Runner(models_dir=scripted_models, max_steps=40, states_dir=states_dir)
    route = Route.load('d2first', start_from=str(require_state(SEGMENT_STATE)), stop_step=SEGMENT_STOP_STEP)
    result, recording = record(runner, route, 0)
    assert (result.result, recording.ending) == ('success', 'win')
    rooms = [event for event in recording.events() if event['type'] == 'room']
    assert [(room['room'], room['step']) for room in rooms] == [(0x3c, SEGMENT_START_STEP), (0x4c, SEGMENT_STOP_STEP)]
    assert recording.states()[-1]['step'] == SEGMENT_STOP_STEP


def _rng_edits(recording):
    """{address: value} of a recording's writes to the game's random numbers ($18-$24) before its first frame
    of play."""
    control = next(event['frame'] for event in recording.events() if event['type'] == 'control')
    return {int(addr): int(value) for frame, addr, _, value in recording.edits()
            if frame <= control and 0x18 <= addr <= 0x24}


def test_runs_that_start_from_a_state_differ_by_the_random_numbers_drawn_for_their_seed(scripted_models, states_dir):
    """What makes two argmax runs two games.  A start state's load redraws the game's random numbers from the run
    seed; a checkpoint is restored as it is unless asked (``randomize_rng``, the golden path's when its models
    don't all sample), and then the redraw is recorded as edits the stitched replay replays."""
    runner = Runner(models_dir=scripted_models, max_steps=40, states_dir=states_dir, act='argmax')
    route = Route.load('d2first', start_from=str(require_state(SEGMENT_STATE)), stop_step=SEGMENT_STOP_STEP)
    (_, first), (_, again), (_, other) = (record(runner, route, seed) for seed in (0, 0, 1))
    assert first.data == again.data, "the same seed is the same run"
    assert len(_rng_edits(first)) == 13 and _rng_edits(first) != _rng_edits(other)
    assert all(model['act'] == 'argmax' for model in first.meta['models'])

    end = first.states()[-1]
    onward = Route.load('d2first', checkpoint=end)
    assert not record(runner, onward, 5)[1].edits()[:, 0].tolist().count(0), "a checkpoint as it is: no write"
    runner.max_steps = 6
    redrawn = Route.load('d2first', checkpoint={**end, 'randomize_rng': True})
    (_, five), (_, six) = (record(runner, redrawn, seed) for seed in (5, 6))
    assert len(_rng_edits(five)) == 13 and _rng_edits(five) != _rng_edits(six)
    assert five.states()[0]['state'] == end['state'], "the redraw is an edit, not another start state"
    joined = _native.Replay(_native.replay_stitch(first.data, five.data))
    assert _native.replay_verify(joined.data)['frames'] == first.frames + five.frames


def test_evaluation_episodes_are_recorded_with_their_endings(scripted_models, states_dir, tmp_path):
    checkpoint = registry.promoted_checkpoint('ow-start', scripted_models)
    config = _native.SpecialistConfig.load('ow-start').replace(start_states=['start'], max_steps=25)
    folder = tmp_path / 'episodes'
    result = evaluate_specialist(config, checkpoint, episodes_per_state=3, parallel=2, seed=4, states_dir=states_dir,
                                 replays=folder, streams=STREAMS, keyframe_frames=60, clips='on')
    files = sorted(folder.iterdir())
    assert [path.name[:8] for path in files] == ['00000004', '00000005', '00000006']
    for path, episode in zip(files, result['records']):
        recording = _native.Replay(path.read_bytes())
        assert path.name == f"{episode['seed']:08d}-{recording.ending}.tfreplay"
        assert (recording.meta['kind'], recording.meta['specialist']) == ('eval', 'ow-start')
        ending, = [event for event in recording.events() if event['type'] == 'episode']
        assert (ending['ending'], ending['outcome'], ending['frame']) == (episode['ending'], episode['outcome'],
                                                                          recording.frames)
        assert len(recording.decisions()['frame']) == episode['steps'] and recording.rewards()
        assert _native.replay_verify(recording.data)['frames'] == recording.frames
        assert np.array_equal(end_of(recording), recording.end_ram())


def test_replay_folders_keep_the_wanted_endings(chain_replays, tmp_path):
    folder, _, _ = chain_replays
    data = sorted(folder.iterdir())[0].read_bytes()
    ending = _native.Replay(data).ending
    unwanted = next(name for name in replay.ENDINGS if name != ending)
    kept, dropped = replay.ReplayDir(tmp_path / 'kept', only=[ending]), replay.ReplayDir(tmp_path / 'dropped',
                                                                                         only=[unwanted])
    assert kept.add(12, data) == tmp_path / 'kept' / f'00000012-{ending}.tfreplay'
    assert dropped.add(12, data) is None and not list((tmp_path / 'dropped').iterdir())
    assert (kept.saved, dropped.saved, kept.endings, dropped.endings) == (1, 0, {ending: 1}, {ending: 1})
    assert (tmp_path / 'kept' / f'00000012-{ending}.tfreplay').read_bytes() == data
    with pytest.raises(ValueError, match='unknown ending'):
        replay.ReplayDir(tmp_path / 'x', only=['victory'])
    with pytest.raises(ValueError, match='unknown replay stream'):
        replay.record_options({}, ['sound'])
    assert replay.parse_streams('keyframes, rewards') == ('rewards', 'keyframes') and replay.parse_streams('') == ()


def test_the_slicer_cuts_runs_into_verified_room_visits_and_compilations(chain_replays, scripted_models, states_dir,
                                                                          tmp_path):
    """``scripts/replay_slicer.py``: pass 1 reads every run's room visits from its events alone (the frames and
    families its chain recorded), pass 2 writes each chosen visit as a replay stripped to what watching needs,
    starting from the machine at its entry and verifying bit for bit, and a run's visits back to back as one
    replay joined by LOAD events."""
    folder, results, _ = chain_replays
    slicer = _script('replay_slicer')
    runs = [slicer.read_visits(str(path)) for path in sorted(folder.iterdir())]
    for run, result in zip(runs, results):
        recorded = [room for room in result.rooms if room.frames > 0]     # a 0-frame milestone record is no visit
        assert [v.exit - v.entry for v in run['visits']] == [room.frames for room in recorded]
        assert [v.family for v in run['visits']] == [room.specialist for room in recorded]
        assert run['visits'][0].tag == 'ox77' and run['visits'][0].number == 1 and not run['warnings']
    stats = slicer.room_stats(runs)
    out = tmp_path / 'out'
    args = slicer.parse_args([str(folder), '--out', str(out), '--rooms', '--families', '--speed', 'all'])
    outputs, index = slicer.plan(args, runs, stats)
    assert outputs and {Path(o.dest).relative_to(out).parts[0] for o in outputs} == {'rooms', 'families'}
    mine = [o for o in outputs if o.visits[0].path == runs[0]['path']]
    for done, o in zip(slicer.write(runs[0]['path'], mine, True), mine):
        visit = o.visits[0]
        assert done['verified'] and done['frames'] == visit.exit - visit.entry
        assert Path(done['dest']).name == visit.name() and visit.name().startswith(f'{visit.seed:08d}-{visit.tag}-v')
        sliced = _native.Replay(Path(done['dest']).read_bytes())
        assert sliced.meta['stripped']['sections'] == ['REWARDS', 'DECISIONS', 'TARGETS', 'MASKS']
        assert sliced.meta['clip']['room'] == visit.tag
        assert 'room' in [e['type'] for e in sliced.events() if e['frame'] == 0]
    slicer.write_index(index, False, out)
    assert (out / 'rooms' / 'ox77' / 'v1' / 'index.md').exists()

    # The scripted segment one step further: 0x3c, then 0x4c, where Link dies; its two visits back to back.
    two = tmp_path / 'two'
    runner = Runner(models_dir=scripted_models, max_steps=60, states_dir=states_dir)
    segment = Route.load('d2first', start_from=str(require_state(SEGMENT_STATE)), stop_step=SEGMENT_STOP_STEP + 1)
    runner.run_many(segment, [0], record=replay.record_options(runner.record_meta(segment)),
                    replays=replay.ReplayDir(two))
    best = tmp_path / 'best'
    args = slicer.parse_args([str(two), '--out', str(best), '--losses-only', '--compile', '--speed', 'all'])
    runs = [slicer.read_visits(str(path)) for path in sorted(two.iterdir())]
    assert [v.tag for v in runs[0]['visits']] == ['ox3c', 'ox4c']
    assert [v.completed for v in runs[0]['visits']] == [True, False]        # Link dies in 0x4c
    (compiled,), index = slicer.plan(args, runs, slicer.room_stats(runs))
    done, = slicer.write(compiled.visits[0].path, [compiled], True)
    assert done['verified'] and done['frames'] == sum(v.exit - v.entry for v in compiled.visits)
    joined = _native.Replay(Path(done['dest']).read_bytes())
    load, = [e for e in joined.events() if e['type'] == 'load']
    assert load['frame'] == compiled.visits[0].exit - compiled.visits[0].entry
    assert [part['room'] for part in joined.meta['clip']['parts']] == ['ox3c', 'ox4c']
    slicer.write_index(index, True, best)
    assert (best / f'{Path(runs[0]["path"]).stem}.all.md').exists()
    # A slice read back as input is no run.
    assert 'META kind clip' in slicer.read_visits(done['dest'])['skip']

    # Two folders holding the same seed: a --visits of it is ambiguous, and the files would clash.
    first, second = tmp_path / 'a', tmp_path / 'b'
    for where in (first, second):
        where.mkdir()
        shutil.copy(sorted(folder.iterdir())[0], where)
    both = [slicer.read_visits(str(path)) for path in [*first.iterdir(), *second.iterdir()]]
    seed = both[0]['seed']
    for options, message in ((['--visits', f'{seed}:ox77:v1'], 'more than one replay'),
                             (['--rooms', '--speed', 'all'], 'from two replays')):
        with pytest.raises(SystemExit, match=message):
            slicer.plan(slicer.parse_args([str(first), str(second), '--out', str(out), *options]), both,
                        slicer.room_stats(both))
    args = slicer.parse_args([str(first), '--out', str(out), '--visits', f'{seed}:ox77:v1'])
    (named,), index = slicer.plan(args, both[:1], slicer.room_stats(both[:1]))
    assert Path(named.dest).parent == out / 'visits' and named.visits[0].key == ('ox77', 1)
    for bad in (['--compile', '--visits', f'{seed}:ox77:v1'], ['--compile', '--top', '3']):
        with pytest.raises(SystemExit):
            slicer.parse_args([str(first), '--out', str(out), *bad])


@pytest.mark.parametrize('relative', [True, False])
def test_the_slicer_index_lists_exactly_the_slices_written(chain_replays, tmp_path, monkeypatch, relative):
    """A folder's ``index.md`` lists the slices pass 2 wrote there and no other (a failed one is left out): the
    planned and written paths are compared as strings, so ``--out`` given relative or absolute must match."""
    folder, _, _ = chain_replays
    slicer = _script('replay_slicer')
    monkeypatch.chdir(tmp_path)
    out = Path('slices') if relative else tmp_path / 'slices'
    runs = [slicer.read_visits(str(path)) for path in sorted(folder.iterdir())]
    args = slicer.parse_args([str(folder), '--out', str(out), '--rooms', '--speed', 'all'])
    outputs, index = slicer.plan(args, runs, slicer.room_stats(runs))
    # Pass 2 for the first run alone: the other runs' slices stand for files that failed.
    mine = [o for o in outputs if o.visits[0].path == runs[0]['path']]
    results = slicer.write(runs[0]['path'], mine, False)
    assert len(mine) < len(outputs) and not [r for r in results if 'error' in r]
    slicer.write_index(index, False, out, {r['dest'] for r in results})
    indexes = sorted(out.glob('rooms/*/v*/index.md'))
    assert indexes
    for path in indexes:
        listed = {line.split('|')[1].strip() for line in path.read_text().splitlines()[6:]}
        on_disk = {p.name for p in path.parent.glob('*.tfreplay')}
        assert listed == on_disk and all(name.startswith(f"{runs[0]['seed']:08d}-") for name in listed)


def test_the_slicer_buckets_each_visit_against_its_room_and_visit():
    """The marks are numpy's linear quantiles of the room+visit's seconds over the selected runs (as
    ``time-wasters.md``): slowest at least D over the 90% mark, slow at least D over the median, fastest at least D
    under the 10% mark (D: 10% of the median clamped to 1-5 s, or ``--min-drift``); a room+visit in fewer than 80% of
    the runs (a detour) has no bucket."""
    slicer = _script('replay_slicer')
    assert [slicer.quantile([0.0, 10.0], q) for q in (0.1, 0.5, 0.9)] == pytest.approx([1.0, 5.0, 9.0])
    assert slicer.quantile(list(map(float, range(11))), 0.9) == pytest.approx(9.0)

    def visit(seed, room, seconds):
        return slicer.Visit('x', seed, 'win', 3, room, False, 1, 'zol', 0, round(seconds * slicer.FPS), 'exit')

    runs = [{'visits': [visit(seed, 0x59, seconds)] + ([visit(seed, 0x60, 5.0)] if seed < 7 else [])}
            for seed, seconds in enumerate([10.0, 11, 12, 13, 14, 15, 16, 17, 18, 40])]
    stats = slicer.room_stats(runs)
    main, detour = stats[('3x59', 1)], stats[('3x60', 1)]
    assert (main['fast'], main['median'], main['slow']) == pytest.approx((10.9, 14.5, 20.2), abs=0.01)
    assert main['drift'] == pytest.approx(0.1 * main['median'])
    assert main['lost'] == pytest.approx(main['mean'] - main['fast']) and not main['detour']
    assert detour['detour'] and detour['runs'] == 7               # 7 of 10 runs: under 80%
    buckets = [slicer.bucket(run['visits'][0], stats) for run in runs]
    assert buckets == [None, None, None, None, None, None, 'slow', 'slow', 'slow', 'slowest']   # 15 s: 0.5 over
    exact = slicer.room_stats(runs, min_drift=0.0)
    assert [slicer.bucket(run['visits'][0], exact) for run in runs] == \
        ['fastest', None, None, None, None, 'slow', 'slow', 'slow', 'slow', 'slowest']
    assert slicer.bucket(runs[0]['visits'][1], stats) is None
    assert slicer.room_tag(0, 0x77, True) == 'ox77cave' and slicer.boss_name('boss-dodongo') == 'dodongo'

    # The owner's case (Nov 28): a fast, consistent room (5 s ± a few frames) where one visit stopped for a sword
    # swing, half a second over the median, is in no bucket (D clamps up to 1 s); a visit seconds over the 90% mark
    # is still slowest; a long room's D clamps down to 5 s; --min-drift fixes D.
    runs = [{'visits': [visit(seed, 0x59, seconds)]}
            for seed, seconds in enumerate([5.0, 5.05, 5.1, 5.0, 5.1, 5.05, 5.0, 5.1, 5.6, 8.0])]
    stats = slicer.room_stats(runs)
    assert stats[('3x59', 1)]['drift'] == 1.0
    assert runs[8]['visits'][0].seconds - stats[('3x59', 1)]['median'] == pytest.approx(0.525, abs=0.02)
    assert [slicer.bucket(run['visits'][0], stats) for run in runs[8:]] == [None, 'slowest']
    assert slicer.bucket(runs[8]['visits'][0], slicer.room_stats(runs, min_drift=0.0)) == 'slow'
    long = [{'visits': [visit(seed, 0x59, 100.0 + seed)]} for seed in range(10)]
    assert slicer.room_stats(long)[('3x59', 1)]['drift'] == 5.0
    assert slicer.room_stats(long, min_drift=2.5)[('3x59', 1)]['drift'] == 2.5

    # Wins and losses together: the visit a lost run ended in (its death) is in no mark and has no bucket however slow;
    # a room+visit only a loss reached, and ended in, has no marks at all.
    def run(ending, *visits):
        return {'ending': ending, 'visits': [
            slicer.Visit('x', 0, ending, 3, room, False, 1, 'zol', 0, round(seconds * slicer.FPS), 'exit', completed)
            for room, seconds, completed in visits]}
    runs = [run('win', (0x59, seconds, True)) for seconds in range(10, 20)]
    runs += [run('death', (0x59, 90.0, False)), run('death', (0x59, 15.0, True), (0x60, 5.0, False))]
    stats = slicer.room_stats(runs, min_drift=0.0)
    main, lost = stats[('3x59', 1)], stats[('3x60', 1)]
    assert main['runs'] == 11 and not main['detour'] and main['slow'] < 20
    assert slicer.bucket(runs[10]['visits'][0], stats) is None and slicer.bucket(runs[9]['visits'][0], stats) == 'slowest'
    assert (lost['runs'], lost['detour'], lost['fast']) == (0, True, None)
    assert slicer.bucket(runs[11]['visits'][1], stats) is None and slicer.marks(stats, ('3x60', 1))['median'] is None
