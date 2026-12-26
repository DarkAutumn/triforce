"""``triforce.arrivals`` (2.0.3.0; the owner, Dec 3: "teachers may also start from arrivals harvested from the
previous model's whole games (real states from real play) [...] and segment measurements are also reported from
typical whole-game arrivals"): the arrival states a harvest takes from a chain's replays are the ones the chain's own
``--harvest`` saved, the manifest says what they are of and a reader refuses a harvest of another model or of
another route, walk or state format, a chain started ``--arrivals`` plays each run from the arrival its seed picks,
and the two starts of a segment are reported side by side.

The fixture's games are two short runs from a saved state (a scripted ow-leever walks E out of 0x29 into its own
0x2a, ``d3first`` step 83), not whole games: ``harvest`` refuses them as they are (only whole games from power on
bring the bag real play brings, M24), and the tests that harvest them say so by replacing ``whole_game``."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from triforce import _native, arrivals, replay
from triforce.inputs import MissingInput, check_harvested
from triforce.lab.collect import task_yaml
from triforce.runner import RoomRecord, Route, Runner, RunnerError, RunResult, write_jsonl
from triforce.specialist import load_specialist

from .conftest import REPO_STATES_DIR, require_state
from .networks import scripted

SEEDS = [0, 1]
ROUTE = 'd3first'
DOOR = '0_2aw'
FAMILY = 'ow-leever'


def machine(data: bytes) -> bytes:
    """A state file's machine alone: re-encoded without its watch (a ``TFZSTATE`` 7 file may carry one beside the
    machine, ``zelda::state_file``; a door's arrival loads without it) and without its executor flags (byte 30,
    ``zcore::state_file``)."""
    data = _native.Snapshot.from_state_file(data).machine_file()
    return data[:30] + data[31:]


@pytest.fixture(scope='module')
def walked(states_dir, models_dir, tmp_path_factory):
    """(folder, results) of the fixture's two runs: recorded into ``replays/``, the chain's own every-room harvest
    in ``chain/``."""
    root = tmp_path_factory.mktemp('arrivals')
    runner = Runner(models_dir=models_dir, max_steps=40, parallel=2, states_dir=states_dir,
                    networks={FAMILY: scripted('MOVE E 16')}, harvest=root / 'chain', harvest_every_room=True)
    route = Route.load(ROUTE, None, str(require_state(f'{ROUTE}_0_29w_0')))
    results = runner.run_many(route, SEEDS, record=replay.record_options(runner.record_meta(route)),
                              replays=replay.ReplayDir(root / 'replays'))
    return root, results


@pytest.fixture(scope='module')
def harvested(walked):
    """(the harvest's folder, its manifest) of the fixture's replays, taken as if they were whole games, played on a
    pool of two processes (the queue's harvest runs on several)."""
    root, _ = walked
    whole, arrivals.whole_game = arrivals.whole_game, lambda meta: None
    try:
        manifest = arrivals.harvest('test-model', [root / 'replays'], root / 'set', per_door=0, processes=2)
    finally:
        arrivals.whole_game = whole
    return root / 'set', manifest


def test_a_replays_arrivals_are_the_states_its_chain_harvested(walked, monkeypatch):
    """``_native.replay_arrivals`` plays a replay on the emulator alone and gives, per room entered, the machine on
    the last frame before the entry and the side Link crossed into it: the bytes the chain itself saved for that entry
    (``--harvest``), under the name the chain gave it, which ``list_arrivals`` gives from the run's own records (the
    room, that side, the visit counted along the run: never the step number's door on today's route)."""
    root, results = walked
    monkeypatch.setattr(arrivals, 'whole_game', lambda meta: None)        # the fixture's games start from a state
    saved = {str(p.relative_to(root / 'chain')): p.read_bytes() for p in (root / 'chain').rglob('*.state')}
    assert {f'{FAMILY}/{ROUTE}_{DOOR}_h{seed}_1.state' for seed in SEEDS} <= set(saved), sorted(saved)
    found = {}
    for path in sorted((root / 'replays').iterdir()):
        listed = arrivals.list_arrivals(str(path))
        own = {arrival['index']: arrival for arrival in listed['arrivals']}
        for entry in _native.replay_arrivals(path.read_bytes()):
            assert entry['captured'] < entry['frame'] and entry['record']['index'] == entry['index']
            arrival = own.get(entry['index'])
            if arrival is not None:
                assert entry['entry'] == arrival['entry'] and entry['family'] == arrival['family']
                found[f"{entry['family']}/{ROUTE}_{arrival['door']}_h{listed['seed']}_{entry['index']}.state"] = entry
    assert set(saved) <= set(found), (sorted(saved), sorted(found))
    for name, data in saved.items():
        entry = found[name]
        assert entry['exit'] == 'exit-correct', name
        assert machine(entry['state']) == machine(data), f"{name}: not the machine the chain saved"
    first = found[f'{FAMILY}/{ROUTE}_{DOOR}_h0_1.state']
    assert (first['index'], first['step'], first['family'], first['entry']) == (1, 83, FAMILY, 'W')
    assert first['record']['health_in'] == results[0].rooms[1].health_in


def test_only_whole_games_from_power_on_are_harvested(walked, tmp_path):
    root, _ = walked
    with pytest.raises(arrivals.ArrivalsError, match='no whole games from power on'):
        arrivals.harvest('test-model', [root / 'replays'], tmp_path / 'refused')
    assert not (tmp_path / 'refused').exists()
    chain = {'start_from': None, 'checkpoint': None, 'stop_at': None, 'stop_step': None}
    power_on = {'kind': 'power-on', 'name': 'LINK', 'delay': 12}
    assert arrivals.whole_game({'kind': 'chain', 'source': power_on, 'chain': chain}) is None
    assert 'not console power on' in arrivals.whole_game({'kind': 'chain', 'chain': chain,
                                                          'source': {'kind': 'state', 'name': '7_79s_0'}})
    assert 'stop_step' in arrivals.whole_game({'kind': 'chain', 'source': power_on, 'chain': {**chain, 'stop_step': 9}})
    assert 'not a chain' in arrivals.whole_game({'kind': 'evaluation'})
    with pytest.raises(arrivals.ArrivalsError, match='holds no replay'):
        arrivals.harvest('test-model', [tmp_path], tmp_path / 'none')


def test_the_harvest_writes_each_doors_arrivals_and_says_what_they_are_of(walked, harvested):
    root, results = walked
    folder, manifest = harvested
    files = sorted(p.name for p in (folder / FAMILY).glob(f'{ROUTE}_{DOOR}_h*.state'))
    assert files == [f'{ROUTE}_{DOOR}_h{seed}_1.state' for seed in SEEDS]
    for name in files:
        assert machine((folder / FAMILY / name).read_bytes()) == machine((root / 'chain' / FAMILY / name).read_bytes())
    assert manifest == arrivals.read_manifest(folder)
    assert (manifest['model'], manifest['route'], manifest['per_door']) == ('test-model', ROUTE, 0)
    assert manifest['games'] == {'replays': 2, 'first_seed': 0, 'last_seed': 1,
                                 'start': 'console power on, the whole game'}
    door = manifest['doors'][DOOR]
    hearts = [result.rooms[1].health_in for result in results]
    assert (door['family'], door['arrivals'], door['states']) == (FAMILY, 2, 2)
    assert door['hearts'] == pytest.approx(sum(hearts) / 2, abs=1e-3)
    written = len(list(folder.rglob('*.state')))
    assert manifest['states'] == sum(d['states'] for d in manifest['doors'].values()) == written
    today = arrivals.identity(ROUTE)
    assert {key: manifest['validated'][key] for key in today} == today and today['tfzstate'] is not None
    assert manifest['played']['version'] == _native.VERSION and manifest['code']['version'] == _native.VERSION
    # A harvest is one model's, made in one go.
    with pytest.raises(arrivals.ArrivalsError, match='not empty'):
        arrivals.harvest('other', [root / 'replays'], folder)
    # A state that holds other hearts than its visit's record, or a replay the emulator cannot play, writes nothing.
    checker, state = arrivals.Checker.of(ROUTE), (folder / FAMILY / files[0]).read_bytes()
    assert checker.problem(files[0][:-len('.state')], state, hearts[0]) is None
    assert checker.problem(files[0][:-len('.state')], state, hearts[0] + 0.5) == 'DIVERGED'
    garbage = root / 'garbage.tfreplay'
    garbage.write_bytes(b'TFREPLAY' + bytes(64))
    wanted = [{'index': 1, 'door': DOOR, 'family': FAMILY, 'hearts': 3.0, 'bombs': 0}]
    row, = arrivals.harvest_replay((str(garbage), 0, wanted, str(root / 'nothing'), ROUTE))
    assert row['problem'] == 'REPLAY' and not (root / 'nothing').exists()


def test_a_reader_refuses_a_harvest_of_another_model_route_or_identity(harvested, tmp_path):
    folder, _ = harvested
    assert arrivals.harvest_problems(folder) == []
    assert arrivals.harvest_problems(folder, 'test-model', [ROUTE]) == []
    other, = arrivals.harvest_problems(folder, '2.0.2.0')
    assert "'test-model'" in other and "'2.0.2.0'" in other
    route, = arrivals.harvest_problems(folder, routes=['d2first'])
    assert "'d3first'" in route and 'd2first' in route
    # No manifest: fine for a reader that names no model (a chain's own --harvest), refused for one that does.
    bare = tmp_path / 'bare'
    (bare / FAMILY).mkdir(parents=True)
    assert arrivals.harvest_problems(bare) == []
    missing, = arrivals.harvest_problems(bare, '2.0.2.0')
    assert 'harvest.json' in missing and '--model 2.0.2.0' in missing
    # Validated against another route or walk: stale until every state is checked again.
    stale = tmp_path / 'stale'
    shutil.copytree(folder, stale)
    manifest = arrivals.read_manifest(stale)
    manifest['validated'].update(route_steps_sha256='0' * 64, entry_states_sha256='1' * 64)
    (stale / arrivals.MANIFEST).write_text(json.dumps(manifest))
    problem, = arrivals.harvest_problems(stale)
    assert "the route's steps and the walk" in problem and 'arrivals validate' in problem
    assert arrivals.main(['check', str(stale)]) == 1 and arrivals.main(['check', str(folder), '--route', ROUTE]) == 0
    # The state format is the one this code writes, not the walked start states' header: a harvest of this code's
    # states checks clean beside older-format start states it reads (v7 code, v6 walk), and one stamped by code
    # writing another format is refused.
    states = sorted((folder / FAMILY).glob('*.state'))
    assert {arrivals.state_format(p.read_bytes()) for p in states} == {_native.STATE_VERSION}
    assert arrivals.identity(ROUTE)['tfzstate'] == _native.STATE_VERSION
    walked_at = arrivals.state_format((REPO_STATES_DIR / 'start.state').read_bytes())
    assert walked_at <= _native.STATE_VERSION and arrivals.harvest_problems(folder, routes=[ROUTE]) == []
    other_format = tmp_path / 'other-format'
    shutil.copytree(folder, other_format)
    manifest = arrivals.read_manifest(other_format)
    manifest['validated']['tfzstate'] = _native.STATE_VERSION - 1
    (other_format / arrivals.MANIFEST).write_text(json.dumps(manifest))
    problem, = arrivals.harvest_problems(other_format)
    assert 'the state file format' in problem
    # A state the route cannot be in at the door its name spells is moved out; the rest stand under today's identity.
    wrong = stale / FAMILY / f'{ROUTE}_9_42s_h7_3.state'        # Ganon's door with the overworld's two hearts
    shutil.copy(next((stale / FAMILY).glob('*.state')), wrong)
    checked = arrivals.validate(stale, processes=2)
    assert not wrong.exists() and (stale / arrivals.INVALID / FAMILY / wrong.name).is_file()
    assert sum(checked['validated']['moved'].values()) == 1 and checked['states'] == manifest['states']
    assert checked['doors'][DOOR]['states'] == 2
    assert arrivals.harvest_problems(stale) == []


def test_an_arrival_is_filed_under_the_family_todays_route_plays_its_door_with(tmp_path, monkeypatch):
    """2.0.5.0 moved 0x27 and 0x28 from ow-zora to ow-peahat: a replay of an older model names ow-zora in its records
    there (and is checked against them), but its arrival at 0x28 from S goes to ow-peahat's folder, as today's route
    plays that door, and the manifest's door says so too."""
    step = next(s for s in _native.route_steps(ROUTE) if (s['level'], s['room'], s['entry']) == (0, 0x28, 'S'))
    door = arrivals.door_of_step(step)
    assert step['specialist'] == 'ow-peahat' and door == '0_28s'
    entry = {'index': 5, 'entry': 'S', 'family': 'ow-zora', 'state': b'state'}
    monkeypatch.setattr(_native, 'replay_arrivals', lambda data: [entry])
    monkeypatch.setattr(arrivals.Checker, 'problem', lambda self, name, data, hearts=None: None)
    monkeypatch.setattr(arrivals, 'state_format', lambda data: _native.STATE_VERSION)
    source = tmp_path / 'old.tfreplay'
    source.write_bytes(b'')
    wanted = [{'index': 5, 'door': door, 'entry': 'S', 'family': 'ow-zora', 'hearts': 3.0, 'bombs': 0}]
    row, = arrivals.harvest_replay((str(source), 7, wanted, str(tmp_path / 'set'), ROUTE))
    assert (row['problem'], row['family']) == (None, 'ow-peahat')
    assert (tmp_path / 'set' / 'ow-peahat' / f'{ROUTE}_{door}_h7_5.state').read_bytes() == b'state'
    assert not (tmp_path / 'set' / 'ow-zora').exists()
    assert arrivals.door_rows([row], {door: 1})[door]['family'] == 'ow-peahat'
    # The replay's own records still decide whether its rooms are the ones it says: another family there is NAME.
    other = [{**wanted[0], 'family': 'ow-peahat'}]
    row, = arrivals.harvest_replay((str(source), 7, other, str(tmp_path / 'x'), ROUTE))
    assert row['problem'] == 'NAME'


def test_a_door_keeps_at_most_its_share_whatever_the_order():
    candidates = [(seed, index) for seed in range(40) for index in (3, 9)]
    kept = arrivals.chosen(candidates, 10)
    assert len(kept) == 10 and kept == arrivals.chosen(list(reversed(candidates)), 10)
    assert arrivals.chosen(candidates, 0) == set(candidates) == arrivals.chosen(candidates, 500)
    assert len({seed for seed, _ in kept}) > 5, "the choice is spread over the games"


def test_a_training_may_draw_only_a_harvest_of_the_model_it_names(walked, harvested):
    root, _ = walked
    folder, _ = harvested
    # The family's task as the generation has it (the overworld's own `harvested_from` draw taken off: the case below)
    task = load_specialist(task_yaml(f'{FAMILY}@{ROUTE}')).replace(harvested_fraction=0.0, harvested_from=None)
    assert task.harvested_fraction == 0 and task.arrivals_from == '2.0.6.1' and check_harvested(task) == []
    drawn = task.replace(harvested_states=str(folder / FAMILY), harvested_fraction=0.25)
    with pytest.raises(MissingInput, match="harvested from 'test-model'"):
        check_harvested(drawn)                  # the generation names 2.0.5.0
    assert len(check_harvested(drawn.replace(arrivals_from='test-model'))) >= 2
    assert len(check_harvested(drawn.replace(arrivals_from=None))) >= 2
    # A task may draw another model's harvest than its table's (`harvested_from`, the overworld's continuation on the
    # stage-1 team's arrivals): the harvest's check names that model, the table keeps `arrivals_from`'s.
    other = drawn.replace(harvested_from='test-model')
    assert other.arrivals_from == '2.0.6.1' and len(check_harvested(other)) >= 2
    with pytest.raises(MissingInput, match="harvested from 'test-model'"):
        check_harvested(drawn.replace(harvested_from='2.0.4.1'))
    # The chain's own harvest says nothing of itself: drawn as before by a task that names no model (a PPO arm's
    # overlay sets `arrivals_from: null`), refused by one that does.
    own = task.replace(harvested_states=str(root / 'chain' / FAMILY), harvested_fraction=0.25, arrivals_from=None)
    assert check_harvested(own)
    with pytest.raises(MissingInput, match='harvest.json'):
        check_harvested(own.replace(arrivals_from='test-model'))


def test_a_task_may_name_the_store_snapshot_its_harvest_comes_from(harvested, tmp_path, monkeypatch):
    """`harvested_snapshot` (Stage85, Dec 7): the task's harvested states come from that store snapshot's family
    folder (the native `harvested_dir`: the pool, the manifest, the checks), over the store's current one; the
    training records it as its harvested source and refuses `--data harvested=` another; one the store does not hold
    is refused at the checks; it does not go with a `harvested_states` path, and `current`, `.` and `..` are no
    snapshot's names."""
    from triforce import manifest, train  # pylint: disable=import-outside-toplevel
    folder, _ = harvested
    store = tmp_path / 'store'
    (store / 'data' / 'harvested' / 'other').mkdir(parents=True)
    (store / 'data' / 'harvested' / 'current').write_text('other\n', encoding='utf-8')
    (store / 'data' / 'harvested' / 'test-snap').symlink_to(folder)
    monkeypatch.setenv('TRIFORCE_SHARED', str(store))
    task = load_specialist(task_yaml(f'{FAMILY}@{ROUTE}')).replace(harvested_fraction=0.25, harvested_from='test-model')
    named = task.replace(harvested_snapshot='test-snap')
    assert Path(named.harvested_dir()) == store / 'data' / 'harvested' / 'test-snap' / FAMILY
    assert named.to_dict()['harvested_snapshot'] == 'test-snap' and len(check_harvested(named)) >= 2
    drawn = manifest.data(named)['harvested']
    assert drawn['dir'] == manifest.label(store / 'data' / 'harvested' / 'test-snap' / FAMILY) and drawn['count'] >= 2
    args = SimpleNamespace(data=[])
    sources = train.data_sources(args, named)
    assert sources['harvested'][1]['snapshot'] == 'test-snap'
    assert "test-snap (named by the task's harvested_snapshot" in train.source_lines(args, sources, named)['harvested']
    assert train.with_data(named, train.Where(Path(), Path(), data=sources)) is named
    assert train.data_sources(SimpleNamespace(data=['harvested=test-snap']), named)['harvested'] == sources['harvested']
    with pytest.raises(SystemExit, match="names harvested_snapshot 'test-snap'"):
        train.data_sources(SimpleNamespace(data=['harvested=other']), named)
    with pytest.raises(SystemExit, match="harvested_snapshot 'nowhere'"):
        train.data_sources(args, task.replace(harvested_snapshot='nowhere'))
    with pytest.raises(MissingInput, match="harvested_snapshot 'nowhere'"):
        check_harvested(task.replace(harvested_snapshot='nowhere', harvested_fraction=0.0))
    with pytest.raises(_native.ConfigError, match='not with harvested_states'):
        named.replace(harvested_states=str(folder / FAMILY))
    for name in ('current', '.', '..'):
        with pytest.raises(_native.ConfigError, match='harvested_snapshot'):
            task.replace(harvested_snapshot=name)


def test_a_chain_from_arrivals_starts_each_run_from_the_arrival_its_seed_picks(walked, harvested, states_dir,
                                                                             models_dir, tmp_path, monkeypatch):
    _, walked_results = walked
    folder, _ = harvested
    saved = str(require_state(f'{ROUTE}_{DOOR}_0'))
    with pytest.raises(RunnerError, match='at least'):
        Route.load(ROUTE, None, saved, arrivals=str(folder))        # two arrivals are no typical sample
    monkeypatch.setattr(arrivals, 'MIN_ARRIVALS', 1)
    with pytest.raises(RunnerError, match='--arrivals needs --from'):
        Route.load(ROUTE, arrivals=str(folder))
    with pytest.raises(RunnerError, match='no such folder'):
        Route.load(ROUTE, None, saved, arrivals=str(tmp_path / 'nowhere'))
    route = Route.load(ROUTE, None, saved, arrivals=str(folder))
    states = route.arrivals['states']
    assert [Path(s).name for s in states] == [f'{ROUTE}_{DOOR}_h{seed}_1.state' for seed in SEEDS]
    assert (route.start_step, route.arrivals['door'], route.arrivals['model']) == (83, DOOR, 'test-model')
    runner = Runner(models_dir=models_dir, max_steps=6, parallel=2, states_dir=states_dir)
    provenance = runner.provenance(route)
    assert provenance['arrivals'] == {'set': folder.name, 'model': 'test-model', 'door': DOOR, 'states': 2,
                                      'sha256': provenance['arrivals']['sha256']}
    assert 'arrivals' not in runner.provenance(Route.load(ROUTE, None, saved))
    seeds = [0, 1, 2, 3, 4, 5]
    results = runner.run_many(route, seeds, record=replay.record_options(runner.record_meta(route)),
                              replays=replay.ReplayDir(tmp_path / 'replays'))
    hearts = {seed: walked_results[seed].rooms[1].health_in for seed in SEEDS}
    for result, path in zip(results, sorted((tmp_path / 'replays').iterdir())):
        picked = states[_native.arrival_index(result.seed, len(states))]
        meta = _native.Replay(path.read_bytes()).meta
        assert meta['source'] == {'kind': 'state', 'name': Path(picked).stem}, result.seed
        assert meta['chain']['arrivals'] == provenance['arrivals']
        assert (result.rooms[0].level, result.rooms[0].room) == (0, '0x2a')
        assert result.rooms[0].health_in == hearts[SEEDS[states.index(picked)]], result.seed
    # The records and provenance read back from the replays alone are the chain's own.
    records, sidecar = replay.chain_records(sorted((tmp_path / 'replays').iterdir()))
    assert sidecar['provenance']['arrivals'] == provenance['arrivals'] and len(records) == len(seeds)


def _chain(path: Path, successes: int, runs: int, hearts: float, bombs: int, source=None, team='a'):
    """A chain output of ``runs`` runs (``successes`` of them won) that all started with ``hearts`` and ``bombs``."""
    start = RoomRecord(0, 7, '0x79', False, 'goriya', health_in=hearts, max_health=9, bombs_in=bombs)
    write_jsonl(str(path), [RunResult(ROUTE, seed, 'success' if seed < successes else 'failure', rooms=[start])
                            for seed in range(runs)])
    provenance = {'route': ROUTE, 'models': [{'name': 'goriya', 'checkpoint_sha1': team}]}
    if source:
        provenance['arrivals'] = source
    Path(f'{path}.meta.json').write_text(json.dumps({'provenance': provenance, 'batches': []}))
    return path


def test_the_two_starts_of_a_segment_are_reported_side_by_side(tmp_path, capsys):
    source = {'set': '261210-arrivals', 'model': '2.0.2.0', 'door': '7_79s', 'states': 300, 'sha256': 'x'}
    _chain(tmp_path / 'd7.jsonl', 80, 100, hearts=9.0, bombs=8)
    _chain(tmp_path / 'd7-arrivals.jsonl', 60, 100, hearts=6.5, bombs=2, source=source)
    _chain(tmp_path / 'd8.jsonl', 5, 10, hearts=9.0, bombs=4)                 # no arrivals twin: not a pair
    pairs = arrivals.pairs_in(tmp_path)
    assert [(segment, a.name, b.name) for segment, a, b in pairs] == [('d7', 'd7.jsonl', 'd7-arrivals.jsonl')]
    row = [line for line in arrivals.compare(pairs).splitlines() if line.startswith('| d7 ')]
    assert row == ["| d7 | 80/100 (80.0%) | 60/100 (60.0%) | -20.0 ± 6.3 | 9.0 / 6.5 | 0.0% / 0.0% | 8.0 / 2.0 | "
                   "0.0% / 0.0% | 2.0.2.0 (261210-arrivals, 300 at 7_79s) |"]
    assert arrivals.main(['compare', '--dir', str(tmp_path), '--out', str(tmp_path / 'two.md')]) == 0
    assert '| d7 | 80/100' in (tmp_path / 'two.md').read_text()
    capsys.readouterr()
    # A pair that is not one: the second file not from arrivals, the first from them, another team.
    for saved, arrived, why in [
            ('d7.jsonl', 'd8.jsonl', 'not played from arrivals'),
            ('d7-arrivals.jsonl', 'd7-arrivals.jsonl', 'played from arrivals, not from the saved state'),
            ('d7.jsonl', _chain(tmp_path / 'other.jsonl', 1, 2, 3.0, 0, source, team='b').name, 'same networks')]:
        with pytest.raises(arrivals.ArrivalsError, match=why):
            arrivals.compare([('d7', tmp_path / saved, tmp_path / arrived)])
    assert arrivals.main(['compare']) == 2 and 'needs --dir or --pair' in capsys.readouterr().err


def test_the_plan_plays_every_saved_state_segment_both_ways():
    command = arrivals.plan('two-way', 'current', 'set-a', runs=300, first_seed=1000, segments=['d7', 'post-d5'],
                            route=ROUTE, agent='Lead')
    assert command.startswith('triforce job run --detach --agent Lead ')
    assert command.count('--chain') == 4 and command.count('--arrivals set-a') == 2
    for entry in ('d7: ', 'd7-arrivals: ', 'post-d5: ', 'post-d5-arrivals: '):
        assert entry in command, entry
    assert '--from 7_79s_0' in command and '--runs 300' in command and '--first-seed 1000' in command
    everything = arrivals.plan('two-way', 'current', 'set-a', 300, 1000, None, ROUTE, 'Lead')
    assert everything.count('--chain') == 2 * 17 and '--power-on' not in everything
    with pytest.raises(arrivals.ArrivalsError, match='no segment'):
        arrivals.plan('two-way', 'current', 'set-a', 300, 1000, ['nowhere'], ROUTE, 'Lead')


def test_a_door_is_named_as_its_start_state_is_and_the_route_has_one_identity():
    steps = _native.route_steps(ROUTE)
    assert arrivals.door_of_step(steps[83]) == DOOR
    for step in steps[1:]:
        named = _native.state_name(f"{arrivals.door_of_step(step)}_0")
        assert named == (step['level'], step['room'], step['in_cave'], step['entry'], step['visit']), step['index']
    assert arrivals.route_identity(ROUTE) == arrivals.route_identity(ROUTE) != arrivals.route_identity('d2first')
    assert len(arrivals.walk_identity(ROUTE, REPO_STATES_DIR)) == 64
    assert arrivals.walk_identity(ROUTE, REPO_STATES_DIR / 'x') == ''
    assert arrivals.state_format(b'TFZSTATE\x06\x00rest') == 6
    assert arrivals.state_format(b'not a state') is None
    assert arrivals.stale({}, arrivals.identity(ROUTE)) == list(arrivals.IDENTITY_WORDS.values())


def test_another_routes_walk_leaves_a_routes_harvest_and_table_as_they_are(tmp_path):
    """Dec 26: the 100% route's walk landed and every any% training would have been refused its own harvest."""
    entries = [{'file': 'd3first_1_0.state', 'route': ROUTE, 'steps': 5}, {'file': 'hundred_1_0.state', 'route': 'hundred'}]
    manifest = tmp_path / 'entry_states.json'
    manifest.write_text(json.dumps(entries), encoding='utf-8')
    before = arrivals.walk_identity(ROUTE, tmp_path)
    manifest.write_text(json.dumps([{**entries[1], 'steps': 9}, entries[0]]), encoding='utf-8')
    assert arrivals.walk_identity(ROUTE, tmp_path) == before != ''
    manifest.write_text(json.dumps([{**entries[0], 'steps': 6}, entries[1]]), encoding='utf-8')
    assert arrivals.walk_identity(ROUTE, tmp_path) != before


def test_a_lab_training_reads_the_snapshots_its_data_options_name(harvested, tmp_path, monkeypatch):
    """`lab.train --data KIND=NAME` (2.0.4.0, the review of r44-int, P1: the generation's harvest could not be named
    and the tracks fell to the store's current snapshot): every task reads the named harvest as its
    `harvested_snapshot` and its curriculum from the named trajectories snapshot; both show in what the run records
    (the arguments, the task, the manifest's data); a snapshot the store lacks, or a task naming another, is refused."""
    from triforce import manifest, paths  # pylint: disable=import-outside-toplevel
    from triforce.lab import collect, train as lab_train  # pylint: disable=import-outside-toplevel
    folder, _ = harvested
    tracks = paths.data_dir('trajectories')
    store = tmp_path / 'store'
    for kind in ('harvested', 'trajectories'):
        (store / 'data' / kind / 'old').mkdir(parents=True)
        (store / 'data' / kind / 'current').write_text('old\n', encoding='utf-8')
    (store / 'data' / 'harvested' / 'gen4h').symlink_to(folder)
    (store / 'data' / 'trajectories' / 'gen12').symlink_to(tracks)
    monkeypatch.setenv('TRIFORCE_SHARED', str(store))
    overlay = tmp_path / 'leever.yaml'
    overlay.write_text(f"extends: {task_yaml(f'{FAMILY}@{ROUTE}')}\nharvested_from: test-model\n"
                       "harvested_fraction: 0.5\n", encoding='utf-8')
    args = lab_train.parse_args(['--name', 'x', '--families', f'{FAMILY}@{ROUTE}={overlay}',
                                 '--data', 'harvested=gen4h', '--data', 'trajectories=gen12'])
    data = collect.data_options(args.data)
    assert data == {'harvested': 'gen4h', 'trajectories': 'gen12'}
    family, = collect.parse_families(args.families, 1, state_route=ROUTE, states_dir=REPO_STATES_DIR,
                                     tracks_dir=tmp_path / 'links', data=data)
    config = family.config
    assert config.harvested_snapshot == 'gen4h'
    assert Path(config.harvested_dir()) == store / 'data' / 'harvested' / 'gen4h' / FAMILY
    links = sorted((tmp_path / 'links').rglob('*'))
    assert links and all(Path(p).resolve().is_relative_to(tracks.resolve()) for p in links if p.is_symlink())
    recorded = manifest.data(config, REPO_STATES_DIR)
    assert recorded['harvested']['dir'] == manifest.label(store / 'data' / 'harvested' / 'gen4h' / FAMILY)
    assert recorded['harvested']['count'] >= 2 and recorded['harvested']['fraction'] == 0.5
    assert vars(args)['data'] == ['harvested=gen4h', 'trajectories=gen12']        # manifest.build's arguments
    # Without --data the store's current snapshot is read (here an empty one): the task's harvest is missing, refused.
    with pytest.raises(SystemExit, match=r'harvested/old/ow-leever holds none'):
        collect.parse_families([f'{FAMILY}@{ROUTE}={overlay}'], 1, curriculum=False, states_dir=REPO_STATES_DIR,
                               data=collect.data_options([]))
    with pytest.raises(SystemExit, match='--data harvested=nowhere'):
        collect.data_options(['harvested=nowhere'])
    with pytest.raises(SystemExit, match='KIND=NAME'):
        collect.data_options(['models=gen4h'])
    with pytest.raises(SystemExit, match="names other"):
        collect.with_data(config.replace(harvested_snapshot='other'), data)


def test_stage_twos_record_tools_read_the_snapshots_their_data_options_name(harvested, tmp_path, monkeypatch):
    """Stage 2's recorders take `--data KIND=NAME` as lab.train does (2.0.4.0): `lab.record` gives every task the named
    snapshots (`lab.collect.with_data`), and `r36_merge_record.py` its 'resets' tasks the same and its 'entries' the
    named harvest's states, recorded in each source's meta.json (`data_snapshots`)."""
    import sys  # pylint: disable=import-outside-toplevel
    from triforce import paths  # pylint: disable=import-outside-toplevel
    from triforce.lab import collect, record  # pylint: disable=import-outside-toplevel
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'experiments'))
    import r36_merge_record  # pylint: disable=import-outside-toplevel,import-error
    folder, _ = harvested
    store = tmp_path / 'store'
    (store / 'data' / 'harvested' / 'old').mkdir(parents=True)
    (store / 'data' / 'harvested' / 'current').write_text('old\n', encoding='utf-8')
    (store / 'data' / 'harvested' / 'gen4h').symlink_to(folder)
    monkeypatch.setenv('TRIFORCE_SHARED', str(store))
    args = record.parse_args(['--families', f'{FAMILY}@{ROUTE}', '--out', str(tmp_path / 'rec'),
                              '--data', 'harvested=gen4h'])
    data = collect.data_options(args.data)
    assert data == {'harvested': 'gen4h'}
    assert r36_merge_record.entry_harvest(data, REPO_STATES_DIR) == store / 'data' / 'harvested' / 'gen4h'
    assert r36_merge_record.entry_harvest({}, REPO_STATES_DIR) == paths.data_dir('harvested',
                                                                                 REPO_STATES_DIR / 'harvested')
    named = r36_merge_record.entry_harvest(data, REPO_STATES_DIR)
    entries = r36_merge_record.entry_states([f'{FAMILY}@{ROUTE}'], named, True)
    assert entries.get(f'{FAMILY}@{ROUTE}'), "the named harvest's states are the entries"
