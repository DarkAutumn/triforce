"""The yardstick (``triforce.lab.bench``): state choice, a run on a small manifest, paired comparison."""

import json

import pytest

from triforce import nets, registry
from triforce.events import PLAN_FILE, PROGRESS_FILE, progress_job
from triforce.lab import bench
from triforce.runner import RunnerError, chain_config, switched_reads
from triforce.specialist import load_specialist

from .conftest import require_rom
from .networks import native_spec, random_network


def test_states_spread_over_room_entries_prefer_the_route_and_fall_back_to_seed_states(tmp_path):
    directory = tmp_path / 'harvested' / 'zol'
    directory.mkdir(parents=True)
    for name in ['d3first_3_7cs_h1_2', 'd3first_3_7cs_h2_2', 'd3first_3_7cs_h3_2', 'd3first_4_40s_h1_9',
                 '3_7cs_h5_2']:
        (directory / f'{name}.state').write_bytes(b'')
    states, source = bench.choose_states('zol', 3, tmp_path)
    assert source == 'harvested' and len(states) == 3
    assert all(s.startswith('harvested/zol/d3first_') for s in states)
    assert sum('4_40s' in s for s in states) == 1        # each entry gets its turn before any gets a second
    assert bench.choose_states('zol', 3, tmp_path) == (states, source)
    # Another route's states (the manifest regenerated with --route): its own entries first.
    (directory / 'd2first_3_7cs_h1_2.state').write_bytes(b'')
    assert bench.choose_states('zol', 3, tmp_path, route='d2first') == (['harvested/zol/d2first_3_7cs_h1_2'],
                                                                        'harvested')


def test_the_manifest_is_regenerated_for_a_routes_states_and_team(tmp_path):
    models = tmp_path / 'models'
    registry.save_checkpoint('zol', 'a', random_network(1), root=models)
    registry.promote('zol', 'a', models)
    (tmp_path / 'states' / 'harvested' / 'zol').mkdir(parents=True)
    (tmp_path / 'states' / 'harvested' / 'zol' / 'd2first_3_7cs_h1_2.state').write_bytes(b'')
    out = tmp_path / 'bench.json'
    assert bench.main(['manifest', '--route', 'd2first', '--models-dir', str(models), '--states-dir',
                       str(tmp_path / 'states'), '--out', str(out), '--states-per-family', '2']) == 0
    manifest = json.loads(out.read_text())
    assert manifest['full']['route'] == 'd2first' and '--route d2first' in manifest['full']['command']
    assert manifest['entries'] == [{'key': 'zol', 'family': 'zol', 'source': 'harvested',
                                    'states': ['harvested/zol/d2first_3_7cs_h1_2']}]


def test_a_bench_run_and_its_paired_comparison(states_dir, tmp_path, logs_dir):
    manifest = {'format': 1, 'act': registry.DEFAULT_ACT, 'episodes': 2, 'seed': 7, 'clips': 'on',
                'entries': [{'key': 'ow-start', 'family': 'ow-start', 'source': 'seed', 'states': ['start']}]}
    paths = [registry.save_checkpoint('ow-start', f'n{seed}', random_network(seed), root=tmp_path)
             for seed in (1, 2)]
    # the bench's job has a log folder and a one-line progress: episodes played of the total, success so far
    with progress_job('lab-bench', 'eval', 2) as progress:
        first = bench.run_bench({'ow-start': str(paths[0])}, manifest, 2, states_dir=states_dir,
                                log=lambda _: None, progress=progress)
    results = [first, bench.run_bench({'ow-start': str(paths[1])}, manifest, 2, states_dir=states_dir,
                                      log=lambda _: None)]
    folder, = logs_dir.glob('*_lab-bench')
    assert json.loads((folder / PLAN_FILE).read_text())['status'] == 'completed'
    events = [json.loads(line) for line in (folder / PROGRESS_FILE).read_text().splitlines()]
    assert [event['event'] for event in events] == ['eval_start', 'eval_progress', 'end']
    assert events[1]['done'] == events[1]['episodes'] == 2 and events[1]['key'] == 'ow-start'
    assert events[1]['success_rate'] == first['keys']['ow-start']['success'] and events[2]['status'] == 'completed'
    row = results[0]['keys']['ow-start']
    assert row['episodes'] == 2 and len(row['records']) == 2
    assert {'success', 'hearts_lost', 'hits_per_visit', 'bubble_touches_per_visit', 'decisions', 'bombs'} <= set(row)
    assert all('bubble_touches' in e for e in row['records'])
    same = bench.compare(results[0], results[0])
    assert same['total']['pairs'] == 2 and same['total']['success'] == (0.0, 0.0)
    other = bench.compare(results[0], results[1])
    want = results[1]['keys']['ow-start']['decisions'] - row['decisions']
    assert abs(other['keys']['ow-start']['decisions'][0] - want) < 1e-9
    assert '**total**' in bench.format_compare(other)
    stored = json.loads(json.dumps(bench.compact(results[1])))
    assert bench.compare(results[0], stored) == other
    # A result written before round 38 has no bubble_touches: the comparison says it is missing, the rest pair.
    old = json.loads(json.dumps(bench.compact(results[1])))
    for key_row in old['keys'].values():
        fields = key_row['records']['fields']
        gone = fields.index('bubble_touches')
        key_row['records'] = {'fields': fields[:gone] + fields[gone + 1:],
                              'rows': [r[:gone] + r[gone + 1:] for r in key_row['records']['rows']]}
    against_old = bench.compare(results[0], old)
    assert against_old['total']['bubble_touches'] is None
    assert against_old['total']['decisions'] == other['total']['decisions']
    assert '| missing |' in bench.format_compare(against_old)


def test_an_entry_playing_what_an_earlier_one_played_is_played_once(states_dir, tmp_path):
    """A family's bare key and ``KEY@route`` played by one network on one config and the same states (a generation
    network on its route slot's config; FableTraining): one row, its episodes counted once in ``total``, and said; a
    different network for the second key plays it."""
    manifest = {'format': 1, 'act': registry.DEFAULT_ACT, 'episodes': 2, 'seed': 7, 'clips': 'on',
                'entries': [{'key': key, 'family': 'ow-start', 'source': 'seed', 'states': ['start']}
                            for key in ('ow-start', 'ow-start@d3first')]}
    paths = [str(registry.save_checkpoint('ow-start', f'n{seed}', random_network(seed), root=tmp_path))
             for seed in (1, 2)]
    said = []
    once = bench.run_bench({'ow-start': paths[0], 'ow-start@d3first': paths[0]}, manifest, 2, states_dir=states_dir,
                           log=said.append)
    assert list(once['keys']) == ['ow-start'] and once['total']['episodes'] == 2
    assert any('ow-start@d3first: the same network, config and states as ow-start' in line for line in said)
    both = bench.run_bench({'ow-start': paths[0], 'ow-start@d3first': paths[1]}, manifest, 2, states_dir=states_dir,
                           log=lambda _: None)
    assert list(both['keys']) == ['ow-start', 'ow-start@d3first'] and both['total']['episodes'] == 4


def test_bench_speed_times_a_network_on_the_rust_actor_and_served_by_torch(states_dir, tmp_path, logs_dir):
    """``python -m triforce.lab.bench speed`` end to end on a small network, the Rust actor and the CPU server (it
    crashed on r40-int at affde0e6: ``_play_policy`` passed ``evaluate._play`` an argument it no longer takes)."""
    manifest = {'format': 1, 'act': registry.DEFAULT_ACT, 'episodes': 2, 'seed': 7, 'clips': 'on',
                'entries': [{'key': 'ow-start', 'family': 'ow-start', 'source': 'seed', 'states': ['start']}]}
    manifest_path, out = tmp_path / 'bench.json', tmp_path / 'speed.json'
    manifest_path.write_text(json.dumps(manifest))
    checkpoint = registry.save_checkpoint('ow-start', 'n1', random_network(1), root=tmp_path)
    assert bench.main(['speed', '--key', 'ow-start', '--paths', 'rust', 'cpu', '--network', str(checkpoint),
                       '--manifest', str(manifest_path), '--states-dir', str(states_dir), '--parallel', '2',
                       '--out', str(out)]) == 0
    result = json.loads(out.read_text())
    assert result['key'] == 'ow-start' and set(result['paths']) == {'rust', 'cpu'}
    for row in result['paths'].values():
        assert row['decisions'] > 0 and row['decisions_per_second'] > 0 and 0.0 <= row['success'] <= 1.0
    assert result['paths']['rust']['decisions'] == result['paths']['cpu']['decisions']
    assert any(logs_dir.glob('*_lab-speed'))


def _row(successes):
    return {'records': [{'state': f's{i}', 'seed': i, 'success': s, 'hearts_lost': 0.0, 'hits': 0, 'visits': 1,
                         'decisions': 1, 'bombs': 0} for i, s in enumerate(successes)]}


def test_compare_lists_the_rows_a_network_loses_on():
    base = {'keys': {'kept': _row([True] * 20), 'lost': _row([True] * 20), 'noise': _row([True] * 20)}}
    new = {'keys': {'kept': _row([True] * 20), 'lost': _row([False] * 10 + [True] * 10),
                    'noise': _row([False] + [True] * 19)}}
    result = bench.compare(base, new)
    assert result['losing'] == ['lost']           # -0.05 on one episode in 20 is within two standard errors
    assert '**Losing** (1 rows' in bench.format_compare(result) and 'lost -0.500' in bench.format_compare(result)


def test_an_arrived_entry_plays_its_states_without_the_familys_randomization(tmp_path):
    entry = {'key': 'darknut@d3first', 'family': 'darknut', 'source': bench.ROOMS, 'arrived': True,
             'states': [f'{bench.ROOMS}/darknut/d3first_3_59n_h5_7']}
    (tmp_path / bench.ROOMS).mkdir()        # the states dir's own harvested-rooms (else the store's snapshot)
    config, directory = bench.entry_task(entry, tmp_path)
    assert directory == str(tmp_path / bench.ROOMS / 'darknut')
    assert config.to_dict()['ram_randomization']['hp'] is None
    config, _ = bench.entry_task({**entry, 'arrived': False}, tmp_path)
    assert config.to_dict()['ram_randomization']['hp'] is not None


def test_a_generation_network_plays_the_bench_on_the_routes_task_and_todays_on_its_own(tmp_path):
    """Stage52: a network that reads the generation's switched blocks (`runner.switched_reads`) plays an entry with
    the config its chain slot has (`runner.chain_config(..., trained=True)`: the route task's inputs and rules), not
    the family's bare task, where its blocks would read zeros; today's networks play the bare task, as the
    references were played; a block the route's task still leaves off is refused as a chain refuses it."""
    require_rom()
    small = {'d_model': 32, 'layers': 1, 'link_out': 32, 'hidden_dim': 32, 'depth': 1, 'hit_dim': 32, 'hit_depth': 1}
    student = nets.create('hitnet', native_spec(), tokens=['type', 'features', 'rel', 'threat', 'chase', 'shooter'],
                          feed=True, **small)
    entry = {'key': 'darknut@d3first', 'family': 'darknut', 'source': bench.ROOMS, 'arrived': True,
             'states': [f'{bench.ROOMS}/darknut/d3first_3_59n_h5_7']}
    (tmp_path / bench.ROOMS).mkdir()
    reads = switched_reads(student)
    config, _ = bench.network_task('darknut@d3first', entry, None, 'd3first', tmp_path, reads)
    routed = chain_config('darknut', 'd3first', trained=True).to_dict()
    want = {k: v for k, v in routed.items() if k not in ('start_states', 'ram_randomization')}
    assert {k: v for k, v in config.to_dict().items() if k in want} == want
    assert config.obs.threat and config.obs.chase and config.to_dict()['obs'].get('shooter')
    assert config.items.bomb_catch == 2 and config.to_dict()['ram_randomization']['hp'] is None
    plain, _ = bench.network_task('darknut@d3first', entry, None, 'd3first', tmp_path, {})
    bare = load_specialist('darknut').to_dict()
    assert plain.to_dict()['obs'] == bare['obs'] and plain.items.bomb_catch == 0
    with pytest.raises(RunnerError, match=r'obs\.chase and obs\.shooter and obs\.threat are off'):
        bench.network_task('darknut', {**entry, 'key': 'darknut'}, None, 'd2first', tmp_path, reads)


def test_the_rooms_manifest_keeps_the_room_entries_that_cost_the_team(tmp_path):
    # The team's pointers only (the keys are read from them): darknut with a run of d3first's own part, as today's.
    models = tmp_path / 'models' / 'darknut'
    models.mkdir(parents=True)
    (models / registry.PROMOTED_NAME).write_text('base\n')
    (models / f'{registry.PROMOTED_NAME}.d3first').write_text('route\n')
    harvest = tmp_path / 'harvest' / 'darknut'
    harvest.mkdir(parents=True)
    for name in ['d3first_3_59n_h5_7', 'd3first_3_59n_h6_7', 'd3first_3_5bw_h5_9']:
        (harvest / f'{name}.state').write_bytes(b'')
    room = {'level': 3, 'room': '0x59', 'health_out': 1.0, 'outcome': 'exit-correct'}
    runs = [{'seed': 5, 'rooms': [{**room, 'index': 7, 'health_in': 2.0},
                                  {**room, 'room': '0x5b', 'index': 9, 'health_in': 1.0}]},
            {'seed': 6, 'rooms': [{**room, 'index': 7, 'health_in': 1.0, 'health_out': 0.0, 'outcome': 'death'}]}]
    chains = tmp_path / 'harv.jsonl'
    chains.write_text(''.join(json.dumps(r) + '\n' for r in runs))
    states = tmp_path / 'states'
    manifest = bench.make_rooms_manifest(tmp_path / 'harvest', [str(chains)], 12, 5, 380000, 0.1, states,
                                         root=tmp_path / 'models')
    entry, = manifest['entries']                  # 0x5b lost nothing: out
    assert entry['key'] == 'darknut@d3first' and entry['name'] == 'darknut@d3first 3_59n' and entry['arrived']
    assert entry['team_visits'] == 2 and entry['team_deaths'] == 1 and entry['team_hearts_lost'] == 1.0
    assert entry['states'] == [f'{bench.ROOMS}/darknut/d3first_3_59n_h5_7', f'{bench.ROOMS}/darknut/d3first_3_59n_h6_7']
    assert (states / bench.ROOMS / 'darknut' / 'd3first_3_59n_h6_7.state').is_file()
    # its route is its own (no full tier): `run --team` and `speed` read it so (a KeyError on 'full' before)
    assert 'full' not in manifest and bench.manifest_route({**manifest, 'route': 'd2first'}) == 'd2first'


def test_the_committed_manifest_covers_the_team():
    manifest = bench.load_manifest()
    assert manifest['act'] == registry.DEFAULT_ACT and len(manifest['entries']) == 51
    assert manifest['full']['segments'][0].startswith('full:')
    assert bench.manifest_route(manifest) == manifest['full']['route'] == 'd3first'
