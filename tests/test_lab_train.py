"""Lab training (``triforce.lab``): several families in one run, teachers, imitation, the recorder."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from triforce import jobs, nets, registry
from triforce.lab import health, record, train
from triforce.lab.collect import Teachers, task_yaml
from triforce.specialist import load_specialist, task_files
from triforce.ppo import PPO
from triforce.runner import Policies

from .conftest import ROOT, lab_start_task as start_task
from .networks import native_spec, random_network

YAML = str(ROOT / 'specialists' / 'ow-start.yaml')
# The training tests' task (``start_task``: ow-start from the bare state ``start``) names no state_routes and the runs
# no --state-route: round 40's refusal (``lab.recipe.check_routes``) stops that unless the run says --all-routes.
ANY_ROUTE = '--all-routes'


def _teachers(root):
    """Two promoted ow-start runs: the default and one for route d3first."""
    for run, seed in (('teach-a', 1), ('teach-b', 2)):
        registry.save_checkpoint('ow-start', run, random_network(seed), root=root)
    registry.promote('ow-start', 'teach-a', root)
    registry.promote('ow-start', 'teach-b', root, route='d3first')


def test_a_route_run_trains_on_its_own_yaml_where_there_is_one():
    """``family@d3first`` reads ``specialists/d3first/<family>.yaml`` (the wood-sword runs' tasks): each loads, on
    the route's states; a key without one (or without a route) reads the family's yaml."""
    # Round 40 (the generation's tasks, Tasks41): every family has its d3first task now (21 -> 34; wizzrobe's was
    # the example of a key without one, d2first's keys are that now); `_generation.yaml` is their common block, no
    # family's task.
    yamls = task_files(ROOT / 'specialists' / 'd3first')
    assert len(yamls) == 34
    for path in yamls:
        assert task_yaml(f'{path.stem}@d3first') == str(path)
        config = load_specialist(str(path))
        assert config.name == path.stem and list(config.state_routes) == ['d3first']
    assert task_yaml('zol') == 'zol' and task_yaml('wizzrobe@d2first') == 'wizzrobe'


def test_teachers_label_with_each_familys_network(tmp_path):
    _teachers(tmp_path)
    teachers = Teachers(['ow-start', 'ow-start@d3first'], 'cpu', tmp_path)
    assert teachers.paths['ow-start@d3first'].endswith('teach-b/ckpt.pt')
    obs = {k: torch.zeros(3, *v['shape'], dtype=torch.long if v['vocab'] else torch.float32)
           for k, v in native_spec().items() if k != 'action_mask'}
    masks = torch.ones(3, 11 * 13, dtype=torch.bool)
    joint, values = teachers.label('ow-start', obs, masks)
    assert joint.shape == (3, 352) and values.shape == (3,)
    want = random_network(1).joint_log_probs(obs, masks)
    assert torch.allclose(joint, want, atol=1e-5)


def test_a_two_family_run_with_teachers_trains_links_and_loads_once(tmp_path, logs_dir):
    _teachers(tmp_path)
    common = ['--families', f'ow-start={start_task()}', f'ow-start@d3first={start_task()}', '--parallel', '2',
              '--steps-per-update', '64', ANY_ROUTE,
              '--device', 'cpu', '--models-dir', str(tmp_path), '--seed', '3', '--save-every', '1']
    # The test's teachers have no training metrics: unjudged, refused without the override (lab.health).
    run = train.main(['--name', 'set', '--run-id', 'r1', '--iterations', '2', '--teacher-coeff', '1.0',
                      '--teacher-fade', '1', '--arch', 'wide', '--arch-config', '{"hidden_dim": 32, "depth": 1}',
                      '--allow-unhealthy-teacher', 'ow-start', 'ow-start@d3first', *common])
    assert run == tmp_path / 'set' / 'r1'
    lines = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    assert len(lines) == 2
    metrics = lines[-1]
    metrics = metrics.get('metrics', metrics)
    assert 'losses/teacher_kl' in metrics and metrics['charts/teacher_coeff'] == 0.0     # faded at iteration 2
    assert metrics['losses/teacher_kl'] > 0.0          # measured at weight 0, not 0.0 like perfect agreement
    assert any(k.startswith('family/ow-start/') for k in metrics)
    assert any(k.startswith('family/ow-start@d3first/') for k in metrics)
    # PbrsFix: the largest absolute reward a step was paid, a family and over the rollout (a real env's: bounded).
    largest = [metrics[f'family/{key}/reward_abs_max'] for key in ('ow-start', 'ow-start@d3first')]
    assert metrics['charts/reward_abs_max'] == max(largest) and 0.0 < max(largest) <= 100.0
    checkpoint = registry.load_checkpoint(run)
    assert checkpoint['families'] == ['ow-start', 'ow-start@d3first'] and checkpoint['model_config']['arch'] == 'wide'
    assert (tmp_path / 'ow-start' / 'r1').is_symlink()
    registry.promote('ow-start', 'r1', tmp_path)
    registry.promote('ow-start', 'r1', tmp_path, route='d3first')
    policies = Policies(tmp_path, names=['ow-start'], route='d3first')
    assert policies.policies[0] is policies.policies[-1]
    assert run_summary(run)['status'] == 'completed'
    # its log folder: a lab-train plan with a run a family, and a stream a family the training GUI draws
    folder, = logs_dir.glob('*_lab-set')
    plan = json.loads((folder / 'training.json').read_text())
    keys = ['ow-start', 'ow-start@d3first']
    assert plan['kind'] == train.KIND == 'lab-train' and plan['status'] == 'completed' and plan['families'] == keys
    assert [(r['specialist'], r['status'], r['target_steps']) for r in plan['runs']] == [
        (key, 'completed', 128) for key in keys]
    for key in keys:
        events = [json.loads(line) for line in (folder / f'{key}.jsonl').read_text().splitlines()]
        assert [e['event'] for e in events] == ['start', 'progress', 'progress', 'train_end', 'end']
        assert events[0]['target_iterations'] == 2 and events[0]['specialist'] == key
        last = events[2]
        assert (last['iteration'], last['iterations'], last['steps'], last['target_steps']) == (2, 2, 128, 128)
        assert last['metrics']['rows_share'] == metrics[f'family/{key}/rows_share']
        assert last['metrics']['teacher_coeff'] == 0.0 and 'losses/teacher_kl' in last['metrics']
        assert events[-1]['status'] == 'completed'


def run_summary(run):
    return json.loads((run / 'train_summary.json').read_text())


def test_the_teacher_term_holds_fades_and_stops_at_its_floor(capsys):
    """Stage52: held for --teacher-hold iterations, then linear over --teacher-fade down to --teacher-floor, which it
    keeps; the floor is recorded only when set (a run without one keeps its recipe), in [0, --teacher-coeff], and
    only with a fade (without one the weight never reaches it)."""
    base = ['--name', 'x', '--families', 'zol', '--teacher-coeff', '1.0', '--teacher-hold', '10',
            '--teacher-fade', '20']
    faded = train.parse_args(base)
    assert [train.teacher_coeff(faded, i) for i in (1, 10, 20, 30, 31, 100)] == [1.0, 1.0, 0.5, 0.0, 0.0, 0.0]
    floor = train.parse_args([*base, '--teacher-floor', '0.3'])
    assert [train.teacher_coeff(floor, i) for i in (1, 10, 20, 26, 30, 100)] == [1.0, 1.0, 0.5, 0.3, 0.3, 0.3]
    faded.aux = floor.aux = []
    record = lambda args: train.training_settings(args, train.PPOConfig(), None, 64, False, {})['teacher']
    assert 'floor' not in record(faded) and record(floor)['floor'] == 0.3
    for bad in (['--teacher-floor', '-0.1'], ['--teacher-floor', '1.5'],
                ['--teacher-fade', '0', '--teacher-floor', '0.3']):
        with pytest.raises(SystemExit):
            train.parse_args([*base, *bad])
    err = capsys.readouterr().err
    assert '--teacher-floor 1.5: the weight the fade stops at lies in [0, --teacher-coeff 1.0]' in err
    assert '--teacher-floor 0.3 without --teacher-fade' in err


def test_imitation_refuses_the_flags_its_loss_ignores(capsys):
    """``--mode imitate`` minimises the teachers' KL at weight 1 alone: a schedule, per-family weights, rehearsal or a
    critic weight would be recorded as applied while doing nothing, so each is refused; its weight defaults to 1
    before the floor's bound is checked; ``--actor teacher`` is imitation's only."""
    base = ['--name', 'x', '--families', 'zol', '--mode', 'imitate']
    assert train.parse_args(base).teacher_coeff == 1.0
    assert train.parse_args([*base, '--teacher-coeff', '1.0']).teacher_coeff == 1.0
    for flags in (['--teacher-coeff', '0.5'], ['--teacher-hold', '3'], ['--teacher-fade', '3'],
                  ['--teacher-floor', '0.3'], ['--teacher-weight', 'zol=0'], ['--rehearse', 'cache'],
                  ['--vf-coeff', '0.1'], ['--rollback-lr-factor', '0.5']):
        with pytest.raises(SystemExit):
            train.parse_args([*base, *flags])
        assert f'{flags[0]}: --mode imitate does not use them' in capsys.readouterr().err
    with pytest.raises(SystemExit):
        train.parse_args(['--name', 'x', '--families', 'zol', '--actor', 'teacher'])
    assert '--actor teacher is for --mode imitate' in capsys.readouterr().err


def test_the_critic_weight_is_a_flag_and_recorded(capsys):
    """Ppo53: --vf-coeff sets PPO's critic weight (default PPOConfig's) and the manifest's ppo settings record it; a
    negative weight is refused."""
    base = ['--name', 'x', '--families', 'zol']
    assert train.parse_args(base).vf_coeff == train.PPOConfig.vf_coeff
    args = train.parse_args([*base, '--vf-coeff', '0.05'])
    args.aux = []
    cfg = train.PPOConfig(vf_coeff=args.vf_coeff)
    assert train.training_settings(args, cfg, None, 64, False, {})['ppo']['vf_coeff'] == 0.05
    assert train.parse_args([*base, '--vf-coeff', '0']).vf_coeff == 0.0
    with pytest.raises(SystemExit):
        train.parse_args([*base, '--vf-coeff', '-0.1'])
    assert "--vf-coeff -0.1: the critic's weight is 0 or more" in capsys.readouterr().err


def test_the_rollback_learning_rate_is_off_by_default_checked_and_recorded(capsys):
    """``--rollback-lr-factor`` and ``--rollback-lr-clean`` (PPO's rule after a rolled-back update, off unless asked):
    the manifest's arguments and PPO settings record both when either is set and neither at the defaults, so a run
    from before the flags has the recipe of a run without them; a factor outside (0, 1] and a clean count without a
    factor are refused."""
    from triforce.lab import recipe
    base = ['--name', 'x', '--families', 'zol']
    args = train.parse_args(base)
    assert (args.rollback_lr_factor, args.rollback_lr_clean, args.no_frozen_stop) == (1.0, 0, False)
    args.aux = []
    default = train.training_settings(args, train.PPOConfig(), None, 64, False, {})['ppo']
    written = recipe.when_set(vars(args))
    for recorded in (default, written):
        assert 'rollback_lr_factor' not in recorded and 'rollback_lr_clean' not in recorded
    assert default == {key: value for key, value in train.PPOConfig().to_dict().items() if key not in recipe.WHEN_SET}
    assert set(vars(args)) - set(written) == set(recipe.WHEN_SET)
    args = train.parse_args([*base, '--rollback-lr-factor', '0.5', '--rollback-lr-clean', '20'])
    args.aux = []
    cfg = train.PPOConfig(rollback_lr_factor=args.rollback_lr_factor, rollback_lr_clean=args.rollback_lr_clean)
    for recorded in (train.training_settings(args, cfg, None, 64, False, {})['ppo'], recipe.when_set(vars(args))):
        assert (recorded['rollback_lr_factor'], recorded['rollback_lr_clean']) == (0.5, 20)
    args = train.parse_args([*base, '--rollback-lr-factor', '0.5'])           # the factor alone: both are written
    written = recipe.when_set(vars(args))
    assert (written['rollback_lr_factor'], written['rollback_lr_clean']) == (0.5, 0)
    for flags, message in ((['--rollback-lr-factor', '0'], 'a factor in (0, 1]'),
                           (['--rollback-lr-factor', '1.5'], 'a factor in (0, 1]'),
                           (['--rollback-lr-clean', '5'], 'only with --rollback-lr-factor below 1'),
                           (['--rollback-lr-factor', '0.5', '--rollback-lr-clean', '-1'], '0 or more updates')):
        with pytest.raises(SystemExit):
            train.parse_args([*base, *flags])
        assert message in capsys.readouterr().err


def test_imitation_alone_with_the_teachers_acting_and_the_recorder(tmp_path, logs_dir):
    _teachers(tmp_path)
    run = train.main(['--name', 'imit', '--run-id', 'r2', '--families', f'ow-start={start_task()}', '--parallel', '2',
                      ANY_ROUTE,
                      '--steps-per-update', '64', '--device', 'cpu', '--models-dir', str(tmp_path), '--seed', '4',
                      '--iterations', '2', '--mode', 'imitate', '--actor', 'teacher', '--epochs', '2',
                      '--allow-unhealthy-teacher', 'ow-start'])
    lines = (run / 'metrics.jsonl').read_text().splitlines()
    assert len(lines) == 2 and 'charts/teacher_agreement' in lines[-1]
    assert nets.arch_of(registry.load_checkpoint(run)['model_config']) == nets.ZELDA
    out = record.main(['--families', f'ow-start={start_task()}', '--rollouts', '2', '--steps-per-env', '16',
                       '--parallel', '2',
                       '--device', 'cpu', '--models-dir', str(tmp_path), '--out', str(tmp_path / 'data')])
    meta, data = record.load(out)
    assert meta['families'] == ['ow-start'] and data['teacher_joint'].shape == (64, 352)
    assert set(np.unique(data['family'])) == {0} and data['obs/grid'].shape[0] == 64
    legal = np.isfinite(data['teacher_joint'])
    assert np.allclose(np.exp(np.where(legal, data['teacher_joint'], -np.inf)).sum(-1), 1.0, atol=1e-4)
    # the recorder's job: a log folder whose one line counts the decisions recorded
    folder, = logs_dir.glob('*_lab-record')
    events = [json.loads(line) for line in (folder / 'progress.jsonl').read_text().splitlines()]
    assert events[0]['event'] == 'eval_start' and (events[0]['episodes'], events[0]['unit']) == (64, 'decisions')
    assert [e['done'] for e in events if e['event'] == 'eval_progress'] == [32, 64]
    assert events[-1]['event'] == 'end' and events[-1]['status'] == 'completed'


@pytest.mark.parametrize('actor', ['teacher', 'student'])
def test_the_recorder_writes_the_shards_of_rollouts_one_after_another(tmp_path, monkeypatch, actor):
    """Perf56 (``record.rollout_shards``): the next rollout plays while a shard is labelled and written; three
    rollouts (the third reuses the first's buffer) of two families, the teachers or a student acting, are the shards
    recorded one rollout after the other (``TRIFORCE_RECORD_OVERLAP=0``), array for array. ``--rollouts 0`` records
    nothing and starts no rollout."""
    _teachers(tmp_path)
    student = registry.save_checkpoint('ow-start', 'student', random_network(5), root=tmp_path)

    def recorded(name):
        out = record.main(['--families', f'ow-start={start_task()}', f'ow-start@d3first={start_task()}',
                           '--rollouts', '3', '--steps-per-env', '8', '--parallel', '4', '--device', 'cpu',
                           '--actor', actor, *(['--student', str(student)] if actor == 'student' else []),
                           '--models-dir', str(tmp_path), '--out', str(tmp_path / name)])
        return record.load(out)[1]

    overlapped = recorded('overlapped')
    monkeypatch.setenv(record.OVERLAP_ENV, '0')
    serial = recorded('serial')
    assert overlapped['obs/grid'].shape[0] == 3 * 8 * 4 and set(np.unique(overlapped['family'])) == {0, 1}
    assert serial.keys() == overlapped.keys()
    assert all(np.array_equal(serial[k], overlapped[k], equal_nan=True) for k in overlapped)
    monkeypatch.delenv(record.OVERLAP_ENV)
    out = record.main(['--families', f'ow-start={start_task()}', '--rollouts', '0', '--parallel', '2',
                       '--device', 'cpu', '--models-dir', str(tmp_path), '--out', str(tmp_path / 'none')])
    assert not list(out.glob('shard-*.npz'))


def _cache(data: dict, cache, key: str):
    """A distillation cache (``r36_merge_distill.py cache``'s layout) of one key from a ``lab.record`` dataset."""
    cache.mkdir()
    fields = [f for f in data if f not in ('action', 'family')]
    for field in fields:
        np.save(cache / f'{field.replace("/", "_")}.npy', data[field])
    np.save(cache / 'key.npy', np.zeros(data['teacher_value'].shape[0], dtype=np.uint8))
    (cache / 'cache.json').write_text(json.dumps({'keys': [key], 'fields': fields}))


def test_teacher_weights_need_targets_and_rehearsal(tmp_path):
    """``--teacher-weight KEY=0`` takes a family's rows out of the teacher term, ``--need-target-for`` sets its need
    target, ``--rehearse`` adds the KL on stored teacher rows of keys outside the rollout."""
    _teachers(tmp_path)
    out = record.main(['--families', f'ow-start={start_task()}', '--rollouts', '1', '--steps-per-env', '16',
                       '--parallel', '2',
                       '--device', 'cpu', '--models-dir', str(tmp_path), '--out', str(tmp_path / 'data')])
    _, data = record.load(out)
    _cache(data, tmp_path / 'cache', 'ow-start')
    run = train.main(['--name', 'reh', '--run-id', 'r3', '--families', f'ow-start@d3first={start_task()}', ANY_ROUTE,
                      '--parallel', '1',
                      '--steps-per-update', '32', '--device', 'cpu', '--models-dir', str(tmp_path), '--seed', '5',
                      '--iterations', '2', '--teacher-coeff', '1.0',
                      '--teacher-weight', 'ow-start@d3first=0', '--sampling', 'need', '--need-target', '0.5',
                      '--need-target-for', 'ow-start@d3first=0.99', '--rehearse', str(tmp_path / 'cache'),
                      '--rehearse-rows', '20', '--allow-unhealthy-teacher', 'ow-start'])
    metrics = json.loads((run / 'metrics.jsonl').read_text().splitlines()[-1])
    metrics = metrics.get('metrics', metrics)
    assert metrics['losses/teacher_kl'] == 0.0           # its only family has no teacher term
    assert metrics['losses/rehearse_kl'] > 0.0
    assert abs(metrics['family/ow-start@d3first/need'] - 0.99 + metrics.get(
        'family/ow-start@d3first/recent_success', 0.0)) < 1e-6


def test_the_wrapper_dry_call_writes_the_training_steps_and_creates_nothing(tmp_path):
    """``triforce job run`` asks a lab training its work first (``$TRIFORCE_JOB_ESTIMATE``, no job id yet): its
    steps, written as ``{kind, work, name}`` before any run folder, log folder or network."""
    estimate = tmp_path / 'estimate.json'
    environ = {**{k: v for k, v in os.environ.items() if k != jobs.JOB_ID_ENV}, jobs.JOB_ESTIMATE_ENV: str(estimate)}
    out = subprocess.run([sys.executable, '-m', 'triforce.lab.train', '--name', 'dry', '--run-id', 'r1', '--families',
                          f'ow-start={start_task()}', ANY_ROUTE, '--parallel', '2', '--steps-per-update', '64',
                          '--iterations',
                          '3', '--device',
                          'cpu', '--models-dir', str(tmp_path / 'models'), '--logs-dir', str(tmp_path / 'logs')],
                         env=environ, cwd=ROOT, capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 0, out.stderr
    assert json.loads(estimate.read_text()) == {
        'kind': 'train', 'work': {'train_steps': 192}, 'name': 'lab-dry', 'card': None}      # on the processor
    assert sorted(p.name for p in tmp_path.iterdir()) == ['estimate.json']


def test_weighted_joint_kl():
    from triforce.ppo import joint_kl
    old = torch.log_softmax(torch.randn(4, 352), -1)
    new = torch.log_softmax(torch.randn(4, 352), -1)
    rows = torch.stack([joint_kl(old[i:i + 1], new[i:i + 1]) for i in range(4)])
    weight = torch.tensor([1.0, 0.0, 2.0, 0.5])
    assert torch.allclose(joint_kl(old, new, weight), (rows * weight).mean())
    assert torch.allclose(joint_kl(old, new), rows.mean())


def test_route_only_keeps_the_routes_states_and_tracks(tmp_path):
    """``route_only``: ``state_routes`` set, the globs the route has no state for dropped, the curriculum on the
    tracks explored from the route's states (none: off)."""
    from triforce.lab.collect import route_only
    config = route_only(load_specialist('ow-lynel'), 'd3first', states_dir=ROOT / 'triforce' / 'states',
                        tracks_dir=tmp_path)
    assert list(config.state_routes) == ['d3first'] and '0_0a*_[0-9]' not in config.start_states
    if config.curriculum.enabled:
        tracks = list((tmp_path / 'd3first' / 'ow-lynel').iterdir())
        assert tracks and all(json.loads((t / 'trajectory.json').read_text())['start_state'].startswith('d3first_')
                              for t in tracks)


def test_route_only_runs_with_other_seeds_keep_each_others_links(tmp_path):
    """FableRules82 P2: the link folder ``<tracks_dir>/<route>/<family>`` is shared by every run of the family in a
    checkout. Two runs with different seed sets each link every track of the route, so neither prunes the other's
    (the native ``Curriculum::of_seeds`` keeps each task's own); a track that failed or holds no point is no track
    (``inputs.track_starts`` as the native ``load_tracks``)."""
    from pathlib import Path
    from triforce.lab.collect import route_only
    states = ROOT / 'triforce' / 'states'
    base = load_specialist('ow-lynel')
    seeds = sorted(Path(p).stem for p in base.replace(state_routes=['d3first']).resolve_start_states(states))[:2]
    assert len(seeds) == 2
    source = tmp_path / 'source'
    for seed, success in [(seeds[0], True), (seeds[1], True), (seeds[1] + '~bad', False)]:
        track = source / seed
        track.mkdir(parents=True)
        (track / 'trajectory.json').write_text(json.dumps({'success': success, 'start_state': seeds[1] if '~' in seed
                                                           else seed}))
        (track / '0000.state').write_bytes(b'')
    curriculum = {**base.to_dict()['curriculum'], 'enabled': True, 'trajectories': str(source)}
    out = tmp_path / 'links'
    for seed in seeds:
        config = base.replace(curriculum=curriculum, start_states=[seed[len('d3first_'):]])
        route_only(config, 'd3first', states_dir=states, tracks_dir=out)
    assert sorted(p.name for p in (out / 'd3first' / 'ow-lynel').iterdir()) == seeds


def test_route_only_keeps_the_curriculum_on_for_phase_starts_and_shares_its_links(tmp_path):
    """2.0.4.0 (T4): with every seed untracked (7x0d's way), the curriculum is off unless the task draws phase starts
    (`curriculum.phase_starts`); then the seed's phase track alone keeps it on. The link folder is shared by every run
    of the family (FableT4): every run whose curriculum is on links every track of the route and every phase track,
    so a run with the share on, one without it, and one whose seeds are all untracked never prune each other's."""
    from pathlib import Path
    from triforce.lab.collect import route_only
    states = ROOT / 'triforce' / 'states'
    base = load_specialist('ow-lynel')
    seed = sorted(Path(p).stem for p in base.replace(state_routes=['d3first']).resolve_start_states(states))[0]
    source = tmp_path / 'source'
    for name, meta in [(seed, {'success': True, 'start_state': seed}),
                       (f'{seed}~phase-clear0', {'success': True, 'start_state': seed, 'phase': 'clear'})]:
        (source / name).mkdir(parents=True)
        (source / name / 'trajectory.json').write_text(json.dumps(meta))
        (source / name / '0000.state').write_bytes(b'')
    plain = {**base.to_dict()['curriculum'], 'enabled': True, 'trajectories': str(source)}
    untracked = {**plain, 'untracked': [seed]}
    task = base.replace(curriculum=untracked, start_states=[seed[len('d3first_'):]])
    links = tmp_path / 'links'
    folder = links / 'd3first' / 'ow-lynel'
    both = sorted([seed, f'{seed}~phase-clear0'])
    on = route_only(task.replace(curriculum={**untracked, 'phase_starts': 0.3}), 'd3first', states_dir=states,
                    tracks_dir=links)
    assert on.curriculum.enabled and on.to_dict()['curriculum']['phase_starts'] == 0.3
    assert sorted(p.name for p in folder.iterdir()) == both
    off = route_only(task, 'd3first', states_dir=states, tracks_dir=links)
    assert not off.curriculum.enabled
    tracked = route_only(task.replace(curriculum=plain), 'd3first', states_dir=states, tracks_dir=links)
    assert tracked.curriculum.enabled and 'phase_starts' not in tracked.to_dict()['curriculum']
    assert sorted(p.name for p in folder.iterdir()) == both
    # The share on and no phase track of the seed (FableT4): refused, never trained silently without one.
    (source / f'{seed}~phase-clear0').rename(tmp_path / 'elsewhere')
    with pytest.raises(SystemExit, match='holds no phase track'):
        route_only(task.replace(curriculum={**untracked, 'phase_starts': 0.3}), 'd3first', states_dir=states,
                   tracks_dir=links)


def test_a_rollouts_time_ends_with_its_last_familys_pool(monkeypatch):
    """Perf56 (the review's gap): ``rollout_seconds`` runs from the rollout's start to the end of its last family's
    pool, not to the learner's ``take`` (a learner-bound run waits longer before it takes); ``rollout_family_wait``
    is the share of the envs' rollout time their family had finished and waited for the slowest."""
    from types import SimpleNamespace

    from triforce.lab import collect
    monkeypatch.setattr(collect.MultiCollector, '_server_counters', staticmethod(lambda: None))
    collector = collect.MultiCollector.__new__(collect.MultiCollector)
    began = collect.time.time() - 20.0              # taken 20 s after it started: 12 s after the rollout ended
    collector.families = [SimpleNamespace(envs=2), SimpleNamespace(envs=1)]
    collector.keys, collector.num_envs, collector.sampler = ['a', 'b'], 3, None
    collector._threads, collector._errors = [], []
    collector._began, collector._served, collector._ended = began, None, [began + 4.0, began + 8.0]
    collector.collectors = [SimpleNamespace(take=lambda: None, episodes=[]) for _ in range(2)]
    collector.take()
    assert collector.rollout_seconds == pytest.approx(8.0)
    assert collector.serve_stats['charts/rollout_family_wait'] == pytest.approx(2 * 4.0 / (3 * 8.0))


def test_the_update_switches_are_recorded_and_printed(monkeypatch):
    """``training.switches`` (the review of Perf56): what a run inherits from its shell is in its record and its
    log's start; '' and '0' are off (``serve.flag``)."""
    assert train.update_switches() == {'sync': False, 'shared_heads': True, 'rehearse_staged': True}
    monkeypatch.setenv('TRIFORCE_PPO_SYNC', '1')
    monkeypatch.setenv('TRIFORCE_PPO_SHARED_HEADS', '0')
    monkeypatch.setenv('TRIFORCE_REHEARSE_STAGED', '')
    switches = train.update_switches()
    assert switches == {'sync': True, 'shared_heads': False, 'rehearse_staged': False}
    text = train.switches_text(switches)
    assert 'TRIFORCE_PPO_SYNC=1' in text and 'two forwards' in text and 'plain rehearsal' in text


def test_a_run_frozen_on_the_kl_rollback_stops_there_says_so_and_a_switch_trains_on(tmp_path, logs_dir, monkeypatch,
                                                                                      capsys):
    """Every update from the sixth on rolled back (``PPO.optimize`` made to say so): the run stops at iteration 15, the
    tenth in a row, with its ``HEALTH:`` line, status ``frozen``, the flag in ``train_summary.json`` and
    ``health.json``, and exit ``EXIT_FROZEN``; it is an ended run (no ``--resume``); ``--no-frozen-stop`` trains its 20
    iterations as before and says it once."""
    optimize, calls = PPO.optimize, []

    def rolled_back(self, network, buffer):
        stats = optimize(self, network, buffer)
        calls.append(1)
        if len(calls) >= 6:
            stats['losses/kl_rollback'] = 1.0
        return stats

    monkeypatch.setattr(PPO, 'optimize', rolled_back)
    common = ['--name', 'set', '--families', f'ow-start={start_task()}', '--parallel', '2', '--steps-per-update', '64',
              ANY_ROUTE, '--device', 'cpu', '--models-dir', str(tmp_path), '--seed', '3', '--iterations', '20',
              '--checkpoint-every', '4', '--arch', 'wide', '--arch-config', '{"hidden_dim": 32, "depth": 1}']
    assert train.cli(['--run-id', 'frozen', *common]) == train.EXIT_FROZEN
    run = tmp_path / 'set' / 'frozen'
    flag = ("FROZEN (KL rollback): 10 updates in a row rolled back, it6-15 (10 or more): the weights are it5's; last "
            "checkpoint before it: it4")
    summary = run_summary(run)
    assert (summary['status'], summary['iterations'], summary['frozen']) == ('frozen', 15, flag)
    out = capsys.readouterr().out
    assert f"[lab] stopping at iteration 15 of 20: {flag} (lab.health; --no-frozen-stop trains on)" in out
    assert 'it15: FLAGGED: lab.health FROZEN (KL rollback): 10 updates' in out
    assert f"[lab] set/frozen ended frozen at iteration 15 of 20: {flag}" in out
    written = health.read_health(run)
    assert written['verdict'] == 'collapse' and written['checkpoints'][15]['frozen'] == [[6, 15]]
    assert registry.load_checkpoint(run)['iterations'] == 15
    folder, = logs_dir.glob('*_lab-set')
    assert json.loads((folder / 'training.json').read_text())['runs'][0]['status'] == 'frozen'
    with pytest.raises(SystemExit, match=r'the run ended \(frozen\)'):
        train.main(['--resume', 'set/frozen', *common])
    calls.clear()
    assert train.cli(['--run-id', 'on', '--no-frozen-stop', *common]) == 0
    summary = run_summary(tmp_path / 'set' / 'on')
    assert (summary['status'], summary['iterations']) == ('completed', 20) and 'frozen' not in summary
    out = capsys.readouterr().out
    assert out.count('the training goes on (--no-frozen-stop)') == 1 and '[lab] stopping' not in out
    assert health.read_health(tmp_path / 'set' / 'on')['checkpoints'][20]['frozen'] == [[6, 20]]
