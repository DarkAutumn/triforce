"""A lab run's recipe (``triforce.lab.recipe``): its manifest, ``--same-recipe-as``, the refusals and ``--resume``.

Every run here is small: ow-start from the bare state ``start`` (``start_task``), one env, 32 decisions an update, on
the CPU (``--all-routes``: the task names no state_routes)."""

import json
import os
import signal
from pathlib import Path

import numpy as np
import pytest
import torch

from triforce import manifest, paths, registry, store
from triforce.lab import groups, recipe, train
from triforce.lab.collect import parse_families
from triforce.lab.groups import Group
from triforce.metrics import MetricsLogger
from triforce.specialist import load_specialist

from .conftest import lab_start_task as start_task
from .networks import native_spec, random_network


def _common(models, *families) -> list[str]:
    """The runs' shared arguments; ``families``: KEY=YAML items beside ``start_task``'s ow-start."""
    return ['--families', f'ow-start={start_task()}', *families, '--parallel', str(1 + len(families)),
            '--steps-per-update', '32', '--device', 'cpu', '--models-dir', str(models), '--all-routes']


def _run(models, run_id, *extra, seed='1', iterations='1', name='gen'):
    return train.main(['--name', name, '--run-id', run_id, '--seed', seed, '--iterations', iterations,
                       *_common(models), *extra])


def _task(tmp_path, name, **changes):
    """``start_task``'s config with ``changes`` (``obs`` merged into its obs block), written as ``<name>.yaml``."""
    config = load_specialist(start_task())
    if 'obs' in changes:
        changes['obs'] = {**config.to_dict()['obs'], **changes['obs']}
    path = tmp_path / f'{name}.yaml'
    path.write_text(config.replace(**changes).to_json())
    return path


def test_a_lab_run_records_its_manifest_and_two_seeds_differ_only_in_seed_and_identity(tmp_path):
    first, second = _run(tmp_path, 's1', seed='1'), _run(tmp_path, 's2', seed='2')
    a, b = manifest.read(first), manifest.read(second)
    assert a['kind'] == 'lab-train' and a['seeds']['seed'] == 1
    task = a['task']['tasks']['ow-start']
    assert task['yaml_sha256'] == manifest.file_sha256(start_task()) and task['effective']['obs']['target']
    assert a['data']['tasks']['ow-start']['start_states']['count'] == 1
    assert a['networks']['student']['arch'] == 'zelda' and a['networks']['student']['parameters'] > 0
    assert a['training']['ppo']['target_steps'] == 32 and a['training']['mode'] == 'ppo'
    changed = {d['path'] for d in manifest.diff(a, b)}
    assert changed == {'arguments.run_id', 'arguments.seed', 'seeds.seed', 'seeds.pools'}, changed
    assert manifest.same_recipe(b, a) == ([], [])
    # --same-recipe-as: a third seed passes; a changed learning rate is refused unless --except names it
    _run(tmp_path, 's3', '--same-recipe-as', str(first), seed='3')
    with pytest.raises(recipe.Refused, match='learning_rate'):
        _run(tmp_path, 's4', '--same-recipe-as', str(first), '--learning-rate', '0.001', seed='4')
    _run(tmp_path, 's4', '--same-recipe-as', str(first), '--learning-rate', '0.001', '--except', 'learning_rate',
         seed='4')


def test_an_edit_of_the_checkout_between_two_runs_does_not_change_their_recipe(tmp_path, monkeypatch):
    """The suite records the code once a worker (``conftest._pin_code``): a tracked file someone edits in the checkout
    while the suite runs (job #2587: the lead's edit of tests/test_job_queue.py landed between two of the runs above,
    and ``--same-recipe-as`` refused the later one for ``code.dirty``) changes no run's recorded recipe."""
    first = _run(tmp_path, 's1')
    edited = {('diff', '--name-only', 'HEAD'): 'tests/test_job_queue.py', ('describe', '--always', '--dirty'): 'x-dirty'}
    monkeypatch.setattr(manifest, '_git', lambda *args: edited.get(args, 'x'))
    second = _run(tmp_path, 's2', '--same-recipe-as', str(first), seed='2')
    assert manifest.read(second)['code'] == manifest.read(first)['code']


def _recipe(tmp_path, families, *argv, group=None) -> dict:
    """``recipe.build`` of a run of ``families`` (KEY=YAML items) without training it; ``group``'s network applied as
    ``--group`` applies it (``lab.train.apply_network``)."""
    args = train.parse_args(['--name', 'x', '--families', *families, '--all-routes', '--models-dir', str(tmp_path),
                             *argv])
    sources = train.apply_network(args, group)
    tasks = parse_families(args.families, len(args.families))
    network = recipe.create_network(args.arch, json.loads(args.arch_config), tasks)
    return recipe.build(args, tasks, network, group=group, envs={t.key: t.envs for t in tasks}, training={},
                        seeds={'seed': 0}, sources=sources)


def test_manifest_diff_names_a_task_switch_a_group_member_and_an_architecture_key(tmp_path):
    off = _task(tmp_path, 'target-off', obs={'target': False})
    base = _recipe(tmp_path, [f'ow-start={start_task()}'])
    switched = _recipe(tmp_path, [f'ow-start={off}'])
    assert any(line.strip().startswith('task.tasks.ow-start.effective.obs.target: true -> false')
               for line in manifest.report(base, switched))
    wide = _recipe(tmp_path, [f'ow-start={start_task()}'], '--arch', 'hitnet', '--arch-config', '{"hidden_dim": 32}')
    wider = _recipe(tmp_path, [f'ow-start={start_task()}'], '--arch', 'hitnet', '--arch-config', '{"hidden_dim": 64}')
    assert 'networks.student.config.hidden_dim' in {d['path'] for d in manifest.diff(wide, wider)}
    assert any(line.startswith('networks (') for line in manifest.report(wide, wider))
    one = Group('pair', 'd3first', ('ow-start@d3first',))
    two = Group('pair', 'd3first', ('ow-start@d3first', 'ow-moblin@d3first'))
    a = _recipe(tmp_path, [f'ow-start@d3first={start_task()}'], group=one)
    b = _recipe(tmp_path, [f'ow-start@d3first={start_task()}', f'ow-moblin@d3first={start_task()}'], group=two)
    paths_ = {d['path'] for d in manifest.diff(a, b)}
    assert 'task.group.members' in paths_ and any(p.startswith('task.tasks.ow-moblin@d3first.') for p in paths_)


def test_a_group_run_records_where_its_network_came_from_and_diff_names_an_override(tmp_path, capsys):
    """``groups.yaml``'s ``network:`` block (the generation's ``hitnet`` at 768) trains with ``--group`` alone; a
    command-line ``--arch-config`` key over it is printed in one line and named by ``manifest diff``."""
    both = _task(tmp_path, 'both', obs={'threat': True, 'chase': True})
    pinned = groups.get('rooms').network
    group = Group('pair', 'd3first', ('ow-start@d3first',), {}, pinned)
    families = [f'ow-start@d3first={both}']
    from_file = _recipe(tmp_path, families, group=group)
    assert capsys.readouterr().out.count('[lab] --group') == 0
    student = from_file['networks']['student']
    assert student['config']['hidden_dim'] == 768 and student['sources'] == {
        'arch': 'group file', 'arch_config': 'group file', 'aux': 'group file', 'try_others': 'group file'}
    assert from_file['task']['group']['network'] == pinned
    narrow = _recipe(tmp_path, families, '--arch-config', '{"hidden_dim": 256}', group=group)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith('[lab] --group')]
    assert lines == ["[lab] --group pair: the command line overrides the group file's arch_config.hidden_dim 768 -> "
                     "256"]
    changed = {d['path'] for d in manifest.diff(from_file, narrow)}
    assert {'networks.student.sources.arch_config', 'networks.student.config.hidden_dim',
            'arguments.arch_config'} <= changed
    assert not any(p.startswith('networks.student.config.tokens') for p in changed)      # the file's other keys kept


def test_the_refusals_say_what_to_change(tmp_path):
    # a task drawing every route's states
    with pytest.raises(recipe.Refused, match='no state_routes .* --state-route d3first'):
        train.main(['--name', 'r', '--families', f'ow-start={start_task()}', '--models-dir', str(tmp_path),
                    '--device', 'cpu'])
    # a task's warm_start (the lab never loads it)
    warm = _task(tmp_path, 'warm', warm_start='ow-moblin')
    with pytest.raises(recipe.Refused, match=r'warm_start.*set the task.s warm_start to null.*--allow-warm-start'):
        train.main(['--name', 'r', *_common(tmp_path, f'ow-start@d3first={warm}')])
    recipe.check_warm_start(parse_families([f'ow-start={warm}'], 1), allow=True)
    # a task that plays some episodes with CLIP masked (a bare `clips: true` is half): the owner's decision
    half = _task(tmp_path, 'clips-half', clips=True)
    with pytest.raises(recipe.Refused, match=r'ow-start@d3first \(50%\).*CLIP masked.*--allow-clips-off'):
        train.main(['--name', 'r', *_common(tmp_path, f'ow-start@d3first={half}')])
    recipe.check_clips_off(parse_families([f'ow-start={half}'], 1), allow=True)
    recipe.check_clips_off(parse_families([f'ow-start={start_task()}'], 1), allow=False)     # clips on throughout
    # tasks that disagree on a switch
    off = _task(tmp_path, 'target-off', obs={'target': False})
    with pytest.raises(recipe.Refused, match=r'obs\.target: True in ow-start; False in ow-start@d3first'):
        train.main(['--name', 'r', *_common(tmp_path, f'ow-start@d3first={off}')])
    # the network reads a block its tasks leave at zero, or the tasks fill one it does not read
    tokens = json.dumps({'tokens': ['type', 'features', 'rel', 'threat'], 'hidden_dim': 32})
    with pytest.raises(recipe.Refused, match='reads entity_threat, which obs.threat fills, and obs.threat is off'):
        train.main(['--name', 'r', *_common(tmp_path), '--arch', 'hitnet', '--arch-config', tokens])
    threat = _task(tmp_path, 'threat', obs={'threat': True})
    with pytest.raises(recipe.Refused, match=r"obs\.threat is on in the tasks and the network \(zelda\) reads none"):
        train.main(['--name', 'r', '--families', f'ow-start={threat}', '--all-routes', '--models-dir', str(tmp_path),
                    '--device', 'cpu'])
    both = _task(tmp_path, 'both', obs={'threat': True, 'chase': True})
    generation = recipe.create_network('hitnet', {'tokens': ['type', 'features', 'rel', 'threat', 'chase'],
                                                  'feed': True}, parse_families([f'ow-start={both}'], 1))
    assert {'entity_threat', 'chase', 'entity_chase'} <= recipe.network_reads(generation)


@pytest.mark.parametrize('flag', ['--name', '--run-id'])
def test_a_name_no_team_spec_could_hold_is_refused_at_once(flag, capsys):
    """A team spec splits on '+' (``store.parse_team_spec``): a run named with one could never be chained or judged."""
    argv = ['--name', 'zol-skg', '--families', 'zol', flag, 'zol+skg']
    with pytest.raises(SystemExit) as stopped:
        train.parse_args(argv)
    assert stopped.value.code == 2
    assert f"{flag}: '+' separates the slots of a team spec" in capsys.readouterr().err


def _demo_file(path, network, zero=(), drop=(), shapes=None, switches=None):
    """A demonstration file holding every key ``network`` reads but ``drop``, ``zero`` all zeros, the rest ones;
    ``shapes`` a key's block shape other than today's; ``switches`` the ``obs:`` switches it states."""
    from triforce.demos import write_demos
    spec = native_spec()
    rows = 4
    arrays = {}
    for key in recipe.network_reads(network) - set(drop):
        shape = (rows, *(shapes or {}).get(key, spec[key]['shape']))
        arrays[f'obs/{key}'] = (np.zeros if key in zero else np.ones)(shape, dtype=np.int64 if spec[key]['vocab']
                                                                       else np.float32)
    arrays['mask'] = np.ones((rows, 143), dtype=bool)
    arrays['actions'] = np.zeros((rows, 3), dtype=np.int64)
    write_demos(path, arrays, switches)
    return str(path)


def test_demonstrations_recorded_without_a_key_the_network_reads_are_refused(tmp_path):
    both = _task(tmp_path, 'both', obs={'threat': True, 'chase': True})
    families = parse_families([f'ow-start={both}'], 1)
    network = recipe.create_network('hitnet', {'tokens': ['type', 'features', 'rel', 'threat', 'chase']}, families)
    good = _demo_file(tmp_path / 'good.npz', network)
    recipe.check_demos(network, families, [good])
    old = _demo_file(tmp_path / 'old.npz', network, drop=('chase', 'entity_chase'))
    with pytest.raises(recipe.Refused, match=r'old\.npz: no chase, entity_chase'):
        recipe.check_demos(network, families, [good, old])
    off = _demo_file(tmp_path / 'off.npz', network, zero=('entity_threat',))
    with pytest.raises(recipe.Refused, match=r'off\.npz: entity_threat all zeros \(recorded with obs\.threat off\)'):
        recipe.check_demos(network, families, [off])
    # A room with no grid-point walker (0x17's Boulders and Zora) leaves `entity_chase` empty while `chase` is filled:
    # the switch was on. Both chase blocks empty is a file recorded with it off.
    no_walker = _demo_file(tmp_path / 'no_walker.npz', network, zero=('entity_chase',))
    recipe.check_demos(network, families, [good, no_walker])
    chase_off = _demo_file(tmp_path / 'chase_off.npz', network, zero=('chase', 'entity_chase'))
    with pytest.raises(recipe.Refused, match=r'chase_off\.npz: chase, entity_chase all zeros \(recorded with '
                                             r'obs\.chase off\)'):
        recipe.check_demos(network, families, [chase_off])
    narrow = _demo_file(tmp_path / 'narrow.npz', network, shapes={'room_state': [91]})
    with pytest.raises(recipe.Refused, match=r"narrow\.npz: room_state \[91\] \(today's \[92\]\): recorded on another "
                                             r"observation schema"):
        recipe.check_demos(network, families, [good, narrow])


def test_a_file_that_states_its_switches_is_judged_by_them(tmp_path):
    """A mined room with no threatening monster (an entrance hall, a cave) holds `entity_threat` all zeros with the
    threat switch on: its stated switches pass it; a file stating the switch off is refused whatever its rows hold."""
    both = _task(tmp_path, 'both', obs={'threat': True, 'chase': True})
    families = parse_families([f'ow-start={both}'], 1)
    network = recipe.create_network('hitnet', {'tokens': ['type', 'features', 'rel', 'threat', 'chase']}, families)
    empty = _demo_file(tmp_path / 'empty.npz', network, zero=('entity_threat',),
                       switches={'threat': True, 'chase': True})
    recipe.check_demos(network, families, [empty])
    off = _demo_file(tmp_path / 'off.npz', network, switches={'threat': False, 'chase': True})
    with pytest.raises(recipe.Refused, match=r'off\.npz: recorded with obs\.threat off \(its obs_switches\)'):
        recipe.check_demos(network, families, [off])


def _stop_at(monkeypatch, iteration: int):
    """SIGTERM this process right after iteration ``iteration``'s metrics are written: the queue's stop, mid-run."""
    original = MetricsLogger.log

    def log(self, it, steps, metrics):
        original(self, it, steps, metrics)
        if it == iteration:
            os.kill(os.getpid(), signal.SIGTERM)
    monkeypatch.setattr(MetricsLogger, 'log', log)


def test_a_stopped_run_resumes_to_the_same_iterations_and_steps_as_one_straight_through(tmp_path, monkeypatch):
    """Four iterations straight against two, a SIGTERM, then ``--resume`` for the rest: the same iteration and step
    counts (the weights are not compared: the resumed pools draw fresh episodes, ``RESUME_SEED_STRIDE``)."""
    extra = ['--sampling', 'need', '--need-target', '1.0', '--save-every', '1']
    straight = _run(tmp_path, 'straight', *extra, seed='9', iterations='4')
    with monkeypatch.context() as patch:
        _stop_at(patch, 2)
        stopped = _run(tmp_path, 'r1', *extra, seed='9', iterations='4')
    assert json.loads((stopped / 'train_summary.json').read_text())['status'] == 'interrupted'
    saved = registry.load_checkpoint(stopped)
    assert saved['iterations'] == 2 and saved['lab']['sampler'] is not None
    assert (stopped / 'tasks' / 'ow-start' / 'curriculum.json').is_file()
    with pytest.raises(recipe.Refused, match='learning_rate'):
        _run(tmp_path, 'r1', *extra, '--resume', 'gen/r1', '--learning-rate', '0.001', seed='9', iterations='4')
    resumed = _run(tmp_path, 'r1', *extra, '--resume', 'gen/r1', seed='9', iterations='4')
    assert resumed == stopped
    mine, theirs = (json.loads((run / 'train_summary.json').read_text()) for run in (resumed, straight))
    assert (mine['status'], mine['iterations'], mine['steps'], mine['start_iteration']) == (
        'completed', theirs['iterations'], theirs['steps'], 2)
    assert [json.loads(line)['iteration'] for line in (resumed / 'metrics.jsonl').read_text().splitlines()] == [
        1, 2, 3, 4]
    record = json.loads((resumed / 'run.json').read_text())
    assert [(r['iteration'], r['previous']['status']) for r in record['resumes']] == [(2, 'interrupted')]
    assert record['resumes'][0]['seeds']['pools'] == 9 + train.RESUME_SEED_STRIDE * 2
    assert registry.load_checkpoint(resumed)['iterations'] == 4
    with pytest.raises(SystemExit, match='the run ended'):
        _run(tmp_path, 'r1', *extra, '--resume', 'gen/r1', seed='9', iterations='4')


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """An empty store root (as ``tests/test_store.py``'s), its team variable restored after the test."""
    root = tmp_path / 'shared'
    monkeypatch.setenv(paths.SHARED_ENV, str(root))
    monkeypatch.setenv(store.TEAM_ENV, 'recorded-so-it-is-restored')
    monkeypatch.delenv(store.TEAM_ENV)
    monkeypatch.setattr(store, '_TEAMS', {})
    monkeypatch.setattr(store, '_VIEWS', {})
    store.init()
    yield root
    store.make_writable(root)


def test_an_interrupted_store_run_stays_open_and_resumes_then_seals(shared, tmp_path, monkeypatch):
    teacher = store.allocate_run('ow-start', 't')
    torch.save({'state_dict': {}, 'tag': 't'}, teacher.path / 'ckpt.pt')
    store.seal_run(teacher)
    store.create_team('t1', {'ow-start': store.slot_of(teacher)}, 'test')
    argv = ['--name', 'gen', '--run-id', 'r1', '--team', 't1', '--families', f'ow-start={start_task()}',
            '--parallel', '1', '--steps-per-update', '32', '--device', 'cpu', '--all-routes', '--no-curriculum',
            '--seed', '5', '--iterations', '3']
    with monkeypatch.context() as patch:
        _stop_at(patch, 1)
        out = train.main(argv)
    run = store.Run('gen', 'r1')
    assert out == run.path and store.get_run(run)['status'] == store.OPEN
    assert registry.load_checkpoint(out)['iterations'] == 1
    out = train.main([*argv, '--resume', 'gen/r1'])
    assert store.get_run(run)['status'] == store.SEALED
    assert json.loads((out / 'train_summary.json').read_text())['iterations'] == 3
    # The training's health went into the run before it was sealed (lab.health; too few episodes: unjudged).
    written = json.loads((out / 'health.json').read_text())
    assert written['final'] == 3 and written['settings']['schema'] == written['schema']


def test_a_store_run_loaded_from_a_store_run_records_its_parent_and_the_files_hash(shared, tmp_path):
    """``lab.train --team T --load NAME/RUN`` (the PPO arms from ``gen1-one/c1-768``): the new store run's parent is
    the loaded run, its ``parent_sha1`` the hash of the file loaded (FableTraining: no parent was recorded)."""
    teacher = store.allocate_run('ow-start', 't')
    registry.save_checkpoint('ow-start', 't', random_network(3), root=paths.runs_dir())
    sealed = store.seal_run(teacher)
    store.create_team('t1', {'ow-start': store.slot_of(teacher)}, 'test')
    train.main(['--name', 'gen', '--run-id', 'r2', '--team', 't1', '--families', f'ow-start={start_task()}',
                '--parallel', '1', '--steps-per-update', '32', '--device', 'cpu', '--all-routes', '--no-curriculum',
                '--seed', '5', '--iterations', '1', '--load', 'ow-start/t'])
    row = store.get_run(store.Run('gen', 'r2'))
    assert row['parent'] == 'ow-start/t' and row['parent_sha1'] == sealed['sha1']


def test_a_resume_crossing_the_hold_keeps_the_schedule_and_records_what_except_changed(tmp_path, monkeypatch):
    """A run stopped at iteration 2 of 4 (hold 1, fade 2, floor 0.25) and resumed with ``--except teacher_floor
    --teacher-floor 0.5``: the first resumed update uses ``teacher_coeff(args, 3)`` of the resumed flags, and the
    resume entry of ``run.json`` records the changed settings (``changed``, ``except``) and the rehearsal seeds."""
    registry.save_checkpoint('ow-start', 'teach-a', random_network(1), root=tmp_path)
    registry.promote('ow-start', 'teach-a', tmp_path)
    extra = ['--teacher-coeff', '1.0', '--teacher-hold', '1', '--teacher-fade', '2', '--save-every', '1',
             '--allow-unhealthy-teacher', 'ow-start']
    with monkeypatch.context() as patch:
        _stop_at(patch, 2)
        stopped = _run(tmp_path, 'h1', *extra, '--teacher-floor', '0.25', seed='9', iterations='4')
    assert registry.load_checkpoint(stopped)['iterations'] == 2
    with pytest.raises(recipe.Refused, match='floor'):
        _run(tmp_path, 'h1', *extra, '--teacher-floor', '0.5', '--resume', 'gen/h1', seed='9', iterations='4')
    resumed = _run(tmp_path, 'h1', *extra, '--teacher-floor', '0.5', '--resume', 'gen/h1', '--except',
                   'teacher_floor,floor', iterations='4', seed='9')
    lines = [json.loads(line) for line in (resumed / 'metrics.jsonl').read_text().splitlines()]
    coeffs = {line['iteration']: line.get('metrics', line)['charts/teacher_coeff'] for line in lines}
    now = train.parse_args(['--name', 'x', '--families', 'zol', *extra, '--teacher-floor', '0.5'])
    assert coeffs == {1: 1.0, 2: 0.5, 3: train.teacher_coeff(now, 3), 4: train.teacher_coeff(now, 4)} == {
        1: 1.0, 2: 0.5, 3: 0.5, 4: 0.5}
    entry, = json.loads((resumed / 'run.json').read_text())['resumes']
    changed = {c['path']: (c['was'], c['now']) for c in entry['changed']}
    assert changed['training.teacher.floor'] == (0.25, 0.5) and changed['arguments.teacher_floor'] == (0.25, 0.5)
    assert entry['except'] == ['teacher_floor', 'floor'] and entry['rehearse_seeds'] is None
    # The teachers' health sits beside the manifest (run.json and each resume), judged again at the resume.
    assert entry['teacher_health']['teachers']['ow-start']['state'] == 'unjudged'
    assert 'teacher_health' not in json.loads((resumed / 'run.json').read_text())['manifest']['networks']


def test_a_rehearsal_of_rows_recorded_with_a_switch_off_is_refused(tmp_path):
    """``--rehearse``: a cache key recorded with a switch off whose block the network reads is refused (its rows
    hold the block as zeros); the keys rehearsed are the ones checked; a cache without ``recorded`` is refused for a
    network reading a switched block, fine for one that reads none."""
    cache = tmp_path / 'cache'
    cache.mkdir()
    fields = [f'obs/{k}' for k in native_spec() if k != 'action_mask'] + ['action_mask', 'teacher_joint']
    recorded = [{'data': 'd', 'key': 'zol@d3first', 'source': 'resets', 'obs': {'threat': True, 'chase': True}},
                {'data': 'd', 'key': 'goriya@d3first', 'source': 'resets', 'obs': {}}]
    (cache / 'cache.json').write_text(json.dumps({'keys': ['goriya@d3first', 'zol@d3first'], 'fields': fields,
                                                  'recorded': recorded}))
    network = recipe.create_network('hitnet', {'tokens': ['type', 'features', 'rel', 'threat', 'chase']})
    with pytest.raises(recipe.Refused, match=r'd/goriya@d3first/resets obs\.threat'):
        recipe.check_rehearsal(network, cache, ['goriya@d3first', 'zol@d3first'])
    recipe.check_rehearsal(network, cache, ['zol@d3first'])
    (cache / 'cache.json').write_text(json.dumps({'keys': ['zol@d3first'], 'fields': fields}))
    with pytest.raises(recipe.Refused, match="no 'recorded'"):
        recipe.check_rehearsal(network, cache, ['zol@d3first'])
    recipe.check_rehearsal(recipe.create_network('zelda', {}), cache, ['zol@d3first'])
    (cache / 'cache.json').write_text(json.dumps({'keys': ['zol@d3first'], 'fields': fields[1:],
                                                  'recorded': recorded}))
    with pytest.raises(recipe.Refused, match=f"no {fields[0][4:]}"):
        recipe.check_rehearsal(network, cache, ['zol@d3first'])


def test_a_rehearsal_of_100_percent_rows_is_refused_to_a_network_without_the_wand(tmp_path):
    """As a demonstration file is: their mask offers swings with the magic wand, whose odds an any% network's third head
    was never trained to give."""
    recorded = [{'data': 'd', 'key': 'zol', 'source': 'resets', 'obs': {'threat': True, 'chase': True}}]
    groups = ['type', 'features', 'rel']
    for wand in (False, True):
        cache = tmp_path / f'cache-{wand}'
        cache.mkdir()
        fields = [f'obs/{k}' for k in recipe.layout({'tokens': ['wand'] if wand else []})] + ['action_mask', 'teacher_joint']
        (cache / 'cache.json').write_text(json.dumps({'keys': ['zol'], 'fields': fields, 'recorded': recorded}))
    network = recipe.create_network('hitnet', {'tokens': groups})
    recipe.check_rehearsal(network, tmp_path / 'cache-False', ['zol'])
    with pytest.raises(recipe.Refused, match='offer the magic wand'):
        recipe.check_rehearsal(network, tmp_path / 'cache-True', ['zol'])
    recipe.check_rehearsal(recipe.create_network('hitnet', {'tokens': [*groups, 'wand']}), tmp_path / 'cache-True', ['zol'])


def test_lab_train_refuses_a_rehearsal_cache_recorded_with_its_students_switch_off(tmp_path):
    """The reviewer's case end to end: a threat-reading hitnet on a threat task, ``--rehearse`` a cache whose source
    recorded no switches on: refused before anything is made (it trained, pulled toward zeros)."""
    task = _task(tmp_path, 'threat', obs={'threat': True})
    cache = tmp_path / 'cache'
    cache.mkdir()
    fields = [f'obs/{k}' for k in native_spec() if k != 'action_mask'] + ['action_mask', 'teacher_joint']
    (cache / 'cache.json').write_text(json.dumps({'keys': ['zol@d3first'], 'fields': fields, 'recorded': [
        {'data': 'd', 'key': 'zol@d3first', 'source': 'resets', 'obs': {}}]}))
    small = {'d_model': 16, 'layers': 1, 'link_out': 16, 'hidden_dim': 32, 'depth': 1, 'hit_dim': 16, 'hit_depth': 1}
    with pytest.raises(recipe.Refused, match=r'zol@d3first/resets obs\.threat'):
        train.main(['--name', 'reh', '--run-id', 'r1', '--families', f'ow-start={task}', '--parallel', '1',
                    '--steps-per-update', '32', '--device', 'cpu', '--models-dir', str(tmp_path / 'models'),
                    '--all-routes', '--iterations', '1', '--arch', 'hitnet', '--arch-config',
                    json.dumps({**small, 'tokens': ['type', 'features', 'threat']}), '--rehearse', str(cache)])
    assert not (tmp_path / 'models' / 'reh').exists()


# darknut@d3first's scripted files before the mined ones (2.0.5.0): what the 2.0.4.0 snapshots hold.
R46_DARKNUT = ['r46-d3-69-in.npz', 'r46-d3-69-out.npz', 'r46-darknut-5b-low.npz', 'r46-darknut-5b-full.npz',
               'r46-darknut-59-b4.npz', 'r46-darknut-59-b8.npz', 'r46-darknut-garden-b0.npz',
               'r46-darknut-garden-b8.npz']


def test_the_darknut_teachers_task_demos_are_accepted_on_todays_observation(monkeypatch):
    """darknut@d3first's ``demos:`` files hold every input the teacher's tokens read, each block as wide as today's
    observation gives it (2.0.2.0: schema 3's ``r45-*`` files lacked ``entity_shooter``; 2.0.4.0: schema 12's
    ``room_state`` was 91 wide against schema 13's 92; both refused by ``check_demos``). 2.0.5.0 (MinedDemos, Dec 14):
    the files are the mined ones (``mined-<door>.npz``, ``visit_index demos``), one group a route step. 2.0.6.0: read
    from the generation's demos snapshot (``GENERATION_DEMOS``, re-rendered under schema 14), not the store's current."""
    from triforce.inputs import MissingInput, task_demos
    from triforce.lab import collect
    from .conftest import REPO_STATES_DIR
    from .test_inputs import GENERATION_DEMOS
    # The generation's harvest is a launch input (`--data harvested=261209-gen4h`, 2.0.4.0), not this checkout's.
    monkeypatch.setattr(collect, 'check_harvested', lambda config, states_dir=None: [])
    group = groups.get('darknut')
    families = parse_families(list(group.members), 1, {}, group.route, curriculum=False,
                              states_dir=str(REPO_STATES_DIR))
    try:
        found, _, names = task_demos(families[0].config,       # the machine's store, read-only
                                     Path.home() / 'triforce-shared' / 'data' / 'demos' / GENERATION_DEMOS)
    except MissingInput as error:
        pytest.skip(f"the demos data is not here: {error}")
    files = [str(path) for path in found]
    assert files and all(Path(file).name.startswith('mined-') for file in files) and len(names) == len(files)
    network = recipe.create_network(group.network['arch'], group.network['arch_config'])
    recipe.check_demos(network, families, files)


def test_a_named_demos_snapshot_is_where_the_task_demos_are_read(tmp_path, monkeypatch):
    """`lab.train --data demos=NAME` (2.0.4.0: 261209-gen7, darknut's files on schema 13, not the store's current):
    the task's `demos.files` are read from that snapshot (`collect.demos_folder`, `inputs.task_demos`), so darknut's
    group passes `check_demos` there while the current snapshot's schema 12 files are refused; the manifest's demos
    entries name the snapshot's files. The task is darknut's with the files it named then (the eight `r46-*`)."""
    from triforce import manifest as manifest_, paths  # pylint: disable=import-outside-toplevel
    from triforce.inputs import task_demos  # pylint: disable=import-outside-toplevel
    from triforce.lab import collect  # pylint: disable=import-outside-toplevel
    from .conftest import REPO_STATES_DIR
    real = Path.home() / 'triforce-shared' / 'data' / 'demos'      # the machine's store, read-only
    if not (real / '261209-gen7').is_dir() or not (real.parent / 'trajectories' / '261209-gen12').is_dir():
        pytest.skip(f"needs the snapshots demos 261209-gen7 and trajectories 261209-gen12 ({real.parent})")
    store = tmp_path / 'store'
    (store / 'data' / 'demos').mkdir(parents=True)
    (store / 'data' / 'demos' / 'gen7').symlink_to(real / '261209-gen7')
    (store / 'data' / 'demos' / 'gen6').symlink_to(real / '261204-gen6')
    (store / 'data' / 'demos' / 'current').write_text('gen6\n', encoding='utf-8')
    (store / 'data' / 'trajectories').mkdir(parents=True)
    (store / 'data' / 'trajectories' / 'gen12').symlink_to(real.parent / 'trajectories' / '261209-gen12')
    monkeypatch.setenv('TRIFORCE_SHARED', str(store))
    monkeypatch.setattr(paths, 'pins', lambda checkout=None: {})        # this store has no snapshot the checkout pins
    monkeypatch.setattr(collect, 'check_harvested', lambda config, states_dir=None: [])
    data = collect.data_options(['demos=gen7', 'trajectories=gen12'])
    assert data == {'demos': 'gen7', 'trajectories': 'gen12'}
    assert collect.demos_folder(data) == store / 'data' / 'demos' / 'gen7'
    assert collect.demos_folder({}) is None
    group = groups.get('darknut')
    families = parse_families(list(group.members), 1, {}, group.route, curriculum=False,
                              states_dir=str(REPO_STATES_DIR), data=data)
    then = families[0].config.replace(demos={'files': R46_DARKNUT, 'coeff': 0.05})
    network = recipe.create_network(group.network['arch'], group.network['arch_config'])
    named = [str(p) for p in task_demos(then, collect.demos_folder(data))[0]]
    assert named and all(Path(p).parent == store / 'data' / 'demos' / 'gen7' for p in named)
    # 2.0.6.0 (schema 14, docs/bomb-proximity.md): gen7's schema 13 files are refused too, each on its own layout;
    # the snapshot read is still the one named, not the current one.
    with pytest.raises(recipe.Refused, match=r"link \[96\] \(today's \[104\]\)"):
        recipe.check_demos(network, families, named)
    current = [str(p) for p in task_demos(then)[0]]
    assert all(Path(p).parent == store / 'data' / 'demos' / 'gen6' for p in current)
    with pytest.raises(recipe.Refused, match=r"room_state \[91\]"):
        recipe.check_demos(network, families, current)
    assert all(e['file'].endswith(Path(p).name) and 'gen7' in e['file']
               for e, p in zip(manifest_.demo_entries(named), named))
