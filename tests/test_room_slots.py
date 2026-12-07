"""The room slot (2.0.3.0, the owner, Dec 7): ``family@route[ROOM]`` plays one room of a family on its route with a
run of its own, over the family's other slots whatever the order a spec names them in (Wallmaster's 1x45 from
``gen3-others/s1b``, its 7x0d from ``gen3-wallmaster/s1``).  Every root is the test's tmp_path."""

import functools
import json

import pytest

from triforce import _native, cli, paths, registry, store
from triforce import runner as runner_module
from triforce.lab import collect
from triforce.runner import Policies, Route, RunnerError, check_team
from triforce.specialist import load_specialist

from .conftest import REPO_STATES_DIR, require_state
from .networks import scripted

ROOM = 'wallmaster@d3first[7x0d]'
PART = 'wallmaster@d3first'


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


def _sealed(family: str, name: str) -> store.Run:
    """A sealed run of a network that waits (a chain's runs stay in their room until their step budget)."""
    run = store.allocate_run(family, name)
    registry.save_checkpoint(family, name, scripted('WAIT 8'), root=paths.runs_dir())
    store.seal_run(run)
    return run


def test_a_room_slot_is_written_in_the_owners_notation():
    assert [store.parse_room(text) for text in ('7x0d', '7X0D', '7:0x0d', '7:0d', 'ox1f', '0x1f', '0:0x1f')] == \
        ['7x0d'] * 4 + ['ox1f'] * 3
    for bad in ('7x8f', '7x0', '10x0d', '0:0x77:cave', 'x0d', '7-0d'):
        with pytest.raises(ValueError, match='owner'):
            store.parse_room(bad)
    assert store.canonical_slot('wallmaster@d3first[7:0x0d]') == ROOM
    assert store.split_slot(ROOM) == ('wallmaster', 'd3first', False) and store.slot_room(ROOM) == '7x0d'
    assert store.slot_room(PART) is None and store.slot_key('wallmaster', 'd3first', room='7:0x0d') == ROOM
    assert store.pointer_name(ROOM) == 'room.d3first.7x0d' and store.pointer_name(PART) == 'promoted.d3first'
    for bad in ('wallmaster[7x0d]', 'wallmaster@d3first:late[7x0d]', 'wallmaster@d3first[7x0d', 'wall]master@d3first'):
        with pytest.raises(store.StoreError, match='bad slot'):
            store.split_slot(bad)
    assert registry.room_policy('wallmaster', 'd3first', '7:0x0d') == ROOM
    assert registry.split_policy(ROOM) == ('wallmaster', 'd3first') and store.split_room(ROOM) == (PART, '7x0d')
    assert registry.canonical_policy('wallmaster@d3first[7:0d]') == ROOM and registry.canonical_policy(PART) == PART
    # The spec: the room's key as the store writes it; a room the family does not play on the route is refused.
    assert store.parse_team_spec('t1+wallmaster@d3first[7:0x0d]=wallmaster/b')[1] == [(ROOM, 'wallmaster/b')]
    assert registry.room_steps('wallmaster', 'd3first', '7x0d') == [173]
    assert registry.room_steps('wallmaster', 'd3first', '1x45') == [76]
    with pytest.raises(store.StoreError, match=r"wallmaster plays no room 3x59 on route d3first \(its rooms there: "
                                               r"1x45, 7x0d\)"):
        store.parse_team_spec('t1+wallmaster@d3first[3x59]=wallmaster/b')
    with pytest.raises(store.StoreError, match='bad slot'):
        store.parse_team_spec('t1+wallmaster@d3first[0:0x77:cave]=wallmaster/b')


def _team(shared):  # pylint: disable=unused-argument
    """t1: wallmaster's d3first slots on ``wallmaster/a``; sealed ``wallmaster/b`` (the room's), ``others/c`` (a
    group's) and ``wallmaster/d``."""
    a, b = _sealed('wallmaster', 'a'), _sealed('wallmaster', 'b')
    c, d = _sealed('others', 'c'), _sealed('wallmaster', 'd')
    store.create_team('t1', {PART: store.slot_of(a), f'{PART}:late': store.slot_of(a)}, 'test')
    return a, b, c, d


def test_room_over_family_over_group_whatever_the_order_written(shared):
    _team(shared)
    assert 'wallmaster@d3first' in [f'{f}@d3first' for f in store.groups()['others'][1]]
    orders = ['t1+@others=others/c+wallmaster@d3first[7x0d]=b',
              't1+wallmaster@d3first[7x0d]=b+@others=others/c',
              't1+wallmaster@d3first[7:0x0d]=wallmaster/b+@others=others/c+wallmaster@d3first:late=d']
    teams = [store.effective_team(spec) for spec in orders]
    for team in teams:
        assert team['slots'][ROOM]['run'] == 'wallmaster/b'           # the room slot: no group or family sets it
        assert team['overrides'][ROOM] == 'wallmaster/b'
        assert team['slots'][PART]['run'] == 'others/c'                # the group over the base's family slot
    assert teams[0]['sha256'] == teams[1]['sha256'] and teams[2]['slots'][f'{PART}:late']['run'] == 'wallmaster/d'
    # Played: the room's key plays 7x0d (step 173), the part's key 1x45 (step 76), whatever the order.
    for index, team in enumerate(teams):
        view = store.write_view(team, shared.parent / f'view{index}')
        assert (view / 'wallmaster' / 'room.d3first.7x0d').read_text().strip() == 'b'
        assert registry.room_promotions('wallmaster', view, 'd3first') == {'7x0d': 'b'}
        assert registry.room_keys('wallmaster', view, 'd3first') == [ROOM]
        assert registry.policy_run(ROOM, view, 'd3first') == 'b' and registry.policy_run(PART, view, 'd3first') == 'c'
        assert registry.policy_checkpoint(ROOM, view, 'd3first').resolve() == \
            store.Run('wallmaster', 'b').path / 'ckpt.pt'
    # The lead's team new takes the slots in any order alike, and refuses a room the family doesn't play.
    from triforce import lead  # pylint: disable=import-outside-toplevel
    assert lead.main(['team', 'new', 't2', '--base', 't1', '--slot', 'wallmaster@d3first[7:0x0d]=wallmaster/b',
                      '--slot', '@others=others/c']) == 0
    assert lead.main(['team', 'new', 't3', '--base', 't1', '--slot', '@others=others/c',
                      '--slot', 'wallmaster@d3first[7x0d]=b']) == 0
    assert store.read_team('t2')['slots'] == store.read_team('t3')['slots'] == teams[0]['slots']
    assert lead.main(['team', 'new', 't4', '--base', 't1', '--slot', 'wallmaster@d3first[3x59]=b']) != 0
    with pytest.raises(paths.MissingError):
        store.read_team('t4')
    # A team made from a models folder reads the room's pointer back.
    assert lead.pointer_slots(shared.parent / 'view0')[ROOM] == ('wallmaster', 'b')


def test_store_teams_shows_a_room_slot(shared, capsys):
    _team(shared)
    from triforce import store_cli  # pylint: disable=import-outside-toplevel
    assert store_cli.main(['teams', 't1+wallmaster@d3first[7x0d]=b']) == 0
    line, = [line for line in capsys.readouterr().out.splitlines() if line.startswith(f'  {ROOM} ')]
    assert 'wallmaster/b' in line and "room 7x0d of d3first (step 173), over wallmaster's other slots" in line


def test_an_old_spec_without_room_slots_resolves_as_before(shared):
    """No room slot: the same slots, overrides, name and hash as the left-to-right rule always gave (a later
    override wins between a group and a family slot), no room pointer in the view, no room key played."""
    a, _, c, d = _team(shared)
    team = store.effective_team('t1+wallmaster@d3first=d+@others=others/c')
    assert team['name'] == 't1+wallmaster@d3first=wallmaster/d+@others=others/c'
    assert team['slots'][PART]['run'] == team['slots'][f'{PART}:late']['run'] == 'others/c'      # the group, later
    later = store.effective_team('t1+@others=others/c+wallmaster@d3first=d')
    assert later['slots'][PART]['run'] == 'wallmaster/d' and later['slots'][f'{PART}:late']['run'] == 'others/c'
    slots = {key: dict(slot) for key, slot in store.read_team('t1')['slots'].items()}
    for key in store.group_slots('others'):
        slots[key] = store.slot_of(c)
    slots[PART] = store.slot_of(d)
    assert later['slots'] == slots and later['sha256'] == store._team_sha256(slots)  # pylint: disable=protected-access
    assert not any(store.slot_room(key) for key in later['slots'])
    view = store.write_view(later, shared.parent / 'view')
    assert not list(view.glob('*/room.*'))
    assert registry.room_keys('wallmaster', view, 'd3first') == []
    policies = Policies(view, names=['wallmaster'], route='d3first')
    assert policies.names == ['wallmaster', PART]
    assert registry.policy_run(PART, view, 'd3first') == 'd' and a.name == 'a'


def test_policies_and_check_team_play_the_room_slot(shared):
    _team(shared)
    view = store.write_view(store.effective_team('t1+wallmaster@d3first[7x0d]=b'), shared.parent / 'view')
    policies = Policies(view, names=['wallmaster'], route='d3first')
    assert policies.names == ['wallmaster', PART, ROOM]
    assert policies.described[ROOM]['run'] == 'b' and policies.described[PART]['run'] == 'a'
    # A family's override plays every room of the family; the room's own override plays its room alone.
    other = str(store.Run('wallmaster', 'd').path)
    assert Policies(view, {'wallmaster': other}, names=['wallmaster'], route='d3first').names == ['wallmaster']
    both = Policies(view, {'wallmaster@d3first[7:0x0d]': other}, names=['wallmaster'], route='d3first')
    assert both.names == ['wallmaster', PART, ROOM] and both.checkpoints[ROOM] == other
    with pytest.raises(RunnerError, match='plays no room 3x59'):
        Policies(view, {'wallmaster@d3first[3x59]': other}, names=['wallmaster'], route='d3first')
    with pytest.raises(RunnerError, match='only on the route it names'):
        Policies(view, {ROOM: other}, names=['wallmaster'], route='d2first')
    # Missing is an error: a room slot without a network is refused before anything plays.
    route = Route.load('d3first', start_from=str(require_state('d3first_7_0dw_0')), stop_step=174)
    check_team(route, policies)
    with pytest.raises(RunnerError, match=r'wallmaster@d3first\[7x0d\] \(step 173'):
        check_team(route, type('P', (), {'names': ['wallmaster', PART], 'missing': {ROOM: 'gone'}})())


def test_a_two_run_chain_plays_each_room_by_its_own_run(shared, monkeypatch, tmp_path):
    """The team of the ask: 1x45 by the family's slot (``wallmaster/a``), 7x0d by the room slot (``wallmaster/b``),
    the spec naming the room slot first.  Each chain of 2 runs: the room record's policy, the chain's provenance and
    manifest, and every decision of the replays name the run that played it."""
    _team(shared)
    monkeypatch.setattr(runner_module, 'Runner', functools.partial(runner_module.Runner, max_steps=8))
    spec = 't1+wallmaster@d3first[7x0d]=b+wallmaster@d3first=a'
    played = {}
    for state, stop, room in (('d3first_1_45w_0', 77, '1x45'), ('d3first_7_0dw_0', 174, '7x0d')):
        output, folder = tmp_path / f'{room}.jsonl', tmp_path / f'replays-{room}'
        assert cli.main(['eval-chain', '--team', spec, '--route', 'd3first', '--from', str(require_state(state)),
                         '--stop-at', f'step:{stop}', '--runs', '2', '--parallel', '2', '--no-log',
                         '--output', str(output), '--replays', str(folder)]) == 0
        runs = [json.loads(line) for line in output.read_text().splitlines()]
        assert len(runs) == 2
        policies = {r['rooms'][0].get('policy') for r in runs}
        meta = json.loads(cli.meta_path(output).read_text())
        models = {m['name']: m for m in meta['provenance']['models']}
        networks = meta['manifest']['networks']
        assert models[ROOM]['run'] == networks[ROOM]['run'] == 'b'
        assert models[PART]['run'] == networks[PART]['run'] == 'a'
        replayed = set()
        for path in sorted(folder.iterdir()):
            recording = _native.Replay(path.read_bytes())
            names = {m['index']: (m['name'], m.get('run')) for m in recording.meta['models']}
            replayed |= {names[int(i)] for i in recording.decisions()['policy']}
        assert len(list(folder.iterdir())) == 2
        played[room] = (policies, replayed)
    assert played['1x45'] == ({PART}, {(PART, 'a')})
    assert played['7x0d'] == ({ROOM}, {(ROOM, 'b')})


def test_stage_two_records_a_room_by_its_own_teacher(shared, tmp_path):
    """``lab.collect``: a room slot's key plays its room alone and its family's key the other rooms (each room's rows
    its own teacher's); a key whose family's room slot the team plays is refused without the room's key."""
    _team(shared)
    view = store.write_view(store.effective_team('t1+wallmaster@d3first[7x0d]=b'), shared.parent / 'view')
    task = load_specialist(collect.task_yaml(PART))         # wallmaster's d3first task: 1x45 and 7x0d
    assert task.curriculum.enabled and task.rooms == [(1, 0x45, False), (7, 0x0d, False)]
    room = collect.room_task(task, ROOM, [PART, ROOM], REPO_STATES_DIR)
    rest = collect.room_task(task, PART, [PART, ROOM], REPO_STATES_DIR)
    assert room.rooms == [(7, 0x0d, False)] and rest.rooms == [(1, 0x45, False)]
    assert room.start_states == ['7_0d*_[0-9]'] and rest.start_states == ['1_45*_[0-9]']
    assert not room.curriculum.enabled and rest.curriculum.enabled     # 7x0d is untracked (Stage84): no track
    assert collect.room_task(task, PART, [PART], REPO_STATES_DIR) is task
    families = collect.parse_families([PART, 'wallmaster@d3first[7:0x0d]'], 2, curriculum=False,
                                      states_dir=REPO_STATES_DIR)
    assert [(f.key, f.config.rooms) for f in families] == [(PART, [(1, 0x45, False)]), (ROOM, [(7, 0x0d, False)])]
    chosen = collect.teacher_paths([PART, ROOM], view, route='d3first')
    assert chosen[ROOM].resolve() == store.Run('wallmaster', 'b').path / 'ckpt.pt'
    assert chosen[PART].resolve() == store.Run('wallmaster', 'a').path / 'ckpt.pt'
    with pytest.raises(SystemExit, match=r'plays wallmaster@d3first\[7x0d\] by a room slot of its own'):
        collect.teacher_paths([PART], view, route='d3first')
    assert collect.teacher_paths([PART], view, {PART: 'x.pt'}, 'd3first') == {PART: 'x.pt'}
