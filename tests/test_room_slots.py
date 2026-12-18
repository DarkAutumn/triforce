"""The room slot (2.0.3.0, the owner, Dec 7): ``family@route[ROOM]`` plays one room of a family on its route with a
run of its own, over the family's other slots whatever the order a spec names them in (Wallmaster's 1x45 from
``gen3-others/s1b``, its 7x0d from ``gen3-wallmaster/s1``).  Every root is the test's tmp_path."""

import functools
import json

import pytest

from triforce import _native, cli, paths, registry, store
from triforce import runner as runner_module
from triforce.lab import collect
from triforce.lab import groups as lab_groups
from triforce.runner import Policies, Route, RunnerError, check_team
from triforce.specialist import load_specialist

from .conftest import REPO_STATES_DIR, require_state
from .networks import scripted

ROOM = 'wallmaster@d3first[7x0d]'
PART = 'wallmaster@d3first'


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """An empty store root (as ``tests/test_store.py``'s), its team variable restored after the test, and a groups file
    whose ``others`` holds Wallmaster as it did through 2.0.4.0 (a group of a family with a room slot: the order the
    precedence below is about; 2.0.5.0's file has each Wallmaster room a teacher of its own)."""
    root = tmp_path / 'shared'
    monkeypatch.setenv(paths.SHARED_ENV, str(root))
    monkeypatch.setenv(store.TEAM_ENV, 'recorded-so-it-is-restored')
    monkeypatch.delenv(store.TEAM_ENV)
    monkeypatch.setattr(store, '_TEAMS', {})
    monkeypatch.setattr(store, '_VIEWS', {})
    groups_file = tmp_path / 'groups.yaml'
    groups_file.write_text("route: d3first\nteachers:\n  others:\n    members: [pols-voice@d3first, wallmaster@d3first, "
                           "lanmola@d3first, patra@d3first]\n")
    monkeypatch.setattr(lab_groups, 'GROUPS_FILE', groups_file)
    store.init()
    yield root
    store.make_writable(root)


def _sealed(family: str, name: str, action: str = 'WAIT 8') -> store.Run:
    """A sealed run of a network that plays ``action`` (a wait: a chain's runs stay in their room until their step
    budget)."""
    run = store.allocate_run(family, name)
    registry.save_checkpoint(family, name, scripted(action), root=paths.runs_dir())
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
    """t1: wallmaster's d3first slots on ``wallmaster/a``; sealed ``wallmaster/b`` (the room's: it waits 4 frames a
    decision where the others wait 8), ``others/c`` (a group's) and ``wallmaster/d``."""
    a, b = _sealed('wallmaster', 'a'), _sealed('wallmaster', 'b', 'WAIT 4')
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


def test_a_family_whose_every_room_is_a_room_slot_loads_neither_of_its_own_keys(shared):
    """2.0.5.0: Wallmaster's 1x45 and 7x0d are each a teacher of its own, so a team whose two room slots are set
    plays the family's own keys nowhere on the route; a base's network left in them (2.0.2.0's, an older schema) is
    neither loaded nor checked."""
    _, b, _, d = _team(shared)
    rooms = [ROOM, 'wallmaster@d3first[1x45]']
    assert registry.rooms_cover('wallmaster', 'd3first', rooms)
    assert not registry.rooms_cover('wallmaster', 'd3first', [ROOM])
    view = store.write_view(store.effective_team('t1+wallmaster@d3first[7x0d]=b+wallmaster@d3first[1x45]=d'),
                            shared.parent / 'view')
    policies = Policies(view, names=['wallmaster'], route='d3first')
    assert policies.names == sorted(rooms)
    assert policies.described[ROOM]['run'] == b.name
    assert policies.described['wallmaster@d3first[1x45]']['run'] == d.name
    check_team(Route.load('d3first', start_from=str(require_state('d3first_7_0dw_0')), stop_step=174), policies)


def test_a_two_run_chain_plays_each_room_by_its_own_run(shared, monkeypatch, tmp_path):
    """The team of the ask: 1x45 by the family's slot (``wallmaster/a``), 7x0d by the room slot (``wallmaster/b``),
    the spec naming the room slot first.  Each chain of 2 runs: the room record's policy, the chain's provenance and
    manifest, and every decision of the replays name the run that played it, and the actions taken are that run's
    (``b`` waits 4 frames, ``a`` 8: the weights that acted, not only the names recorded)."""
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
        replayed, actions = set(), set()
        for path in sorted(folder.iterdir()):
            recording = _native.Replay(path.read_bytes())
            names = {m['index']: (m['name'], m.get('run')) for m in recording.meta['models']}
            decisions = recording.decisions()
            replayed |= {names[int(i)] for i in decisions['policy']}
            actions |= {tuple(int(x) for x in row) for row in decisions['action']}
        assert len(list(folder.iterdir())) == 2
        played[room] = (policies, replayed, actions)
    assert played['1x45'][:2] == ({PART}, {(PART, 'a')})
    assert played['7x0d'][:2] == ({ROOM}, {(ROOM, 'b')})
    assert played['1x45'][2] and played['7x0d'][2] and not played['1x45'][2] & played['7x0d'][2]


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
    # Without a route (a bare key, its states on no one route): refused all the same.
    with pytest.raises(SystemExit, match=r'plays wallmaster@d3first\[7x0d\] by a room slot of its own'):
        collect.teacher_paths(['wallmaster'], view)


def test_room_task_keeps_a_familys_caves():
    """A cave has no room slot: with 0x21's room slot the family's key keeps 0x21's cave, flag and all, and its
    states (``d3first_0_21cave_0``), and the room's key has 0x21 alone (``d3first_0_21s_0``, ``_0_21c_0``)."""
    task = load_specialist('ow-ghini').replace(rooms=['(0, 0x21)', '(0, 0x21, cave)'], start_states=['0_21*_0'],
                                              state_routes=['d3first'])
    keys = ['ow-ghini@d3first', 'ow-ghini@d3first[ox21]']
    rest = collect.room_task(task, keys[0], keys, REPO_STATES_DIR)
    assert rest.rooms == [(0, 0x21, True)] and rest.start_states == ['d3first_0_21cave_0']
    room = collect.room_task(task, keys[1], keys, REPO_STATES_DIR)
    assert room.rooms == [(0, 0x21, False)] and room.start_states == ['d3first_0_21c_0', 'd3first_0_21s_0']


def test_a_team_file_spells_a_room_slot_so_old_readers_refuse_it(shared):
    """On disk a room slot's key starts with ``@`` (``store.DISK_ROOM_PREFIX``): code from before room slots splits a
    slot on its first ``@``, finds no family and refuses the team ("bad slot") instead of playing the room with the
    family's slot.  ``read_team`` gives the key back as in memory; the hash is the in-memory slots'."""
    a, b, _, _ = _team(shared)
    made = store.create_team('t2', {PART: store.slot_of(a), ROOM: store.slot_of(b)}, 'test')
    written = json.loads(paths.team_file('t2').read_text())
    assert sorted(written['slots']) == [f'@{ROOM}', PART] and written['sha256'] == made['sha256']
    with pytest.raises(store.StoreError, match='bad slot'):
        store.split_slot(f'@{ROOM}')            # as the old split_slot does: an empty family
    team = store.read_team('t2')
    assert sorted(team['slots']) == [PART, ROOM] and team['slots'] == made['slots']
    assert team['sha256'] == store._team_sha256(team['slots'])  # pylint: disable=protected-access
    assert store.effective_team('t2')['slots'] == team['slots']
    assert sorted(json.loads(paths.team_file('t1').read_text())['slots']) == [PART, f'{PART}:late']   # as before


def test_an_inherited_room_slot_is_named_again_or_dropped(shared):
    """A base team's room slot outlives no new run of its family on its route unseen: an override that sets the
    family's slot there (its own or a group's) is refused unless the room slot is named again or dropped (``=-``)."""
    a, b, c, d = _team(shared)
    store.create_team('t2', {PART: store.slot_of(a), ROOM: store.slot_of(b)}, 'test')
    for spec in ('t2+@others=others/c', 't2+wallmaster@d3first=d'):
        with pytest.raises(store.StoreError, match=r'room slot wallmaster@d3first\[7x0d\] \(wallmaster/b\) comes '
                                                   r'from the base team'):
            store.effective_team(spec)
    named = store.effective_team('t2+@others=others/c+wallmaster@d3first[7x0d]=d')
    assert named['slots'][ROOM]['run'] == 'wallmaster/d' and named['slots'][PART]['run'] == 'others/c'
    dropped = store.effective_team('t2+wallmaster@d3first[7:0x0d]=-+@others=others/c')
    assert ROOM not in dropped['slots'] and dropped['overrides'][ROOM] == '-'
    assert dropped['name'] == 't2+wallmaster@d3first[7x0d]=-+@others=others/c'
    assert store.effective_team('t2+wallmaster=d')['slots'][ROOM]['run'] == 'wallmaster/b'    # the bare slot: d2first
    with pytest.raises(store.StoreError, match='no such room slot'):
        store.effective_team('t1+wallmaster@d3first[7x0d]=-')
    with pytest.raises(store.StoreError, match='only a room slot is dropped'):
        store.effective_team('t2+wallmaster@d3first=-')
    from triforce import lead  # pylint: disable=import-outside-toplevel
    assert lead.main(['team', 'new', 't3', '--base', 't2', '--slot', '@others=others/c']) != 0
    assert lead.main(['team', 'new', 't3', '--base', 't2', '--slot', '@others=others/c',
                      '--slot', 'wallmaster@d3first[7x0d]=-']) == 0
    assert ROOM not in store.read_team('t3')['slots'] and c.name == 'c'


def test_a_part_override_the_teams_room_slot_would_hide_is_refused(shared):
    """``--checkpoint wallmaster@d3first=X`` with a team that plays 7x0d by a room slot: X would never play 7x0d.
    Refused unless the room's key is overridden too (or the family's)."""
    _team(shared)
    view = store.write_view(store.effective_team('t1+wallmaster@d3first[7x0d]=b'), shared.parent / 'view')
    other = str(store.Run('wallmaster', 'd').path)
    with pytest.raises(RunnerError, match=r'wallmaster@d3first is overridden, but the team plays '
                                          r'wallmaster@d3first\[7x0d\] by a room slot'):
        Policies(view, {PART: other}, names=['wallmaster'], route='d3first')
    both = Policies(view, {PART: other, ROOM: other}, names=['wallmaster'], route='d3first')
    assert both.checkpoints[PART] == both.checkpoints[ROOM] == other


def test_select_replaces_the_start_rooms_slot(shared, tmp_path):
    """``triforce select``'s candidates from 7x0d replace the team's room slot there, and its promoted baseline is
    that slot's run (a part override would never play the room)."""
    from triforce import select_checkpoint  # pylint: disable=import-outside-toplevel
    _team(shared)
    view = store.write_view(store.effective_team('t1+wallmaster@d3first[7x0d]=b'), shared.parent / 'view')
    args = select_checkpoint.build_parser().parse_args(
        ['wallmaster', 'd', '--from', 'd3first_7_0dw_0', '--route', 'd3first', '--models-dir', str(view),
         '--chains-dir', str(tmp_path / 'chains'), '--stop-at', 'step:174'])
    plan, pool = select_checkpoint.build_plan(args)
    assert plan.policy == ROOM
    promoted, = [c for c in pool if c.label == select_checkpoint.PROMOTED]
    assert promoted.path.resolve() == store.Run('wallmaster', 'b').path / 'ckpt.pt'
    args.start_from = 'd3first_1_45w_0'
    args.stop_at = 'step:77'
    assert select_checkpoint.build_plan(args)[0].policy == PART


def test_select_refuses_a_team_override_its_segment_never_plays(shared, tmp_path, monkeypatch, capsys):
    """Scope88: a selection whose team spec overrides a family its segment never plays exits 2 before it announces
    its work; one whose spec plays there goes on."""
    from triforce import select_checkpoint  # pylint: disable=import-outside-toplevel
    _team(shared)
    _sealed('patra', 'x')

    def announce(*_):
        raise SystemExit('announced')
    monkeypatch.setattr(select_checkpoint, 'announce', announce)
    argv = ['wallmaster', 'd', '--from', str(require_state('d3first_7_0dw_0')), '--route', 'd3first', '--chains-dir',
            str(tmp_path / 'chains'), '--stop-at', 'step:174']
    assert select_checkpoint.main([*argv, '--team', 't1+wallmaster@d3first[7x0d]=b+patra@d3first=patra/x']) == 2
    assert 'patra plays no step of this chain' in capsys.readouterr().err
    monkeypatch.setattr(store, '_TEAMS', {})
    with pytest.raises(SystemExit, match='announced'):
        select_checkpoint.main([*argv, '--team', 't1+wallmaster@d3first[7x0d]=b'])


def test_the_bench_plays_a_room_slots_entries_by_its_run(shared):
    """``lab.bench --team``: an entry in a room the team plays by a room slot is that slot's; an entry over that room
    and another is refused; the team's keys end with its room slots, and a manifest entry a key keeps its rooms."""
    from triforce.lab import bench  # pylint: disable=import-outside-toplevel
    _team(shared)
    view = store.write_view(store.effective_team('t1+wallmaster@d3first[7x0d]=b'), shared.parent / 'view')
    room_entry = {'key': PART, 'states': ['harvested-rooms/wallmaster/d3first_7_0dw_h380021_15']}
    other_entry = {'key': PART, 'states': ['harvested/wallmaster/d3first_1_45w_h60061_15']}
    assert bench.team_entry_key(room_entry, view, 'd3first') == ROOM
    assert registry.policy_checkpoint(ROOM, view, 'd3first').resolve() == \
        store.Run('wallmaster', 'b').path / 'ckpt.pt'
    assert bench.team_entry_key(other_entry, view, 'd3first') == PART
    with pytest.raises(SystemExit, match='no one network plays it'):
        bench.team_entry_key({'key': PART, 'states': room_entry['states'] + other_entry['states']}, view, 'd3first')
    keys = bench.team_keys(view)
    assert keys == [ROOM]           # t1 has no bare slot, so no family key (team_keys' rule); its room slot last
    states = room_entry['states'] + other_entry['states']
    assert bench.room_states(ROOM, keys, states, 'd3first') == room_entry['states']
    assert bench.room_states(PART, keys, states, 'd3first') == other_entry['states']
    assert bench.room_states('wallmaster', keys, states, 'd3first') == other_entry['states']


def test_the_canary_expects_the_room_slot_on_its_step():
    """``run_stats``: 20 visits of 7x0d (step 173) played by the room slot: no canary for the part's key, which no
    step of the span plays; none played by it (another network did): the room slot's canary."""
    from triforce import run_stats  # pylint: disable=import-outside-toplevel
    steps = _native.route_steps('d3first')
    stats = {'rate': {'n': 20, 'successes': 10, 'rate': 0.5}, 'endings': {'errors': 0, 'stuck': 0},
             'records': {'counters': 'round40'}, 'by_step': {'173': {'room': '7:0x0d', 'exits': 0}},
             'by_family': {'wallmaster': {'visits': 20}},
             'provenance': {'route': 'd3first', 'stop_step': 174, 'clips': True,
                            'team': {'wallmaster': {}, PART: {}, ROOM: {}}}}

    def runs(policy):
        room = {'specialist': 'wallmaster', 'level': 7, 'room': '0x0d', 'in_cave': False, 'step': 173,
                'outcome': 'exit-correct', 'decisions': {'n': 5}, **({'policy': policy} if policy else {})}
        return [{'rooms': [room]} for _ in range(20)]
    names = lambda flags: [f['code'] for f in flags]  # noqa: E731
    until = registry.own_models_until('d3first')
    assert 'network-no-decisions' not in names(run_stats.chain_flags(stats, steps, until, runs(ROOM)))
    flagged = run_stats.chain_flags(stats, steps, until, runs(PART))
    assert [f['text'] for f in flagged if f['code'] == 'network-no-decisions'] == [
        f"the team lists {ROOM} for steps this chain played and it made no decision: another network played its "
        "rooms; check the team and the --checkpoint overrides"]


def test_a_room_slot_of_untracked_seeds_keeps_its_phase_starts(tmp_path):
    """2.0.4.0 (T4, FableT4): 7x0d's room slot has only untracked seeds; with `curriculum.phase_starts` and a phase
    track of its seed the curriculum stays on (its share and the stuck rule kept); with the share and no phase track
    the slot is refused, never trained silently without them; without the share it is off as before."""
    task = load_specialist(collect.task_yaml(PART))
    seed = 'd3first_7_0dw_0'
    track = tmp_path / f'{seed}~phase-clear0'
    track.mkdir()
    (track / 'trajectory.json').write_text(json.dumps({'start_state': seed, 'success': True, 'phase': 'clear'}))
    (track / '0000.state').write_bytes(b'')
    curriculum = {**task.to_dict()['curriculum'], 'trajectories': str(tmp_path), 'phase_starts': 0.2,
                  'stuck': {'episodes': 300, 'success': 0.05}}
    on = collect.room_task(task.replace(curriculum=curriculum), ROOM, [PART, ROOM], REPO_STATES_DIR)
    assert on.curriculum.enabled and on.to_dict()['curriculum']['phase_starts'] == 0.2
    assert on.to_dict()['curriculum']['stuck'] == {'episodes': 300, 'success': 0.05}
    for name in ('trajectory.json', '0000.state'):
        (track / name).unlink()
    track.rmdir()
    with pytest.raises(SystemExit, match='holds no phase track'):
        collect.room_task(task.replace(curriculum=curriculum), ROOM, [PART, ROOM], REPO_STATES_DIR)
    assert not collect.room_task(task, ROOM, [PART, ROOM], REPO_STATES_DIR).curriculum.enabled
