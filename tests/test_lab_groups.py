"""The generation's teachers as data (``triforce/groups.yaml``, ``triforce.lab.groups``) and ``lab.train --group``."""

import json
from pathlib import Path

import pytest
import torch

from triforce import _native, registry, store
from triforce.lab import collect, groups, recipe, train
from triforce.lab.collect import parse_families, task_yaml
from triforce.specialist import load_specialist

from .conftest import REPO_STATES_DIR
from .networks import native_spec

# The lead's pins for 2.0.1.0 (four groups; Darknuts, Goriyas, Wizzrobes and the seven bosses each their own teacher);
# 2.0.5.0 (the owner, Dec 13): Wallmaster's two rooms each a teacher of its own, out of `others`; 2.0.6.0 (the owner,
# Dec 20): the Olive Garden a room teacher of its own beside `darknut`, and from the next generation 7x1b W beside
# `goriya` and Patra alone, out of `others`.
TEACHERS = {
    'overworld': ['ow-start', 'ow-tektite', 'ow-leever', 'ow-moblin', 'ow-octorok', 'ow-zora', 'ow-peahat', 'ow-lynel',
                  'ow-ghini', 'ow-boulder'],
    'walkers': ['gibdo', 'stalfos-keese-gel', 'zol', 'like-like', 'vire', 'd2-rope', 'dodongo-crossing', 'moldorm'],
    'darknut': ['darknut'],
    'darknut-5x05': ['darknut'],
    'goriya': ['goriya'],
    'goriya-7x1b': ['goriya'],
    'wizzrobe': ['wizzrobe'],
    'others': ['pols-voice', 'lanmola'],
    'patra': ['patra'],
    'wallmaster-7x0d': ['wallmaster'],
    'wallmaster-1x45': ['wallmaster'],
    'rooms': ['equipment-room', 'trap-room'],
    **{boss: [boss] for boss in ('boss-manhandla', 'boss-gleeok', 'boss-aquamentus', 'boss-dodongo', 'boss-digdogger',
                                 'boss-gohma', 'ganon')},
}


def _member_entry(group, key):
    """A member as ``--group`` hands it to ``--families``: ``KEY=YAML`` where the group file names its task."""
    return f'{key}={group.tasks[key]}' if key in group.tasks else key


def test_the_file_names_every_teacher_and_every_step_of_the_route_once():
    loaded = groups.load()
    assert {name: group.families for name, group in loaded.items()} == TEACHERS
    assert loaded['wallmaster-7x0d'].members == ('wallmaster@d3first[7x0d]',)
    assert loaded['wallmaster-1x45'].members == ('wallmaster@d3first[1x45]',)
    assert all(group.route == 'd3first' and all(registry.split_policy(key)[1] == 'd3first' for key in group.members)
               for group in loaded.values())
    # Every step of the route is played by exactly one teacher: the one holding its room, else its family's, whose
    # run then trains without the room (`rooms_elsewhere`).
    for step in _native.route_steps('d3first'):
        if not step['specialist']:
            continue
        room = store.room_tag(step['level'], step['room'])
        held = [(name, key) for name, group in loaded.items() for key in group.members
                if registry.split_policy(key)[0] == step['specialist'] and not step['in_cave']
                and groups.member_room(key) == room]
        whole = [name for name, group in loaded.items() for key in group.members
                 if registry.split_policy(key)[0] == step['specialist'] and groups.member_room(key) is None]
        owners = [name for name, _ in held] or whole
        assert len(owners) == 1, (step['index'], step['specialist'], room, owners)
        assert all(key in loaded[name].rooms_elsewhere for name in whole for _, key in held), (step['index'], room)


def test_every_members_task_file_exists_and_loads():
    for group in groups.load().values():
        for key in group.members:
            task = group.tasks.get(key) or task_yaml(key)
            config = load_specialist(task)
            assert config.name == registry.split_policy(key)[0], (key, task)


def test_a_room_members_group_trains_its_room_alone_and_fills_its_room_slot(monkeypatch):
    """2.0.5.0 (the owner, Dec 13): Wallmaster's two rooms each a teacher of its own. ``--group wallmaster-7x0d``
    trains the room slot's key on 2.0.4.0's 7x0d recipe (its flush starts), on 7x0d's start states alone
    (``collect.room_task``); ``+@wallmaster-7x0d=RUN`` sets the room slot, nothing else."""
    monkeypatch.setattr(collect, 'check_harvested', lambda config, states_dir=None: [])
    arm = 'experiments/r44/wallmaster-7x0d.yaml'
    args = train.parse_args(['--name', 'x', '--group', 'wallmaster-7x0d'])
    group = train.expand_group(args)
    assert args.families == [f'wallmaster@d3first[7x0d]={arm}'] and args.state_route == 'd3first'
    assert group.record()['tasks'] == {'wallmaster@d3first[7x0d]': arm}
    seven, = parse_families(args.families, 1, state_route='d3first', states_dir=REPO_STATES_DIR, curriculum=False)
    assert seven.key == 'wallmaster@d3first[7x0d]' and seven.config.to_dict()['curriculum']['phase_starts'] == 0.3
    assert all('7_0d' in Path(p).stem for p in seven.config.resolve_start_states(REPO_STATES_DIR))
    args = train.parse_args(['--name', 'x', '--group', 'wallmaster-1x45'])
    train.expand_group(args)
    assert args.families == ['wallmaster@d3first[1x45]']
    one, = parse_families(args.families, 1, state_route='d3first', states_dir=REPO_STATES_DIR, curriculum=False)
    assert all('1_45' in Path(p).stem for p in one.config.resolve_start_states(REPO_STATES_DIR))
    assert store.group_slots('wallmaster-7x0d') == ['wallmaster@d3first[7x0d]']
    assert store.group_slots('wallmaster-1x45') == ['wallmaster@d3first[1x45]']
    assert not any(slot.startswith('wallmaster') for slot in store.group_slots('others'))


def test_the_olive_garden_trains_alone_and_darknut_without_it(tmp_path, monkeypatch):
    """2.0.6.0 (the owner, Dec 20: "Yes split olive garden this run"): ``--group darknut-5x05`` trains darknut's own
    task on 5:0x05 alone, both its route steps (from E and back up from the stairs): its seed states and its harvested
    arrivals; ``--group darknut`` trains the family's other rooms, none of 5:0x05's starts, and is otherwise the task
    gen70 built (its demonstrations too, as every room teacher's are the task's). ``+@darknut-5x05=RUN`` sets the room
    slot alone; ``@darknut`` the family's slots."""
    monkeypatch.setattr(collect, 'check_harvested', lambda config, states_dir=None: [])
    harvest = tmp_path / 'darknut'
    harvest.mkdir()
    for door in ('5_05e', '5_05c', '3_59n', '8_3fw'):
        for i in range(5):
            (harvest / f'd3first_{door}_h{i}_3.state').write_bytes(b'')
    room_args = train.parse_args(['--name', 'x', '--group', 'darknut-5x05'])
    room_group = train.expand_group(room_args)
    assert room_args.families == ['darknut@d3first[5x05]'] and room_group.rooms_elsewhere == ()
    assert 'tasks' not in room_group.record()                       # darknut's own task, exactly
    garden, = parse_families(room_args.families, 1, state_route='d3first', states_dir=REPO_STATES_DIR,
                             curriculum=False, others=room_group.rooms_elsewhere)
    family_args = train.parse_args(['--name', 'x', '--group', 'darknut'])
    family_group = train.expand_group(family_args)
    assert family_args.families == ['darknut@d3first']
    assert family_group.rooms_elsewhere == ('darknut@d3first[5x05]',)
    rest, = parse_families(family_args.families, 1, state_route='d3first', states_dir=REPO_STATES_DIR,
                           curriculum=False, others=family_group.rooms_elsewhere)
    whole = load_specialist(task_yaml('darknut@d3first'))
    assert garden.config.rooms == [(5, 0x05, False)]
    assert sorted(rest.config.rooms) == sorted(r for r in whole.rooms if r != (5, 0x05, False))
    doors = lambda config: {_native.state_name(Path(p).stem)[:2] + (_native.state_name(Path(p).stem)[3],)
                            for p in config.resolve_start_states(REPO_STATES_DIR)}
    assert doors(garden.config) == {(5, 5, 'E'), (5, 5, 'cave')}
    assert (5, 5, 'E') not in doors(rest.config) and (3, 0x59, 'N') in doors(rest.config)
    drawn = lambda config: {Path(p).stem.rsplit('_h', 1)[0]
                            for p in config.replace(harvested_states=str(harvest)).resolve_harvested_states(
                                str(REPO_STATES_DIR))}
    assert drawn(garden.config) == {'d3first_5_05e', 'd3first_5_05c'}
    assert drawn(rest.config) == {'d3first_3_59n', 'd3first_8_3fw'}
    # Both keys are darknut's task as gen70 built it (no key beside it) but for the room's cut.
    gen70, = parse_families(family_args.families, 1, state_route='d3first', states_dir=REPO_STATES_DIR,
                            curriculum=False)
    cut = ('rooms', 'start_states')
    for built in (garden, rest):
        assert ({k: v for k, v in built.config.to_dict().items() if k not in cut}
                == {k: v for k, v in gen70.config.to_dict().items() if k not in cut})
    assert gen70.config.rooms == whole.rooms and drawn(gen70.config) == drawn(garden.config) | drawn(rest.config)
    assert store.group_slots('darknut-5x05') == ['darknut@d3first[5x05]']
    assert store.group_slots('darknut') == ['darknut@d3first', 'darknut@d3first:late']


def test_7x1b_is_a_room_teacher_and_goriya_trains_without_it(monkeypatch):
    """The owner, Dec 20 ("From now on, let's give 7x1b it's own teacher"): ``--group goriya-7x1b`` trains its task
    file (goriya's, with the crossing's bombs) on 7x1b W alone; ``--group goriya`` trains the family's other rooms,
    none of 7x1b's starts. Patra is a teacher of its own, out of ``others``."""
    monkeypatch.setattr(collect, 'check_harvested', lambda config, states_dir=None: [])
    arm = 'experiments/r45/goriya-7x1b.yaml'
    args = train.parse_args(['--name', 'x', '--group', 'goriya-7x1b'])
    group = train.expand_group(args)
    assert args.families == [f'goriya@d3first[7x1b]={arm}'] and group.rooms_elsewhere == ()
    room, = parse_families(args.families, 1, state_route='d3first', states_dir=REPO_STATES_DIR, curriculum=False)
    doors = lambda config: {_native.state_name(Path(p).stem)[:2] + (_native.state_name(Path(p).stem)[3],)
                            for p in config.resolve_start_states(REPO_STATES_DIR)}
    assert room.config.rooms == [(7, 0x1b, False)] and doors(room.config) == {(7, 0x1b, 'W')}
    args = train.parse_args(['--name', 'x', '--group', 'goriya'])
    group = train.expand_group(args)
    assert args.families == ['goriya@d3first'] and group.rooms_elsewhere == ('goriya@d3first[7x1b]',)
    rest, = parse_families(args.families, 1, state_route='d3first', states_dir=REPO_STATES_DIR, curriculum=False,
                           others=group.rooms_elsewhere)
    whole = load_specialist(task_yaml('goriya@d3first'))
    assert sorted(rest.config.rooms) == sorted(r for r in whole.rooms if r != (7, 0x1b, False))
    assert all(door[:2] != (7, 0x1b) for door in doors(rest.config)) and (7, 0x49, 'S') in doors(rest.config)
    assert store.group_slots('goriya-7x1b') == ['goriya@d3first[7x1b]']
    assert store.group_slots('patra') == ['patra@d3first', 'patra@d3first:late']
    assert not any(slot.startswith('patra') for slot in store.group_slots('others'))


# 2.1.0.0's stage-1 harvest (`--data harvested=261226-gen8h2`), in the machine's store: the session's store links only
# the current and pinned snapshots.
GENERATION_HARVEST = Path.home() / 'triforce-shared' / 'data' / 'harvested' / '261226-gen8h2'


@pytest.mark.skipif(not (GENERATION_HARVEST / 'darknut').is_dir(), reason=f'no {GENERATION_HARVEST}')
def test_every_teacher_draws_the_harvest_it_drew_before_but_its_split_rooms(tmp_path, monkeypatch):
    """2.0.6.0 (the lead, Dec 20: the Olive Garden split must leave every other draw as it was, "that run, except X"):
    on 2.0.6.0's harvest, every member of every teacher, built as ``lab.train --group`` builds it, draws exactly the
    harvested states the rule before the room split drew (every file of the family's namespaces, ``d3first_*``),
    except a split room's, which go from its family's teacher to its own whole (5:0x05's 600 to ``darknut-5x05``;
    7:0x1b's 300, from W, to ``goriya-7x1b``); and every member whose group holds no room of another is the task it was
    before the split (``parse_families`` without the keys beside it, as gen70 built it)."""
    monkeypatch.setattr(collect, 'check_harvested', lambda config, states_dir=None: [])
    drawn = {}
    for group in groups.load().values():
        for key in group.members:
            entry = _member_entry(group, key)
            built = lambda others: parse_families(
                [entry], 1, state_route=group.route, states_dir=REPO_STATES_DIR, tracks_dir=tmp_path,
                curriculum=False, others=others)[0].config
            config = built(group.rooms_elsewhere)
            if not group.rooms_elsewhere:
                assert config.to_dict() == built(()).to_dict(), key
            folder = GENERATION_HARVEST / config.name
            config = config.replace(harvested_states=str(folder))
            was = {str(p) for p in folder.glob('*.state')}
            assert was and all(Path(p).name.startswith(f'{group.route}_') for p in was), key
            drawn[key] = ({str(p) for p in config.resolve_harvested_states(str(REPO_STATES_DIR))}, was,
                          config.harvested_fraction)
    split = {'darknut@d3first': ('darknut@d3first[5x05]', 'd3first_5_05', 600),   # 300 from E, 300 up the stairs
             'goriya@d3first': ('goriya@d3first[7x1b]', 'd3first_7_1b', 300)}     # from W
    moved = {}
    for family, (room, prefix, count) in split.items():
        moved[room] = {p for p in drawn[family][1] if Path(p).name.startswith(prefix)}
        assert len(moved[room]) == count
        assert drawn[family][0] == drawn[family][1] - moved[room] and drawn[family][2] == 0.5
    for key, (now, was, share) in drawn.items():
        if key in moved:
            assert now == moved[key] and share == 0.5, key
        elif key not in split:      # wallmaster's two rooms draw none (share 0, seed states), before and after
            assert now == was if share > 0 else share == 0, key


def test_every_generation_task_loads_on_the_route_as_it_does_without_it(tmp_path, monkeypatch):
    """``--group`` implies ``--state-route d3first`` (``lab.collect.route_only``): every member's task loads there
    (its inputs checked) and keeps its curriculum settings, the ``untracked`` declaration among them.  The lead hit
    the fault this pins (Nov 24): ``route_only`` rebuilt the curriculum block from ``enabled`` and the link folder
    alone, so a task declaring states untracked (zol@d3first's Dungeon 5/6/9 states then) was refused.  Round 45
    tracked every walked door, so the declaration kept is ow-boulder@d3first's (its bare task's 0x17-0x19 from E).
    2.0.5.1: ow-zora@d3first draws its dock starts (`scripts/dock_starts.py`, built from the previous model's
    harvest); until the trajectories this checkout pins hold them its load is refused by name (`inputs.dock_gaps`,
    tests/test_inputs.py), and it loads as the others without the curriculum's check; so do 2.1.0.0's ow-ghini and wizzrobe
    for theirs (`scripts/taught_ways.py`)."""
    # The generation's harvest is a launch input (`--data harvested=261209-gen4h`, 2.0.4.0), not this checkout's
    # snapshot: tests/test_starts.py pins its share and draw, tests/test_inputs.py its checks.
    monkeypatch.setattr(collect, 'check_harvested', lambda config, states_dir=None: [])
    awaited = set()
    for group in groups.load().values():
        for key in group.members:
            entry = _member_entry(group, key)
            checked = True
            try:
                parse_families([entry], 1, states_dir=REPO_STATES_DIR)
            except SystemExit as refusal:
                assert 'phase track' in str(refusal), (key, refusal)
                awaited.add(key)
                checked = False
            bare, = parse_families([entry], 1, states_dir=REPO_STATES_DIR, curriculum=checked)
            routed, = parse_families([entry], 1, state_route=group.route, states_dir=REPO_STATES_DIR,
                                     tracks_dir=tmp_path, curriculum=checked)
            assert list(routed.config.state_routes) == [group.route], key
            mine, theirs = routed.config.to_dict()['curriculum'], bare.config.to_dict()['curriculum']
            if mine['enabled']:
                assert {k: v for k, v in mine.items() if k != 'trajectories'} == {
                    k: v for k, v in theirs.items() if k != 'trajectories'}, key
    assert awaited <= {'ow-ghini@d3first', 'ow-zora@d3first', 'wizzrobe@d3first'}, awaited
    boulder, = parse_families(['ow-boulder@d3first'], 1, state_route='d3first', states_dir=REPO_STATES_DIR,
                              tracks_dir=tmp_path)
    assert '0_17e_[0-9]' in boulder.config.to_dict()['curriculum']['untracked']


@pytest.mark.parametrize('text, message', [
    ("route: d3first\nteachers:\n  a: {members: [zol@d3first]}\n  b: {members: [zol@d3first, vire@d3first]}\n",
     'zol is in two teachers'),
    ("route: d3first\nteachers:\n  a: {members: [zol@d2first]}\n", 'not on route d3first'),
    ("route: d3first\nteachers:\n  a: {members: [zol]}\n", 'write it zol@d3first'),
    ("route: d3first\nteachers:\n  a+b: {members: [zol@d3first]}\n", "without '\\+'"),
    ("route: d3first\nteachers:\n  a: {members: [zol@d3first], shares: {vire@d3first: 2}}\n", 'name no member'),
    ("route: d3first\nteachers:\n  a: {members: []}\n", 'no members'),
    # 2.0.5.0: a room member (a room slot's key) is owned once, on a room the family plays.
    ("route: d3first\nteachers:\n  a: {members: ['wallmaster@d3first[7x0d]']}\n"
     "  b: {members: ['wallmaster@d3first[7:0x0d]']}\n", 'is in two teachers'),
    ("route: d3first\nteachers:\n  a: {members: ['wallmaster@d3first[3x59]']}\n", 'plays no room 3x59'),
    ("route: d3first\nteachers:\n  a: {members: ['wallmaster@d3first[7x0d]', 'wallmaster@d3first[1x45]']}\n",
     'two members of one family'),
    ("route: d3first\nteachers:\n  a: {members: [zol@d3first], tasks: {vire@d3first: specialists/d3first/vire.yaml}}"
     "\n", r"tasks \['vire@d3first'\] name no member"),
    ("route: d3first\nteachers:\n  a: {members: [zol@d3first], tasks: {zol@d3first: experiments/nope.yaml}}\n",
     'or no file'),
    ("route: d3first\nteachers:\n  a: {members: [darknut@d3first]}\n  b: {members: ['darknut@d3first[5x05]']}\n"
     "  c: {members: ['darknut@d3first[5:0x05]']}\n", r'darknut@d3first\[5:0x05\] is in two teachers, b and c'),
])
def test_a_malformed_file_is_refused_naming_what_to_change(tmp_path, text, message):
    path = tmp_path / 'groups.yaml'
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        groups.load(path)


def test_a_room_member_takes_its_room_from_its_familys_teacher(tmp_path):
    """2.0.6.0 (the owner, Dec 20): a room member beside its whole family in another teacher takes that room from it:
    the family's teacher names the room among ``rooms_elsewhere`` (its manifest too), the room's own teacher does not,
    and a family whose rooms no other teacher holds names none."""
    path = tmp_path / 'groups.yaml'
    path.write_text("route: d3first\nteachers:\n  a: {members: [darknut@d3first, zol@d3first]}\n"
                    "  b: {members: ['darknut@d3first[5:0x05]']}\n  c: {members: ['darknut@d3first[3x59]']}\n")
    loaded = groups.load(path)
    assert loaded['a'].rooms_elsewhere == ('darknut@d3first[5x05]', 'darknut@d3first[3x59]')
    assert loaded['a'].record()['rooms_elsewhere'] == ['darknut@d3first[5x05]', 'darknut@d3first[3x59]']
    assert loaded['b'].rooms_elsewhere == () and 'rooms_elsewhere' not in loaded['b'].record()
    assert groups.load()['wizzrobe'].rooms_elsewhere == ()


def test_shares_are_read_by_member(tmp_path):
    path = tmp_path / 'groups.yaml'
    path.write_text("route: d3first\nteachers:\n  pair: {members: [zol@d3first, vire@d3first], "
                    "shares: {vire@d3first: 3}}\n")
    group = groups.get('pair', path)
    assert group.shares == {'vire@d3first': 3.0} and group.record()['members'] == ['zol@d3first', 'vire@d3first']
    with pytest.raises(SystemExit, match='no such teacher'):
        groups.get('nope', path)


def test_group_expands_to_its_members_on_its_route():
    args = train.parse_args(['--name', 'rooms', '--group', 'rooms'])
    group = train.expand_group(args)
    assert group.name == 'rooms'
    assert args.families == ['equipment-room@d3first', 'trap-room@d3first'] and args.state_route == 'd3first'
    with pytest.raises(SystemExit, match='one or the other'):
        train.expand_group(train.parse_args(['--name', 'x', '--group', 'rooms', '--families', 'zol']))
    with pytest.raises(SystemExit, match='not --state-route d2first'):
        train.expand_group(train.parse_args(['--name', 'x', '--group', 'rooms', '--state-route', 'd2first']))
    with pytest.raises(SystemExit, match='--families KEY'):
        train.expand_group(train.parse_args(['--name', 'x']))
    args = train.parse_args(['--name', 'x', '--families', 'zol'])
    assert train.expand_group(args) is None and args.families == ['zol']


def test_a_group_member_takes_an_arms_task_file():
    # GanonScout (Dec 8): an experiment arm trains a group with one member's file swapped for its own.
    arm = 'specialists/experiments/ganon-scout/mask.yaml'
    args = train.parse_args(['--name', 'x', '--group', 'ganon', '--task', f'ganon@d3first={arm}'])
    train.expand_group(args)
    assert args.families == [f'ganon@d3first={arm}'] and args.state_route == 'd3first'
    with pytest.raises(SystemExit, match='a member of --group ganon'):
        train.expand_group(train.parse_args(['--name', 'x', '--group', 'ganon', '--task', f'zol@d3first={arm}']))
    with pytest.raises(SystemExit, match='without --group'):
        train.expand_group(train.parse_args(['--name', 'x', '--families', 'zol', '--task', f'zol={arm}']))


GENERATION = {'arch': 'hitnet', 'arch_config': {'tokens': ['type', 'features', 'rel', 'threat', 'chase', 'shooter',
                                                           'wizzrobe'],
                                                'feed': True, 'room': True, 'hidden_dim': 768},
              'aux': ['hit=hit:0.5'], 'try_others': '4:0.25'}


def test_the_files_network_block_is_every_teachers_and_group_applies_it(capsys):
    """The owner's width (768 everywhere) and the lead's pins live in the file: ``--group NAME`` alone trains them.
    Every teacher's network reads ``entity_shooter`` and ``entity_wizzrobe`` (schema 11: always filled; stage 2's one
    network reads every teacher's inputs); no teacher overrides the block."""
    assert all(group.network == GENERATION for group in groups.load().values())
    args = train.parse_args(['--name', 'rooms', '--group', 'rooms'])
    sources = train.apply_network(args, train.expand_group(args))
    assert (args.arch, json.loads(args.arch_config), args.aux, args.try_others) == (
        'hitnet', GENERATION['arch_config'], ['hit=hit:0.5'], '4:0.25')
    assert set(sources.values()) == {'group file'} and '[lab] --group' not in capsys.readouterr().out
    # the command line wins, by key for --arch-config, and one line names what it changed
    args = train.parse_args(['--name', 'rooms', '--group', 'rooms', '--arch-config', '{"hidden_dim": 256}', '--aux',
                             'hit=hit:1.0', '--try-others', '4:0.25'])
    sources = train.apply_network(args, train.expand_group(args))
    assert json.loads(args.arch_config) == {**GENERATION['arch_config'], 'hidden_dim': 256}
    assert args.aux == ['hit=hit:1.0'] and args.try_others == '4:0.25'
    assert sources == {'arch': 'group file', 'arch_config': 'command line', 'aux': 'command line',
                       'try_others': 'command line'}
    out = [line for line in capsys.readouterr().out.splitlines() if line.startswith('[lab] --group')]
    assert out == ["[lab] --group rooms: the command line overrides the group file's arch_config.hidden_dim 768 -> "
                   '256; aux ["hit=hit:0.5"] -> ["hit=hit:1.0"]']
    # another architecture takes none of the file's settings
    args = train.parse_args(['--name', 'rooms', '--group', 'rooms', '--arch', 'wide'])
    train.apply_network(args, train.expand_group(args))
    assert (args.arch, args.arch_config) == ('wide', '{}')
    assert "arch_config: the file's is hitnet's, not used" in capsys.readouterr().out


def test_a_teacher_overrides_a_key_and_a_file_without_the_block_behaves_as_before(tmp_path):
    path = tmp_path / 'groups.yaml'
    path.write_text("route: d3first\nnetwork: {arch: hitnet, arch_config: {feed: true, hidden_dim: 768}, "
                    "aux: [hit=hit:0.5]}\nteachers:\n  a: {members: [zol@d3first]}\n"
                    "  b: {members: [vire@d3first], network: {arch_config: {hidden_dim: 512}, try_others: '2:0.5'}}\n")
    loaded = groups.load(path)
    assert loaded['a'].network == {'arch': 'hitnet', 'arch_config': {'feed': True, 'hidden_dim': 768},
                                   'aux': ['hit=hit:0.5']}
    assert loaded['b'].network == {'arch': 'hitnet', 'arch_config': {'feed': True, 'hidden_dim': 512},
                                   'aux': ['hit=hit:0.5'], 'try_others': '2:0.5'}
    path.write_text("route: d3first\nteachers:\n  a: {members: [zol@d3first]}\n")
    bare = groups.get('a', path)
    assert bare.network == {} and 'network' not in bare.record()
    args = train.parse_args(['--name', 'x', '--group', 'a'])
    sources = train.apply_network(args, bare)
    plain = train.parse_args(['--name', 'x', '--families', 'zol'])
    assert train.apply_network(plain, None) is None
    assert (args.arch, args.arch_config, args.aux, args.try_others) == (
        plain.arch, plain.arch_config, plain.aux, plain.try_others) == ('zelda', '{}', [], None)
    assert set(sources.values()) == {'default'}
    path.write_text("route: d3first\nnetwork: {width: 768}\nteachers:\n  a: {members: [zol@d3first]}\n")
    with pytest.raises(ValueError, match="unknown keys \\['width'\\]"):
        groups.load(path)


def test_the_generations_hitnet_builds_at_768_and_runs_a_forward_pass():
    network = recipe.create_network(GENERATION['arch'], GENERATION['arch_config'])
    # Schema 11: the wizzrobe group 2,048, `target_belief` 128. Schema 12: `ringleader` gone, `room_state` 2 wider.
    # Schema 13: `room_state` 1 wider (`wallmaster_flush`), 1,792. Schema 14 (docs/bomb-proximity.md): the entity
    # `bomb_proximity` and `link`'s 8 bomb columns, 15,488.
    assert network.parameter_count() == 4_989_700
    obs = {key: (torch.randint(0, spec['vocab'], (2, *spec['shape'])) if spec['vocab']
                 else torch.rand(2, *spec['shape'])) for key, spec in native_spec().items() if key != 'action_mask'}
    heads, _ = network.heads(obs)
    assert heads.kind.shape == (2, 11) and heads.value.shape == (2,) and heads.aux['hit'].shape == (2, 352)


def test_the_hundred_routes_teachers_hold_every_step_the_relay_lost():
    """`groups.hundred.yaml`: `--group` finds a route's own teachers by their name's start, and they hold every step that
    fewer than 98% of the relay's games passed (Dec 26) but five, where Link came in with too few hearts to judge the play
    (5x24, 8x0f, 8x4c, 8x3c) or a rule was at fault (0x52)."""
    lost = {52: 'ow', 79: 'ow', 90: 'rope', 91: 'goriya', 108: 'ow', 114: 'ow', 125: 'ow', 162: 'ow', 194: 'ow', 213: 'wizzrobe',
            215: 'wizzrobe', 221: 'wizzrobe', 237: 'ow', 240: 'ow', 241: 'ow', 242: 'ow', 247: 'darknut', 251: 'darknut',
            253: 'darknut', 255: 'gohma', 256: 'darknut', 259: 'gohma', 261: 'darknut', 262: 'darknut', 271: 'ow', 275: 'ow',
            321: 'patra', 323: 'patra', 324: 'wizzrobe', 325: 'wizzrobe', 327: 'wizzrobe', 334: 'wizzrobe'}
    names = {'ow': 'hundred-overworld', 'rope': 'hundred-rope', 'goriya': 'hundred-goriya-2x4f', 'gohma': 'hundred-gohma-8x1e',
             'wizzrobe': 'hundred-wizzrobe', 'darknut': 'hundred-darknut', 'patra': 'hundred-patra'}
    steps = _native.route_steps('hundred')
    assert groups.get('goriya').route == 'd3first'
    for index, name in lost.items():
        group, step = groups.get(names[name]), steps[index]
        room = f"{step['level']}x{step['room']:02x}"
        assert group.route == 'hundred'
        assert {f"{step['specialist']}@hundred", f"{step['specialist']}@hundred[{room}]"} & set(group.members), (index, name)
