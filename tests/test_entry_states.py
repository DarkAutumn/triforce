"""``triforce.entry_states``: the start state, route-built pre-entry states and the audit.

A missing shipped route state fails the tests over it with the command that builds it.
"""

import fnmatch
import glob
import json
import os
import shutil

import pytest

from triforce import _native as native
from triforce import entry_states
from triforce.entry_states import (BASE_HEARTS, CHAINS, DEFAULT_ROUTE, MANIFEST, _manifest_step, _merge_manifest,
                                   _named_room, _state_glob, alternate_steps, audit_problems, audit_state, build_parser,
                                   build_path, format_audit, full_monster_counts, game_rooms, install, is_pre_entry,
                                   parse_state_name, path_entry, path_route_fields, pending_room, route_hearts,
                                   route_steps, state_label, write_entry_state, write_start_state)
from triforce.paths import SPECIALISTS_DIR
from triforce.specialist import SpecialistConfig, list_specialists, load_specialist, task_files
from triforce.zelda_enums import MapLocation

from .conftest import REPO_STATES_DIR, require_rom

BUILD = "build them with `python -m triforce.entry_states build`"


def configured_states():
    return sorted({p for name in list_specialists()
                   for p in load_specialist(name).resolve_start_states(str(REPO_STATES_DIR))})


def walk_north_with_capture(game):
    """From the start room, walks into 0x67; returns the pre-entry snapshot of that room entry."""
    game.load('start', randomize_rng=False)
    game.capture_pre_entry = True
    for _ in range(40):
        change = game.act('MOVE N 16')
        if change.changed_location:
            break
    game.capture_pre_entry = False
    assert game.state.full_location == (0, 0x67, False)
    return game.last_pre_entry


# --- the shipped states ---

def test_every_trainable_specialist_has_start_states():
    require_rom()
    missing = [name for name in list_specialists() if load_specialist(name).trainable
               and not load_specialist(name).resolve_start_states(str(REPO_STATES_DIR))]
    if missing:
        pytest.fail(f"missing start states for {', '.join(missing)}: {BUILD}", pytrace=False)


# 2.0.3.0: the route lost 0x47's heart and the red ring's stretch (the owner, Nov 28 and Dec 3) while no walk could
# run; Stage78's segment walk from `d3first_0_6dc_0` (step 229, docs/routes/d3first.md "The walk without the red
# ring") re-made the 40 doors from 0x38 to Zelda's room, recording each door's exit, and its install removed the 16 the
# route no longer has. No door waits for a walk (`entry_states.pending_walk`); a door that joins the list fails this.
RETIRED = """0_38s_v2 0_47c 0_47cave 0_47e 0_48n 0_48w_v2 9_00cave 9_07c 9_07s 9_16s 9_17n 9_17s 9_26e 9_26n
    9_27n 9_27w""".split()


def test_no_door_waits_for_the_next_walk():
    """`pending_walk`: a door whose walk record numbers another step than the route gives its name now, or whose step's
    exit is not the one it was walked to, or that comes at or after a crossing the route changed (rebuild), or whose
    name is no step any more (retired): none on `d3first` since NoPickup's walk (the owner, Dec 13: 1:0x44 crossed,
    every door from 1:0x45 on walked again, 1:0x45's crossing recorded `clear: false`; Stage78's 0x38 from W walked to
    N, 9:0x16 from W at 245), none on a route of bare names."""
    assert entry_states.pending_walk('d3first', str(REPO_STATES_DIR)) == {}
    assert entry_states.pending_walk(DEFAULT_ROUTE, str(REPO_STATES_DIR)) == {}
    record = entry_states.walk_record_v2(entry_states.read_walk_record('d3first', str(REPO_STATES_DIR)))
    index = entry_states.RouteIndex('d3first')
    states = str(REPO_STATES_DIR)
    assert record['doors']['d3first_1_45w_0.state']['clear'] is False
    door = record['doors']['d3first_0_38w_v2_0.state']
    assert door['exit'] == index.steps[index.by_name['d3first_0_38w_v2']].exit == 'N'
    assert index.step_of(os.path.join(states, 'd3first_9_16w_0.state')) == index.by_name['d3first_9_16w'] == 245
    assert not any(os.path.exists(os.path.join(states, f'd3first_{name}_0.state')) for name in RETIRED)
    row = {'name_ok': True, 'named_room_matches': True, 'pre_entry': True, 'full_count': 0, 'full': True,
           'hearts': 15, 'expected_hearts': 14, 'route_step': 245}
    assert audit_problems(row) == ['HEARTS']
    assert audit_problems({**row, 'pending': 'rebuild'}) == ['PENDING-WALK']
    assert audit_problems({**row, 'pending': 'retired', 'route_step': None}) == ['RETIRED']


def test_configured_start_states_are_clean():
    """Every configured state passes the audit: named room and entry side, pre-entry, the full room, the route's max
    hearts at full health, a route step.  A state is audited against the route its manifest entry names (the shipped
    states are steps of ``d2first`` and of ``d3first``); a ``d3first`` state is its walk's (round 44: listed in
    ``d3first_walk.json`` with its bytes) and loads with its room memory as saved."""
    require_rom()
    paths = configured_states()
    if not paths:
        pytest.fail(f"missing start states: {BUILD}", pytrace=False)
    game, full = native.Game(states_dir=str(REPO_STATES_DIR)), full_monster_counts()
    indexes = {DEFAULT_ROUTE: entry_states.RouteIndex()}
    problems = {}
    for path in paths:
        route = (indexes[DEFAULT_ROUTE].manifest_entry(path) or {}).get('route', DEFAULT_ROUTE)
        index = indexes.setdefault(route, entry_states.RouteIndex(route))
        walked = entry_states.walked_state(path)
        row = audit_state(game, path, loads=2, full=full, index=index, walked=walked)
        problems[os.path.basename(path)] = audit_problems({**row, 'walked': walked})
    assert {name: found for name, found in problems.items() if found} == {}
    assert set(indexes) == {DEFAULT_ROUTE, 'd3first'}


def test_every_shipped_state_but_start_has_a_manifest_entry():
    """F023/F046: the hearts check and ``path --source`` need each state's route step."""
    with open(REPO_STATES_DIR / MANIFEST, encoding='utf-8') as file:
        manifest = {entry['file'] for entry in json.load(file)}
    shipped = {os.path.basename(p) for p in glob.glob(str(REPO_STATES_DIR / '*.state'))}
    assert shipped - {'start.state'} - manifest == set()
    index = entry_states.RouteIndex()
    assert [p for p in configured_states() if state_label(p) != 'start' and index.manifest_entry(p) is None] == []


def test_every_start_state_pattern_matches_a_shipped_state():
    """F033: a glob that matches nothing silently trains on fewer states than the yaml says.  A route's own tasks
    (``specialists/<route>/``) are asked once the route's walk is installed: until then they match nothing, and
    ``inputs.check_route_tables`` lets nothing train on them."""
    def waiting(path):
        route = os.path.basename(os.path.dirname(path))
        namespace = native.route_namespace(route) if route in native.routes() else None
        return namespace is not None and entry_states.read_walk_record(namespace, str(REPO_STATES_DIR)) is None

    dead = [(os.path.basename(path), pattern) for path in map(str, task_files(SPECIALISTS_DIR)) if not waiting(path)
            for pattern in SpecialistConfig.load(path).start_states
            if not SpecialistConfig.load(path).replace(start_states=[pattern])
            .resolve_start_states(str(REPO_STATES_DIR))]
    assert dead == []


def test_build_defaults_to_the_shipped_chains():
    """F007: a plain ``build`` regenerates every chain the states dir holds."""
    shipped = {parse_state_name(state_label(p))[3] for p in glob.glob(str(REPO_STATES_DIR / '*.state'))
               if parse_state_name(state_label(p))}
    chains = build_parser().parse_args(['build']).chains
    assert [int(c) for c in chains.split(',')] == sorted(shipped) == list(CHAINS)


# --- tools on the base state ---

def test_start_state_is_the_first_controllable_frame(tmp_path):
    require_rom()
    path = write_start_state(str(tmp_path))
    assert os.path.basename(path) == 'start.state'
    game = native.Game(states_dir=str(tmp_path))
    state = game.load('start', randomize_rng=False, controllable=True)
    assert state.mode == 5 and state.full_location == (0, 0x77, False)
    assert state.max_health == BASE_HEARTS


def test_idle_writes_the_shipped_power_on_idle_states(tmp_path, capsys):
    """The command that regenerates ``triforce/states/power_on_v2`` writes the files that are checked in."""
    require_rom()
    assert entry_states.main(['idle', '--out', str(tmp_path)]) == 0
    names = [f'idle_{frames:05}.state' for frames in range(2000, 130_001, 2000)]
    written = sorted(p.name for p in tmp_path.iterdir())
    assert written == sorted(names)
    assert capsys.readouterr().out.splitlines() == [str(tmp_path / name) for name in names]
    shipped = REPO_STATES_DIR / native.IDLE_STATES_DIR
    stale = [name for name in written if (tmp_path / name).read_bytes() != (shipped / name).read_bytes()]
    assert not stale, f"regenerate them with `python -m triforce.entry_states idle`: {stale}"


def test_game_rooms_reads_game_yaml():
    rooms = game_rooms()
    assert rooms[(0, 0x77, True)]['treasure'] == 'wood-sword'
    assert rooms[(1, 0x44, False)]['treasure'] == 'boomerang'
    assert 'Zora' in rooms[(0, 0x17, False)]['enemies']
    counts = full_monster_counts()
    assert counts[(0, 0x17)] == 0                   # boulder generator (a hazard), Zoras and boulders: no monsters
    assert (0, 0x77) in counts
    assert counts[(1, 0x7f)] == 4                   # the bow cellar's Blue Keese (an underworld in_cave room)


def test_state_building_bombs_a_boss_freely_and_a_wall_only_where_it_opens():
    steps = {s.filename(0): s for s in route_steps()}
    bombs = {name: entry_states.step_config(steps[name], name).items.bombs
             for name in ('2_0es_0.state', '3_4dw_0.state', '0_2ce_0.state', '0_67e_0.state', '4_11s_0.state',
                          '0_1ae_0.state')}
    assert bombs == {'2_0es_0.state': 'free', '3_4dw_0.state': 'free', '0_2ce_0.state': 'required',
                     '0_67e_0.state': 'required', '4_11s_0.state': 'required', '0_1ae_0.state': 'never'}


def test_pre_entry_snapshot_is_written_fresh_and_audits_clean(game, tmp_path):
    pre_entry = walk_north_with_capture(game)
    game.restore(pre_entry)
    assert is_pre_entry(game.read) and pending_room(game.read) == (0, 0x67)
    path = str(tmp_path / '0_67s_9.state')
    write_entry_state(game, pre_entry, path, MapLocation(0, 0x67, False))
    row = audit_state(game, path, loads=3)
    assert row['pre_entry'] and row['named_room_matches'] and row['full']
    assert (row['level'], row['room'], row['hearts']) == (0, '0x67', BASE_HEARTS)
    assert row['monsters_max'] == row['full_count'] > 0
    # The door's file is a TFZSTATE 7 with the walk's watch beside the machine (a door's reset never reads it).
    assert (row['format'], row['watch']) == (native.STATE_VERSION, native.WATCH_VERSION)
    assert '  v7+watch  ' in format_audit([row])


def test_build_path_writes_the_next_room_and_its_manifest_entry(states_dir, tmp_path):
    manifest, failed = build_path('start', [MapLocation(0, 0x67, False)], chain=0, out=str(tmp_path),
                                  iterations=200, patience=5, log=lambda _: None, route=DEFAULT_ROUTE,
                                  states_dir=str(states_dir))
    assert [e['file'] for e in manifest] == ['0_67s_0.state'] and failed == []
    entry = manifest[0]
    assert entry['entry'] == 'S' and entry['specialist'] == native.specialist_for((0, 0x67))
    step = next(s for s in route_steps() if s.location == MapLocation(0, 0x67, False) and s.entry == 'S')
    assert entry['route_step'] == step.index and not entry['off_route']
    with open(tmp_path / MANIFEST, encoding='utf-8') as file:
        assert json.load(file) == manifest
    row = audit_state(native.Game(states_dir=str(states_dir)), str(tmp_path / '0_67s_0.state'), loads=2)
    assert row['pre_entry'] and row['full'] and row['named_room_matches']
    assert not audit_problems(row)


# --- helpers without exploration ---

def _row(**update):
    row = {'state': '1_44w_0', 'level': 1, 'room': '0x44', 'in_cave': False, 'name_ok': True,
           'named_room_matches': True, 'entry': 'w', 'entry_matches': True, 'pre_entry': True, 'monsters_min': 3,
           'monsters_max': 3, 'full_count': 3, 'full': True, 'layouts': 4, 'health': 5.0, 'hearts': 5,
           'route_step': 64, 'expected_hearts': 5, 'max_route_hearts': 7, 'boss_entry_ok': True, 'triforce': 1}
    return {**row, **update}


def test_audit_problems_flag_each_defect():
    assert not audit_problems(_row())
    assert audit_problems(_row(named_room_matches=False, pre_entry=False, full=False)) == \
        ['MISNAMED', 'POST-ENTRY', 'SHORT']
    assert not audit_problems(_row(pre_entry=False, full_count=0))          # nothing to spawn: entry doesn't matter
    assert not audit_problems(_row(pre_entry=False, full_count=None))       # room without game.yaml monsters
    assert audit_problems(_row(name_ok=False)) == ['NAME']
    assert audit_problems(_row(entry_matches=False)) == ['ENTRY']
    assert audit_problems(_row(hearts=16, health=16.0)) == ['HEARTS']                     # never a route state
    assert audit_problems(_row(hearts=16, health=16.0, expected_hearts=None)) == ['HEARTS']
    assert not audit_problems(_row(hearts=16, health=16.0, expected_hearts=16, max_route_hearts=16))   # the 100% route's
    assert audit_problems(_row(hearts=6, health=6.0)) == ['HEARTS']                       # not the route's 5 here
    assert audit_problems(_row(health=0.5)) == ['HP']
    assert audit_problems(_row(route_step=None, expected_hearts=None)) == ['OFFROUTE']
    assert audit_problems(_row(boss_entry_ok=False)) == ['BOSS-ENTRY']
    lines = format_audit([_row(), _row(state='1_45w_0', full=False, monsters_min=1)]).splitlines()
    assert lines[0].split()[:2] == ['1_44w_0', 'L1:44'] and not lines[0].endswith('SHORT')
    assert lines[1].endswith('SHORT') and 'monsters 1-3/3' in lines[1] and 'hearts  5.0/5' in lines[1]
    assert 'triforce 1  v6  ' in format_audit([_row(format=6, watch=None)]) and ' v' not in lines[0]


def test_route_hearts_follow_the_heart_containers():
    steps = route_steps()
    first = {name: next(s.index for s in steps if s.filename(0) == name)
             for name in ('2_0es_0.state', '0_2ccave_0.state', '1_35s_0.state', '3_4dw_0.state')}
    assert [route_hearts(i) for i in first.values()] == [3, 4, 5, 6]
    assert [route_hearts(i + 1) for i in first.values()] == [4, 5, 6, 7]
    assert route_hearts(0) == BASE_HEARTS


def test_audit_flags_crafted_copies_and_fails(states_dir, tmp_path, capsys):
    """F024/F057: a wrong entry letter, chain 7, an unparsable name, a boss room's other entry; exit status 1."""
    require_rom()
    for name in ('1_44e_0', '1_44w_7', 'junk'):
        shutil.copy(REPO_STATES_DIR / '1_44w_0.state', tmp_path / f'{name}.state')
    shutil.copy(REPO_STATES_DIR / '2_0es_0.state', tmp_path / '2_0ew_0.state')
    shutil.copy(REPO_STATES_DIR / '1_44w_0.state', tmp_path / '1_44w_0.state')
    rows = {r['state']: audit_problems(r) for r in entry_states.audit(
        sorted(glob.glob(str(tmp_path / '*.state'))), loads=1, states_dir=str(REPO_STATES_DIR))}
    assert rows == {'1_44w_0': [], '1_44e_0': ['ENTRY', 'OFFROUTE'], '1_44w_7': ['NAME', 'OFFROUTE'],
                    'junk': ['NAME', 'OFFROUTE'], '2_0ew_0': ['ENTRY', 'OFFROUTE', 'BOSS-ENTRY']}
    assert entry_states.main(['audit', '--states', str(tmp_path / '1_44w_0.state'), '--loads', '1']) == 0
    assert entry_states.main(['audit', '--dir', str(tmp_path), '--loads', '1']) == 1
    out = capsys.readouterr().out
    assert 'MISSING 0_77cave_0.state' in out and 'ORPHAN junk.state' in out
    with pytest.raises(SystemExit):
        entry_states.main(['audit', '--specialist', 'goriya', '--states', 'x'])


def test_state_names_and_globs():
    assert state_label('/x/1_44w_0.state') == '1_44w_0' and state_label('start') == 'start'
    assert _named_room('1_44w_0') == (1, 0x44) and _named_room('0_77cave_2') == (0, 0x77)
    assert _named_room('start') is None
    assert _state_glob('1_44*', '/s') == '/s/1_44*.state'
    assert _state_glob('1_44w_0.state', '/s') == '/s/1_44w_0.state'
    assert _state_glob('/elsewhere/*.state', '/s') == '/elsewhere/*.state'
    steps = route_steps()
    assert [steps[i].filename(2) for i in (1, 2, 3)] == ['0_77cave_2.state', '0_77c_2.state', '0_67s_2.state']
    assert [(origin, alt.filename(0), alt.index) for origin, alt in alternate_steps(steps)
            if (alt.level, alt.room) == (0, 0x78)] == [(2, '0_78w_0.state', 3)]


def test_manifest_merge_replaces_rebuilt_files_and_steps_resolve(tmp_path):
    out = str(tmp_path)
    assert _manifest_step(out, 'anything') is None                          # no manifest yet
    _merge_manifest(out, [{'file': '0_67s_0.state', 'chain': 0, 'route_step': 3},
                          {'file': '0_57s_0.state', 'chain': 0, 'route_step': -1, 'from_step': 3},
                          {'file': '0_47s_0.state', 'chain': 0, 'route_step': -1}])
    _merge_manifest(out, [{'file': '0_67s_0.state', 'chain': 0, 'route_step': 3, 'rebuilt': True},
                          {'file': '0_67s_1.state', 'chain': 1, 'route_step': 3}], command='python -m x')
    with open(tmp_path / MANIFEST, encoding='utf-8') as file:
        manifest = json.load(file)
    assert [(e['file'], e.get('command')) for e in manifest] == [
        ('0_47s_0.state', None), ('0_57s_0.state', None), ('0_67s_0.state', 'python -m x'),
        ('0_67s_1.state', 'python -m x')]
    assert manifest[2]['rebuilt']
    assert _manifest_step(out, '0_67s_0') == 3
    assert _manifest_step(out, str(tmp_path / '0_57s_0.state')) == 3      # off route: the step it came from
    assert _manifest_step(out, '0_47s_0') is None and _manifest_step(out, 'unknown') is None


def test_path_route_fields():
    assert path_route_fields(DEFAULT_ROUTE, 0, 0x67, 'S') == {'route': DEFAULT_ROUTE, 'route_step': 3,
                                                              'off_route': False}
    assert path_route_fields(DEFAULT_ROUTE, 0, 0x67, 'N') == {'route': DEFAULT_ROUTE, 'route_step': -1,
                                                              'off_route': True}
    assert path_route_fields(None, 0, 0x67, 'S') == {'route_step': -1, 'off_route': True}


# --- later visits (round 24): the test route of crates/env/tests/fixtures/revisit_routes.yaml ---

REVISIT_FIXTURE = REPO_STATES_DIR.parent.parent / 'crates' / 'env' / 'tests' / 'fixtures' / 'revisit_routes.yaml'
# zelda::game_map::route_visits of the route's own steps (crates/env/tests/state_visits.rs asserts the same list).
REVISIT_VISITS = [3, 3, 3, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2]


def _revisit_steps() -> list:
    """The test route ``revisit`` as ``_native.route_steps`` would list it with the fixture in routes.yaml: d2first's
    steps but its last (Zelda's room: `exit: end` ends every route it is in; state_visits.rs drops it too), then the
    fixture's (a stretch's clip way, then its plain way), with their visits."""
    yaml = pytest.importorskip('yaml')
    with open(REVISIT_FIXTURE, encoding='utf-8') as file:
        route = yaml.safe_load(file)['revisit']
    own = []
    for element in route['steps']:
        if 'stretch' not in element:
            own.append((element, None, None))
            continue
        own += [(step, way, element['stretch']) for way in ('clips', 'plain') for step in element[way]]
    steps = list(native.route_steps(route['extends']))[:-1]
    assert len(own) == len(REVISIT_VISITS)
    for (step, way, stretch), visit in zip(own, REVISIT_VISITS):
        steps.append({'index': len(steps), 'level': step['level'], 'room': int(step['room'], 16),
                      'in_cave': bool(step.get('in_cave')), 'entry': step['entry'], 'exit': step['exit'],
                      'specialist': step['specialist'], 'way': way, 'stretch': stretch, 'visit': visit})
    return steps


@pytest.fixture
def revisit(monkeypatch):
    """``route_steps('revisit')`` serves the test route (the other routes stay the native ones)."""
    steps, native_steps = _revisit_steps(), entry_states.native_route_steps
    monkeypatch.setattr(entry_states, 'native_route_steps',
                        lambda route=DEFAULT_ROUTE: steps if route == 'revisit' else native_steps(route))
    return route_steps('revisit')


def test_later_visit_names_round_trip():
    """Make, parse, glob: the first visit keeps the bare name, a later one adds ``_v<visit>`` before the chain; the
    audit's parser, the native one (the envs' ``StateName``), the chain's start step and a family's room glob read
    them alike."""
    for name, (level, room, side, chain, visit), entry in (
            ('0_1be_0', (0, 0x1b, 'e', 0, 1), 'E'), ('0_1be_v2_2', (0, 0x1b, 'e', 2, 2), 'E'),
            ('5_07cave_v2_1', (5, 0x07, 'cave', 1, 2), 'S'), ('0_3cc_v12_0', (0, 0x3c, 'c', 0, 12), 'cave')):
        assert parse_state_name(name) == (level, room, side, chain, visit)
        in_cave = side == 'cave'
        assert entry_states.state_stem(level, room, in_cave, entry, visit) + f'_{chain}' == name
        assert native.state_name(name) == (level, room, in_cave, entry, visit)
        assert native.state_name(f'/x/{name[:-2]}_h42_3.state') == (level, room, in_cave, entry, visit)
        assert fnmatch.fnmatch(f'{name}.state', f'{level}_{room:02x}*_[0-9].state')
    for bad in ('0_1be_v1_0', '0_1be_v02_0', '0_1be_v_0', '0_1be_v2_3', '0_1be_h3_v2_0'):
        assert parse_state_name(bad) is None, bad
    assert native.state_name('0_1be_v1_0') is None and native.state_name('start') is None
    step = entry_states.RouteStep(7, 5, 0x07, True, 'S', 'E', 'equipment-room', visit=2)
    assert step.filename(1) == '5_07cave_v2_1.state'
    later = [(s.index, s.filename(0)) for s in route_steps() if s.visit > 1]   # d2first: the legs and Dungeon 5's
    # Round 31, Dungeon 1's door: 1:0x73 from S again (the N door open) and 0:0x37 from the cave mouth again (out of
    # the D1 triforce); every later step four fewer than before (0x72, 0x74, 0x52 and 0x42 left the route).
    assert later == [(48, '1_73s_v2_0.state'), (64, '0_37c_v2_0.state'),
                     (143, '0_59w_v2_0.state'), (144, '0_5aw_v2_0.state'), (145, '0_5bw_v2_0.state'),
                     (146, '0_5cw_v2_0.state'), (147, '0_5dw_v2_0.state'), (160, '0_2ds_v2_0.state'),
                     (178, '0_2ce_v2_0.state'), (179, '0_1cs_v2_0.state'), (180, '0_1be_v2_0.state'),
                     (192, '5_07cave_v2_0.state'),
                     # Round 26, the leg to Dungeon 7: 0x55 from N again on either way of dock-44 (one name).
                     (207, '0_55n_v2_0.state'), (208, '0_54e_v2_0.state'), (209, '0_55n_v2_0.state'),
                     (211, '0_64e_v2_0.state'), (221, '0_53e_v2_0.state'), (222, '0_52e_v2_0.state'),
                     # Round 27, the leg to the magic sword: 0x51 from E on both ways of woods, 0x50 from E (clips).
                     (246, '0_51e_v2_0.state'), (247, '0_50e_v2_0.state'), (248, '0_51e_v2_0.state'),
                     # Round 28, the leg to Dungeon 8: 0x4c from N, 0x4d from W and 0x6d from N again (the earlier
                     # legs had the first).  Round 29, the leg to Dungeon 9 (0x38 from W, 0x48 from N, back from
                     # 0x47's heart cave) and Dungeon 9's tunnel 0x75 the second time.
                     (279, '0_4cn_v2_0.state'), (280, '0_4dw_v2_0.state'), (282, '0_6dn_v2_0.state'),
                     (295, '0_38w_v2_0.state'), (296, '0_48n_v2_0.state'), (341, '9_75cave_v2_0.state')]


def test_the_audit_follows_later_visits_and_counts_hearts_along_each_way(revisit, tmp_path):
    """A later visit's name is its own step (d2first's second visit of 0x5d from W, the test route's third); a
    room and side on both ways of a stretch is one visit, named for the clip way's step.  A stretch's plain way
    doesn't count the clip way's heart container room (d2first's coast stretch: 0x5f on both ways): 8 hearts up to
    0x5f on either way, 9 from the rejoin 0x4f, 10 after 0x2f's cave."""
    require_rom()
    steps, first = revisit, len(route_steps()) - 1
    index = entry_states.RouteIndex('revisit')
    at = {s.filename(0)[:-len('_0.state')]: s.index for s in steps[first:]}
    assert list(at) == ['0_5cw_v3', '0_5dw_v3', '0_6dn_v3', '0_6ew_v2', '0_6fw_v2', '0_5fs_v2', '0_7fn', '0_6fs',
                        '0_4fs_v2', '0_6fs_v2', '1_7fcave_v2']
    assert all(index.by_name[name] == i for name, i in at.items() if name not in ('0_6fw_v2', '0_5fs_v2'))
    assert index.by_name['0_6fw_v2'] == first + 4 and index.by_name['0_5fs_v2'] == first + 5   # the clip way's step
    assert index.by_name['0_5dw'] < index.by_name['0_5dw_v2'] < first and index.by_name['1_7fcave'] < first
    assert [s.way for s in steps[first + 4:first + 10]] == ['clips', 'clips', 'plain', 'plain', 'plain', 'plain']
    coast = next(s for s in native.route_stretches(DEFAULT_ROUTE) if s['name'] == 'coast-heart')
    hearts = {way: [index.hearts(i) for i in coast[way]] for way in ('clips', 'plain')}
    assert hearts == {'clips': [8] * len(coast['clips']), 'plain': [8] * len(coast['plain'])}
    assert [steps[i].room for i in (coast['clips'][-1], coast['plain'][-1], coast['rejoin'])] == [0x5f, 0x5f, 0x4f]
    assert index.hearts(coast['rejoin']) == 9
    cave = next(s.index for s in steps if (s.level, s.room, s.in_cave) == (0, 0x2f, True))
    assert (index.hearts(cave), index.hearts(cave + 1), index.max_hearts) == (9, 10, 15)
    assert {index.hearts(s.index) for s in steps[first:]} == {15}                   # after 0x47's container
    for name in ('0_5dw_0', '0_5dw_v2_0', '0_5dw_v3_0'):
        shutil.copy(REPO_STATES_DIR / '0_5dw_0.state', tmp_path / f'{name}.state')
    rows = {r['state']: r for r in entry_states.audit(sorted(glob.glob(str(tmp_path / '*.state'))), loads=1,
                                                      states_dir=str(REPO_STATES_DIR), route='revisit')}
    first_visit, second_visit, third_visit = rows['0_5dw_0'], rows['0_5dw_v2_0'], rows['0_5dw_v3_0']
    assert (first_visit['route_step'], first_visit['expected_hearts'], audit_problems(first_visit)) == \
        (index.by_name['0_5dw'], BASE_HEARTS, [])
    assert (second_visit['route_step'], second_visit['expected_hearts']) == (index.by_name['0_5dw_v2'], 8)
    assert (third_visit['route_step'], third_visit['expected_hearts']) == (first + 1, 15)
    for row in (second_visit, third_visit):                             # the first visit's 3 hearts, not the route's
        assert audit_problems(row) == ['HEARTS'], row
    missing = entry_states.directory_problems(str(tmp_path), 'revisit')
    assert 'MISSING 0_5dw_v2_1.state' in missing and 'MISSING 0_5dw_v3_1.state' in missing
    assert 'MISSING 1_7fcave_v2_0.state' in missing


def test_path_names_a_later_visit_after_the_step_it_comes_from(revisit, monkeypatch, tmp_path):
    """``path`` walks on from its source's step: from the step before the test route's own (Ganon's room, d2first's
    last step but Zelda's) 0x5c and 0x5d from W are the test route's third visits (``_v3``), from d2first's coast
    plain way (0x5b from W, its second visit) the second, from d2first's first 0x5b the first."""
    require_rom()
    first = len(route_steps()) - 1                                      # the test route's first own step
    _fake_crossings(monkeypatch, {})
    rooms = [MapLocation(0, 0x5c, False), MapLocation(0, 0x5d, False)]
    visits = {v: [s.index for s in revisit[:first]
                  if (s.level, s.entry, s.visit) == (0, 'W', v) and s.room in (0x5c, 0x5d)] for v in (1, 2)}
    plain_5b = next(s.index for s in revisit[:first] if (s.level, s.room, s.entry, s.visit) == (0, 0x5b, 'W', 2))
    for out, step, (files, indices) in (
            ('late', first - 1, (['0_5cw_v3_2.state', '0_5dw_v3_2.state'], [first, first + 1])),
            ('coast', plain_5b, (['0_5cw_v2_2.state', '0_5dw_v2_2.state'], visits[2])),
            ('early', None, (['0_5cw_2.state', '0_5dw_2.state'], visits[1]))):
        source, out = tmp_path / f'{out}_0.state', tmp_path / out
        shutil.copy(REPO_STATES_DIR / '0_5bw_0.state', source)
        out.mkdir()
        if step is not None:
            _merge_manifest(str(out), [{'file': source.name, 'chain': 0, 'route_step': step}])
        manifest, failed = build_path(str(source), rooms, chain=2, out=str(out), iterations=1, patience=1,
                                      log=lambda _: None, route='revisit', states_dir=str(REPO_STATES_DIR))
        assert failed == [] and [(e['file'], e['route_step']) for e in manifest] == list(zip(files, indices))


class FakeCrossing:
    """Stands in for Go-Explore: fails into the rooms in ``fail`` (room -> failures before it succeeds)."""

    def __init__(self, fail):
        self.fail = dict(fail)
        self.calls = []

    def __call__(self, step, goal, source, seed, iterations, patience, **_):
        self.calls.append((goal.room, seed, os.path.basename(source)))
        stats = {'env_steps': 10, 'attempts': 1, 'seconds': 0.0}
        if self.fail.get(goal.room, 0) > 0:
            self.fail[goal.room] -= 1
            return None, stats
        return (step.room, goal.room), {**stats, 'steps': 5, 'health': 3.0, 'ending': 'exit'}


def _fake_crossings(monkeypatch, fail, raise_on=None):
    crossing = FakeCrossing(fail)
    if raise_on is not None:
        def crossing_or_crash(*args, **kwargs):
            if len(crossing.calls) + 1 == raise_on:
                raise KeyboardInterrupt
            return crossing(*args, **kwargs)
        monkeypatch.setattr(entry_states, 'cross_room', crossing_or_crash)
    else:
        monkeypatch.setattr(entry_states, 'cross_room', crossing)
    monkeypatch.setattr(entry_states, 'write_entry_state',
                        lambda game, pre_entry, path, expected: open(path, 'wb').close())
    return crossing


def _fake_build_path(monkeypatch, states_dir, out, fail, rooms=(0x67, 0x57, 0x47), source='start'):
    crossing, logs = _fake_crossings(monkeypatch, fail), []
    locations = [room if isinstance(room, MapLocation) else MapLocation(0, room, False) for room in rooms]
    manifest, failed = build_path(source, locations, chain=2, out=str(out), iterations=1, patience=1,
                                  log=logs.append, route=DEFAULT_ROUTE, states_dir=str(states_dir))
    return manifest, crossing.calls, logs, failed


def test_build_path_backtracks_into_the_previous_room_with_a_new_seed(monkeypatch, states_dir, tmp_path):
    manifest, calls, _, failed = _fake_build_path(monkeypatch, states_dir, tmp_path, {0x57: 2})
    assert failed == []
    assert calls == [(0x67, 2, 'start'), (0x57, 2, '0_67s_2.state'),
                     (0x67, 1002, 'start'), (0x57, 2, '0_67s_2.state'),
                     (0x67, 2002, 'start'), (0x57, 2, '0_67s_2.state'), (0x47, 2, '0_57s_2.state')]
    assert [(e['file'], e['explore_seed'], e['from']) for e in manifest] == [
        ('0_67s_2.state', 2002, 'start'), ('0_57s_2.state', 2, str(tmp_path / '0_67s_2.state')),
        ('0_47s_2.state', 2, str(tmp_path / '0_57s_2.state'))]
    assert (manifest[0]['route_step'], manifest[0]['off_route']) == (3, False)
    # Off-route rooms remember the route step they were reached from.
    assert [(e['route_step'], e.get('from_step')) for e in manifest[1:]] == [(-1, 3), (-1, 3)]
    assert all(e['entry'] == 'S' and e['specialist'] == (native.specialist_for((0, int(e['room'], 16))) or 'none')
               for e in manifest)
    with open(tmp_path / MANIFEST, encoding='utf-8') as file:
        assert sorted(e['file'] for e in json.load(file)) == sorted(e['file'] for e in manifest)


def test_build_path_gives_up_after_the_backtracks(monkeypatch, states_dir, tmp_path):
    manifest, calls, logs, failed = _fake_build_path(monkeypatch, states_dir, tmp_path, {0x57: 99})
    assert [seed for room, seed, _ in calls if room == 0x67] == [2, 1002, 2002, 3002]
    assert len(calls) == 8
    assert logs[-1] == '[path] not built: 0_57s_2.state, 0_47s_2.state'
    assert [(e['file'], e['explore_seed']) for e in manifest] == [('0_67s_2.state', 3002)]
    assert failed == ['0_57s_2.state', '0_47s_2.state']

    manifest, calls, _, failed = _fake_build_path(monkeypatch, states_dir, tmp_path / 'first', {0x67: 99})
    assert manifest == [] and calls == [(0x67, 2, 'start')]                 # nothing earlier to re-cross
    assert failed == ['0_67s_2.state', '0_57s_2.state', '0_47s_2.state']


def test_an_interrupted_build_keeps_every_written_state_in_the_manifest(monkeypatch, states_dir, tmp_path):
    """F046: each file's entry is merged as it is written, not at the end."""
    _fake_crossings(monkeypatch, {}, raise_on=3)
    with pytest.raises(KeyboardInterrupt):
        build_path('start', [MapLocation(0, room, False) for room in (0x67, 0x57, 0x47)], chain=2, out=str(tmp_path),
                   iterations=1, patience=1, log=lambda _: None, route=DEFAULT_ROUTE, states_dir=str(states_dir))
    with open(tmp_path / MANIFEST, encoding='utf-8') as file:
        assert sorted(e['file'] for e in json.load(file)) == ['0_57s_2.state', '0_67s_2.state']
    assert not (tmp_path / entry_states.BUILD_RECORD).exists()          # unfinished: install refuses it
    with pytest.raises(RuntimeError, match='still running or was stopped'):
        install(str(tmp_path), str(tmp_path / 'live'))


def test_build_and_path_exit_non_zero_naming_the_first_state_not_rebuilt(monkeypatch, states_dir, tmp_path, capsys):
    """F118: a failed on-route crossing is an error, and the staged result only goes live through ``install``."""
    monkeypatch.setattr(entry_states, 'STATES_DIR', states_dir)
    _fake_crossings(monkeypatch, {0x67: 99})
    staged = tmp_path / 'staged'
    assert entry_states.main(['build', '--chains', '0', '--out', str(staged)]) == 1
    out = capsys.readouterr().out
    assert 'FAILED: not rebuilt from 0_67s_0.state' in out
    assert sorted(p.name for p in staged.glob('*.state')) == ['0_77c_0.state', '0_77cave_0.state']
    live = tmp_path / 'live'
    with pytest.raises(RuntimeError, match='failed at 0_67s_0.state'):
        install(str(staged), str(live))
    assert install(str(staged), str(live), partial=True) == ['0_77c_0.state', '0_77cave_0.state']
    with open(live / MANIFEST, encoding='utf-8') as file:
        assert [e['file'] for e in json.load(file)] == ['0_77cave_0.state', '0_77c_0.state']
    assert entry_states.main(['path', '--source', 'start', '--rooms', '0:0x67', '--out', str(tmp_path / 'p')]) == 1


def test_path_names_entries_across_a_level_boundary_like_the_route(monkeypatch, tmp_path):
    """F115: a dungeon's entrance room is entered S, the overworld out of a dungeon ``c`` (cave)."""
    require_rom()
    assert path_entry(MapLocation(0, 0x37, False), MapLocation(1, 0x73, False)) == 'S'
    assert path_entry(MapLocation(2, 0x7d, False), MapLocation(0, 0x3c, False)) == 'cave'
    with pytest.raises(ValueError, match='not adjacent'):
        path_entry(MapLocation(0, 0x37, False), MapLocation(0, 0x39, False))
    manifest, *_ = _fake_build_path(monkeypatch, REPO_STATES_DIR, tmp_path / 'd1', {},
                                    rooms=[MapLocation(1, 0x73, False)], source='0_37e_0')
    step = next(s for s in route_steps() if s.location == MapLocation(1, 0x73, False) and s.entry == 'S')
    assert [(e['file'], e['route_step']) for e in manifest] == [('1_73s_2.state', step.index)]
    manifest, *_ = _fake_build_path(monkeypatch, REPO_STATES_DIR, tmp_path / 'ow', {},
                                    rooms=[MapLocation(0, 0x3c, False)], source='2_7ds_0')
    step = next(s for s in route_steps() if s.location == MapLocation(0, 0x3c, False) and s.entry == 'cave')
    assert [(e['file'], e['route_step']) for e in manifest] == [('0_3cc_2.state', step.index)]


def test_audit_cli_reports_rows_and_writes_json(states_dir, tmp_path, capsys):
    out = tmp_path / 'audit.json'
    assert entry_states.main(['audit', '--states', str(states_dir / 'start.state'), '--loads', '2',
                              '--output', str(out)]) == 0
    assert capsys.readouterr().out.splitlines()[0].startswith('start ')
    row, = json.loads(out.read_text())
    assert (row['state'], row['level'], row['room'], row['in_cave']) == ('start', 0, '0x77', False)
    assert not audit_problems(row)                  # the game start has no entry before it and no monsters


def test_entry_side_tells_the_whirlwind_from_a_walk_in_from_the_west():
    """Round 26: a built ``0_45r`` state's first playable frame has Link at X 0 facing E, as a walk in from the W
    has, but carried by the whirlwind (object $2E in a slot); released, he stands at X $80."""
    class State:
        def __init__(self, x, objects=(), direction='E', level=0):
            self.full_location = (level, 0x45, False)
            self.link = {'direction': direction, 'x': x, 'y': 0x8D}
            self._types = dict(objects)

        def read(self, address):
            return self._types.get(address - entry_states.OBJ_TYPE, 0)

    side = entry_states.entry_side
    assert side(State(0)) == 'w'
    assert side(State(0, {1: 0x0A})) == 'w'                          # a monster is no whirlwind
    assert side(State(0, {3: entry_states.OBJ_WHIRLWIND})) == 'r'
    assert side(State(entry_states.WHIRLWIND_RELEASE_X)) == 'r'
    assert side(State(0xF0, {3: entry_states.OBJ_WHIRLWIND}, direction='W')) == 'e'
    assert side(State(0, {3: entry_states.OBJ_WHIRLWIND}, level=7)) == 'w'


def test_entry_side_reads_a_dock_landing_as_the_whirlwind():
    """Round 36: a dock warp (0:0x55 -> 0x34, 0:0x3f -> 0x31) sets Link down one row above the level's stand-in room
    facing N, with the whirlwind still in the room; facing N without it he walked in from the S."""
    class State:
        def __init__(self, x, objects=(), room=0x34):
            self.full_location = (0, room, False)
            self.link = {'direction': 'N', 'x': x, 'y': 0x8D}
            self._types = dict(objects)

        def read(self, address):
            return self._types.get(address - entry_states.OBJ_TYPE, 0)

    side = entry_states.entry_side
    assert side(State(0xF0, {2: entry_states.OBJ_WHIRLWIND})) == 'r'
    assert side(State(0xE0, {2: entry_states.OBJ_WHIRLWIND}, room=0x31)) == 'r'
    assert side(State(0xF0)) == 's'


# --- round 44: one state per door, from one real walk ---

def test_a_walked_route_has_one_state_per_door():
    """``d3first`` (its own start states) has chain 0 alone, built by ``walk``; ``d2first`` keeps chains 0-2 and
    ``build``.  A whole-directory audit wants every door's ``_0`` file and the walk record."""
    assert entry_states.route_chains('d3first') == (entry_states.WALK_CHAIN,) == (0,)
    assert entry_states.route_chains(DEFAULT_ROUTE) == CHAINS
    steps = route_steps('d3first')
    assert all(s.clear is not None for s in steps)
    assert steps[9].planned_kills() == {'max_kills': 1, 'exit_kills': 1}        # 3x5b's first pass: one Darknut
    assert [s.planned_kills() for s in steps[:4]] == [{'clear': True}] * 3 + [{'max_kills': 0}]


def test_build_and_path_refuse_a_walked_route(capsys):
    assert entry_states.main(['build', '--route', 'd3first']) == 2
    assert entry_states.main(['path', '--route', 'd3first', '--source', '3_7cs_0', '--rooms', '3:0x7b']) == 2
    assert 'walk --route d3first' in capsys.readouterr().err


def test_the_walk_record_names_each_file_by_its_bytes(tmp_path):
    """UNWALKED: a namespaced state its walk record does not list with these very bytes (another chain, a file
    edited after the walk); a bare name is no walk's.  WALK-RECORD: a walked route without its record."""
    name = 'd3first_3_7cs_0.state'
    shutil.copyfile(REPO_STATES_DIR / '0_05e_0.state', tmp_path / name)
    shutil.copyfile(REPO_STATES_DIR / '0_05e_0.state', tmp_path / 'd3first_3_7cs_1.state')
    shutil.copyfile(REPO_STATES_DIR / '0_05e_0.state', tmp_path / '0_05e_0.state')
    assert entry_states.walked_state(str(tmp_path / name)) is False                 # no record
    assert any(p.startswith('WALK-RECORD d3first') for p in entry_states.directory_problems(str(tmp_path), 'd3first'))
    record = {'route': 'd3first', 'walk': 'w', 'commit': 'abc', 'boot': {'name': 'LINK', 'delay': 1},
              'doors': {name: {'sha256': entry_states._sha256(str(tmp_path / name))}}}  # pylint: disable=protected-access
    (tmp_path / 'd3first_walk.json').write_text(json.dumps(record))
    assert entry_states.walked_state(str(tmp_path / name)) is True
    assert entry_states.walked_state(str(tmp_path / 'd3first_3_7cs_1.state')) is False
    assert entry_states.walked_state(str(tmp_path / '0_05e_0.state')) is None
    problems = entry_states.directory_problems(str(tmp_path), 'd3first')
    assert not any(p.startswith('WALK-RECORD') for p in problems)
    assert 'MISSING d3first_3_7be_0.state' in problems and 'MISSING d3first_3_7be_1.state' not in problems
    with open(tmp_path / name, 'r+b') as file:
        file.seek(-1, os.SEEK_END)
        last = file.read(1)
        file.seek(-1, os.SEEK_END)
        file.write(bytes([last[0] ^ 1]))
    assert entry_states.walked_state(str(tmp_path / name)) is False
    assert 'UNWALKED' in audit_problems({'name_ok': True, 'named_room_matches': True, 'pre_entry': True,
                                         'full_count': 0, 'full': True, 'hearts': 3, 'walked': False})


def test_installing_a_walk_replaces_the_routes_states(tmp_path):
    """A walk's build installs its record beside the states and removes every other state of its namespace (and its
    manifest entry): one state per door, all from one walk; another route's states stay."""
    staged, states = tmp_path / 'staged', tmp_path / 'states'
    staged.mkdir()
    states.mkdir()
    for name in ('d3first_3_7cs_0.state',):
        shutil.copyfile(REPO_STATES_DIR / '0_05e_0.state', staged / name)
    for name in ('d3first_3_7cs_1.state', 'd3first_3_7be_0.state', '0_05e_0.state'):
        shutil.copyfile(REPO_STATES_DIR / '0_05e_0.state', states / name)
    _merge_manifest(str(states), [{'file': n, 'chain': int(n[-7]), 'route_step': 1}
                                  for n in ('d3first_3_7cs_1.state', 'd3first_3_7be_0.state', '0_05e_0.state')])
    _merge_manifest(str(staged), [{'file': 'd3first_3_7cs_0.state', 'chain': 0, 'route_step': 6}])
    (staged / entry_states.BUILD_RECORD).write_text(json.dumps({'command': None, 'files': [], 'failed': []}))
    record = {'route': 'd3first', 'walk': 'w', 'commit': 'abc', 'boot': {'name': 'LINK', 'delay': 1},
              'doors': {'d3first_3_7cs_0.state': {'sha256': 'x'}}}
    (staged / entry_states.WALK_RECORD).write_text(json.dumps(record))
    assert install(str(staged), str(states)) == ['d3first_3_7cs_0.state']
    files = sorted(f for f in os.listdir(states) if not f.endswith('.lock'))
    assert files == ['0_05e_0.state', 'd3first_3_7cs_0.state', 'd3first_walk.json', MANIFEST]
    with open(states / MANIFEST, encoding='utf-8') as file:
        assert sorted(e['file'] for e in json.load(file)) == ['0_05e_0.state', 'd3first_3_7cs_0.state']
    installed = entry_states.read_walk_record('d3first', str(states))
    assert installed['doors'] == {'d3first_3_7cs_0.state': {'sha256': 'x', 'walk': 'w'}}
    assert installed['walks'] == {'w': {'commit': 'abc', 'boot': {'name': 'LINK', 'delay': 1}}}


def test_a_segment_walk_merges_into_the_record(tmp_path):
    """A segment (walked from its start door's checked state) installs beside the first walk: each door names its
    walk, a walk no door names is dropped, and the audit asks each walk for a commit and a start."""
    states = tmp_path / 'states'
    states.mkdir()
    first = {'route': 'd3first', 'current': 'a', 'walks': {'a': {'commit': 'c', 'boot': {'name': 'LINK', 'delay': 1}},
                                                            'old': {'commit': 'c', 'boot': {'delay': 1}}},
             'doors': {'d3first_3_7cs_0.state': {'sha256': 'x', 'walk': 'a'},
                       'd3first_0_37c_v2_0.state': {'sha256': 'y', 'walk': 'a'}}}
    (states / 'd3first_walk.json').write_text(json.dumps(first))
    staged = tmp_path / 'staged'
    staged.mkdir()
    (staged / entry_states.BUILD_RECORD).write_text(json.dumps({'command': None, 'files': [], 'failed': []}))
    second = {'route': 'd3first', 'current': 'b', 'walks': {'b': {'commit': 'c', 'segment': {'start_step': 79}}},
              'doors': {'d3first_2_7ds_0.state': {'sha256': 'z', 'walk': 'b'}}}
    (staged / entry_states.WALK_RECORD).write_text(json.dumps(second))
    install(str(staged), str(states), partial=True)
    merged = entry_states.read_walk_record('d3first', str(states))
    assert sorted(merged['walks']) == ['a', 'b'] and 'current' not in merged
    assert {name: door['walk'] for name, door in merged['doors'].items()} == {
        'd3first_3_7cs_0.state': 'a', 'd3first_0_37c_v2_0.state': 'a', 'd3first_2_7ds_0.state': 'b'}
    assert not any(p.startswith('WALK-RECORD') for p in entry_states.directory_problems(str(states), 'd3first'))


def test_a_walks_install_removes_the_doors_the_route_no_longer_has(tmp_path):
    """2.0.3.0: a door of an earlier walk whose name is no step of the route any more (`d3first_9_16s`: 9:0x16 from S,
    gone with the red ring's stretch) leaves the record, the states dir and the manifest when a later walk installs,
    a segment's too; a door the route still has stays as it was until its own walk replaces it."""
    states, staged = tmp_path / 'states', tmp_path / 'staged'
    states.mkdir()
    staged.mkdir()
    doors = ('d3first_9_16s_0.state', 'd3first_9_16w_0.state', 'd3first_3_7cs_0.state')
    for name in doors:
        shutil.copyfile(REPO_STATES_DIR / '0_05e_0.state', states / name)
    _merge_manifest(str(states), [{'file': name, 'chain': 0, 'route_step': 1} for name in doors])
    first = {'route': 'd3first', 'walks': {'a': {'commit': 'c', 'boot': {'name': 'LINK', 'delay': 1}}},
             'doors': {name: {'sha256': 'x', 'walk': 'a', 'route_step': 1} for name in doors}}
    (states / 'd3first_walk.json').write_text(json.dumps(first))
    assert entry_states.pending_walk('d3first', str(states))['d3first_9_16s_0.state'] == 'retired'
    (staged / entry_states.BUILD_RECORD).write_text(json.dumps({'command': None, 'files': [], 'failed': []}))
    step = entry_states.RouteIndex('d3first').by_name['d3first_9_16w']
    second = {'route': 'd3first', 'current': 'b', 'walks': {'b': {'commit': 'c', 'segment': {'start_step': 231}}},
              'doors': {'d3first_9_16w_0.state': {'sha256': 'z', 'walk': 'b', 'route_step': step}}}
    (staged / entry_states.WALK_RECORD).write_text(json.dumps(second))
    shutil.copyfile(REPO_STATES_DIR / '0_05e_0.state', staged / 'd3first_9_16w_0.state')
    _merge_manifest(str(staged), [{'file': 'd3first_9_16w_0.state', 'chain': 0, 'route_step': step}])
    install(str(staged), str(states), partial=True)
    merged = entry_states.read_walk_record('d3first', str(states))
    assert {name: door['walk'] for name, door in merged['doors'].items()} == {
        'd3first_9_16w_0.state': 'b', 'd3first_3_7cs_0.state': 'a'}
    assert sorted(f for f in os.listdir(states) if f.endswith('.state')) == [
        'd3first_3_7cs_0.state', 'd3first_9_16w_0.state']
    with open(states / MANIFEST, encoding='utf-8') as file:
        assert sorted(e['file'] for e in json.load(file)) == ['d3first_3_7cs_0.state', 'd3first_9_16w_0.state']
    pending = entry_states.pending_walk('d3first', str(states))
    assert 'd3first_9_16w_0.state' not in pending and 'd3first_9_16s_0.state' not in pending


def test_a_door_whose_step_changed_its_exit_waits_for_the_walk(tmp_path):
    """2.0.3.0 (the review of route65): `d3first_0_38w_v2` kept its step (231) while the step's exit went S -> N, so
    its tracks lead to the old exit: `pending_walk` compares the exit a walk recorded for the door (`exit`, written by
    every walk since) with the step's, and a record without one by `WALKED_EXITS`; a walk to the step as it stands
    clears it."""
    states = tmp_path / 'states'
    states.mkdir()
    step = entry_states.RouteIndex('d3first').by_name['d3first_0_38w_v2']
    assert step == 231 and entry_states.WALKED_EXITS['d3first'] == {'d3first_0_38w_v2': 'S'}

    def pending(door):
        record = {'route': 'd3first', 'current': 'a', 'walks': {'a': {'commit': 'c'}},
                  'doors': {'d3first_0_38w_v2_0.state': {'sha256': 'x', 'walk': 'a', 'route_step': step, **door}}}
        (states / 'd3first_walk.json').write_text(json.dumps(record))
        return entry_states.pending_walk('d3first', str(states)).get('d3first_0_38w_v2_0.state')
    assert pending({}) == 'rebuild'
    assert pending({'exit': 'S'}) == 'rebuild'
    assert pending({'exit': 'N'}) is None


def test_a_walk_and_an_installed_route_are_of_one_console_timing(tmp_path):
    """A walk is not resumed on the other timing (its machine is carried from door to door), nor are doors of two
    timings installed side by side. A record that names none is of ``V1``."""
    here = native.ZCORE_TIMING
    other = 'V2' if here == 'V1' else 'V1'

    def record(folder, door, timing):
        folder.mkdir(exist_ok=True)
        name = f'd3first_{door}_0.state'
        walk = {'commit': door, **({} if timing == 'V1' else {'timing': timing})}
        entry_states.write_json_atomic(folder / 'walk.json', {
            'route': 'd3first', 'current': door, 'walks': {door: walk},
            'doors': {name: {'walk': door, 'route_step': 1, 'sha256': 'x'}}})
        entry_states.write_json_atomic(folder / 'build.json', {'failed': []})
        (folder / name).write_bytes(b'state')
        return name

    record(tmp_path / 'walk', '1_45w', other)
    with pytest.raises(ValueError, match=f'was walked on a {other} console'):
        entry_states.walk('d3first', str(tmp_path / 'walk'), 1, 1, start_step=1, source='carry/x.state')
    states = tmp_path / 'states'
    first = record(tmp_path / 'first', '1_44w', other)
    entry_states.install(str(tmp_path / 'first'), str(states))
    second = record(tmp_path / 'second', '1_43n', here)
    with pytest.raises(RuntimeError, match='two timings'):
        entry_states.install(str(tmp_path / 'second'), str(states), partial=True)
    assert (states / first).is_file() and not (states / second).exists()


def test_doors_after_a_crossing_the_route_changed_wait_for_the_walk(tmp_path):
    """2.0.5.0 (the owner, Dec 13: 1:0x44 crossed without its kills): a door whose walk record says it was reached by a
    crossing (``clear`` of its ``from_step``) other than the route's now waits for the walk, and so does every door at
    or after it (their machines were carried on from it); a door before it, and every door once the record's crossing
    is the route's, does not."""
    states = tmp_path / 'states'
    states.mkdir()
    index = entry_states.RouteIndex('d3first')
    d1 = index.by_name['d3first_1_44w']
    assert index.steps[d1].clear is False
    names = {'before': 'd3first_1_43n', 'door': 'd3first_1_45w', 'after': 'd3first_1_35s'}

    def pending(crossing):
        doors = {f'{name}_0.state': {'sha256': 'x', 'walk': 'a', 'route_step': index.by_name[name], 'exit':
                                     index.steps[index.by_name[name]].exit, 'from_step': index.by_name[name] - 1,
                                     'clear': index.steps[index.by_name[name] - 1].clear} for name in names.values()}
        doors['d3first_1_45w_0.state']['clear'] = crossing
        record = {'route': 'd3first', 'current': 'a', 'walks': {'a': {'commit': 'c'}}, 'doors': doors}
        (states / 'd3first_walk.json').write_text(json.dumps(record))
        return entry_states.pending_walk('d3first', str(states))
    assert pending(True) == {'d3first_1_45w_0.state': 'rebuild', 'd3first_1_35s_0.state': 'rebuild'}
    assert pending(False) == {}
    assert pending(0) == {'d3first_1_45w_0.state': 'rebuild', 'd3first_1_35s_0.state': 'rebuild'}
