"""The start rules of the ``d3first`` generation's tasks (2.0.3.0; the owner, Dec 3: "Training starts match real
play"): no task stages kills (one that did would need its evidence, and the loader refuses it without), every task
draws its hearts and bombs as the generation does or says why, half the resets start from the previous model's
harvested arrivals (2.0.4.0; wallmaster, with its 7x0d room slot, none), and the families' own files, which older
routes share, are as they were."""

import json
from pathlib import Path

import pytest
import yaml

from triforce import _native, starts
from triforce.lab.collect import task_yaml
from triforce.specialist import ConfigError, load_specialist

from .conftest import REPO_STATES_DIR

ROUTE = 'd3first'
TASKS = starts.route_tasks(ROUTE)
GENERATION = starts.generation_file(ROUTE)

# The draws that differ from the generation's default and have no reason on record (Starts65, Dec 3: the reasons were
# copied from the task files' comments where one was written; none was invented). Each needs a reason from the lead or
# the owner, or its removal; this list only shrinks. Empty since Dec 4: Manhandla's `bombs: [2, 8]` was removed (the
# owner, question 26: the bag comes from the arrivals).
AWAITING_A_REASON: dict[str, list[str]] = {}

# What was staged until Dec 3, as `specialists/d3first/_staged_kills_off.yaml` keeps it: task -> room -> kills.
WAS_STAGED = {
    'darknut': {'(3, 0x5b, W)': [1, 3], '(5, 0x05)': [1, 5], '(5, 0x64)': [1, 5], '(8, 0x5e)': [1, 4],
                '(8, 0x3e)': [1, 5]},
    'goriya': {'(7, 0x49)': [1, 5], '(7, 0x1a)': [1, 5], '(7, 0x1b)': [1, 5]},
    'like-like': {'(9, 0x14)': [1, 4]},
    'wallmaster': {'(7, 0x0d)': [1, 4]},
    'wizzrobe': {'(6, 0x38)': [1, 6], '(6, 0x3a)': [1, 6], '(9, 0x05)': [1, 4], '(9, 0x10)': [1, 4]},
}


def effective(key: str) -> dict:
    return load_specialist(task_yaml(key)).to_dict()


def test_the_generation_draws_half_from_the_previous_models_refit_by_default():
    """The owner, Dec 3: "the hearts and bombs draws are refitted from 2.0.2.0's whole games by default"; Dec 4,
    question 28: "the share of resets drawn from real arrivals 0.5" (it was 1.0, the builder's reading). Half the seed
    resets take the hearts and bombs of one of the previous model's arrivals at their door (`chain_hp`, `chain_bombs`
    0.5) once the table says it was fitted from that model (`arrivals_from`), with no further edit, the other half the
    `hp`, `full_hp`, `bombs` and `bombs_share` draws; before that refit a training that draws it is refused
    (`triforce.inputs.check_arrival_table`, tests/test_inputs.py), and a load draws nothing from it
    (`env::config::GameData::arrivals`, crates/env/tests/game_data.rs). 2.0.4.0: the previous model is 2.0.3.0, the
    table refitted from its two 1000-game sets from power on, and the table says so; and half the resets start from
    one of its harvested arrivals (`harvested_fraction` 0.5, the lead, Dec 9). 2.0.5.0: the previous model is 2.0.4.0
    (its two official sets, refit by Data205). 2.0.5.1: 2.0.5.0 (its 5,000 official games, refit by Data2051), and
    the bombs closer to its arrivals (the owner, Dec 18: "it should draw closer to 2.0.5.0"): `chain_bombs` 0.8, the
    other fifth 0-8 (`bombs_share` 1.0: the walked state's own bag is not drawn)."""
    assert starts.generation_defaults(ROUTE) == {
        'draws': {'hp': [0.15, 'max'], 'full_hp': 0.5, 'chain_hp': 0.5, 'chain_bombs': 0.8, 'bombs': [0, 8],
                  'bombs_share': 1.0, 'room_bombs': None, 'room_bombs_share': None, 'room_bomb_counts': None,
                  'room_low_hearts': None},
        'arrivals_from': '2.0.5.0', 'harvested_fraction': 0.5}
    table = json.loads((Path(__file__).resolve().parents[1] / 'triforce' / 'chain_hp.d3first.json').read_text())
    assert table['provenance']['model'] == '2.0.5.0'
    assert set(starts.DRAW_SETTINGS) == set(starts.generation_defaults(ROUTE)['draws'])
    assert len(TASKS) == 34


@pytest.mark.parametrize('key', TASKS)
def test_no_task_draws_its_share_from_the_table_otherwise(key):
    """Question 28 (the owner, Dec 4): every task draws the generation's share, the six that stated half before with
    an old reason (Digdogger, Like-Like, Vire, Ganon, Patra, Wizzrobe) too; so no task's own `hp`, `full_hp`,
    `bombs` or `bombs_share` is hidden by a share of 1.0 (the review of starts65, P2: Gleeok's `full_hp: 0.25` and
    Manhandla's `bombs: [2, 8]` were, under the builder's 1.0)."""
    task = effective(key)
    defaults = starts.generation_defaults(ROUTE)
    draws, reasons = task['ram_randomization'], task['ram_randomization'].get('reasons') or {}
    # 2.0.4.0: the refit from 2.0.3.0's whole games fits every door of the route (Dungeon 9 and the leg to it too), so
    # no task states its own share any more (Stage78's four, whose doors 2.0.2.0's table left unfitted, draw it now).
    assert draws.get('chain_hp') == 0.5 and draws.get('chain_bombs') == 0.8
    assert 'chain_hp' not in reasons and 'chain_bombs' not in reasons
    assert starts.hidden_overrides(task, defaults) == []


def test_goriyas_staged_kill_track_is_left_out_of_its_curriculum(tmp_path):
    """The owner's D2 ("staged kills are off by default, kept only [...] with the evidence written down"), question 27
    (Dec 4: "staged kills off everywhere unless a teacher fails without them", that state too): goriya@d3first's one
    track of 7x49 from S starts with four kills banked (`d3first_7_49s_0~k4`) and no evidence is on record, so the
    task declares the seed untracked and no training draws it (`inputs.seed_tracks`, as the native
    `Curriculum::of_seeds`); the lab links every other track of the task's seeds, none of that seed's and none of
    another route's or a retired door's (`lab.collect.route_only`)."""
    from triforce import inputs                       # pylint: disable=import-outside-toplevel
    from triforce.lab.collect import route_only     # pylint: disable=import-outside-toplevel
    goriya = load_specialist(task_yaml(f'goriya@{ROUTE}'))
    assert goriya.to_dict()['curriculum']['untracked'] == ['d3first_7_49s_[0-9]']
    source = tmp_path / 'tracks'
    for track, start in [('d3first_7_49s_0~k4', 'd3first_7_49s_0'), ('d3first_7_79s_0', 'd3first_7_79s_0'),
                         ('7_49s_0~k4', '7_49s_0'), ('d3first_9_27w_0', 'd3first_9_27w_0')]:
        (source / track).mkdir(parents=True)
        (source / track / 'trajectory.json').write_text(json.dumps({'start_state': f'{start}.state', 'success': True}))
        (source / track / '0000.state').write_bytes(b'')
    assert inputs.seed_tracks(goriya, source, REPO_STATES_DIR) == {'d3first_7_79s_0': 'd3first_7_79s_0'}
    curriculum = {**goriya.to_dict()['curriculum'], 'trajectories': str(source)}
    routed = route_only(goriya.replace(curriculum=curriculum), ROUTE, REPO_STATES_DIR, tmp_path / 'links')
    # The link folder holds every track of the route (FableRules82 P2: shared by the family's runs in a checkout);
    # the native curriculum keeps the task's own.
    assert sorted(p.name for p in Path(routed.curriculum.trajectories).iterdir()) == [
        'd3first_7_49s_0~k4', 'd3first_7_79s_0', 'd3first_9_27w_0']
    assert routed.to_dict()['curriculum']['untracked'] == ['d3first_7_49s_[0-9]']


@pytest.mark.parametrize('key', TASKS)
def test_no_task_draws_a_staged_kill_track(key):
    """Question 27 (the owner, Dec 4): staged kills off everywhere, the curriculum's too: of the tracks in the task's
    folder of this checkout's trajectories (or the store's snapshot), the ones a training draws (`inputs.seed_tracks`)
    include no staged-kill track (`<state>~k<K>`, `python -m triforce.explore --room-kills`)."""
    from triforce import inputs, paths                # pylint: disable=import-outside-toplevel
    from .conftest import REPO_STATES_DIR             # pylint: disable=import-outside-toplevel
    config = load_specialist(task_yaml(key))
    if not config.curriculum.enabled:
        return
    folder = Path(config.curriculum.trajectories or paths.data_dir('trajectories') / config.name)
    if not folder.is_dir():
        pytest.skip(f"{folder}: no trajectories here")
    assert [track for track in inputs.seed_tracks(config, folder, REPO_STATES_DIR) if '~k' in track] == []


@pytest.mark.parametrize('key', TASKS)
def test_no_task_stages_kills_without_evidence(key):
    """Every task of the generation is under its staged-kill switch (it extends ``_generation.yaml``, so the loader
    refuses an entry without evidence) and stages nothing today: no from-scratch teacher has yet been shown to fail
    a room without it. A task that stages again carries its evidence, checked here too."""
    task = effective(key)
    assert task['ram_randomization'].get('room_kills_need_evidence') is True, f"{key} does not extend {GENERATION.name}"
    assert starts.unjustified(task) == []
    for entry in starts.staged(task):
        assert entry['evidence'], f"{key}: {entry['room']} staged without evidence"
    assert starts.staged(task) == [], f"{key} stages kills again: is the evidence a from-scratch teacher's failure?"
    assert task['ram_randomization'].get('room_kills_share') is None


def test_a_staged_kill_added_to_a_task_is_refused_without_its_evidence(tmp_path):
    goriya = Path(task_yaml(f'goriya@{ROUTE}')).resolve()
    staged = "ram_randomization:\n  room_kills:\n    (7, 0x49): [1, 5]\n  room_kills_share: 0.5\n"
    bare = tmp_path / 'staged.yaml'
    bare.write_text(f"extends: {goriya}\n{staged}")
    with pytest.raises(ConfigError, match=r"room_kills: \(7, 0x49\).*room_kills_evidence"):
        load_specialist(str(bare))
    vague = tmp_path / 'vague.yaml'
    vague.write_text(f"extends: {goriya}\n{staged}  room_kills_evidence:\n    (7, 0x49): the room is hard\n")
    with pytest.raises(ConfigError, match='name the run'):
        load_specialist(str(vague))
    kept = tmp_path / 'kept.yaml'
    kept.write_text(f"extends: {goriya}\n{staged}  room_kills_evidence:\n"
                    "    (7, 0x49): 'gen3-goriya/s1 ended 7x49 at 0.02 after 20M steps without the staging'\n")
    task = load_specialist(str(kept)).to_dict()
    entry, = starts.staged(task)
    assert (entry['room'], entry['range']) == ('(7, 0x49)', [1, 5]) and 'gen3-goriya/s1' in entry['evidence']
    assert starts.unjustified(task) == [] and task['ram_randomization']['room_kills_share'] == 0.5


def test_what_was_staged_is_kept_on_record_and_the_families_own_files_are_untouched():
    record = yaml.safe_load((GENERATION.parent / '_staged_kills_off.yaml').read_text(encoding='utf-8'))
    assert record['share'] == 0.5
    kept = {task: {room: entry['kills'] for room, entry in rooms.items()} for task, rooms in record['staged'].items()}
    assert kept == WAS_STAGED
    for rooms in record['staged'].values():
        assert all(entry['why'].strip() and entry['doors'] for entry in rooms.values())
    doors = sorted(door for rooms in record['staged'].values() for entry in rooms.values() for door in entry['doors'])
    assert doors == sorted(['3_5bw', '5_05c', '5_05e', '5_64c', '5_64e', '8_3es', '8_5es', '7_1ac', '7_1aw', '7_1bw',
                            '7_49s', '9_14c', '7_0dw', '6_38s', '6_3aw', '9_05e', '9_10c', '9_10s'])
    assert '_staged_kills_off@d3first' not in TASKS and '_generation@d3first' not in TASKS
    # The families' own files (d2first's tasks and today's team read them) still stage what they staged; the
    # generation's wizzrobe, which extends its family's file, takes those entries away.
    for family in ('darknut', 'goriya', 'like-like', 'wallmaster', 'wizzrobe'):
        own = load_specialist(family).to_dict()['ram_randomization']
        assert own['room_kills'] and own['room_kills_share'] == 0.5 and 'room_kills_need_evidence' not in own
    wizzrobe = load_specialist('wizzrobe').to_dict()['ram_randomization']['room_kills']
    assert {room: list(kills) for room, kills in wizzrobe.items()} == WAS_STAGED['wizzrobe']


@pytest.mark.parametrize('key', TASKS)
def test_a_task_draws_as_its_generation_does_or_says_why(key):
    task = effective(key)
    defaults = starts.generation_defaults(ROUTE)
    assert starts.unreasoned(task, defaults) == AWAITING_A_REASON.get(key, []), (
        f"{key}: a hearts or bombs draw differs from {GENERATION.name} without ram_randomization.reasons (or one "
        f"awaited now has its reason: take it off AWAITING_A_REASON)")
    assert starts.idle_reasons(task, defaults) == [], f"{key}: a reason for a draw that is the generation's"
    assert task['harvested_fraction'] == harvested_share(key) and task['arrivals_from'] == '2.0.5.0'
    assert starts.task_problems(key) == {'unreasoned': AWAITING_A_REASON.get(key, []), 'idle_reasons': [],
                                         'unjustified': [], 'ungoverned': False}


def harvested_share(key: str) -> float:
    """The generation's 0.5, but wallmaster's 0 (2.0.4.0: its 7x0d room slot kept its flush starts on seed states, when
    a harvest was not yet split by room; since 2.0.6.0 `env::start_states::harvested_file_drawn` splits it)."""
    return 0.0 if key.split('@')[0] == 'wallmaster' else 0.5


def _arrivals(folder: Path, door: str, count: int) -> Path:
    """``count`` harvested arrivals at ``door``: copies of its walked state under harvested names."""
    folder.mkdir(parents=True)
    walked = (REPO_STATES_DIR / f'{ROUTE}_{door}_0.state').read_bytes()
    for seed in range(count):
        (folder / f'{ROUTE}_{door}_h{seed}_1.state').write_bytes(walked)
    return folder


def _drawn(config, folder: Path, resets: int) -> int:
    """Of ``resets`` resets of ``config`` drawing its harvested states from ``folder``, those that started there."""
    config = config.replace(harvested_states=str(folder))
    env = _native.Env(config, states_dir=str(REPO_STATES_DIR), seed=0)
    return sum(Path(env.reset()[1]['start_state']).parent == folder for _ in range(resets))


def test_half_the_resets_start_from_a_harvested_arrival_and_a_room_slot_its_rooms(tmp_path):
    """2.0.4.0 (the lead, Dec 9): a d3first task's resets draw about half from the harvested snapshot, the other half
    its seed states; wallmaster's task and its 7x0d room slot's (experiments/r44/wallmaster-7x0d.yaml) draw none.
    2.0.6.0 (the owner, Dec 20: the Olive Garden a room teacher of its own): a room slot's key draws its room's
    arrivals from the family's harvest, and its family's key the others (`env::start_states::harvested_file_drawn`)."""
    from triforce.lab import collect  # pylint: disable=import-outside-toplevel
    zol = load_specialist(task_yaml(f'zol@{ROUTE}'))
    assert zol.harvested_fraction == 0.5
    folder = _arrivals(tmp_path / 'zol', '3_7cs', 4)
    drawn = _drawn(zol, folder, 400)
    assert 160 <= drawn <= 240, f"{drawn} of 400 resets from the harvest"
    slot_task = Path(__file__).resolve().parents[1] / 'experiments' / 'r44' / 'wallmaster-7x0d.yaml'
    part, room = f'wallmaster@{ROUTE}', f'wallmaster@{ROUTE}[7x0d]'
    family = load_specialist(task_yaml(part))
    for n, wallmaster in enumerate((family, load_specialist(str(slot_task)))):
        assert wallmaster.harvested_fraction == 0
        folder = _arrivals(tmp_path / f'wallmaster{n}', '7_0dw', 4)
        assert _drawn(wallmaster, folder, 100) == 0
    assert collect.room_task(family, room, [part, room], REPO_STATES_DIR).rooms == [(7, 0x0d, False)]
    assert collect.room_task(family, part, [part, room], REPO_STATES_DIR).rooms == [(1, 0x45, False)]
    darknut = load_specialist(task_yaml(f'darknut@{ROUTE}'))
    part, room = f'darknut@{ROUTE}', f'darknut@{ROUTE}[5x05]'
    folder = _arrivals(tmp_path / 'darknut', '5_05e', 5)
    walked = (REPO_STATES_DIR / f'{ROUTE}_3_59n_0.state').read_bytes()
    for seed in range(5):
        (folder / f'{ROUTE}_3_59n_h{seed}_1.state').write_bytes(walked)
    for key, kept, dropped in ((room, '_5_05e_h', '_3_59n_h'), (part, '_3_59n_h', '_5_05e_h')):
        config = collect.room_task(darknut, key, [part, room], REPO_STATES_DIR).replace(harvested_states=str(folder))
        env = _native.Env(config, states_dir=str(REPO_STATES_DIR), seed=0)
        names = [Path(env.reset()[1]['start_state']).name for _ in range(100)]
        assert any(kept in n for n in names) and not any(dropped in n for n in names), key


def test_the_7x1b_room_teacher_draws_the_fight_and_the_crossing(tmp_path):
    """The owner, Dec 20 ("Both pass through and fight for bombs"): 7x1b W is fought for its four bombs with 5 or
    fewer on entry and crossed with 6 or more (routes.yaml `treasure_below_rooms`). Real arrivals nearly never cross
    (2.0.5.0: 19 of 4,133), so the room teacher's task (experiments/r45/goriya-7x1b.yaml) puts 6-8 bombs in a quarter of
    the resets into the room, seed and harvested alike, with its reasons; goriya's own task crosses on a few percent."""
    from triforce.lab import collect  # pylint: disable=import-outside-toplevel
    path = Path(__file__).resolve().parents[1] / 'experiments' / 'r45' / 'goriya-7x1b.yaml'
    task = load_specialist(str(path))
    defaults = starts.generation_defaults(ROUTE)
    assert sorted(o['setting'] for o in starts.draw_overrides(task.to_dict(), defaults) if o['reason']) == [
        'room_bombs', 'room_bombs_share']
    assert starts.unreasoned(task.to_dict(), defaults) == [] and starts.idle_reasons(task.to_dict(), defaults) == []
    folder = _arrivals(tmp_path / 'goriya', '7_1bw', 5)       # copies of the walked state: its 5 bombs, a fight
    part, room = f'goriya@{ROUTE}', f'goriya@{ROUTE}[7x1b]'
    crossed = {}
    for name, config in (('room', task), ('family', load_specialist(task_yaml(part)))):
        config = collect.room_task(config, room, [part, room], REPO_STATES_DIR)
        config = config.replace(harvested_states=str(folder), curriculum={'enabled': False})
        env = _native.Env(config, states_dir=str(REPO_STATES_DIR), seed=0)
        bags = []
        for _ in range(600):
            env.reset()
            bags.append(env.state.bombs)
        assert any(b <= 5 for b in bags), name
        crossed[name] = sum(b >= 6 for b in bags) / len(bags)
    assert 0.18 <= crossed['room'] <= 0.40 and crossed['family'] <= 0.10, crossed


def test_the_overrides_on_record_carry_their_reasons():
    defaults = starts.generation_defaults(ROUTE)
    reasoned = {key: sorted(o['setting'] for o in starts.draw_overrides(effective(key), defaults) if o['reason'])
                for key in TASKS}
    assert {key: settings for key, settings in reasoned.items() if settings} == {
        'boss-aquamentus@d3first': ['room_low_hearts'],
        'boss-digdogger@d3first': ['hp'], 'boss-gleeok@d3first': ['full_hp'],
        'ganon@d3first': ['full_hp', 'hp']}
    assert set(AWAITING_A_REASON) <= set(TASKS)


def test_manhandlas_bag_comes_from_the_arrivals():
    """Question 26 (the owner, Dec 4): "Manhandla's bomb draw from real arrivals": boss-manhandla@d3first no longer
    draws its own `bombs: [2, 8]` (round 25, no reason on record); its resets take the generation's draws, half of
    them an arrival's bag from the fitted table. Its forced bomb drop (`drop_bombs`) stays."""
    task = effective('boss-manhandla@d3first')
    assert starts.draw_overrides(task, starts.generation_defaults(ROUTE)) == []
    assert not task['ram_randomization'].get('reasons') and task['ram_randomization']['drop_bombs'] == 0.75


def test_draw_overrides_compare_the_resolved_draws_with_the_generations():
    defaults = {'draws': {**{key: None for key in starts.DRAW_SETTINGS}, 'hp': [0.15, 'max'], 'full_hp': 0.5,
                          'chain_hp': 0.5, 'chain_bombs': 0.5}}
    same = {'ram_randomization': {'hp': [0.15, 'max'], 'full_hp': 0.5, 'chain_hp': 0.5, 'chain_bombs': 0.5,
                                  'room_bombs': {}, 'help_count': [0, 9]}}
    assert starts.draw_overrides(same, defaults) == [] and starts.unreasoned(same, defaults) == []
    differs = {'ram_randomization': {'hp': [0.15, 0.45], 'full_hp': 0.5, 'chain_hp': 0.5,
                                     'room_bombs': {'(3, 0x5b, W)': [8, 8]},
                                     'reasons': {'hp': 'the bow detour', 'full_hp': 'left behind'}}}
    found = starts.draw_overrides(differs, defaults)
    assert [(o['setting'], o['value'], o['default'], o['reason']) for o in found] == [
        ('hp', [0.15, 0.45], [0.15, 'max'], 'the bow detour'), ('chain_bombs', None, 0.5, None),
        ('room_bombs', {'(3, 0x5b, W)': [8, 8]}, None, None)]
    assert starts.unreasoned(differs, defaults) == ['chain_bombs', 'room_bombs']
    assert starts.idle_reasons(differs, defaults) == ['full_hp']
    assert tuple(_native.DRAW_SETTINGS) == starts.DRAW_SETTINGS
