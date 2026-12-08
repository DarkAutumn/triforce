"""The start rules of the ``d3first`` generation's tasks (2.0.3.0; the owner, Dec 3: "Training starts match real
play"): no task stages kills (one that did would need its evidence, and the loader refuses it without), every task
draws its hearts and bombs as the generation does or says why, no task draws harvested states until the previous
model's harvest exists, and the families' own files, which older routes share, are as they were."""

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

# Stage78 (Dec 4): the tasks whose every seed door lies after the red ring's route change, where the table refitted
# from 2.0.2.0 has no arrival (`chain_hp.d3first.json` `provenance.mapping.unfitted`); the native loader refuses a share
# drawn with no arrival in any of a task's rooms, so they state none, with the reason, until the route's own chains.
NO_ARRIVALS = ('ganon@d3first', 'lanmola@d3first', 'ow-boulder@d3first', 'patra@d3first')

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


def test_the_generation_draws_half_from_2_0_2_0s_refit_by_default():
    """The owner, Dec 3: "the hearts and bombs draws are refitted from 2.0.2.0's whole games by default"; Dec 4,
    question 28: "the share of resets drawn from real arrivals 0.5" (it was 1.0, the builder's reading). Half the seed
    resets take the hearts and bombs of one of 2.0.2.0's arrivals at their door (`chain_hp`, `chain_bombs` 0.5) once
    the table says it was fitted from 2.0.2.0 (`arrivals_from`), with no further edit, the other half the `hp`,
    `full_hp`, `bombs` and `bombs_share` draws; before that refit a training that draws it is refused
    (`triforce.inputs.check_arrival_table`, tests/test_inputs.py), and a load draws nothing from it
    (`env::config::GameData::arrivals`, crates/env/tests/game_data.rs). No harvested start unless a task states its
    share."""
    assert starts.generation_defaults(ROUTE) == {
        'draws': {'hp': [0.15, 'max'], 'full_hp': 0.5, 'chain_hp': 0.5, 'chain_bombs': 0.5, 'bombs': [0, 8],
                  'bombs_share': 0.5, 'room_bombs': None, 'room_bombs_share': None, 'room_bomb_counts': None,
                  'room_low_hearts': None},
        'arrivals_from': '2.0.2.0', 'harvested_fraction': 0}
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
    if key in NO_ARRIVALS:
        assert draws.get('chain_hp') == 0 and draws.get('chain_bombs') == 0 and {'chain_hp', 'chain_bombs'} <= set(reasons)
        table = json.loads((Path(__file__).resolve().parents[1] / 'triforce' / 'chain_hp.d3first.json').read_text())
        doors = {Path(p).stem[len('d3first_'):-len('_0')]
                 for p in load_specialist(task_yaml(key)).resolve_start_states(str(REPO_STATES_DIR))}
        assert doors and doors <= set(table['provenance']['mapping']['unfitted']), doors
    else:
        assert draws.get('chain_hp') == 0.5 and draws.get('chain_bombs') == 0.5
        assert 'chain_hp' not in reasons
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
    assert task['harvested_fraction'] == 0 and task['arrivals_from'] == '2.0.2.0'
    assert starts.task_problems(key) == {'unreasoned': AWAITING_A_REASON.get(key, []), 'idle_reasons': [],
                                         'unjustified': [], 'ungoverned': False}


def test_the_overrides_on_record_carry_their_reasons():
    defaults = starts.generation_defaults(ROUTE)
    reasoned = {key: sorted(o['setting'] for o in starts.draw_overrides(effective(key), defaults) if o['reason'])
                for key in TASKS}
    assert {key: settings for key, settings in reasoned.items() if settings} == {
        'boss-aquamentus@d3first': ['room_low_hearts'],
        'boss-digdogger@d3first': ['hp'], 'boss-gleeok@d3first': ['full_hp'],
        'darknut@d3first': ['room_bomb_counts', 'room_bombs', 'room_bombs_share'],
        'ganon@d3first': ['chain_bombs', 'chain_hp', 'full_hp', 'hp'],
        **{key: ['chain_bombs', 'chain_hp'] for key in NO_ARRIVALS if key != 'ganon@d3first'}}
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
