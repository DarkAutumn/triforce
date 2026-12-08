"""The preflight scripts (docs/training-preflight.md): the reset draw `training_starts.hearts_draw` reproduces
`env::start_states::ram_randomization_values` (half-to-even rounding, `full_hp`, `chain_hp` on seed starts only and only
with `MIN_CHAIN_SAMPLES` arrivals), and a chain-file argument that matches nothing stops the comparison instead of
passing it."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))      # the scripts import preflight_presets from their own folder


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


starts = _script('training_starts')
presets = _script('preflight_presets')
inputs = _script('training_inputs')


def close(a: dict, b: dict):
    a, b = ({k: v for k, v in d.items() if v} for d in (a, b))     # a value drawn with probability 0 is not drawn
    assert set(a) == set(b)
    for k in a:
        assert a[k] == pytest.approx(b[k])


def test_full_hp_puts_its_share_at_full_and_spreads_the_rest_below():
    # 4 containers = 8 half hearts; a floor of 0.5 is 4 half hearts (2 hearts).
    dist = starts.hearts_draw({'hp': [0.5, 'max'], 'full_hp': 0.5}, 4, None, 0.0)
    close(dist, {4: 0.125, 5: 0.125, 6: 0.125, 7: 0.125, 8: 0.5})


def test_the_floor_rounds_half_to_even_and_is_at_least_half_a_heart():
    # 0.25 of 10 half hearts is 2.5: half to even gives 2 (1 heart), not 3.
    assert min(starts.hearts_draw({'hp': [0.25, 'max'], 'full_hp': 0.5}, 5, None, 0.0)) == 2
    assert min(starts.hearts_draw({'hp': [0.0, 'max'], 'full_hp': 0.5}, 3, None, 0.0)) == 1


def test_chain_hp_needs_five_arrivals_and_never_reaches_curriculum_starts():
    spec = {'hp': [0.5, 'max'], 'full_hp': 0.5, 'chain_hp': 1.0}
    base = starts.hearts_draw({'hp': [0.5, 'max'], 'full_hp': 0.5}, 4, None, 0.0)
    close(starts.hearts_draw(spec, 4, [1.0] * 4, 0.0), base)          # four arrivals: the profile is not used
    close(starts.hearts_draw(spec, 4, [1.0] * 5, 0.0), {2: 1.0})      # every seed start from the profile
    close(starts.hearts_draw(spec, 4, [1.0] * 5, 1.0), base)          # curriculum starts: never the profile
    half = starts.hearts_draw({**spec, 'chain_hp': 0.5}, 4, [1.0] * 5, 0.0)
    close(half, {2: 0.5, **{h: v / 2 for h, v in base.items()}})


def test_a_chain_argument_that_matches_nothing_stops_the_report(tmp_path):
    (tmp_path / 'a-d4.jsonl').write_text('')
    assert presets.chain_files(str(tmp_path / '*.jsonl')) == [str(tmp_path / 'a-d4.jsonl')]
    with pytest.raises(SystemExit, match='no chain file matches'):
        presets.chain_files(f"{tmp_path / '*.jsonl'},{tmp_path / 'missing-*.jsonl'}")


def test_a_preset_finds_one_file_a_scope_or_says_which_are_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(presets, 'STORE', tmp_path)
    monkeypatch.setitem(presets.CHAINS, 'test', (('1-job',), 'tag'))
    folder = tmp_path / 'jobs' / '1-job' / 'chain'
    folder.mkdir(parents=True)
    for scope in presets.SCOPES[:-1]:
        (folder / f'tag-{scope}.jsonl').write_text('')
    with pytest.raises(SystemExit, match='tag-route'):
        presets.preset_chains('test')
    (folder / 'tag-route.jsonl').write_text('')
    assert len(presets.preset_chains('test')) == len(presets.SCOPES)


def test_a_state_name_gives_its_room():
    assert inputs.room_of('d3first_7_1bw_0') == (7, 0x1b, False)
    assert inputs.room_of('d3first_0_2fcave_0') == (0, 0x2f, True)
    assert inputs.room_of('d3first_1_23s_h5000_57') == (1, 0x23, False)


def test_the_state_formats_say_which_files_carry_the_watch(game, tmp_path):
    """``training_inputs.formats``: a state saved from a live game is a ``TFZSTATE`` 7 file with the observation's
    memory beside the machine; the corpus's version 6 states hold the machine alone."""
    old = sorted((ROOT / 'corpus' / 'states').glob('*.tfzstate'))[:2]
    game.load('start')
    game.act('MOVE N 16')
    game.save_state_file(str(tmp_path / 'here.state'))
    assert inputs.formats(old) == 'TFZSTATE 6 ×2'
    assert inputs.formats([*old, tmp_path / 'here.state']) == 'TFZSTATE 6 ×2, TFZSTATE 7+watch ×1'
    assert inputs.formats([]) == 'no files'


def test_a_landed_versions_whole_games_are_an_arrivals_source(monkeypatch, tmp_path):
    monkeypatch.setattr(presets, 'STORE', tmp_path)
    with pytest.raises(SystemExit, match='whole:2.0.9.9'):
        presets.chain_files('whole:2.0.9.9')
    chain = tmp_path / 'replays' / '2.0.9.9' / '1000' / 'chains' / 'route-po.jsonl'
    chain.parent.mkdir(parents=True)
    chain.write_text('')
    assert presets.chain_files('whole:2.0.9.9') == [str(chain)]


def test_the_table_is_read_by_door_and_its_bombs_join_the_draw():
    code = starts.Code.__new__(starts.Code)
    code.profile = {'7:0x1c': [3.0] * 6}
    assert code.table('7_1cw', '7:0x1c') == ([3.0] * 6, None) and code.table('7_39s', '7:0x39') == (None, None)
    code.profile = {'format': 2, 'provenance': {}, 'doors': {'9_27w': {'hearts': [2.0] * 5, 'bombs': [4] * 5}}}
    assert code.table('9_27w', '9:0x27') == ([2.0] * 5, [4] * 5) and code.table('9_27n', '9:0x27') == (None, None)
    # A task naming the model its arrivals come from reads only a table fitted from it: before the refit, nothing.
    assert code.table('9_27w', '9:0x27', '2.0.2.0') == (None, None)
    code.profile['provenance'] = {'model': '2.0.2.0'}
    assert code.table('9_27w', '9:0x27', '2.0.2.0') == ([2.0] * 5, [4] * 5)
    assert code.table('9_27w', '9:0x27', '2.0.3.1') == (None, None)
    code.profile = {'7:0x1c': [3.0] * 6}
    assert code.table('7_1cw', '7:0x1c', '2.0.2.0') == (None, None)
    plain = {'bombs': [0, 8], 'bombs_share': 0.5}
    close(starts.bombs_draw(plain, 2, 9, 0x27, 'W', [4] * 5), starts.bombs_draw(plain, 2, 9, 0x27, 'W'))
    drawn = starts.bombs_draw({**plain, 'chain_bombs': 0.5}, 2, 9, 0x27, 'W', [4] * 5)
    close(drawn, {**{b: 0.25 / 9 for b in range(9)}, 2: 0.25 / 9 + 0.25, 4: 0.25 / 9 + 0.5})
    close(starts.bombs_draw({**plain, 'chain_bombs': 0.5}, 2, 9, 0x27, 'W', [4] * 4),       # too few arrivals
          starts.bombs_draw(plain, 2, 9, 0x27, 'W'))
    # A room's own counts stand over the table, as at the reset (`apply_room_values`).
    counts = {**plain, 'chain_bombs': 1.0, 'room_bomb_counts': {'(9, 0x27, W)': [4, 8]}}
    close(starts.bombs_draw(counts, 2, 9, 0x27, 'W', [1] * 5), {4: 0.5, 8: 0.5})


def test_a_bag_far_from_the_arrivals_is_a_look_where_the_task_may_use_bombs():
    """M24: Digdogger drew 6 bombs on average where the whole game brings 4 to most arrivals."""
    train = starts.train_row({18: 1.0}, {8: 0.75, 0: 0.25}, 9)        # 6 bombs on average
    visits = [{'health_in': 9.0, 'health_out': 9.0, 'max_health': 9, 'bombs_in': 2}] * 30
    note, = starts.looks(train, starts.arrival_row(visits), 'whole', None, None)
    assert 'arrives with 2.0 bombs' in note and 'the draw' in note
    assert starts.looks(train, starts.arrival_row(visits), 'whole', None, None, bag=False) == []


def test_the_start_rules_are_errors_for_the_task_files_about_to_train():
    """A staged kill without evidence and a draw that differs from the generation's without a reason are errors;
    with the evidence and the reason they are notes."""
    key = 'goriya@d3first'
    base = {'ram_randomization': {'hp': [0.15, 'max'], 'full_hp': 0.5, 'chain_hp': 0.5, 'chain_bombs': 0.5,
                                  'bombs': [0, 8], 'bombs_share': 0.5},
            'harvested_fraction': 0.0}
    assert starts.start_rules(key, base) == ([], [])
    broken = {'ram_randomization': {**base['ram_randomization'], 'full_hp': 0.25, 'room_kills': {'(7, 0x49)': [1, 5]}}}
    errors, notes = starts.start_rules(key, broken)
    assert len(errors) == 2
    assert 'stages 1-5 kills at `(7, 0x49)` without `room_kills_evidence`' in errors[0]
    assert '`full_hp: 0.25`, the generation `0.5`, and gives no reason' in errors[1]
    # At the generation's share (0.5: the owner, Dec 4, question 28) the task's own `full_hp` draws the other half.
    assert notes == []
    stated = {'ram_randomization': {**broken['ram_randomization'],
                                    'room_kills_evidence': {'(7, 0x49)': 'gen3-goriya/s1: 0.02 at 20M steps'},
                                    'reasons': {'full_hp': 'the beam matters less here', 'hp': 'left behind'}}}
    errors, notes = starts.start_rules(key, stated)
    assert errors == [] and len(notes) == 3
    assert 'evidence: gen3-goriya/s1' in notes[0] and 'reason: the beam matters less here' in notes[1]
    assert 'gives a reason for `hp`' in notes[2]
    # The review of starts65: a task that sets `chain_hp: 1.0` itself draws its own `full_hp` only where the fitted
    # table falls back; a warning, never an error.
    whole = {'ram_randomization': {**stated['ram_randomization'], 'chain_hp': 1.0,
                                   'reasons': {**stated['ram_randomization']['reasons'], 'chain_hp': 'more arrivals'}}}
    errors, notes = starts.start_rules(key, whole)
    assert errors == [] and len(notes) == 5
    assert '`full_hp: 0.25` is hidden by `chain_hp: 1.0`' in notes[-1] and '(the beam matters less here)' in notes[-1]


def test_the_inputs_report_says_what_the_table_was_fitted_from(tmp_path):
    (tmp_path / 'triforce').mkdir()
    assert inputs.table_says(tmp_path, set()) == ''
    table = tmp_path / 'triforce' / f'chain_hp.{inputs.ROUTE}.json'
    table.write_text('{"9:0x27": [1.0, 2.0]}')
    assert 'old format' in inputs.table_says(tmp_path, {None}) and '**' in inputs.table_says(tmp_path, {'2.0.2.0'})
    cell = inputs.start_rules('boss-manhandla@d3first',
                              {'ram_randomization': {'hp': [0.15, 'max'], 'full_hp': 0.5, 'chain_hp': 0.5,
                                                     'chain_bombs': 0.5, 'bombs': [2, 8], 'bombs_share': 0.5,
                                                     'room_kills_need_evidence': True},
                               'harvested_fraction': 0.0}, str(tmp_path / 'harvested' / 'boss-manhandla'))
    assert cell == 'arrivals_from none named; **bombs [2, 8]: no reason**'
    # A task drawing another model's harvest than its table's names it beside `arrivals_from`.
    cell = inputs.start_rules('boss-manhandla@d3first',
                              {'ram_randomization': {'hp': [0.15, 'max'], 'full_hp': 0.5, 'chain_hp': 0.5,
                                                     'chain_bombs': 0.5, 'bombs': [0, 8], 'bombs_share': 0.5,
                                                     'room_kills_need_evidence': True},
                               'harvested_fraction': 0.0, 'arrivals_from': '2.0.2.0',
                               'harvested_from': 'gen3-teachers'}, str(tmp_path / 'harvested' / 'boss-manhandla'))
    assert cell.startswith('arrivals_from 2.0.2.0; harvested_from gen3-teachers')


def test_a_task_naming_a_snapshot_the_store_lacks_is_an_error_in_both_reports(tmp_path, monkeypatch):
    """`harvested_snapshot` (2.0.3.0): the store must hold the snapshot a task names, whatever its share; both
    preflight reports say so with the training's own message (``inputs.named_snapshot_missing``)."""
    (tmp_path / 'store' / 'data' / 'harvested' / 'snap').mkdir(parents=True)
    monkeypatch.setenv('TRIFORCE_SHARED', str(tmp_path / 'store'))
    key = 'goriya@d3first'
    base = {'ram_randomization': {'hp': [0.15, 'max'], 'full_hp': 0.5, 'chain_hp': 0.5, 'chain_bombs': 0.5,
                                  'bombs': [0, 8], 'bombs_share': 0.5},
            'harvested_fraction': 0.0}
    assert starts.start_rules(key, {**base, 'harvested_snapshot': 'snap'}) == ([], [])
    errors, _ = starts.start_rules(key, {**base, 'harvested_snapshot': 'nowhere'})
    assert len(errors) == 1 and f"{key} names harvested_snapshot 'nowhere': no harvested snapshot" in errors[0]
    folder = str(tmp_path / 'harvested' / 'goriya')
    assert 'harvested_snapshot snap' in inputs.start_rules(key, {**base, 'harvested_snapshot': 'snap'}, folder)
    assert (f"**{key} names harvested_snapshot 'nowhere'"
            in inputs.start_rules(key, {**base, 'harvested_snapshot': 'nowhere'}, folder))


def test_a_tasks_harvest_is_of_the_model_harvested_from_names_else_arrivals_froms():
    from triforce.arrivals import harvest_model  # pylint: disable=import-outside-toplevel
    assert harvest_model({'arrivals_from': '2.0.2.0'}) == '2.0.2.0'
    assert harvest_model({'arrivals_from': '2.0.2.0', 'harvested_from': 'gen3-teachers'}) == 'gen3-teachers'
    assert harvest_model({'harvested_from': 'gen3-teachers'}) == 'gen3-teachers'
    assert harvest_model({}) is None
