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
