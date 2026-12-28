"""``scripts/experiments/r36_merge_record.py`` with ``--state-route d3first`` records no start state outside the
route's namespace (round 38: the start-state pool drew ``d2first``'s bare-named harvest at ``harvested_fraction``
until it kept to its namespaces; the record's manifest, ``start_states_used``, found it)."""

import functools
import sys
import types
from pathlib import Path

import pytest

from triforce import _native, paths, registry
from triforce.lab import record
from triforce.lab.teacher.records import door_of

from .conftest import REPO_STATES_DIR

ROOT = Path(__file__).resolve().parents[1]
ROUTE = 'd3first'


def script():
    sys.path.insert(0, str(ROOT / 'scripts' / 'experiments'))
    import r36_merge_record  # pylint: disable=import-outside-toplevel,import-error
    return r36_merge_record


def test_foreign_starts_names_every_state_outside_the_route():
    used = {'d3first_4_13w_0': 3, 'd3first_4_13w_h5032_16': 1, '4_13w_h5032_16': 2, '3_7cs_0': 1}
    assert script().foreign_starts(used, ROUTE) == ['3_7cs_0', '4_13w_h5032_16']
    assert script().foreign_starts(['d3first_0_77c_0'], ROUTE) == []


def test_a_route_part_with_both_routes_harvest_records_only_its_own(tmp_path):
    """boss-gleeok@d3first's harvested folder holds bare-named (``d2first``) and ``d3first_`` states; its task on
    the route's states draws harvested starts (``harvested_fraction``) only of ``d3first``.  The harvested states are
    the pool's (``paths.data_dir``: the checkout's folder while it has one, else the store's current snapshot)."""
    key = 'boss-gleeok@d3first'
    folder = paths.data_dir('harvested', REPO_STATES_DIR / 'harvested') / 'boss-gleeok'
    names = [p.stem for p in folder.glob('*.state')] if folder.is_dir() else []
    if not any(_native.state_namespace(n) is None for n in names) or not any(n.startswith('d3first_') for n in names):
        pytest.skip(f"needs boss-gleeok's harvested states of both routes ({folder})")
    try:
        registry.load_checkpoint(registry.policy_checkpoint(key))
    except Exception:  # pylint: disable=broad-exception-caught
        pytest.skip(f"needs {key}'s teacher (the store's current team, which `triforce job test` gives the suites), "
                    "on this code's schemas (2.0.1.x's networks are action schema 3)")
    from triforce.lab.collect import Teachers, route_only, task_yaml  # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist  # pylint: disable=import-outside-toplevel
    config = route_only(load_specialist(task_yaml(key)), ROUTE, REPO_STATES_DIR, tmp_path / 'tracks')
    config = config.replace(harvested_fraction=1.0)
    teachers = Teachers([key], 'cpu')
    meta = script().record(key, config, str(REPO_STATES_DIR), tmp_path / 'out', 2, 38, teachers, 2)
    used = meta['start_states_used']
    assert used and any('_h' in s for s in used), used
    assert script().foreign_starts(used, ROUTE) == []


def _starts(monkeypatch, tmp_path, keys):
    """``phase_starts`` of each of ``keys`` for the kind ``clock``, on the pinned tracks: key -> (task, track names)."""
    module = script()
    if not (paths.data_dir('trajectories') / 'wallmaster').is_dir():
        pytest.skip('needs the pinned trajectories snapshot')
    monkeypatch.setattr(module, 'parse_families', functools.partial(module.parse_families, states_dir=REPO_STATES_DIR,
                                                                    tracks_dir=tmp_path))
    monkeypatch.setattr(module, 'seed_phase_tracks', functools.partial(module.seed_phase_tracks, states_dir=REPO_STATES_DIR))
    args = types.SimpleNamespace(parallel=1, state_route=ROUTE)
    return {key: module.phase_starts(key, module.teacher_task(key), ['clock'], keys, args, {}) for key in keys}


def test_the_starts_source_is_the_teachers_own_task_from_its_phase_tracks_alone(monkeypatch, tmp_path):
    """7x0d's starts under the clock (2.1.0.0's second student): recorded on the task its teacher trains on, whose way out
    is a success, and from no other start; 1x45, whose teacher draws none, has none."""
    slot, other = 'wallmaster@d3first[7x0d]', 'wallmaster@d3first[1x45]'
    found = _starts(monkeypatch, tmp_path, [slot, other])
    task, tracks = found[slot]
    assert len(tracks) >= 100 and all(name.startswith('d3first_7_0dw_0~phase-clock') for name in tracks)
    assert task.to_dict()['endings']['clock-out'] == 'success' and task.rooms == [(7, 0x0d, False)]
    assert found[other] == (None, [])
    # An episode's info names the track's file (``0000``) and the track: the start is the track, its door the seed state's.
    started = record.start_name({'start_state': '0000', 'curriculum': {'track': tracks[0], 'phase': 'clock'}})
    assert started == tracks[0] and door_of(started) == ('7_0dw', None)
    assert record.start_name({'start_state': 'd3first_7_0dw_h41_169'}) == 'd3first_7_0dw_h41_169'
    assert script().foreign_starts([started], ROUTE) == []


def test_the_starts_source_and_its_kinds_are_named_together(capsys):
    for argv in (['--sources', 'starts'], ['--sources', 'resets', '--start-kinds', 'clock']):
        with pytest.raises(SystemExit):
            script().main(['--out', 'x', '--keys', 'wallmaster@d3first[7x0d]', *argv])
        assert 'go together' in capsys.readouterr().err
