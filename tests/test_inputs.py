"""Round 40 (the owner: missing is an error, never "none"): every input a run declares that resolves to nothing stops
it before it starts, naming where it looked; where none is a legitimate recipe the task declares it."""

import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from triforce import _native, arrivals, build, chain_hp, inputs, job, paths, registry, route_tasks, train
from triforce.inputs import (MissingInput, check_arrival_table, check_curriculum, check_harvested,
                             check_start_states, check_task, declaration, track_starts, untracked,
                             unwatched_track_points, watch_note)
from triforce.runner import Policies, Route, RunnerError, check_configs, check_inputs, check_team, switched_reads
from triforce.specialist import SpecialistConfig, load_specialist, task_files

from .conftest import REPO_STATES_DIR, require_rom
from .networks import scripted

ROOT = Path(__file__).resolve().parents[1]
# The previous model the d3first generation's arrivals come from (`arrivals_from` of its `_generation.yaml`).
GENERATION_MODEL = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'zol.yaml')).arrivals_from


@pytest.fixture
def zol():
    """zol@d3first's task (ten start-state globs, a curriculum) with harvested states at 0.25 (the generation draws
    none since round 43, the reset rule; the machinery stands for a task that sets a share)."""
    require_rom()
    return load_specialist(str(ROOT / 'specialists' / 'd3first' / 'zol.yaml')).replace(harvested_fraction=0.25)


def _harvested(directory: Path, names) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / f'{name}.state').write_bytes(b'x')
    return directory


def test_a_start_state_glob_that_matches_nothing_is_refused(zol):
    matched = check_start_states(zol, REPO_STATES_DIR)
    assert all(matched.values()) and len(matched) == len(zol.start_states)
    with pytest.raises(MissingInput, match=r"\['9_99\*_\[0-9\]'\] match no state file under"):
        check_start_states(zol.replace(start_states=[*zol.start_states, '9_99*_[0-9]']), REPO_STATES_DIR)


def test_harvested_states_a_task_draws_must_be_there(zol, tmp_path):
    empty = zol.replace(harvested_states=str(tmp_path / 'none'))
    with pytest.raises(MissingInput, match=f"draws 25% of its resets from harvested start states and {tmp_path}/none"):
        check_harvested(empty, REPO_STATES_DIR)
    # Another route's (bare names) don't count: zol@d3first draws its own namespace's only.
    other = _harvested(tmp_path / 'bare', ['3_7cs_h1_0'])
    with pytest.raises(MissingInput):
        check_harvested(zol.replace(harvested_states=str(other)), REPO_STATES_DIR)
    own = _harvested(tmp_path / 'own', ['d3first_3_7cs_h1_0'])
    # A folder without a manifest (a chain's own --harvest) is drawn only by a task that names no model (a PPO arm's
    # overlay: `arrivals_from: null`); the generation's tasks name GENERATION_MODEL and draw only its harvest.
    with pytest.raises(MissingInput, match=f"no harvest.json.*names {re.escape(repr(GENERATION_MODEL))}"):
        check_harvested(zol.replace(harvested_states=str(own)), REPO_STATES_DIR)
    unnamed = zol.replace(harvested_states=str(own), arrivals_from=None)
    assert len(check_harvested(unnamed, REPO_STATES_DIR)) == 1
    assert check_harvested(zol.replace(harvested_fraction=0.0, harvested_states=str(tmp_path / 'none'))) == []


def _table(path: Path, counts: dict, model=GENERATION_MODEL, steps=None, unfitted=None) -> Path:
    """A fitted table of format 2 (``python -m triforce.chain_hp --model``) with ``counts`` arrivals at its doors."""
    provenance = {'model': model, 'route': 'd3first',
                  'identity': {'route_steps_sha256': steps or arrivals.route_identity('d3first')},
                  'mapping': {'offset': 0, 'route_change': None, 'left_out': {}, 'unfitted': unfitted or {}}}
    doors = {door: {'hearts': [2.0] * n, 'bombs': [4] * n} for door, n in counts.items()}
    path.write_text(json.dumps({'format': 2, 'provenance': provenance, 'doors': doors}))
    return path


def test_a_task_drawing_a_named_models_table_is_refused_until_the_refit_and_says_where_it_falls_back(
        tmp_path, monkeypatch):
    """The review of ``starts65`` (P1): before the refit, a task naming 2.0.2.0 (`arrivals_from`) with
    `chain_hp`/`chain_bombs` above 0 drew nothing from the table without a word (Nov 23: "a run drew nothing from an
    input that was not there"); the launch refuses it, naming the refit and the overlay that trains on the old draws.
    (P2) A seed door with fewer than 5 arrivals keeps the old draws only where the table says why (after a route
    change) or the task declares it (`fallback_doors`); the doors are listed. With no table, nothing more is refused
    than the table's absence."""
    require_rom()
    # The table alone (the generation's harvest, a launch input since 2.0.4.0, is check_harvested's to refuse).
    task = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'zol.yaml')).replace(harvested_fraction=0.0)
    spec = task.to_dict()['ram_randomization']
    doors = sorted({arrivals.door_name(*_native.state_name(Path(p).stem))
                    for p in task.resolve_start_states(str(REPO_STATES_DIR))})
    path = tmp_path / 'chain_hp.d3first.json'
    monkeypatch.setattr(chain_hp, 'table_path', lambda namespace: str(path))
    (tmp_path / 'entry_rule.d3first.json').write_text('{}')      # the reset rule is there (check_route_tables)
    # A table of the old format (Teach61's, hearts by room): no table of GENERATION_MODEL's arrivals.
    path.write_text(json.dumps({'7:0x1b': [2.0] * _native.MIN_CHAIN_SAMPLES}))
    with pytest.raises(MissingInput, match=r"zol draws chain_hp 0\.5 and chain_bombs 0\.8 of its seed resets.*"
                                           r"old format.*"
                                           rf"python -m triforce\.chain_hp --model {re.escape(GENERATION_MODEL)}.*"
                                           r"chain_hp: 0, chain_bombs: 0"):
        check_arrival_table(task, REPO_STATES_DIR)
    with pytest.raises(MissingInput, match='old format'):
        check_task(task, REPO_STATES_DIR)
    assert check_arrival_table(task.replace(ram_randomization={**spec, 'chain_hp': 0.0, 'chain_bombs': 0.0}),
                               REPO_STATES_DIR) == {}
    assert check_arrival_table(task.replace(arrivals_from=None), REPO_STATES_DIR) == {}
    path.unlink()

    with pytest.raises(MissingInput, match='is not there'):
        check_arrival_table(task, REPO_STATES_DIR)
    full = {door: _native.MIN_CHAIN_SAMPLES for door in doors}
    _table(path, full, model='2.0.1.0')
    with pytest.raises(MissingInput, match="fitted from '2.0.1.0'"):
        check_arrival_table(task, REPO_STATES_DIR)
    _table(path, full, steps='0' * 64)
    with pytest.raises(MissingInput, match="steps as they were, not today's"):
        check_arrival_table(task, REPO_STATES_DIR)
    _table(path, full)
    assert check_arrival_table(task, REPO_STATES_DIR) == {} == check_task(task, REPO_STATES_DIR)

    few, gone, after = doors[0], doors[1], doors[-1]
    counts = {**full, few: _native.MIN_CHAIN_SAMPLES - 1}
    del counts[gone], counts[after]
    _table(path, counts, unfitted={after: 'after the route change (the test)'})
    with pytest.raises(MissingInput, match='fallback_doors') as refused:
        check_arrival_table(task, REPO_STATES_DIR)
    assert "at 2 of its seed doors" in str(refused.value) and str(sorted([few, gone])) in str(refused.value)
    declared = task.replace(ram_randomization={**spec, 'fallback_doors': {
        few: 'four arrivals: few games reach it', f'{gone[:4]}*': 'no game reached it'}})
    assert check_arrival_table(declared, REPO_STATES_DIR) == {
        few: 'four arrivals: few games reach it', gone: 'no game reached it',
        after: 'after the route change (the test)'}


def _tracks(directory: Path, starts) -> Path:
    for index, start in enumerate(starts):
        track = directory / f'{start}~t{index}'
        track.mkdir(parents=True)
        (track / 'trajectory.json').write_text(json.dumps({'start_state': f'{start}.state', 'success': True}))
        (track / '0000.state').write_bytes(b'')
    return directory


def test_every_seed_state_has_a_track_or_is_declared_untracked(zol, tmp_path):
    seeds = sorted(Path(p).stem for p in zol.resolve_start_states(str(REPO_STATES_DIR)))
    with pytest.raises(MissingInput, match='holds no track'):
        check_curriculum(zol, tmp_path / 'nothing', REPO_STATES_DIR)
    tracked = _tracks(tmp_path / 'tracks', seeds[:-1])                  # round 44: one state per door
    assert set(track_starts(tracked).values()) == set(seeds[:-1])
    bare = zol.replace(curriculum={'enabled': True})
    with pytest.raises(MissingInput, match=r"1 of \d+ seed states have no curriculum track") as refused:
        check_curriculum(bare, tracked, REPO_STATES_DIR)
    glob = seeds[-1][:-1] + '[0-9]'
    assert f"curriculum.untracked: ['{glob}']" in str(refused.value)
    declared = zol.replace(curriculum={'enabled': True, 'untracked': [glob]})
    assert len(check_curriculum(declared, tracked, REPO_STATES_DIR)) == len(seeds) - 1
    # Every seed declared (Stage84, Dec 6: the r40-switch arms play 7x0d alone, whose track wallmaster@d3first left
    # out): no track drawn, as the lab trains it with the curriculum off.
    every = zol.replace(curriculum={'enabled': True, 'untracked': [s[:-1] + '[0-9]' for s in seeds]})
    assert check_curriculum(every, tmp_path / 'nothing', REPO_STATES_DIR) == {}


def _phase(directory: Path, start: str, k: int = 0) -> Path:
    track = directory / f'{start}~phase-clear{k}'
    track.mkdir(parents=True)
    (track / 'trajectory.json').write_text(json.dumps({'start_state': start, 'success': True, 'phase': 'clear',
                                                       'steps': 1, 'actions': []}))
    (track / '0000.state').write_bytes(b'')
    return track


def test_phase_tracks_are_no_tracks_and_are_drawn_only_when_on(zol, tmp_path):
    """2.0.4.0 (T4): a phase track (trajectory.json `phase`) never stands for a seed's backward track; with
    `curriculum.phase_starts` on, a seed's phase track is drawn whatever `untracked` says, and a task with none is
    refused (as the native `Curriculum::of_seeds`)."""
    seeds = sorted(Path(p).stem for p in zol.resolve_start_states(str(REPO_STATES_DIR)))
    folder = _tracks(tmp_path / 'tracks', seeds[:-1])
    clear = _phase(folder, seeds[-1]).name
    _phase(folder, 'd3first_9_27w_0')                                    # no seed of zol's
    assert seeds[-1] not in track_starts(folder).values()
    assert inputs.phase_tracks(folder) == {clear: seeds[-1], 'd3first_9_27w_0~phase-clear0': 'd3first_9_27w_0'}
    glob = seeds[-1][:-1] + '[0-9]'
    curriculum = {'enabled': True, 'untracked': [glob]}
    off = zol.replace(curriculum=curriculum)
    assert inputs.phase_share(off) == 0.0 and inputs.seed_phase_tracks(off, folder, REPO_STATES_DIR) == {}
    assert clear not in check_curriculum(off, folder, REPO_STATES_DIR)
    on = zol.replace(curriculum={**curriculum, 'phase_starts': 0.2})
    assert inputs.seed_phase_tracks(on, folder, REPO_STATES_DIR) == {clear: seeds[-1]}
    assert check_curriculum(on, folder, REPO_STATES_DIR)[clear] == seeds[-1]
    # The undeclared seed is still refused: a phase track is no backward track.
    with pytest.raises(MissingInput, match='1 of'):
        check_curriculum(zol.replace(curriculum={'enabled': True, 'phase_starts': 0.2}), folder, REPO_STATES_DIR)
    shutil.rmtree(folder / clear)
    with pytest.raises(MissingInput, match='phase_starts is 0.2'):
        check_curriculum(on, folder, REPO_STATES_DIR)
    # A task that names its kinds draws those alone (`curriculum.phase_kinds`), and a kind without a track is refused.
    clear, wall = _phase(folder, seeds[0]), _phase(folder, seeds[0], 1)
    meta = json.loads((wall / 'trajectory.json').read_text())
    (wall / 'trajectory.json').write_text(json.dumps({**meta, 'phase': 'open-wall'}))
    assert sorted(inputs.seed_phase_tracks(on, folder, REPO_STATES_DIR)) == sorted([clear.name, wall.name])
    only = zol.replace(curriculum={**curriculum, 'phase_starts': 0.2, 'phase_kinds': ['open-wall']})
    assert inputs.seed_phase_tracks(only, folder, REPO_STATES_DIR) == {wall.name: seeds[0]}
    shutil.rmtree(wall)
    with pytest.raises(MissingInput, match='phase_starts is 0.2'):
        check_curriculum(only, folder, REPO_STATES_DIR)
    shutil.rmtree(clear)
    # A kind the native loader does not take (it would fail every load of the folder) is refused here too.
    track = _phase(folder, seeds[0])
    meta = json.loads((track / 'trajectory.json').read_text())
    (track / 'trajectory.json').write_text(json.dumps({**meta, 'phase': 'Clear'}))
    with pytest.raises(MissingInput, match="phase 'Clear' is no phase kind"):
        inputs.phase_tracks(folder)


def test_curriculum_spec_carries_the_t4_switches(zol, tmp_path):
    """2.0.4.0 (T4): the task's `curriculum.stuck` and `phase_starts` reach the native spec; off by default."""
    tracks = _tracks(tmp_path / 'tracks', ['d3first_3_7cs_0'])
    args = Namespace(no_curriculum=False, curriculum=str(tracks), curriculum_fraction=None, curriculum_threshold=None,
                     curriculum_unrecorded=None)
    out = tmp_path / 'run'
    out.mkdir()
    spec, _ = train.curriculum_spec(args, zol, out)
    assert (spec.stuck, spec.phase_fraction, spec.phase_kinds) == (None, 0.0, [])
    on = zol.replace(curriculum={**zol.to_dict()['curriculum'], 'stuck': {'episodes': 300, 'success': 0.05},
                                 'phase_starts': 0.2, 'phase_kinds': ['clear']})
    spec, _ = train.curriculum_spec(args, on, out)
    assert (spec.stuck, spec.phase_fraction, spec.phase_kinds) == ((300, 0.05), 0.2, ['clear'])


def test_track_points_inside_the_room_without_a_watch_are_reported_not_refused(zol, game, tmp_path):
    """2.0.3.0 (FableObs70; the owner's question): a curriculum point past ``0000`` saved without the watch (every
    track explored before ``TFZSTATE`` 7) starts unwatched; the preflight names them per track and refuses nothing."""
    old = sorted((ROOT / 'corpus' / 'states').glob('*.tfzstate'))[0].read_bytes()      # TFZSTATE 6
    game.load('start')
    game.act('MOVE N 16')
    watched = game.save_state()                                                       # TFZSTATE 7 with the watch
    tracks = _tracks(tmp_path / 'tracks', ['a_0', 'b_0'])
    for track, points in (('a_0~t0', [old, old, watched, old]), ('b_0~t1', [old, watched])):
        for index, data in enumerate(points):
            (tracks / track / f'{index:04}.state').write_bytes(data)
    assert unwatched_track_points(tracks) == {'a_0~t0': ['0001', '0003']}
    note = watch_note(zol, str(tracks))
    assert note.startswith(f'{zol.name}: 2 curriculum track points inside the room carry no watch') and \
        note.endswith('tracks: a_0~t0 (2)'), note
    assert watch_note(zol, None) is None and watch_note(zol, str(tmp_path / 'none')) is None
    for index, data in enumerate([old, watched, watched, watched]):
        (tracks / 'a_0~t0' / f'{index:04}.state').write_bytes(data)
    assert unwatched_track_points(tracks) == {} and watch_note(zol, str(tracks)) is None


def test_a_declaration_never_covers_a_tracked_state():
    seeds = ['a_0', 'a_1', 'a_2', 'b_0', 'b_1']
    assert declaration(['a_1', 'b_0', 'b_1'], seeds) == ['a_1', 'b_[0-9]']


def _draws_a_named_models_table(config) -> bool:
    spec = config.to_dict()['ram_randomization']
    return config.arrivals_from is not None and ((spec.get('chain_hp') or 0) > 0 or (spec.get('chain_bombs') or 0) > 0)


def test_the_shipped_tasks_declare_every_input_they_draw():
    """Every task of specialists/ passes its checks on this checkout's data (the declarations of round 40); until
    the refit from GENERATION_MODEL's whole games is committed (`triforce/chain_hp.d3first.json` of format 2, fitted
    from it), every task drawing that table is refused instead: all of the d3first generation's tasks (its
    `_generation.yaml` draws `chain_hp` and `chain_bombs` 0.5 and names the model) and the experiments extending them.
    2.0.5.1: ow-zora@d3first draws its dock starts (`curriculum.phase_starts`, `scripts/dock_starts.py`: built from
    the previous model's harvested arrivals, so after the harvest); until the trajectories snapshot this checkout
    pins holds them at both docks (`inputs.dock_gaps`) its launch is refused by name, and it passes every other
    check. 2.1.0.0: ow-ghini's starts on the way to 0x31's wrap and wizzrobe's at 9x10's push (`scripts/taught_ways.py`) wait
    the same way; no other task does."""
    require_rom()
    table = json.loads(Path(chain_hp.table_path('d3first')).read_text(encoding='utf-8'))
    refit = 'doors' in table and (table.get('provenance') or {}).get('model') == GENERATION_MODEL
    refused, awaited = [], []
    for path in task_files():
        config = load_specialist(str(path))
        if path.parent.name == 'hundred':
            # The 100% route's tasks: the relay's table is there and its harvest a launch input; no track is yet.
            check_task(config.replace(harvested_fraction=0.0), REPO_STATES_DIR, None)
            continue
        if config.arrivals_from == GENERATION_MODEL:
            # The generation's harvest is a launch input (`--data harvested=261209-gen4h`, 2.0.4.0), not this
            # checkout's snapshot: its share and draw are tests/test_starts.py's, its checks check_harvested's tests'.
            config = config.replace(harvested_fraction=0.0)
        trajectories = (str(config.curriculum.trajectories or paths.data_dir('trajectories') / config.name)
                        if config.curriculum.enabled else None)
        if trajectories is not None and not Path(trajectories).is_dir():
            pytest.skip(f"{trajectories}: this checkout has no trajectories")
        if trajectories is not None and inputs.phase_share(config) > 0 and (
                not inputs.seed_phase_tracks(config, trajectories, REPO_STATES_DIR)
                or inputs.dock_gaps(config, trajectories, REPO_STATES_DIR)):
            with pytest.raises(MissingInput, match='phase track'):
                check_curriculum(config, trajectories, REPO_STATES_DIR)
            awaited.append(path.relative_to(ROOT / 'specialists').as_posix())
            config = config.replace(curriculum={**config.to_dict()['curriculum'], 'phase_starts': 0.0, 'phase_kinds': []})
        if refit or not _draws_a_named_models_table(config):
            check_task(config, REPO_STATES_DIR, trajectories)
            continue
        with pytest.raises(MissingInput, match='refit it'):
            check_task(config, REPO_STATES_DIR, trajectories)
        check_start_states(config, REPO_STATES_DIR)
        check_harvested(config, REPO_STATES_DIR)
        if trajectories is not None:
            check_curriculum(config, trajectories, REPO_STATES_DIR)
        refused.append(path.relative_to(ROOT / 'specialists').as_posix())
    generation = {f'd3first/{p.name}' for p in task_files(ROOT / 'specialists' / 'd3first')}
    assert refit or (generation <= set(refused) and all(p.startswith(('d3first/', 'experiments/')) for p in refused))
    waiting = {f'd3first/{family}.yaml' for family in ('ow-ghini', 'ow-zora', 'wizzrobe')}
    assert set(awaited) <= waiting | {'experiments/heart-scale/wizzrobe-57.yaml'}, awaited


# Round 40 (Tracks40): the seed states whose stale tracks left the generation's curricula and that the explorer did
# not solve in 3000 iterations (with darknut's 0x59 from N at 4 bombs, States40's), per family, beside the same
# rooms' chains that do have a track. Both of the family's tasks draw them (its d3first part's and its own).
# Tracks41 gave all 25 a track (round40.md "The untracked states' tracks": the scripted rules, Darknut40's fighter,
# the explorer at a larger budget), so none is left and every one of them is a chain with a track now. Round 44:
# d3first has one state per door (chain 0), so each room's seed is its `_0` state alone.
LEFT_WITHOUT_A_TRACK = {
    'darknut': (set(), {f'd3first_3_{room}_0' for room in ('59n', '5bw')}),
    'zol': (set(), {'d3first_3_4bs_0'}),
    'vire': (set(), {f'd3first_4_{room}_0' for room in ('12n', '31w')}),
    'like-like': (set(), {'d3first_4_32w_0', 'd3first_4_32c_0'}),
    'boss-gleeok': (set(), {'d3first_4_13w_0'}),
    'goriya': (set(), {f'd3first_{room}_0' for room in ('1_23s', '2_1es', '7_1bw')}),
    'boss-digdogger': (set(), {'d3first_7_1cw_0', 'd3first_7_39s_0', 'd3first_5_24e_0'}),
}


def test_the_d3first_tasks_declare_the_rooms_left_without_a_track():
    """Round 40 (the lead, Nov 24): 0:0x76's explored tracks walk across and kill, so ow-tektite@d3first trains its
    seed (round 44: one state per door, chain 0) without one; and the states left without a track
    (`LEFT_WITHOUT_A_TRACK`: Tracks40's, all tracked since Tracks41). The tasks load, and the declarations cover
    exactly those seeds: never a chain of the same room that has a track."""
    require_rom()
    tektite = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'ow-tektite.yaml'))
    seeds = sorted(Path(p).stem for p in tektite.resolve_start_states(str(REPO_STATES_DIR)))
    assert [s for s in seeds if s.startswith('d3first_0_76e_')] == ['d3first_0_76e_0']
    assert declaration(['d3first_0_76e_0'], seeds) == untracked(tektite)
    for family, (left, tracked) in LEFT_WITHOUT_A_TRACK.items():
        for path in (ROOT / 'specialists' / 'd3first' / f'{family}.yaml', ROOT / 'specialists' / f'{family}.yaml'):
            config = load_specialist(str(path))
            if not config.curriculum.enabled:           # boss-digdogger@d3first trains without a curriculum
                continue
            seeds = {Path(p).stem for p in config.resolve_start_states(str(REPO_STATES_DIR))}
            declared = untracked(config)
            assert left | tracked <= seeds, path
            assert all(any(fnmatch.fnmatchcase(s, g) for g in declared) for s in left), path
            assert not any(fnmatch.fnmatchcase(s, g) for s in tracked for g in declared), path


# Round 45 (the lead, Nov 26): the walked d3first doors a route step's specialist task deliberately does not draw as a
# seed state, with the reason. Empty: ow-lynel@d3first's Death Mountain (0x05-0x32), boss-gleeok@d3first's 8:0x3c and
# ow-tektite@d3first's 0x1e and 0x0d were left out of their `start_states` (round 38 and the rebuilt run tasks) and
# nothing flagged it; they are seeds now.
NOT_DRAWN: dict[str, str] = {}


def test_every_walked_door_is_a_seed_of_its_steps_task():
    """Every walked door of d3first (`triforce/states/d3first_walk.json`) is a seed state of its route step's
    specialist's d3first task (`specialists/d3first/<family>.yaml`), so a reset can start the room the route plays
    there; a door the task deliberately leaves to the chains is listed in `NOT_DRAWN` with its reason."""
    require_rom()
    from triforce import entry_states   # pylint: disable=import-outside-toplevel
    index = entry_states.RouteIndex('d3first')
    steps = {step.index: step for step in index.steps}
    doors = json.loads((REPO_STATES_DIR / 'd3first_walk.json').read_text(encoding='utf-8'))['doors']
    seeds = {}
    missing = []
    for name in doors:
        stem = Path(name).stem
        # 2.0.3.0: a door that waits for the route's next walk is its name's step on the route as it stands; one the
        # route no longer has (`entry_states.pending_walk`: retired; pinned in test_entry_states.PENDING_RETIRED) is
        # no task's seed by rule.
        step = index.step_of(str(REPO_STATES_DIR / name))
        if step is None:
            assert index.pending(str(REPO_STATES_DIR / name)) == 'retired', name
            continue
        family = steps[step].specialist
        if family not in seeds:
            config = load_specialist(str(ROOT / 'specialists' / 'd3first' / f'{family}.yaml'))
            seeds[family] = {Path(p).stem for p in config.resolve_start_states(str(REPO_STATES_DIR))}
        if stem not in seeds[family] and stem not in NOT_DRAWN:
            missing.append(f'{family}: {stem}')
    assert not missing, missing
    assert not set(NOT_DRAWN) - {Path(name).stem for name in doors}, 'NOT_DRAWN names a door the walk lacks'


# Round 40, the fresh generation (2.0.1.0): every teacher's task, `specialists/d3first/<family>.yaml` (the lead's pins:
# four groups and seven bosses, every family of the route).
GENERATION = ['ow-start', 'ow-tektite', 'ow-leever', 'ow-moblin', 'ow-octorok', 'ow-zora', 'ow-peahat', 'ow-lynel',
              'ow-ghini', 'ow-boulder', 'darknut', 'gibdo', 'stalfos-keese-gel', 'zol', 'like-like', 'vire', 'goriya',
              'd2-rope', 'dodongo-crossing', 'moldorm', 'wizzrobe', 'pols-voice', 'wallmaster', 'lanmola', 'patra',
              'equipment-room', 'trap-room', 'boss-manhandla', 'boss-gleeok', 'boss-aquamentus', 'boss-dodongo',
              'boss-digdogger', 'boss-gohma', 'ganon']

# The effective configs (SHA-256 of `to_dict()`, as `manifest.task` hashes them; first 16 hex) of the bare task
# files, the ones today's team and every `d2first` chain play with: unchanged by the generation's tasks (r40-tasks:
# the same before and after on `r40-gen` 42d15e02). A deliberate change to a bare task updates its row: Tracks41
# (r40-gen fee9db0c) dropped `curriculum.untracked` entries from boss-digdogger, boss-gleeok, darknut, goriya,
# like-like, vire and zol (their states got tracks); Tracks45 (round 45) dropped the rest of them (every walked
# d3first door got tracks): boss-dodongo, boss-gleeok, boss-gohma, boss-manhandla, d2-rope, darknut, dodongo-crossing,
# equipment-room, ganon, gibdo, goriya, lanmola, like-like, moldorm, ow-boulder, ow-ghini, ow-lynel, ow-moblin,
# ow-peahat, ow-start, ow-zora, patra, pols-voice, trap-room, vire, wizzrobe and zol. Obs58 (2.0.2.0, schema 11):
# `obs.hidden_positions` defaults to `last_seen`, every family's effective config with it. Stage78 (2.0.3.0): goriya
# declares `d3first_7_49s_[0-9]` untracked again (its one track was the staged-kill `~k4`, left out of 261204-gen8).
# 2.0.5.0 (the owner, Dec 10: "move those two over to peahat"): 0x27 and 0x28 left ow-zora's rooms and start states
# for ow-peahat's, in the bare tasks too (configs, game.yaml tags and routes.yaml families agree). The 100% route's
# (`hundred`, Dec 22) changes none: its own rooms (2:0x4f, 2:0x3f) are listed by its own tasks
# (`specialists/hundred/`), never by a family's file.
BARE_EFFECTIVE = {
    'boss-aquamentus': 'fc0871eef588a1a3', 'boss-digdogger': '1080e2a4705028d8', 'boss-dodongo': '71b0f10996d83d79',
    'boss-gleeok': '6710d97a270ece75', 'boss-gohma': 'bf485a1bd2ae839f', 'boss-manhandla': '400d80c8b3c24f87',
    'd2-rope': 'a004246227823820', 'darknut': 'e8d472f4dd59112f', 'dodongo-crossing': '33f858cda4f576e9',
    'equipment-room': 'f2db7b2ddbe74926', 'ganon': '25f24e8fa8d37c52', 'gibdo': '15cf6bdbe30b9da1',
    'goriya': '3cdfd1e794729fc8', 'lanmola': '867b7308009d2939', 'like-like': 'edf327bd1942b193',
    'moldorm': '9f00f07bf4a9d694', 'ow-boulder': 'ed01603ceb9ba94f', 'ow-ghini': '62e11332ad22e626',
    'ow-leever': 'a907ce40b003cd0a', 'ow-lynel': '41d5f1e3b34f5af2', 'ow-moblin': 'cf6528021f285b39',
    'ow-octorok': 'd02adb10e8a104a1', 'ow-peahat': 'a4cc136c800393fb', 'ow-start': '4f224c58f627c10e',
    'ow-tektite': '87c5949a3ea0562e', 'ow-zora': 'e44e28e084135668', 'patra': 'f3c4dd895705c1b0',
    'pols-voice': 'e62f9ec7270f1fdd', 'stalfos-keese-gel': '482575e1560709eb', 'trap-room': '5760cfc509bddac3',
    'vire': '48ce01c31e7206ea', 'wallmaster': 'fa9def761c124afa', 'wizzrobe': 'e3607510cbd7337f',
    'zol': '40326906e850821f',
}

# Any%'s tasks as the landed version has them (r46-int `37c42178`, 2.0.6.0's code; computed there on Dec 24): the
# effective config of every `specialists/d3first/<family>.yaml` a teacher trains on, and of what a `d3first` chain
# plays the family with (`for_chain`: any slot, and a slot whose network trained on the route's task). The owner, Dec
# 22: any% never carries 100%'s items, code or network shape; so a room, a switch or a default added for another
# route must leave every row as it is. A deliberate change to an any% task updates its row, and says so here:
# - ow-tektite, Dec 25 (the owner: 0x1e W to E by the screen wrap): `clips: {wrap_ways: true}`, and step 111's
#   demonstrations out; was '42a511d9110a8a6e', chained '4267dbf9a990e5cd'.
# - every row, Dec 26 (2.1.0.0's settled changes; the owner, Dec 25 and 26; `specialists/d3first/_generation.yaml` has
#   each one's reason): no pay for range, the three reward faults put right, a stall a failure; the packs of bombs to 5 in
#   hand, judged where they fell (`_bomb_drops.yaml`, 21 tasks); 0x31's wrap (ow-ghini), 9:0x10's push W (wizzrobe), a missed bomb 0.50
#   (boss-manhandla), 0x1e's demonstrations back (ow-tektite). A chain with an older network plays as before: its rows'
#   first column stands.
# - wallmaster, Dec 28 (the lead, for 2.1.0.0's second student): 7:0x0d's starts under the clock and the way out paid
#   (`_clock_starts.yaml`); was '5cf7c126063cf935'. Its chain's rows stand: starts and endings are the training's.
D3FIRST_EFFECTIVE = {
    'boss-aquamentus': 'f5a1e41bf2f7cf75', 'boss-digdogger': 'd369a31b36343f31', 'boss-dodongo': 'fbdcffe1c938ec60',
    'boss-gleeok': '5eccccd1be2d634e', 'boss-gohma': '0742f74625d2967a', 'boss-manhandla': 'dd9bd5297b3a48b3',
    'd2-rope': '0d25ca4a713169f1', 'darknut': 'c979d632db2589ec', 'dodongo-crossing': '479cb544647e6fca',
    'equipment-room': 'bcedd0f362356c68', 'ganon': '02b86380d36d1849', 'gibdo': '4d058dca69f1f683',
    'goriya': '6c1c26cf8c808f2c', 'lanmola': '1f4be8394edd6c3e', 'like-like': 'a8b50da6e96b5e5a',
    'moldorm': '5f22392c41035fd2', 'ow-boulder': '663154d40a43fd22', 'ow-ghini': 'e7887c197bd5d664',
    'ow-leever': 'e653f18c34fa1686', 'ow-lynel': '15405e2456900df3', 'ow-moblin': '081339c2cb81c956',
    'ow-octorok': '0e1aad11b620e16d', 'ow-peahat': 'f9800a1beced7684', 'ow-start': '2b708d2dbaa8cf74',
    'ow-tektite': '4d062b8fc048db75', 'ow-zora': '454cb051fb9bae83', 'patra': '6b565bb5b4929901',
    'pols-voice': '307594f4c3343353', 'stalfos-keese-gel': '0a99003ac29e1eff', 'trap-room': 'c30b5736ff7a3f71',
    'vire': '80e467286339083a', 'wallmaster': '02f83cfac8f249ca', 'wizzrobe': '14ded37b5da1113e',
    'zol': '4ac991f11712fd95',
}
D3FIRST_CHAIN = {
    'boss-aquamentus': ('05715f7ac0a0bf8b', '099069174a1281ac'),
    'boss-digdogger': ('9772edf6d068a1c7', 'a2b987bf5d35fa28'),
    'boss-dodongo': ('9fddee6828d350ac', '54771a1d3bec0bb4'), 'boss-gleeok': ('2f7e738615975a28', '59fa3e83391ff427'),
    'boss-gohma': ('a9f936b79b434134', 'a16d4791a85947a7'),
    'boss-manhandla': ('a1e2df5d6f51986a', 'fbd51ba38aa3a9b5'), 'd2-rope': ('2aa5e71ed9c61478', 'ede1625828ef887e'),
    'darknut': ('1569256bb0e0b270', 'e2306690d8816dfc'), 'dodongo-crossing': ('5769a84c46c9fb89', 'a2d39d18510f3202'),
    'equipment-room': ('f72717e374819a21', '070aa5a71dfd63b9'), 'ganon': ('1b133d92501c507e', '4d0d465ef599114c'),
    'gibdo': ('2b0b7185b69938d6', '3ef0e86d76230170'), 'goriya': ('a91564f2c755b8c8', '608df3fcbaa8f17e'),
    'lanmola': ('759a8d4ee58c178e', 'a7b3cc43dfa86438'), 'like-like': ('c69482203abc6df8', 'b2d46b5f62f6faa8'),
    'moldorm': ('b69ceff31ce614f3', '0e236cdfdca66965'), 'ow-boulder': ('541d6ba6befaccfe', '679ceaa4617ea0fe'),
    'ow-ghini': ('3d0aed182a0c7f5f', '9bbcacb67e99896a'), 'ow-leever': ('9c22a54848c0804b', '28eb748de8eb976d'),
    'ow-lynel': ('98466310ba7e47fe', 'f990f3f2cee509eb'), 'ow-moblin': ('71192b68f42d2ee7', 'd92b047ac08ed330'),
    'ow-octorok': ('64ddcb6158ccb18a', '1161aabdc43d98a3'), 'ow-peahat': ('e0af3bb60b58ac85', 'c4dd153df2e35466'),
    'ow-start': ('a5973d70a7b6835c', '3d1cb6cef477d772'), 'ow-tektite': ('9ad7e4da4958a639', '70c8ece7e3a18bd2'),
    'ow-zora': ('0029df7dd6c53fed', '8fa080daa9b01885'), 'patra': ('c4331eff2083f56b', 'f3f991055747f883'),
    'pols-voice': ('eedda837989402d4', '1e53dc56d002dbdc'),
    'stalfos-keese-gel': ('9ed05c9bba49eae5', 'cf783d30ce914aa1'),
    'trap-room': ('8c673fbc2efb3b7e', '0f1eef92643140d0'), 'vire': ('cc71063aa0d0c8c4', '6e64f453ba784f8e'),
    'wallmaster': ('aac932cbf2ddecc5', '4f9081436c71f299'), 'wizzrobe': ('b3b56cce0cf8181e', '9a557517195ab6c0'),
    'zol': ('3ab00323dd5d28d4', '58b1e41d62fe6621'),
}


def _effective(config) -> str:
    return hashlib.sha256(json.dumps(config.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


def test_every_generation_task_trains_from_scratch_with_the_generations_inputs():
    """Round 40 (the lead's pins): every teacher's d3first task has `obs.threat` and `obs.chase` on (Stage52: stage
    2's one network reads every teacher's inputs; `entity_shooter` and `entity_wizzrobe` have no switch since schema
    11), the aimless penalty at 0.002 (`_generation.yaml`,
    one place), no chase penalty (an arm, not a default), no warm start, and the route's states only; the
    exposed-attack penalty at 0.1 in the Goriya teacher's task and the walkers' eight (the owner, Nov 26), nowhere
    else; darknut's bombs catch two or more; the Bubble rooms' items as Switch40 measured."""
    exposed = {'goriya', 'gibdo', 'stalfos-keese-gel', 'zol', 'like-like', 'vire', 'd2-rope', 'dodongo-crossing',
               'moldorm'}
    require_rom()
    tasks = sorted(p.stem for p in task_files(ROOT / 'specialists' / 'd3first'))
    assert tasks == sorted(GENERATION) == sorted(SpecialistConfig.names())
    crossed = {'boss-digdogger', 'boss-gohma', 'dodongo-crossing', 'equipment-room', 'ganon', 'lanmola',
               'moldorm', 'pols-voice'}
    for family in GENERATION:
        config = load_specialist(str(ROOT / 'specialists' / 'd3first' / f'{family}.yaml'))
        assert config.name == family
        assert config.obs.threat and config.obs.chase and 'shooter' not in config.to_dict()['obs'], family
        # 2.0.4.0: the cellars charge 0.006 (cellar-stall.md §7) and their Keese pay nothing once the exit is the
        # objective; every generation task keeps the 16th-kill fairy (W6).
        aimless = 0.006 if family == 'equipment-room' else 0.002
        assert config.reward.aimless_penalty == aimless and config.reward.chase_penalty == 0, family
        assert config.to_dict()['reward'].get('keep_fairy') is True, family
        assert bool(config.to_dict()['reward'].get('cellar_keese')) == (family == 'equipment-room'), family
        # 2.0.5.1 (the owner, Dec 15): the split swing pays 0.6 V for one side and 2.0 V for both in every task
        # (`_generation.yaml`; 2.0.5.0 trained at the unwritten default, 0.85 V and 1.7 V).
        assert (config.reward.split_one_side, config.reward.split_both) == (0.6, 2.0), family
        # 2.1.0.0 (the owner, Dec 26): a stall is a failure in every task but the Wallmasters', by the console's frames.
        task = config.to_dict()
        stall = (task['endings'].get('no-damage'), task['endings'].get('max-steps'), task.get('no_damage_frames'))
        cutoff = 1800 if family.startswith('ow-') or family in crossed else 2400
        cutoff = {'boss-gleeok': 1440, 'boss-aquamentus': 900}.get(family, cutoff)      # shorter, or they stand off
        assert stall == ((None,) * 3 if family == 'wallmaster' else ('hard-failure', 'hard-failure', cutoff)), family
        # 2.1.0.0, no pay for range (the owner, Dec 25): a shot's hit pays the blade's 0.25, and nothing pays distance.
        reward = task['reward']
        assert reward['beam_hit_reward'] == 0.25 and not any(
            reward[key] for key in ('beam_distance_reward', 'beam_kill_reward', 'beam_timed_reward',
                                    'beam_unfired_penalty')), family
        assert config.to_dict()['reward'].get('exposed_attack_penalty', 0) == (0.1 if family in exposed else 0), family
        assert config.warm_start is None, family
        assert list(config.state_routes) == ['d3first'], family
    darknut = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'darknut.yaml'))
    assert darknut.items.bomb_catch == 2 and darknut.items.bombs == 'free'
    # 2.0.5.0 (the no-boomerang run): BOOMERANG off in every task, the Bubble rooms' too; their CANDLE as measured.
    wallmaster = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'wallmaster.yaml'))   # 7:0x0d
    assert not wallmaster.items.boomerang and wallmaster.items.candle
    wizzrobe = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'wizzrobe.yaml'))       # 6:0x38
    assert not wizzrobe.items.boomerang and not wizzrobe.items.candle


# The generation's demonstrations: the demos snapshot `_generation.yaml`'s data line names (`--data demos=NAME`;
# pinned, and not the store's current one). 2.1.0.0: mined from 2.0.6.1's games.
GENERATION_DEMOS = '261226-gen17'


def test_every_generation_tasks_demos_resolve_in_the_generations_snapshot():
    """2.0.5.1 (`target/demo205/demos_refs.py`'s check, made standing): `_generation.yaml`'s last data line names demos
    snapshot GENERATION_DEMOS, and against it every d3first task's `demos:` block resolves (a name the snapshot lacks
    refuses the training at launch, hours into a queue: ow-boulder and ow-moblin named 2.0.5.0's `r59-*` files, which
    the mined and rewritten snapshot does not hold). One file and one group a route step, the file its door's
    (`mined-<door>.npz`, the snapshot's `mined-demos.json`), no file of the snapshot left unnamed, and the clone
    weight 0.05 everywhere (at 0.2 ow-boulder's training rolled back every update: `gen5-ow-boulder/c1`)."""
    require_rom()
    text = (ROOT / 'specialists' / 'd3first' / '_generation.yaml').read_text(encoding='utf-8')
    assert re.findall(r'--data demos=([\w-]+)', text)[-1] == GENERATION_DEMOS
    # A launch that names none gets it too: the store's current ones have the same file names (the review of Dec 26).
    assert paths.pins()['demos'] == GENERATION_DEMOS
    folder = Path.home() / 'triforce-shared' / 'data' / 'demos' / GENERATION_DEMOS      # the machine's store, read-only
    if not folder.is_dir():
        pytest.skip(f"needs the demos snapshot {GENERATION_DEMOS} ({folder.parent})")
    tally = json.loads((folder / 'mined-demos.json').read_text(encoding='utf-8'))
    doors = {step['door']: step for step in tally['steps'] if step['file']}
    named = {}
    for family in GENERATION:
        config = load_specialist(str(ROOT / 'specialists' / 'd3first' / f'{family}.yaml'))
        files, coeff, groups = inputs.task_demos(config, folder)        # MissingInput names what the folder lacks
        if not files:
            continue
        assert coeff == 0.05, family
        assert groups is not None and len(groups) == len(files) == len(set(groups)), family
        for path, group in zip(files, groups):
            assert path.name == f'mined-{group}.npz' == doors[group]['file'], (family, path.name, group)
            assert doors[group]['family'] == family and doors[group]['rows'] > 0, (family, group)
            assert named.setdefault(path.name, family) == family, f"{path.name}: {named[path.name]} and {family}"
    unnamed = {path.name for path in folder.glob('*.npz')} - set(named)
    assert not unnamed, "a file of the snapshot no task names"


def test_every_generation_task_draws_the_drop_state_by_one_rule_and_the_bosses_keep_their_bombs():
    """Round 43 (the owner, Nov 25): one rule in `_generation.yaml` for every teacher's task, no task file with a
    counter draw of its own: the forced-drop counters as real play holds them at a door (`drop_state: real`) and the
    `help_count` streak only where a room states its own drop cycle (darknut's 3:0x5b from S, 0 or 1, as before).
    Manhandla's and Dodongo's tasks end an exit that leaves their bombs lying (`drops-left`), point at the drops, and
    arm the bomb drop in training (0.75 and 0.5 of the resets). 2.1.0.0 (the owner, Dec 25): every other task whose rooms
    dropped bombs in 2.0.6.1's 5,000 games has the narrowed ending, to 5 of his own bombs where it fell within
    16 tiles, and 3 at 6 or farther (`_bomb_drops.yaml`)."""
    bosses = {'boss-manhandla', 'boss-dodongo'}
    none_fell = {'boss-gohma', 'dodongo-crossing', 'equipment-room', 'ganon', 'lanmola', 'ow-boulder', 'ow-ghini',
                 'ow-leever', 'ow-peahat', 'ow-start', 'pols-voice'}
    require_rom()
    folder = ROOT / 'specialists' / 'd3first'
    for family in GENERATION:
        text = (folder / f'{family}.yaml').read_text(encoding='utf-8')
        assert not re.search(r'^\s*(help_count|drop_state)\s*:|[{,]\s*help_count\s*:', text, re.M), family
        rr = load_specialist(str(folder / f'{family}.yaml')).to_dict()['ram_randomization']
        assert rr['drop_state'] == 'real' and list(rr['help_count']) == [0, 9], family
        task = load_specialist(str(folder / f'{family}.yaml')).to_dict()
        assert ('drops-left' in task['endings']) == (family not in none_fell), family
        rule = (task.get('drops_left_narrow'), task.get('drops_left_bag'), task.get('drops_left_far'),
                task.get('drops_left_price'))
        assert rule == ((None,) * 4 if family in bosses | none_fell else (True, 5, 16, 3.0)), family
    darknut = load_specialist(str(folder / 'darknut.yaml')).to_dict()['ram_randomization']
    assert {k: list(v) for k, v in darknut['room_kill_cycle'].items()} == {'(3, 0x5b, S)': [0, 1]}
    for family, share in (('boss-manhandla', 0.75), ('boss-dodongo', 0.5)):
        task = load_specialist(str(folder / f'{family}.yaml')).to_dict()
        assert task['endings']['drops-left'] == 'soft-failure', family
        assert task['reward']['drops_first'] and task['ram_randomization']['drop_bombs'] == share, family


def test_the_generations_tasks_change_no_bare_task_and_no_d2first_chain():
    """The bare task files (today's team, `d2first`) are as `r40-gen` had them, and a `d2first` chain plays every
    family with its bare task; the common block is no family."""
    require_rom()
    assert {family: _effective(load_specialist(family)) for family in GENERATION} == BARE_EFFECTIVE
    for family in GENERATION:
        assert SpecialistConfig.for_chain(family, 'd2first').to_json() == load_specialist(family).to_json(), family
    assert '_generation' not in SpecialistConfig.names()


def test_no_other_routes_data_changes_an_any_percent_task():
    """Every `d3first` task, as trained and as chained, is the landed version's (D3FIRST_EFFECTIVE, D3FIRST_CHAIN):
    another route's rooms and states live in that route's own tasks. `hundred`'s are `specialists/hundred/`, one
    for every family its steps name and no other file, each what `triforce.route_tasks` writes: `d3first`'s task of
    the family on the route's own states, with the rooms the route's map tags (its own among them, each with a
    start-state glob), the relay's arrivals (for `HARVESTED`'s families too), the heart price off, the magic wand on with the pay it needs
    (docs/wand-action.md) and the candle in the families whose trees it burns; nothing else differs. So a chain of the
    route plays every family with the switches a `d3first` chain does, but for the heart price it has no table for, the
    wand with its pay and those candles."""
    require_rom()
    assert sorted(D3FIRST_EFFECTIVE) == sorted(D3FIRST_CHAIN) == sorted(GENERATION)
    trained = {family: _effective(load_specialist(str(ROOT / 'specialists' / 'd3first' / f'{family}.yaml')))
               for family in GENERATION}
    assert trained == D3FIRST_EFFECTIVE
    chained = {family: (_effective(SpecialistConfig.for_chain(family, 'd3first')),
                        _effective(SpecialistConfig.for_chain(family, 'd3first', True))) for family in GENERATION}
    assert chained == D3FIRST_CHAIN
    assert route_tasks.stale() == [], "run `python -m triforce.route_tasks`"
    steps = _native.route_steps('hundred')
    paths = sorted((ROOT / 'specialists' / 'hundred').glob('*.yaml'))
    assert [path.stem for path in paths] == sorted({step['specialist'] for step in steps})
    own_rooms, trees = {}, route_tasks.burned_trees('hundred')
    assert sorted(trees) == [(0, 0x28), (0, 0x47), (0, 0x48), (0, 0x4d), (0, 0x62), (0, 0x6b), (0, 0x6d)]
    assert set(trees.values()) == {'ow-peahat', 'ow-zora', 'ow-leever', 'ow-moblin'}
    for path in paths:
        family = path.stem
        own = load_specialist(str(path)).to_dict()
        theirs = load_specialist(str(ROOT / 'specialists' / 'd3first' / path.name)).to_dict()
        differing = {key for key in own.keys() | theirs.keys() if own.get(key) != theirs.get(key)}
        assert {'state_routes', 'arrivals_from'} <= differing and ('reward' in differing) == (family in route_tasks.HEART_PRICED), family
        assert differing <= {'state_routes', 'arrivals_from', 'ram_randomization', 'reward', 'rooms', 'start_states',
                             'items', 'curriculum', 'harvested_fraction'}, (family, differing)
        assert own['harvested_fraction'] == route_tasks.HARVESTED.get(family, theirs['harvested_fraction']) > 0, family
        # Phase starts are moments of d3first's own doors and games; a door without a track is declared.
        assert not own['curriculum'].get('phase_starts') and not own['curriculum'].get('phase_kinds'), family
        kept = {'phase_starts', 'phase_kinds', 'untracked'} | ({'stuck'} if family in route_tasks.STUCK else set()) \
            | ({'enabled'} if family in route_tasks.CURRICULUM else set())
        assert {k: v for k, v in own['curriculum'].items() if k not in kept} \
            == {k: v for k, v in theirs['curriculum'].items() if k not in kept}, family
        assert route_tasks.UNTRACKED.get(family) or own['curriculum'].get('untracked') == theirs['curriculum'].get('untracked')
        extra = {'wand': True, **({'candle': True} if family in trees.values() else {})}
        assert own['items'] == {**theirs['items'], **extra} and 'wand' not in theirs['items'], family
        assert (own['state_routes'], theirs['state_routes']) == (['hundred'], ['d3first']), family
        # The draws are d3first's, from the relay's arrivals (the route's own table and harvest).
        assert own['arrivals_from'] == route_tasks.ARRIVALS, family
        assert own['ram_randomization'] == {**theirs['ram_randomization'], 'bombs_to_bag': True}, family
        assert (own['ram_randomization']['chain_hp'], own['ram_randomization']['chain_bombs']) == (0.5, 0.8), family
        # The reward is d3first's, the settled pay with the wand in hand too (trial T7), but for the families whose
        # hearts this route prices, by d3first's one rule (the route's table is flat).
        priced = {'heart_value'} if family in route_tasks.HEART_PRICED else set()
        assert {key: value for key, value in own['reward'].items() if key not in priced} \
            == {key: value for key, value in theirs['reward'].items() if key not in priced}, family
        if priced:
            rule = {'exit': True, 'potential': 20, 'cap': 1, 'min_per_heart': 0.6}
            assert {k: v for k, v in own['reward']['heart_value'].items() if v} == rule, family
            assert not any(theirs['reward']['heart_value'].get(k) for k in rule if k != 'cap'), family
        # The rooms: each tagged with the family on the route's own map, every room of the route's steps of the
        # family among them, and a start-state glob for each room added.
        assert all(_native.specialist_for(room, 'hundred') == family for room in own['rooms']), family
        played = {route_tasks.room_text((step['level'], step['room'], step['in_cave']))
                  for step in steps if step['specialist'] == family}
        assert played <= set(own['rooms']), (family, sorted(played - set(own['rooms'])))
        added = sorted(set(own['rooms']) - set(theirs['rooms']))
        if added:
            own_rooms[family] = added
        # A room of the route's steps of the family has a start-state glob, so its doors are some task's states (a walk
        # enters every room, a stretch's plain way as a branch); d3first's globs of rooms this route never enters are
        # left out.
        for step in steps:
            if step['specialist'] == family:
                door = f"{step['level']}_{step['room']:02x}x_0"
                assert any(fnmatch.fnmatch(door, glob) for glob in own['start_states']), (family, door)
        # As chained: every slot as a d3first chain's, a trained slot too but for the heart price.
        if family in D3FIRST_CHAIN:
            assert _effective(SpecialistConfig.for_chain(family, 'hundred')) == D3FIRST_CHAIN[family][0], family
            slot, theirs_slot = (SpecialistConfig.for_chain(family, route, True).to_dict()
                                 for route in ('hundred', 'd3first'))
            assert {key for key in slot.keys() | theirs_slot.keys() if slot.get(key) != theirs_slot.get(key)} \
                <= {'reward', 'items'}, family
    assert own_rooms == {
        'boss-gleeok': ['(6, 0x18)'],
        'boss-gohma': ['(8, 0x1e)'],
        'boss-manhandla': ['(4, 0x10)', '(8, 0x2e)', '(8, 0x7d)'],
        'd2-rope': ['(2, 0x6d)'],
        'darknut': ['(8, 0x1f)', '(8, 0x7c)'],
        'dodongo-crossing': ['(7, 0x48)', '(7, 0x58)'],
        'equipment-room': ['(6, 0x75, cave)', '(8, 0x0f, cave)', '(8, 0x6f, cave)'],
        'gibdo': ['(5, 0x34)', '(5, 0x46)'],
        'goriya': ['(2, 0x4f)'],
        'like-like': ['(6, 0x19)'],
        'moldorm': ['(7, 0x7a)'],
        'ow-boulder': ['(0, 0x08)', '(0, 0x16)'],
        'ow-ghini': ['(0, 0x20)', '(0, 0x30)'],
        'ow-leever': ['(0, 0x48, cave)', '(0, 0x7b)', '(0, 0x7b, cave)', '(0, 0x7c)'],
        'ow-lynel': ['(0, 0x04)', '(0, 0x14)', '(0, 0x15)', '(0, 0x23)', '(0, 0x23, cave)', '(0, 0x33)'],
        'ow-moblin': ['(0, 0x43)', '(0, 0x4b)', '(0, 0x4d, cave)', '(0, 0x4e)', '(0, 0x5e)', '(0, 0x6b)',
            '(0, 0x6b, cave)', '(0, 0x6c)', '(0, 0x72)'],
        'ow-octorok': ['(0, 0x49)', '(0, 0x69)', '(0, 0x6a)'],
        'ow-peahat': ['(0, 0x24)', '(0, 0x25)', '(0, 0x25, cave)', '(0, 0x26)', '(0, 0x28, cave)'],
        'ow-start': ['(0, 0x0e)', '(0, 0x0e, cave)'],
        'ow-tektite': ['(0, 0x79)', '(0, 0x7a)'],
        'ow-zora': ['(0, 0x2d, cave)', '(0, 0x35)', '(0, 0x36)', '(0, 0x7f)'],
        'patra': ['(9, 0x21)', '(9, 0x71)'],
        'pols-voice': ['(5, 0x77)'],
        'stalfos-keese-gel': ['(1, 0x54)', '(4, 0x70)', '(5, 0x16)', '(5, 0x17)', '(7, 0x68)', '(7, 0x6a)'],
        'trap-room': ['(2, 0x3f)'],
        'vire': ['(9, 0x24)'],
        'wizzrobe': ['(6, 0x09)', '(6, 0x1a)', '(6, 0x3c)', '(6, 0x7a)', '(9, 0x46)'],
        'zol': ['(8, 0x7f)']}


def test_the_wrap_ways_are_on_for_0x1e_and_0x31_alone():
    """The owner, Dec 25, of 0x1e W to E ("He should screen wrap to the W wall [...]"), and Dec 26 of 0x31 N to E ("Yes."):
    ow-tektite's and ow-ghini's d3first tasks have `clips: {wrap_ways}` on, as trained and as chained, no other. Step
    111's demonstrations are back since 2.0.6.1's games wrap there."""
    require_rom()
    folder = ROOT / 'specialists' / 'd3first'
    tasks = {family: load_specialist(str(folder / f'{family}.yaml')).to_dict() for family in GENERATION}
    chained = {family: SpecialistConfig.for_chain(family, 'd3first', True).to_dict() for family in GENERATION}
    for played in (tasks, chained):
        on = {family for family, task in played.items() if task['clips'].get('wrap_ways')}
        assert on == {'ow-ghini', 'ow-tektite'} and all(played[family]['clips']['enabled'] for family in on)
    demos = tasks['ow-tektite']['demos']
    assert '0_1ew' in demos['groups'] and len(demos['files']) == len(demos['groups']) == 10


def test_the_wizzrobes_alone_push_by_the_whole_trip():
    """2.1.0.0: 9:0x10's block is pushed W from the corridor (`reward.push_trip`), as trained and as chained; the other
    rooms with a push gain 3 frames at most and keep the nearest spot."""
    require_rom()
    for family in GENERATION:
        task = load_specialist(str(ROOT / 'specialists' / 'd3first' / f'{family}.yaml')).to_dict()
        chained = SpecialistConfig.for_chain(family, 'd3first', True).to_dict()
        assert [t['reward'].get('push_trip', False) for t in (task, chained)] == [family == 'wizzrobe'] * 2, family


def test_no_other_routes_task_draws_the_hundred_routes_states(tmp_path):
    """A route's start states are drawn by the tasks that name the route in `state_routes`, and by a task naming none
    only where the route says `default_states` (routes.yaml: `d3first`, which the families' base tasks were built for
    beside the bare names). So with the 100% route's states present (here a `hundred_*` state beside every `d3first`
    door, in the states dir, in each family's harvested folder and as a curriculum track) and absent, every `d3first`
    task and every base task (the families' own files, which the old `d2first` team reads) draws the same list of
    start states, file for file; a task that names `hundred` draws them. Installing the 100% route's walk changes
    nothing another route trains from, and no other task comes to need its tables."""
    require_rom()
    states, absent = tmp_path / 'states', tmp_path / 'absent'
    states.mkdir()
    absent.mkdir()
    for path in REPO_STATES_DIR.glob('*.state'):
        os.symlink(path, states / path.name)
        if path.name.startswith('hundred_'):
            continue        # the 100% route's own installed states: present only
        os.symlink(path, absent / path.name)
    for path in REPO_STATES_DIR.glob('d3first_*.state'):
        beside = states / f"hundred_{path.name[len('d3first_'):]}"
        if not beside.exists():
            os.symlink(path, beside)
    assert any(states.glob('hundred_*.state')) and not any(absent.glob('hundred_*.state'))
    assert _native.state_namespace('hundred_3_7cs_0') == 'hundred' and _native.route_namespace('hundred') == 'hundred'
    for family in GENERATION:
        config = load_specialist(str(ROOT / 'specialists' / 'd3first' / f'{family}.yaml'))
        assert list(config.state_routes) == ['d3first'], family
        drawn = [Path(p).name for p in config.resolve_start_states(str(states))]
        # Its own route's doors, and for ow-start the game's start state, which no route owns (`start.state`).
        seeds = [name for name in drawn if name.startswith('d3first_')]
        assert seeds and [name for name in drawn if name not in seeds] == (['start.state'] if family == 'ow-start' else [])
        assert not any(_native.state_namespace(name[:-len('.state')]) == 'hundred' for name in drawn), family
        # The other route's state of every one of those doors lies beside it, and is not drawn.
        assert all((states / f"hundred_{name[len('d3first_'):]}").exists() for name in seeds), family
        door = seeds[0][len('d3first_'):-len('_0.state')]
        # Harvested: the family's folder holds an arrival of the door in each namespace.
        folder = tmp_path / 'harvested' / family
        folder.mkdir(parents=True)
        for namespace in ('d3first_', 'hundred_', ''):
            os.symlink(states / seeds[0], folder / f'{namespace}{door}_h1000_1.state')
        harvested = config.replace(harvested_states=str(folder)).resolve_harvested_states(str(states))
        assert [Path(p).name for p in harvested] == [f'd3first_{door}_h1000_1.state'], (family, harvested)
        # Curriculum: a track explored from the door in each route's namespace.
        tracks = tmp_path / 'tracks' / family
        for namespace in ('d3first_', 'hundred_'):
            track = tracks / f'{namespace}{door}_0'
            track.mkdir(parents=True)
            (track / 'trajectory.json').write_text(json.dumps({'success': True, 'start_state': f'{namespace}{door}_0'}))
            (track / '0000.state').write_bytes(b'')
        kept = inputs.seed_tracks(config, str(tracks), str(states))
        assert all(start.startswith('d3first_') for start in kept.values()), (family, kept)
        declared = any(fnmatch.fnmatchcase(f'd3first_{door}_0', glob) for glob in inputs.untracked(config))
        assert (f'd3first_{door}_0' in kept.values()) == (not declared), (family, kept)
    # File for file: every d3first task and every base task, with the hundred states present and absent.
    assert _native.routes() == ['d2first', 'd3first', 'hundred', 'clips-gauntlet']

    def names(config, folder):
        return [Path(p).name for p in config.resolve_start_states(str(folder))]

    route_tasks = [load_specialist(str(ROOT / 'specialists' / 'd3first' / f'{family}.yaml')) for family in GENERATION]
    base_tasks = [load_specialist(name) for name in SpecialistConfig.names()]
    assert len(base_tasks) >= len(GENERATION)
    for config in route_tasks + base_tasks:
        with_them, without = names(config, states), names(config, absent)
        assert with_them == without and not any(name.startswith('hundred_') for name in with_them), config.name
    # The base tasks draw the bare names and d3first's, as they did before the 100% route had states.
    bare = names(load_specialist('darknut'), states)
    assert any(name.startswith('d3first_') for name in bare) and any(name[0].isdigit() for name in bare)
    # A task that names the 100% route draws its states, and only its.
    own = names(load_specialist('darknut').replace(state_routes=['hundred']), states)
    assert own and all(name.startswith('hundred_') for name in own)


def test_no_arrival_table_no_training(tmp_path, monkeypatch):
    """A task that draws a route's own states trains only once that namespace's arrival table exists
    (`inputs.check_route_tables`, the first table check of `check_task`): without `hundred`'s a task naming it is refused
    whatever shares it draws, and without its reset rule too; no task of the bare names or `d3first` is stopped."""
    require_rom()
    states = tmp_path / 'states'
    states.mkdir()
    for path in REPO_STATES_DIR.glob('d3first_5_*.state'):
        os.symlink(path, states / f"hundred_{path.name[len('d3first_'):]}")
    shipped = chain_hp.table_path
    inputs.check_route_tables(load_specialist('darknut').replace(state_routes=['hundred']), str(states))
    monkeypatch.setattr(chain_hp, 'table_path',
                        lambda namespace: tmp_path / 'chain_hp.hundred.json' if namespace == 'hundred' else shipped(namespace))
    named = load_specialist('darknut').replace(state_routes=['hundred'])
    assert named.resolve_start_states(str(states))
    refusal = r"namespace 'hundred' and .*chain_hp\.hundred\.json is not there: no arrival table, no training"
    with pytest.raises(MissingInput, match=refusal):
        inputs.check_route_tables(named, str(states))
    for config in (load_specialist('darknut'), load_specialist(str(ROOT / 'specialists' / 'd3first' / 'darknut.yaml'))):
        assert inputs.check_route_tables(config, str(REPO_STATES_DIR)) is None
    # Pinned to one start, too, by the state's name or the task's.
    d3first = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'darknut.yaml'))
    for config, start in ((d3first, 'hundred_3_59n_0'), (d3first, str(states / 'hundred_3_59n_0.state')), (named, 'start')):
        with pytest.raises(MissingInput, match=refusal):
            inputs.check_route_tables(config, str(states), start)
    assert inputs.check_route_tables(d3first, str(states), 'd3first_3_59n_0') is None
    # The table alone is not enough.
    (tmp_path / 'chain_hp.hundred.json').write_text('{}')
    with pytest.raises(MissingInput, match='entry_rule.hundred.json is not there: no reset rule, no training'):
        inputs.check_route_tables(named, str(states))
    (tmp_path / 'chain_hp.hundred.json').unlink()
    with pytest.raises(MissingInput, match=refusal):
        train.main(['--specialist', str(ROOT / 'specialists' / 'd3first' / 'darknut.yaml'), '--iterations', '1',
                    '--parallel', '1', '--no-curriculum', '--no-task-demos', '--models-dir', str(tmp_path), '--device', 'cpu',
                    '--start-state', 'hundred_3_59n_0'])
    # The lab's launchers: the route's own task, and any%'s sent to the route's states.
    from triforce.lab.collect import parse_families    # pylint: disable=import-outside-toplevel
    for state_route in (None, 'hundred'):
        with pytest.raises(SystemExit, match=refusal):
            parse_families(['darknut@hundred'], 1, state_route=state_route, curriculum=False, states_dir=REPO_STATES_DIR)
    # It is one of the checks every training makes before it starts.
    order = []
    for name in ('check_start_states', 'check_pending_walk', 'check_harvested', 'check_route_tables',
                 'check_arrival_table', 'check_pending_refit', 'check_unfitted_hearts'):
        monkeypatch.setattr(inputs, name, lambda *args, _name=name, **kwargs: order.append(_name) or {})
    inputs.check_task(named, str(states))
    assert order.index('check_route_tables') < order.index('check_arrival_table')


def test_a_d3first_chain_takes_the_route_tasks_observation_switches_and_nothing_else():
    """`SpecialistConfig.for_chain` (`GameData::chain_specialist`): the family's own task with the route task's `obs`
    block (`CHAIN_FROM_ROUTE_TASK`); items, rewards and every other rule stay the bare task's."""
    require_rom()
    for family in GENERATION:
        chained = json.loads(SpecialistConfig.for_chain(family, 'd3first').to_json())
        bare = json.loads(load_specialist(family).to_json())
        routed = load_specialist(str(ROOT / 'specialists' / 'd3first' / f'{family}.yaml'))
        assert chained['obs'] == json.loads(routed.to_json())['obs'], family
        assert {k: v for k, v in chained.items() if k != 'obs'} == {k: v for k, v in bare.items() if k != 'obs'}
    darknut = SpecialistConfig.for_chain('darknut', 'd3first')
    assert darknut.obs.threat and darknut.obs.chase
    assert darknut.items.bomb_catch == 0 and darknut.reward.aimless_penalty == 0    # the bare task's rules


def _reader(tokens):
    from triforce import nets
    from .networks import native_spec
    small = {'d_model': 32, 'layers': 1, 'link_out': 32, 'hidden_dim': 32, 'depth': 1, 'hit_dim': 32, 'hit_depth': 1}
    return nets.create('hitnet', native_spec(), tokens=tokens, feed=True, **small)


def test_a_chain_refuses_a_network_that_reads_a_block_its_switch_leaves_zero(tmp_path):
    """A `hitnet` reading `entity_threat` / `chase` is refused where the config it is chained with has the switch
    off (every `d2first` chain today), naming the family and the switch; on `d3first` (the generation's tasks) it
    plays; a network without those groups plays anywhere."""
    require_rom()
    reader = _reader(['type', 'features', 'rel', 'threat', 'chase'])
    assert switched_reads(reader) == {'entity_threat': 'threat', 'entity_chase': 'chase', 'chase': 'chase'}
    with pytest.raises(RunnerError) as refused:
        Policies(tmp_path, networks={'darknut': reader}, names=['darknut'], route='d2first')
    message = str(refused.value)
    assert "family darknut's network reads" in message and 'obs.chase and obs.threat are off' in message
    assert 'specialists/darknut.yaml (route d2first has no task of its own for it)' in message
    assert Policies(tmp_path, networks={'darknut': reader}, names=['darknut'], route='d3first').names
    threat_only = _reader(['type', 'features', 'rel', 'threat'])
    threat_on = load_specialist('darknut').replace(obs={'objective': True, 'target': True, 'threat': True})
    with pytest.raises(RunnerError, match=r"reads entity_threat \(obs\.threat\), but obs\.threat is off"):
        Policies(tmp_path, networks={'darknut': threat_only}, names=['darknut'], route='d2first')
    assert Policies(tmp_path, networks={'darknut': threat_only}, specialist_configs={'darknut': threat_on},
                    names=['darknut'], route='d2first').names == ['darknut']
    plain = _reader(['type', 'features', 'rel', 'contact'])
    assert switched_reads(plain) == {}
    assert Policies(tmp_path, networks={'darknut': plain}, names=['darknut'], route='d2first').names == ['darknut']


def test_a_network_reading_the_always_filled_blocks_plays_on_any_chain(tmp_path):
    """Schema 11 (docs/observation-2.0.2.0.md): `entity_shooter` and `entity_wizzrobe` have no switch, every task
    fills them, so a teacher reading them is chained on any route, `d2first`'s bare tasks included; the guard refuses
    only a switched block read and left off."""
    require_rom()
    teacher = _reader(['type', 'features', 'rel', 'contact', 'shooter', 'wizzrobe'])
    assert switched_reads(teacher) == {}
    assert Policies(tmp_path, networks={'zol': teacher}, names=['zol'], route='d2first').names == ['zol']
    for trained in (False, True):
        config = SpecialistConfig.for_chain('zol', 'd3first', trained=trained)
        check_inputs('zol@d3first', switched_reads(teacher), config, 'd3first')     # no raise


# `env::config::TRAINED_FROM_ROUTE_TASK`: the keys a slot whose network trained on the route's task takes from it.
TRAINED_KEYS = ('obs', 'items', 'clips', 'reward', 'max_steps', 'no_progress_steps', 'one_room')


def test_a_slot_trained_on_the_route_task_takes_every_rule_the_chain_reads_from_it():
    """`for_chain(..., trained=True)`: the route task's `TRAINED_KEYS` over the family's own task, nothing else
    (`rooms`, `endings`, `start_states`... stay the bare task's: no chain reads them for play)."""
    require_rom()
    for family in GENERATION:
        trained = json.loads(SpecialistConfig.for_chain(family, 'd3first', trained=True).to_json())
        bare = json.loads(load_specialist(family).to_json())
        routed = json.loads(load_specialist(str(ROOT / 'specialists' / 'd3first' / f'{family}.yaml')).to_json())
        assert {k: trained[k] for k in TRAINED_KEYS} == {k: routed[k] for k in TRAINED_KEYS}, family
        assert ({k: v for k, v in trained.items() if k not in TRAINED_KEYS}
                == {k: v for k, v in bare.items() if k not in TRAINED_KEYS}), family
    darknut = SpecialistConfig.for_chain('darknut', 'd3first', trained=True)
    assert darknut.items.bomb_catch == 2 and darknut.reward.aimless_penalty == 0.002
    assert SpecialistConfig.for_chain('wallmaster', 'd3first', trained=True).items.candle
    # d2first has no tasks of its own: a trained slot there would get the bare task (and the guard refuses it).
    bare_darknut = load_specialist('darknut').to_json()
    assert SpecialistConfig.for_chain('darknut', 'd2first', trained=True).to_json() == bare_darknut


def test_each_slot_plays_with_the_rules_its_network_trained_under(tmp_path):
    """Round 40 (the lead): per slot, by the network in it. A generation network (it reads the switched blocks) plays
    the route task's masks; today's network in the other slot of the same family keeps the bare masks."""
    require_rom()
    reader = _reader(['type', 'features', 'rel', 'threat', 'chase'])
    policies = Policies(tmp_path, networks={'darknut': scripted('WAIT 8'), 'darknut@d3first': reader,
                                            'wallmaster': reader}, names=['darknut', 'wallmaster'], route='d3first')
    configs = dict(zip(policies.names, policies.configs))
    assert configs['darknut@d3first'].items.bomb_catch == 2 and configs['darknut'].items.bomb_catch == 0
    assert configs['darknut'].obs.threat and configs['darknut'].reward.aimless_penalty == 0   # obs only
    assert configs['wallmaster'].items.candle
    today = Policies(tmp_path, networks={'wallmaster': scripted('WAIT 8')}, names=['wallmaster'], route='d3first')
    assert not today.configs[0].items.candle


def test_a_warm_start_names_a_checkpoint_or_a_family_with_one(tmp_path):
    (tmp_path / 'empty-run').mkdir()
    with pytest.raises(MissingInput, match='a directory without ckpt.pt'):
        train.resolve_warm_start(str(tmp_path / 'empty-run'), tmp_path)
    with pytest.raises(MissingInput, match='no checkpoint file or run dir there, and no family of that name'):
        train.resolve_warm_start(str(tmp_path / 'models' / 'zol' / 'r34d3-zol-s34'), tmp_path)
    with pytest.raises(MissingInput, match='no checkpoint file or run dir there'):
        train.resolve_warm_start('zoll', tmp_path)
    with pytest.raises(MissingInput, match="No promoted model for specialist 'zol'"):
        train.resolve_warm_start('zol', tmp_path)
    saved = registry.save_checkpoint('zol', 'r1', scripted('WAIT 8'), root=tmp_path)
    assert train.resolve_warm_start(str(saved.parent), tmp_path) == saved.parent


def test_train_refuses_a_missing_input_before_it_waits(tmp_path):
    """In the wrapper's dry call (``$TRIFORCE_JOB_ESTIMATE``), so the job never joins the line."""
    result = subprocess.run([sys.executable, '-m', 'triforce.train', '--specialist', 'zol', '--device', 'cpu',
                             '--load', str(tmp_path / 'nowhere'), '--models-dir', str(tmp_path)],
                            capture_output=True, text=True, check=False,
                            env={**os.environ, 'TRIFORCE_JOB_ESTIMATE': str(tmp_path / 'work.json')})
    assert result.returncode == 2 and not (tmp_path / 'work.json').exists()
    assert f"warm start {tmp_path}/nowhere" in result.stderr, result.stderr


def test_a_continuation_of_a_run_without_its_curriculum_record_must_say_what_to_do(zol, tmp_path):
    loaded = tmp_path / 'old'
    loaded.mkdir()
    (loaded / 'curriculum.json').write_text('{}')
    (loaded / 'run.json').write_text(json.dumps({'args': {}}))
    tracks = _tracks(tmp_path / 'tracks', ['d3first_3_7cs_0'])
    out = tmp_path / 'new'
    out.mkdir()
    args = Namespace(no_curriculum=False, curriculum=str(tracks), curriculum_fraction=None, curriculum_threshold=None,
                     curriculum_unrecorded=None)
    with pytest.raises(MissingInput, match='--curriculum-unrecorded resume'):
        train.curriculum_spec(args, zol, out, loaded)
    args.curriculum_unrecorded = 'resume'
    train.curriculum_spec(args, zol, out, loaded)
    assert (out / 'curriculum.json').read_text() == '{}'
    args.curriculum_unrecorded = 'fresh'
    train.curriculum_spec(args, zol, out, loaded)
    assert not (out / 'curriculum.json').exists()


def test_the_lab_refuses_missing_harvested_states(tmp_path):
    from triforce.lab.collect import parse_families  # pylint: disable=import-outside-toplevel
    require_rom()
    # zol@d3first's task plus the one line (round 40: the task extends `_generation.yaml` beside it, so a copy of its
    # text elsewhere no longer loads; the test's task extends it instead, as an experiment's file does).
    task = tmp_path / 'zol.yaml'
    task.write_text(f"extends: {ROOT / 'specialists' / 'd3first' / 'zol.yaml'}\nharvested_fraction: 0.25\n"
                    f"harvested_states: {tmp_path / 'none'}\n")
    with pytest.raises(SystemExit, match='holds none'):
        parse_families([f'zol@d3first={task}'], 1, curriculum=False, states_dir=REPO_STATES_DIR)


def test_a_chain_refuses_a_policy_its_runs_reach_without_a_network():
    require_rom()
    route = Route.load('d3first', start_from='3_7cs_0', stop_step=24, states_dir=REPO_STATES_DIR)
    played = {step['specialist'] for step in route.steps_in_play()}
    assert 'zol' in played and 'ganon' not in played
    check_team(route, SimpleNamespace(names=['zol@d3first'], missing={'ganon': 'no promoted run'}))
    with pytest.raises(RunnerError, match=r"zol \(step \d+: none\)"):
        check_team(route, SimpleNamespace(names=[], missing={'zol': 'none'}))


def test_a_specialist_config_the_runs_never_play_is_refused_unless_meant():
    """An unplayed config is refused; with ``--allow-unplayed`` a whole team's configs are meant (NoPickup: 2.0.4.0's
    team with the split swing off on every family, the segment chains past Dungeon 1)."""
    require_rom()
    route = Route.load('d3first', start_from='3_7cs_0', stop_step=24, states_dir=REPO_STATES_DIR)
    check_configs(route, {'zol': load_specialist('zol')})
    with pytest.raises(RunnerError, match=r"--specialist-config for \['ganon'\].*--allow-unplayed if meant"):
        check_configs(route, {'ganon': load_specialist('ganon')})
    check_configs(route, {'zol': load_specialist('zol'), 'ganon': load_specialist('ganon')}, allow_unplayed=True)


def test_an_override_that_drops_a_hit_head_must_be_declared(tmp_path):
    team = tmp_path / 'models'
    with_head = registry.checkpoint_path('zol', 'head', team)
    with_head.parent.mkdir(parents=True)
    torch.save({'specialist': 'zol', 'state_dict': {'hit.hit_head.weight': torch.zeros(1)}}, with_head)
    (team / 'zol' / 'promoted').write_text('head\n')
    bare = registry.save_checkpoint('zol', 'bare', scripted('WAIT 8'), root=tmp_path / 'other')
    with pytest.raises(RunnerError, match='has no hit head and replaces zol .*declare it with --headless zol'):
        Policies(team, {'zol': str(bare)}, names=['zol'])
    assert Policies(team, {'zol': str(bare)}, names=['zol'], headless=['zol']).names == ['zol']
    (team / 'zol' / 'promoted').write_text('bare\n')
    registry.save_checkpoint('zol', 'bare', scripted('WAIT 8'), root=team)
    with pytest.raises(RunnerError, match='replaces no network with a hit head'):
        Policies(team, {'zol': str(bare)}, names=['zol'], headless=['zol'])
    with pytest.raises(RunnerError, match="--headless \\['goriya'\\]: no --checkpoint"):
        Policies(team, {'zol': str(bare)}, names=['zol'], headless=['goriya'])


def _git(root: Path, *args):
    subprocess.run(['git', '-C', str(root), *args], check=True, capture_output=True)


def test_a_module_not_built_from_the_sources_is_refused(tmp_path):
    root = tmp_path / 'checkout'
    (root / 'crates' / 'a' / 'src').mkdir(parents=True)
    (root / 'triforce').mkdir()
    (root / 'crates' / 'a' / 'src' / 'lib.rs').write_text('fn a() {}\n')
    (root / 'Cargo.toml').write_text('[workspace]\n')
    _git(root, 'init', '-q')
    _git(root, 'add', '.')
    _git(root, '-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-qm', 'one')
    assert 'no built module' in build.problem(root)
    (root / 'triforce' / '_native.abi3.so').write_bytes(b'one')
    assert 'was not built by `triforce job build`' in build.problem(root)
    assert build.write_stamp(root) == 0 and build.problem(root) is None
    (root / 'triforce' / '_native.abi3.so').write_bytes(b'rebuilt by uv run')     # the same sources: no problem
    assert build.problem(root) is None
    (root / 'crates' / 'a' / 'src' / 'lib.rs').write_text('fn a() { 1; }\n')
    assert 'changed since the module was built' in build.problem(root)
    build.write_stamp(root)
    (root / 'crates' / 'a' / 'src' / 'new.rs').write_text('fn b() {}\n')          # an untracked source counts too
    assert 'changed since' in build.problem(root)


def test_the_video_module_is_built_after_the_native_one_and_stamped_apart(tmp_path):
    """Dec 4: main's venv never had trivideo and zelda-map drew no rooms; a build makes and stamps both."""
    root = tmp_path / 'checkout'
    (root / 'video' / 'crates' / 'r' / 'src').mkdir(parents=True)
    (root / 'video' / 'py' / 'trivideo').mkdir(parents=True)
    (root / 'triforce').mkdir()
    (root / 'video' / 'crates' / 'r' / 'src' / 'lib.rs').write_text('fn r() {}\n')
    (root / 'video' / 'py' / 'pyproject.toml').write_text('[project]\n')
    _git(root, 'init', '-q')
    _git(root, 'add', '.')
    _git(root, '-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-qm', 'one')
    steps = job.build_steps(root, ['--profile', 'dev'])
    assert [step.name for step in steps] == ['build', 'stamp', 'build video', 'stamp video']
    assert steps[0].command[-2:] == ['--profile', 'dev'] and steps[2].command[-1] == '--release'
    assert steps[2].cwd == root / 'video' / 'py'
    assert [step.name for step in job.build_steps(root, [], video=False)] == ['build', 'stamp']    # an older tree
    assert 'no built module' in build.problem(root, build.VIDEO)
    (root / 'video' / 'py' / 'trivideo' / '_video.abi3.so').write_bytes(b'one')
    assert 'was not built by `triforce job build`' in build.problem(root, build.VIDEO)
    assert steps[3].command() == 0 and build.problem(root, build.VIDEO) is None
    assert 'no built module' in build.problem(root)                                   # the native one is its own
    (root / 'video' / 'crates' / 'r' / 'src' / 'lib.rs').write_text('fn r() { 1; }\n')
    assert 'changed since the module was built' in build.problem(root, build.VIDEO)


def test_a_build_also_builds_tf_when_the_tree_has_it(tmp_path):
    """Dec 7: main's tf was older than its sources and the C proof's test failed; a build makes tf too (release,
    with the Zelda core), after the modules, in a tree that has crates/tools."""
    root = tmp_path / 'checkout'
    (root / 'crates' / 'tools').mkdir(parents=True)
    assert [step.name for step in job.build_steps(root, [], video=False)] == ['build', 'stamp']    # no tools crate
    (root / 'crates' / 'tools' / 'Cargo.toml').write_text('[package]\n')
    steps = job.build_steps(root, ['--profile', 'dev'], video=False)
    assert [step.name for step in steps] == ['build', 'stamp', 'build tf']
    assert steps[2].command == ['cargo', 'build', '--release', '-p', 'triforce-tools', '--features', 'zelda/zcore']
    assert steps[2].cwd == root and '--profile' not in steps[2].command                     # extra: the first only
    assert [step.name for step in job.build_steps(root, [], video=False, tf=False)] == ['build', 'stamp']


def test_a_stale_module_stops_a_tool_before_it_waits():
    result = subprocess.run([sys.executable, '-c', 'from triforce import jobs, build; '
                             'build.problem = lambda: "the crates changed"; jobs.announce("train")'],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 2 and 'rebuild with `triforce job build' in result.stderr, result.stderr


def test_the_test_suites_play_the_stores_current_team(tmp_path, monkeypatch):
    monkeypatch.delenv('TRIFORCE_MODELS_DIR', raising=False)
    monkeypatch.delenv('TRIFORCE_TEAM', raising=False)
    shared = tmp_path / 'shared'
    monkeypatch.setenv('TRIFORCE_SHARED', str(shared))
    root = tmp_path / 'checkout'
    (root / 'models').mkdir(parents=True)          # a checkout's own folder is never the suites' team
    with pytest.raises(job.JobError, match="play the store's current team and there is none"):
        job.test_steps(root, ['python'], [])
    (shared / 'teams').mkdir(parents=True)
    (shared / 'store.db').write_bytes(b'')
    (shared / 'teams' / 'current').write_text('2.0.0.15\n')
    (step,) = job.test_steps(root, ['python'], [])
    assert step.env['TRIFORCE_TEAM'] == '2.0.0.15' and 'TRIFORCE_MODELS_DIR' not in step.env
    monkeypatch.setenv('TRIFORCE_TEAM', '2.0.0.14')      # the caller's team is kept
    (step,) = job.test_steps(root, ['python'], [])
    assert 'TRIFORCE_TEAM' not in step.env


def test_a_missing_demonstration_file_is_refused(tmp_path):
    result = subprocess.run([sys.executable, '-m', 'triforce.train', '--specialist', 'ow-start', '--device', 'cpu',
                             '--start-state', 'start', '--demos', str(tmp_path / 'gone.npz'),
                             '--models-dir', str(tmp_path)], capture_output=True, text=True, check=False,
                            env={**os.environ, 'TRIFORCE_JOB_ESTIMATE': str(tmp_path / 'work.json')})
    assert result.returncode == 2 and f"--demos {tmp_path}/gone.npz: no such file" in result.stderr, result.stderr


def test_a_task_that_starts_from_doors_waiting_for_the_walk_is_refused(tmp_path, monkeypatch):
    """2.0.3.0 (`inputs.check_pending_walk`, in `check_task`): a task whose seed states include doors that wait for
    their route's next walk (`entry_states.pending_walk`: a route changed after its walk) is refused with their names,
    unless `$TRIFORCE_ALLOW_PENDING_WALK` is set; a task of doors the walk made as the route stands is not. Since
    Stage78's walk of Dungeon 9 no `d3first` door waits: a copy of the states plays one, 9:0x16 from W recorded at
    another step (walked on the route before a change) and from S (a door the route lost)."""
    require_rom()
    # `arrivals_from: null`: nothing here is about the generation's hearts and bombs table (check_arrival_table)
    patra = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'patra.yaml')).replace(arrivals_from=None)
    darknut = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'darknut.yaml')).replace(arrivals_from=None)
    monkeypatch.setenv(inputs.ALLOW_PENDING_WALK, '0')
    assert inputs.check_pending_walk(patra, str(REPO_STATES_DIR)) == {}
    states = tmp_path / 'states'
    shutil.copytree(REPO_STATES_DIR, states, symlinks=True)
    record = json.loads((states / 'd3first_walk.json').read_text(encoding='utf-8'))
    record['doors']['d3first_9_16s_0.state'] = dict(record['doors']['d3first_9_16w_0.state'])
    record['doors']['d3first_9_16w_0.state']['route_step'] += 6
    (states / 'd3first_walk.json').write_text(json.dumps(record), encoding='utf-8')
    shutil.copyfile(states / 'd3first_9_16w_0.state', states / 'd3first_9_16s_0.state')
    monkeypatch.setenv(inputs.ALLOW_PENDING_WALK, '1')
    assert inputs.check_pending_walk(patra, str(states)) == {'d3first_9_16w_0': 'rebuild',
                                                             'd3first_9_16s_0': 'retired'}
    for value in ('0', ''):
        monkeypatch.setenv(inputs.ALLOW_PENDING_WALK, value)
        with pytest.raises(MissingInput, match=r'2 of its start states wait.*d3first_9_16s_0 \(retired\)'):
            inputs.check_task(patra, str(states))
    monkeypatch.delenv(inputs.ALLOW_PENDING_WALK)
    with pytest.raises(MissingInput, match='TRIFORCE_ALLOW_PENDING_WALK'):
        inputs.check_pending_walk(patra, str(states))
    assert inputs.check_pending_walk(darknut, str(states)) == {}


def test_a_training_draws_only_the_tracks_of_its_seeds(tmp_path, monkeypatch):
    """2.0.3.0 (the owner, Dec 4: "tracks that are no seed of the task are filtered out"; `inputs.seed_tracks`, as the
    native `Curriculum::of_seeds` keeps them): a family's folder holding, beside its seeds' tracks, another route's
    track of the same room, a retired door's (`d3first_9_27w`: the ring stretch's Patra) and a changed door's that is
    no seed of the task (`d3first_0_38w_v2`, waiting for the walk) trains on its seeds' tracks alone: nothing to
    refuse (before, `check_pending_tracks` refused the folder, the native curriculum drawing every track of it). A
    folder of no seed's track is refused as one of no track."""
    require_rom()
    # `arrivals_from: null`: the generation's draw from a named model's table is refused until its refit
    # (check_arrival_table)
    darknut = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'darknut.yaml')).replace(arrivals_from=None)
    seeds = sorted(Path(p).stem for p in darknut.resolve_start_states(str(REPO_STATES_DIR)))
    folder = _tracks(tmp_path / 'tracks', [*seeds, '9_27w_0', 'd3first_9_27w_0', 'd3first_0_38w_v2_0'])
    assert len(track_starts(folder)) == len(seeds) + 3
    assert sorted(inputs.seed_tracks(darknut, folder, REPO_STATES_DIR).values()) == seeds
    monkeypatch.setenv(inputs.ALLOW_PENDING_WALK, '0')
    check_task(darknut, REPO_STATES_DIR, folder)
    assert check_curriculum(darknut, folder, REPO_STATES_DIR) == inputs.seed_tracks(darknut, folder, REPO_STATES_DIR)
    foreign = _tracks(tmp_path / 'foreign', ['9_27w_0', 'd3first_9_27w_0'])
    with pytest.raises(MissingInput, match='holds no track .* of its seed states'):
        check_curriculum(darknut, foreign, REPO_STATES_DIR)
    # A seed the task declares untracked (goriya's staged-kill track of 7x49 from S) is left out too.
    declared = darknut.replace(curriculum={**darknut.to_dict()['curriculum'], 'untracked': [seeds[0]]})
    assert seeds[0] not in inputs.seed_tracks(declared, folder, REPO_STATES_DIR).values()


def test_a_task_that_prices_hearts_from_rows_waiting_for_their_refit_is_refused(tmp_path, monkeypatch):
    """2.0.3.0 (the review of route65; `inputs.check_pending_refit`, in `check_task`): a heart-value table realigned
    onto a changed route, not refitted (`pending_refit.from_step`, as `heart_value.d3first.json` was at 229 until
    Stage78 took those rows' curves out): a task with a `reward.heart_value` term whose seeds (so its drawn tracks'
    seeds, `inputs.seed_tracks`) sit at or after that step is refused naming them, unless
    `$TRIFORCE_ALLOW_PENDING_REFIT` is set; one before it, or one that prices no hearts, is not.  The checked-in table
    (refitted from 229 by D9x86) refuses nothing."""
    require_rom()
    patra = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'patra.yaml'))
    darknut = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'darknut.yaml'))
    ganon = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'ganon.yaml'))
    for value in ('0', ''):
        monkeypatch.setenv(inputs.ALLOW_PENDING_REFIT, value)
        assert inputs.check_pending_refit(patra, REPO_STATES_DIR) == {}
    table = json.loads((ROOT / 'triforce' / 'heart_value.d3first.json').read_text(encoding='utf-8'))
    table['pending_refit'] = {'from_step': 229, 'why': 'realigned, not refitted'}
    (tmp_path / 'heart_value.d3first.json').write_text(json.dumps(table), encoding='utf-8')
    monkeypatch.setattr('triforce.heart_value.TABLE_PATH', str(tmp_path / 'heart_value.json'))
    monkeypatch.setenv(inputs.ALLOW_PENDING_REFIT, '1')
    late = inputs.check_pending_refit(patra, REPO_STATES_DIR)
    assert late and min(late.values()) >= 229 and 'd3first_9_16w_0' in late
    for value in ('0', ''):
        monkeypatch.setenv(inputs.ALLOW_PENDING_REFIT, value)
        with pytest.raises(MissingInput, match=r"waits for its refit .* d3first_9_16w_0 \(step 245\).*"
                                               r"TRIFORCE_ALLOW_PENDING_REFIT"):
            inputs.check_pending_refit(patra, REPO_STATES_DIR)
    assert inputs.check_pending_refit(darknut, REPO_STATES_DIR) == {}
    # A task that prices no hearts, its seeds in Level 9 (since 2.0.5.0 the overworld families price hearts).
    assert ganon.to_dict()['reward']['heart_value']['potential'] == 0
    assert inputs.check_pending_refit(ganon, REPO_STATES_DIR) == {}
    seeds = sorted(Path(p).stem for p in darknut.resolve_start_states(str(REPO_STATES_DIR)))
    tracks = _tracks(tmp_path / 'tracks', [*seeds, 'd3first_9_16w_0'])
    # A late track in the folder that is no seed of the task is not drawn (Dec 4): nothing to price from it.
    assert 'd3first_9_16w_0' not in inputs.seed_tracks(darknut, tracks, REPO_STATES_DIR).values()


def test_a_task_on_unfitted_heart_rows_is_refused_or_stated(tmp_path, monkeypatch):
    """FableData82 P2 (`inputs.check_unfitted_hearts`, in `check_task` and `lab.train`): a table that leaves its rows
    from a step on without curves (`unfitted`; the checked-in d3first table did from 229, the owner's stage-1 ruling of
    Dec 5, until D9x86's refit). A task that prices hearts with seeds there is refused naming them and the table's
    why, unless `$TRIFORCE_ALLOW_UNFITTED_HEARTS` is set; then the seeds are stated in one line. One before the step
    is neither, and the checked-in table, fitted throughout, refuses nothing."""
    require_rom()
    patra = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'patra.yaml'))
    darknut = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'darknut.yaml'))
    table = json.loads((ROOT / 'triforce' / 'heart_value.d3first.json').read_text(encoding='utf-8'))
    assert 'unfitted' not in table
    monkeypatch.setenv(inputs.ALLOW_UNFITTED_HEARTS, '0')
    assert inputs.check_unfitted_hearts(patra, REPO_STATES_DIR) == {}
    from triforce import heart_value                             # pylint: disable=import-outside-toplevel
    table = heart_value.unfit_table(table, 229, 'no chain of the route yet')
    (tmp_path / 'heart_value.d3first.json').write_text(json.dumps(table), encoding='utf-8')
    monkeypatch.setattr('triforce.heart_value.TABLE_PATH', str(tmp_path / 'heart_value.json'))
    for value in ('0', ''):
        monkeypatch.setenv(inputs.ALLOW_UNFITTED_HEARTS, value)
        with pytest.raises(MissingInput, match=r"unfitted .*d3first_9_16w_0 \(step 245\).*TRIFORCE_ALLOW_UNFITTED"):
            inputs.check_unfitted_hearts(patra, REPO_STATES_DIR)
        assert inputs.check_unfitted_hearts(darknut, REPO_STATES_DIR) == {}
    monkeypatch.setenv(inputs.ALLOW_UNFITTED_HEARTS, '1')
    lines = []
    late = inputs.check_unfitted_hearts(patra, REPO_STATES_DIR, log=lines.append)
    assert 'd3first_9_16w_0' in late and len(lines) == 1 and table['unfitted']['why'] in lines[0]


def test_a_task_with_no_fitted_door_in_its_rooms_is_refused(tmp_path, monkeypatch):
    """FableData82 P3: the env refuses a task drawing from the arrivals table when no door of its rooms holds enough
    arrivals (`GameData::check_chain_hp`, "one of its rooms"); `check_arrival_table` refuses it before the job waits,
    though every seed door's fallback is declared (here the table's own `unfitted`)."""
    darknut = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'darknut.yaml'))
    from triforce import chain_hp                                # pylint: disable=import-outside-toplevel
    table = json.loads(Path(chain_hp.table_path('d3first')).read_text(encoding='utf-8'))
    rooms = {(3, 0x5b), (3, 0x59), (3, 0x69), (3, 0x5c), (5, 0x64), (5, 0x06), (5, 0x05), (5, 0x37), (8, 0x5e),
             (8, 0x4e), (8, 0x3e), (8, 0x3f)}
    unfitted = table['provenance']['mapping'].setdefault('unfitted', {})
    for name, door in table['doors'].items():
        if (int(name.split('_')[0]), int(name.split('_')[1][:2], 16)) in rooms:
            door['hearts'] = []
            unfitted[name] = 'none here'
    path = tmp_path / 'chain_hp.d3first.json'
    path.write_text(json.dumps(table), encoding='utf-8')
    monkeypatch.setattr(chain_hp, 'table_path', lambda ns: str(path))
    with pytest.raises(MissingInput, match="in any of the task's rooms"):
        inputs.check_arrival_table(darknut, REPO_STATES_DIR)
