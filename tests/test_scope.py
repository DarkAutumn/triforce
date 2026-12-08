"""Scope88: an override that plays no step of a chain is refused before anything plays (``runner.check_scope``,
``eval_batch.check_chain_scopes``) and flagged after the fact (``run_stats``' ``network-no-decisions``).  D9x86's chain
from ``9_76s_0`` named ``+patra@d3first=gen3-patra/c1`` alone, and every patra room past d3first's
``own_models_until`` (step 192) was played by the base team's ``patra@d3first:late``: the arm was the baseline."""

import argparse

import pytest

from triforce import _native, eval_batch, registry, run_stats, store
from triforce.cli import add_eval_chain_arguments
from triforce.runner import Route, RunnerError, check_scope, scope_problems

from .conftest import require_state

PATRA, LATE = 'patra@d3first', 'patra@d3first:late'
WALL, WALL_ROOM = 'wallmaster@d3first', 'wallmaster@d3first[7x0d]'
BASE = {key: {'run': f"{key.split('@')[0]}/base", 'sha1': 'x', 'act': 'sample'}
        for key in ('patra', PATRA, LATE, 'zol', 'zol@d3first', 'zol@d3first:late', WALL, f'{WALL}:late',
                    *store.group_slots('others'))}


def team(*overrides: tuple, slots: dict = BASE) -> dict:
    """An effective team (``store.effective_team``'s fields the check reads) of ``BASE`` with ``overrides``
    (``(slot or @GROUP, run)``, in order); no store."""
    slots = {key: dict(slot) for key, slot in slots.items()}
    changed = {}
    for key, run in overrides:
        keys = store.group_slots(key[1:]) if key.startswith('@') else [key]
        for each in keys:
            slots[each] = {'run': run, 'sha1': 'y', 'act': 'sample'}
            changed[each] = run
    name = 't' + ''.join(f'+{key}={run}' for key, run in overrides)
    return {'name': name, 'slots': slots, 'overrides': changed,
            'groups': {key[1:]: run for key, run in overrides if key.startswith('@')}}


def from_9_76s():
    return Route.load('d3first', start_from=str(require_state('d3first_9_76s_0')))


def test_the_d9x86_chain_is_refused_and_named_late_too_it_plays():
    route = from_9_76s()
    assert route.start_step > registry.own_models_until('d3first')
    with pytest.raises(RunnerError) as refused:
        check_scope(route, team=team((PATRA, 'patra/c1')))
    text = str(refused.value)
    assert text.startswith(f"--team +{PATRA}=patra/c1: slot {PATRA} plays no step of this chain (route d3first steps "
                           f"238..")
    assert "it plays patra's steps before step 192 (own_models_until) only" in text
    assert f"{LATE} (the base team's patra/base) on steps 245, 251, 262, 272 plays patra's steps instead" in text
    assert f"name that slot too (+{LATE}=RUN), or put one run in every slot of the family with its group " \
           "(+@others=FAMILY/RUN)" in text
    # The flag allows a family the chain never plays, never a family played by another slot.
    with pytest.raises(RunnerError, match='plays no step'):
        check_scope(route, team=team((PATRA, 'patra/c1')), allow_unplayed=True)
    check_scope(route, team=team((PATRA, 'patra/c1'), (LATE, 'patra/c1')))
    check_scope(route, team=team((LATE, 'patra/c1')))


def test_an_early_override_on_an_early_segment_plays():
    early = Route.load('d3first', stop_step=10)
    check_scope(early, team=team(('zol@d3first', 'zol/x')))
    # A family the segment never plays: a mistake unless meant (a whole team for a segment).
    with pytest.raises(RunnerError, match=r"--team \+patra@d3first=patra/x: patra plays no step of this chain "
                                          r"\(route d3first steps 0\.\.9\).*--allow-unplayed"):
        check_scope(early, team=team(('zol@d3first', 'zol/x'), (PATRA, 'patra/x')))
    check_scope(early, team=team(('zol@d3first', 'zol/x'), (PATRA, 'patra/x')), allow_unplayed=True)


def test_a_group_override_plays_where_one_of_its_slots_does():
    check_scope(from_9_76s(), team=team(('@others', 'others/c')))
    with pytest.raises(RunnerError, match=r"--team \+@others=others/c: no slot of group others plays a step"):
        check_scope(Route.load('d3first', stop_step=10), team=team(('@others', 'others/c')))


def test_room_slots():
    """A room slot plays its room alone: on a segment without it while its family's part plays there, refused naming
    the part; on its room's segment it plays; there the part plays nothing, but the room slot is the spec's own."""
    room_team = team((WALL_ROOM, 'wallmaster/b'))
    at_1x45 = Route.load('d3first', start_from=str(require_state('d3first_1_45w_0')), stop_step=77)
    with pytest.raises(RunnerError, match=rf"slot {WALL_ROOM.replace('[', r'\[').replace(']', r'\]')} plays no step "
                                          rf".*it plays room 7x0d alone\): {WALL} \(the base team's wallmaster/base\) "
                                          r"on step 76 plays"):
        check_scope(at_1x45, team=room_team)
    at_7x0d = Route.load('d3first', start_from=str(require_state('d3first_7_0dw_0')), stop_step=174)
    check_scope(at_7x0d, team=room_team)
    check_scope(at_7x0d, team=team((WALL_ROOM, 'wallmaster/b'), (WALL, 'wallmaster/d')))
    # The part alone where the team plays the room by a room slot: the room slot plays instead.
    with_room = {**BASE, WALL_ROOM: {'run': 'wallmaster/r', 'sha1': 'x', 'act': 'sample'}}
    with pytest.raises(RunnerError, match=rf"{WALL_ROOM.replace('[', r'\[').replace(']', r'\]')} \(the base team's "
                                          r"wallmaster/r\) on step 173 plays"):
        check_scope(at_7x0d, team=team((WALL, 'wallmaster/d'), slots=with_room))


def test_checkpoint_overrides():
    route = from_9_76s()
    with pytest.raises(RunnerError, match=rf"--checkpoint {PATRA}=/c1: {PATRA} plays no step .* give "
                                          r"--checkpoint patra=PATH"):
        check_scope(route, {PATRA: '/c1'}, team())
    check_scope(route, {'patra': '/c1'}, team())
    written, problems = scope_problems(route, {'patra': '/c1'}, team((LATE, 'patra/x')))
    assert written == [f'--team +{LATE}=patra/x', '--checkpoint patra=/c1'] and problems == []


def test_an_override_beside_another_of_its_family_still_needs_every_player_overridden():
    """``+patra@d3first`` with patra's 9x61 room slot from ``9_76s_0``: the room slot plays 9x61, the base ``:late``
    patra's other rooms; ``patra@d3first`` plays nothing, so the arm is half the baseline: refused."""
    room = 'patra@d3first[9x61]'
    with pytest.raises(RunnerError, match=rf"slot {PATRA} plays no step .*name that slot too \(\+{LATE}=RUN\)"):
        check_scope(from_9_76s(), team=team((PATRA, 'patra/c1'), (room, 'patra/c1')))
    check_scope(from_9_76s(), team=team((PATRA, 'patra/c1'), (room, 'patra/c1'), (LATE, 'patra/c1')))


def test_a_models_folder_names_its_slots_by_its_pointers(tmp_path):
    """No store team: the slots are the folder's pointers (``promoted.<route>``, ``late.<route>``, a room's)."""
    for name in ('promoted', 'promoted.d3first', 'late.d3first'):
        (tmp_path / 'patra').mkdir(exist_ok=True)
        (tmp_path / 'patra' / name).write_text('r\n')
    with pytest.raises(RunnerError, match=rf"{LATE} \(the models folder's\) on steps 245"):
        check_scope(from_9_76s(), {PATRA: '/c1'}, models_dir=tmp_path)
    (tmp_path / 'patra' / 'late.d3first').unlink()          # the bare slot plays past own_models_until
    with pytest.raises(RunnerError, match=r"patra \(the models folder's\) on steps 245"):
        check_scope(from_9_76s(), {PATRA: '/c1'}, models_dir=tmp_path)
    (tmp_path / 'patra' / 'room.d3first.9x61').write_text('r\n')
    with pytest.raises(RunnerError, match=r"patra@d3first\[9x61\] \(the models folder's\) on steps 251, 262"):
        check_scope(from_9_76s(), {PATRA: '/c1'}, models_dir=tmp_path)


def _chain(*args: str) -> eval_batch.Entry:
    parser = argparse.ArgumentParser()
    add_eval_chain_arguments(parser)
    parsed = parser.parse_args(['--route', 'd3first', *args])
    return eval_batch.Entry(' '.join(args), 'chain', [], chain=parsed)


def test_a_batch_checks_each_override_against_all_its_chains(monkeypatch):
    late = _chain('--from', str(require_state('d3first_9_76s_0')))
    early = _chain('--stop-at', 'step:10')
    monkeypatch.setattr(registry, 'team_in_use', lambda root=None: team((LATE, 'patra/x')))
    eval_batch.check_chain_scopes([early, late])            # patra plays in the late segment
    with pytest.raises(eval_batch.BatchError, match='patra plays no step'):
        eval_batch.check_chain_scopes([early])
    eval_batch.check_chain_scopes([_chain('--stop-at', 'step:10', '--allow-unplayed')])
    eval_batch.check_chain_scopes([early], allow_unplayed=True)         # eval-batch --allow-unplayed
    # An early-only arm of a family that also plays late: the arm in the early segment, the baseline in the late one.
    monkeypatch.setattr(registry, 'team_in_use', lambda root=None: team(('zol@d3first', 'zol/x')))
    eval_batch.check_chain_scopes([early, late])
    with pytest.raises(eval_batch.BatchError, match=r"slot zol@d3first plays no step"):
        eval_batch.check_chain_scopes([late])
    # D9x86's spec over d3first's segments: patra@d3first plays in none, its family by :late; no flag lifts it.
    monkeypatch.setattr(registry, 'team_in_use', lambda root=None: team((PATRA, 'patra/x')))
    with pytest.raises(eval_batch.BatchError, match=rf"chain --from .*: --team \+{PATRA}=patra/x: slot {PATRA}"):
        eval_batch.check_chain_scopes([early, late], allow_unplayed=True)
    # The batch's chains skip the check: the batch made it.
    options = eval_batch.Options('b', 1, 1, None, False)
    entry = eval_batch.chain_entry('e', ['--route', 'd3first', '--stop-at', 'step:10'], options)
    assert '--batch-checked' in entry.commands[0] and entry.chain.stop_at == 'step:10'


def test_the_bench_and_a_recording_refuse_a_key_that_names_nothing(tmp_path):
    from triforce.lab import bench, collect  # pylint: disable=import-outside-toplevel
    with pytest.raises(SystemExit, match=rf"--keys/--checkpoint {PATRA}: no entry of the manifest plays it"):
        bench.main(['run', '--checkpoint', f'{PATRA}=/x', '--out', str(tmp_path / 'o.json')])
    with pytest.raises(SystemExit, match=r"teacher\(s\) for patra: no such key among zol"):
        collect.teacher_paths(['zol'], tmp_path, {'patra': '/x'})


def _flags(spec: dict, visits: list, models: list, overrides=(), start='d3first_9_76s_0') -> list:
    """``network-no-decisions`` of 20 runs of ``visits`` ((step, policy)) played by team ``spec``."""
    steps = _native.route_steps('d3first')
    runs = [{'seed': seed, 'result': 'failure', 'reason': 'died', 'frames': 100,
             'rooms': [{'level': steps[i]['level'], 'room': f"0x{steps[i]['room']:02x}", 'in_cave': steps[i]['in_cave'],
                        'step': i, 'specialist': steps[i]['specialist'], 'policy': policy, 'outcome': 'exit-correct',
                        'frames': 10, 'decisions': {'n': 4}} for i, policy in visits]} for seed in range(20)]
    meta = {'provenance': {'route': 'd3first', 'clips': True, 'start_from': start,
                           'team': store.team_record({**spec, 'sha256': 'h'}),
                           'models': [{'name': name, 'run': 'r'} for name in models]},
            'batches': [{'first_seed': 0, 'runs': 20, 'finished': True}]}
    stats = run_stats.chain_stats(runs, meta, steps, registry.own_models_until('d3first'), overrides=list(overrides))
    return [f['text'] for f in stats['flags'] if f['code'] == 'network-no-decisions']


PATRA_STEPS = (245, 251, 262, 272)


def test_the_canary_names_the_slot_that_played_nothing():
    """After the fact: D9x86's records (patra's rooms played by its family's key, the ``:late`` slot past step 192)
    with the team naming ``patra@d3first`` alone raise ``network-no-decisions``; naming ``:late`` too, none."""
    visits = [(i, 'patra') for i in PATRA_STEPS]
    assert _flags(team((PATRA, 'patra/c1')), visits, ['patra']) == [
        f"the team names {PATRA} (patra/c1) for this chain and it made no decision: {LATE} played patra's rooms "
        f"(steps 245-272), so the chain measured the team without the override; name {LATE} too, or the family's "
        "group (+@GROUP=FAMILY/RUN)"]
    assert _flags(team((PATRA, 'patra/c1'), (LATE, 'patra/c1')), visits, ['patra']) == []
    # Beside an override of its 9x61 room slot, the base :late still plays 245 and 272: flagged all the same.
    room = 'patra@d3first[9x61]'
    mixed = [(i, room if i in (251, 262) else 'patra') for i in PATRA_STEPS]
    assert len(_flags(team((PATRA, 'patra/c1'), (room, 'patra/c1')), mixed, ['patra', room])) == 1


def test_a_family_checkpoint_plays_its_part_and_room_slots_without_a_flag():
    """``--checkpoint zol=P`` (``Policies`` loads no ``zol@d3first``): zol's early rooms are recorded under ``zol``,
    the slot that plays them is the part; ``--checkpoint wallmaster=P`` plays the team's 7x0d room slot."""
    zol = [(i, 'zol') for i in (6, 7, 8, 10, 12, 23, 35, 137)]
    assert _flags(team(), zol, ['zol'], ['zol = P'], start=None) == []
    assert len(_flags(team(), zol, ['zol', 'zol@d3first'], start=None)) == 1   # the part loaded and silent: flagged
    with_room = {**BASE, WALL_ROOM: {'run': 'wallmaster/r', 'sha1': 'x', 'act': 'sample'}}
    assert _flags(team(slots=with_room), [(173, 'wallmaster')], ['wallmaster'], ['wallmaster = P'],
                  start='d3first_7_0dw_0') == []


def test_an_empty_span_has_no_slot_flag():
    assert run_stats.slot_flags({'route': 'd3first', 'team_slots': [PATRA]}, [], 192, []) == []
