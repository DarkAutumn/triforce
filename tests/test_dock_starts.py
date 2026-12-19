"""2.0.5.1: the dock starts (``scripts/dock_starts.py``), Link on a dock warp's water spot at moments spread over the
Zora's cycle, built in the emulator from each dock's walked door state filed as a harvested arrival; what they hold
is what the game's RAM says, the native curriculum draws them, and a RECORDER played from them ends the episode as
the task says: `exit-correct` carried, `whirlwind-missed` when the whirlwind goes by."""

import importlib.util
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from triforce import _native, inputs
from triforce.specialist import load_specialist, task_files

from .conftest import REPO_STATES_DIR, require_state

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'dock_starts.py'
DOORS = {0x3f: ('d3first_0_3fn_0', 189), 0x55: ('d3first_0_55n_v2_0', 147)}
SURFACED = {'surfaced-before-shot', 'surfaced-after-shot'}


@pytest.fixture(scope='module')
def builder():
    spec = importlib.util.spec_from_file_location('dock_starts', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _task():
    from triforce.lab.collect import task_yaml  # pylint: disable=import-outside-toplevel
    return load_specialist(task_yaml('ow-zora@d3first'))


def test_the_waits_stand_all_over_the_cycle(builder):
    """A door's waits are every multiple of 4 frames below the span, each once in a round, and a little over one
    cycle of the Zora (asm:Burrower_StateTimes: 32 + 15 + 34 + 16 + 96 frames, 195 mound to mound); the first few
    starts of a door already stand far apart."""
    waits = builder.offsets(builder.SPAN)
    assert sorted(waits) == list(range(0, builder.SPAN, 4)) and builder.SPAN >= builder.CYCLE
    assert builder.CYCLE == 32 + 15 + 34 + 16 + 96 + 2
    first = sorted(waits[:8])
    assert max(b - a for a, b in zip(first, first[1:])) <= 48 and first[-1] - first[0] >= 140, first
    assert builder.offsets(8) == [0, 4]


def test_a_start_is_counted_by_what_the_zora_is_doing(builder):
    """The strata read the game's own bytes (asm:Burrower_Update: the state in `ObjState`, its frames left in
    `ObjTimer`; asm:Zora_Update: the fireball, type `$55`, on state 3's third frame, the timer then cut to `$20`)."""
    def room(state=None, timer=0, fireball=False):
        ram = bytearray(0x800)
        if state is not None:
            ram[builder.OBJ_TYPE + 3], ram[builder.OBJ_STATE + 3], ram[builder.OBJ_TIMER + 3] = builder.ZORA, state, timer
            ram[builder.OBJ_X + 3], ram[builder.OBJ_Y + 3] = 0x40, 0x5D
        if fireball:
            ram[builder.OBJ_TYPE + 7], ram[builder.OBJ_X + 7], ram[builder.OBJ_Y + 7] = builder.FIREBALL, 0x50, 0x60
        return bytes(ram)

    def moment(*args, **kwargs):
        return builder.moment(builder.zora(room(*args, **kwargs)))

    assert moment() == 'under' and moment(fireball=True) == 'under+fireball'
    assert moment(1, 0x20) == 'mound-rising'
    assert moment(2, 0x0F) == moment(3, 0xFF) == moment(3, 0xFD) == 'surfaced-before-shot'
    assert moment(3, 0x20, fireball=True) == moment(4, 0x10, fireball=True) == moment(4, 1) == 'surfaced-after-shot'
    assert moment(5, 0x60, fireball=True) == 'mound-sunk+fireball' and moment(5, 3) == 'mound-sunk'
    found = builder.zora(room(3, 0x20, fireball=True))
    assert (found['at'], found['fireballs'], found['shot']) == ([0x40, 0x5D], [[0x50, 0x60]], True)


def test_the_task_names_the_ending_and_draws_the_dock_starts(builder):
    """ow-zora@d3first, and no other task of the generation: a missed whirlwind is a soft failure, and a share of
    the resets starts on the docks' spots; the kind is one both loaders know."""
    task = _task().to_dict()
    assert task['endings'] == {'whirlwind-missed': 'soft-failure'}
    assert task['curriculum']['phase_starts'] == 0.15 and task['curriculum']['enabled']
    assert builder.PHASE == 'dock' in inputs.PHASE_KINDS
    for path in task_files(ROOT / 'specialists' / 'd3first'):
        other = load_specialist(str(path)).to_dict()
        assert ('whirlwind-missed' in other['endings']) == (path.stem == 'ow-zora'), path.stem
    assert {room: door for room, (door, _, _, _) in builder.doors().items()} == {r: d for r, (d, _) in DOORS.items()}
    assert {room: step for room, (_, step, _, _) in builder.doors().items()} == {r: s for r, (_, s) in DOORS.items()}


def test_dock_starts_from_real_arrivals_cover_the_cycle_and_end_as_the_task_says(builder, tmp_path):
    """0x3f's starts over the whole span (every wait once) and a few of 0x55's (the wrap's way is ten times the
    walk), each dock's walked door state filed as its one harvested arrival."""
    for door, _ in DOORS.values():
        require_state(door)
    arrivals = tmp_path / 'harvested' / 'ow-zora'
    arrivals.mkdir(parents=True)
    for door, step in DOORS.values():
        shutil.copy(Path(REPO_STATES_DIR) / f'{door}.state', arrivals / f"{door.rsplit('_', 1)[0]}_h1_{step}.state")
    out = tmp_path / 'out'
    spans = {0x3f: builder.SPAN, 0x55: 32}
    summary = {}
    for room, span in spans.items():
        summary.update(builder.build(out, arrivals, span // 4, 7, span, {room}))
    assert sorted(summary) == ['0x3f', '0x55']
    game = _native.Game(seed=0, states_dir=str(REPO_STATES_DIR))
    for room, (door, step) in DOORS.items():
        dock, per_door = summary[f'0x{room:02x}'], spans[room] // 4
        assert (dock['door'], dock['route_step'], dock['kept']) == (door, step, per_door)
        tracks = sorted((out / 'ow-zora').glob(f'{door}~phase-dock*'))
        assert [t.name for t in tracks] == [f'{door}~phase-dock{i:03d}' for i in range(per_door)]
        metas = [json.loads((t / 'trajectory.json').read_text()) for t in tracks]
        assert all((m['start_state'], m['phase'], m['steps'], m['success'], m['actions']) == (door, 'dock', 1, True, [])
                   for m in metas)
        # Every wait once: the starts stand all over the span, whatever the walk's own timing.
        assert sorted(m['source']['wait'] for m in metas) == list(range(0, spans[room], 4))
        moments = Counter(m['source']['moment'] for m in metas)
        assert moments == Counter(dock['moments']), "the summary counts what the tracks say"
        plays = Counter(m['source']['play_now']['result'] for m in metas)
        assert plays == Counter(dock['play_now']) and plays['carried'], plays
        # What a track says of its state is what the state holds (the machine as saved: no draw, no frame played).
        for track, meta in list(zip(tracks, metas))[::6]:
            state = game.load(str(track / '0000.state'), randomize_rng=False, controllable=True)
            ram = bytes(state.ram)
            assert tuple(state.full_location) == (0, room, False)
            assert [ram[builder.OBJ_X], ram[builder.OBJ_Y]] == meta['source']['spot'] == [dock['spot_x'], 0x7D]
            assert builder.zora(ram) == meta['source']['zora']
            assert ram[builder.LINK_INVINCIBLE] == meta['source']['invincible']
        if spans[room] < builder.CYCLE:
            continue
        # The whole span: every part of the Zora's cycle is stood at, about a third of the starts with it surfaced (65
        # of 195 frames), a fireball in the air at some; and a RECORDER played at once is carried from some moments
        # and missed from others (the lesson's two sides).
        assert SURFACED <= set(moments) and moments['mound-rising'], moments
        assert moments['mound-sunk'] + moments['mound-sunk+fireball'], moments
        assert any(m['source']['zora']['fireballs'] for m in metas), "a fireball in the air at some start"
        assert 0.2 <= sum(moments[name] for name in SURFACED) / per_door <= 0.5, moments
        assert plays['carried'] >= 5 and plays['missed'] >= 3, plays
    # The curriculum draws them: at a phase share of 1 every reset stands on a spot with RECORDER offered, both docks
    # drawn. Played at once (and again where a hit cut the plays short) the episode ends `exit-correct`, carried, or
    # `whirlwind-missed`, a soft failure, and both happen; a hit between the plays can also land Link elsewhere.
    on = _native.CurriculumSpec(str(out / 'ow-zora'), str(tmp_path / 'progress.json'), fraction=0.0, phase_fraction=1.0)
    env = _native.Env(_task(), curriculum=on, strict_actions=False)
    rooms, endings = Counter(), Counter()
    for seed in range(30):
        obs, _ = env.reset(seed=seed)
        ram = builder.ram(env)
        room = ram[builder.ROOM]
        rooms[room] += 1
        assert room in DOORS and builder.ok_of(obs)('RECORDER'), (seed, hex(room))
        assert [ram[builder.OBJ_X], ram[builder.OBJ_Y]] == [builder.DOCKS[room][2], 0x7D]
        step = 'RECORDER'
        for _ in range(builder.MAX_PLAY):
            obs, _, terminated, truncated, info = env.step(step)
            if terminated or truncated:
                endings[(info['ending'], info['outcome'])] += 1
                assert info['curriculum']['phase'] == 'dock'
                break
            ok = builder.ok_of(obs)
            step = next(s for s in ('RECORDER', 'WAIT 4', *builder.MOVES) if ok(s))
        else:
            pytest.fail(f"seed {seed}: the play did not end")
    assert set(rooms) == set(DOORS), rooms
    assert endings[('exit-correct', 'success')] >= 10 and endings[('whirlwind-missed', 'soft-failure')] >= 1, endings
    assert set(endings) <= {('exit-correct', 'success'), ('whirlwind-missed', 'soft-failure'),
                            ('exit-wrong', 'soft-failure')}, endings
