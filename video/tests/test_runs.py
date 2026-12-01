"""trivideo.runs: places in a run, a replay item's plan, a camera following Link through runs (no ROM)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from trivideo import runs  # noqa: E402

# A run's room entries: ox77, 3x7c, 3x5c twice, 3x4d.
ENTRIES = [(100, 0, 0x77), (200, 3, 0x7C), (300, 3, 0x5C), (400, 3, 0x4D), (500, 3, 0x5C)]


def test_a_place_in_a_run_is_a_rooms_nth_entry_and_frames_from_it():
    assert runs.position("3x5c") == runs.Position(3, 0x5C)
    assert runs.position("ox77#2+30") == runs.Position(0, 0x77, 2, 30)
    assert runs.position("4x31 - 0.5s") == runs.Position(4, 0x31, 1, -30)
    assert runs.position(17000) == 17000
    assert str(runs.position("Ox3D#2-10")) == "ox3d#2-10"
    for bad in ("3x5", "0x5c", "3x5c#0", "3x5c+1.5", "soon", -4):
        with pytest.raises(runs.RunError):
            runs.position(bad)
    assert runs.replay_frame(runs.position("3x5c"), ENTRIES) == 300
    assert runs.replay_frame(runs.position("3x5c#2-10"), ENTRIES) == 490
    assert runs.replay_frame(runs.position("ox77-500"), ENTRIES) == 0, "never before the replay's start"
    with pytest.raises(runs.RunError, match="comes only once into 3x4d"):
        runs.replay_frame(runs.position("3x4d#2"), ENTRIES)
    with pytest.raises(runs.RunError, match="never comes into 9x42"):
        runs.replay_frame(runs.position("9x42"), ENTRIES)


def test_a_plan_stops_where_asked_and_plays_its_stretches_faster():
    base = [f for f in range(100, 200) if not 120 <= f < 130]  # its skips (menuing 120-129) left out
    frames, mixes = runs.plan(base, 180, [runs.Window(140, 160, 3, mix=0)], runs.EFFECTS)
    # The stride carries on past the stretch: 158 then 161.
    assert frames == [*range(100, 120), *range(130, 140), *range(140, 160, 3), *range(161, 180)]
    assert mixes == [2] * 30 + [0] * 7 + [2] * 19, "the stretch's own sound, the replay's after it"
    # A fractional speed keeps the stretch's pace on average; no frame twice.
    frames, _ = runs.plan(list(range(100)), None, [runs.Window(0, 100, 2.5)], 7)
    assert frames == [0, 2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 27, 30, 32, 35, 37, 40, 42, 45, 47, 50, 52, 55, 57, 60,
                      62, 65, 67, 70, 72, 75, 77, 80, 82, 85, 87, 90, 92, 95, 97]


def test_a_slow_stretch_shows_each_frame_again():
    frames, mixes = runs.plan(list(range(10)), None, [runs.Window(3, 6, 0.5, mix=0)], 7)
    assert frames == [0, 1, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9]
    assert mixes == [7] * 3 + [0] * 6 + [7] * 4
    frames, _ = runs.plan(list(range(4)), None, [runs.Window(0, 4, 0.25)], 7)
    assert frames == [f for f in range(4) for _ in range(4)], "a quarter: each frame four times"


def run(name: str, begin: int, frames: list[int], x0: float) -> runs.Run:
    """A run whose Link walks right a pixel a frame from (x0, 100)."""
    return runs.Run(name, begin, frames, [(x0 + i, 100.0) for i in range(len(frames))])


def test_a_jump_starts_when_the_followed_run_reaches_its_place():
    a = run("a", 0, list(range(1000)), 0)
    jumps = [runs.Jump(runs.position("3x5c"), "b", 50, 0.5), runs.Jump(runs.position("3x4d+5"), "c", 60, 0.5)]
    entries = {"a": ENTRIES, "b": ENTRIES, "c": ENTRIES}
    starts = runs.jump_frames(a, jumps, entries, {"b": list(range(350, 900)), "c": list(range(600, 900))})
    assert starts == [300, 300 + 55], "b enters at 300 and shows replay frame 405 (3x4d+5) 55 frames later"
    with pytest.raises(runs.RunError, match="starts before the jump before it ends"):
        runs.jump_frames(a, jumps, entries, {"b": list(range(400, 900)), "c": []})
    with pytest.raises(runs.RunError, match="a stops before it"):
        runs.jump_frames(run("a", 0, list(range(250)), 0), jumps[:1], entries, {"b": []})


def test_a_following_camera_keeps_link_in_the_middle_and_dips_out_across_a_jump():
    a, b = run("a", 0, list(range(200)), 0), run("b", 100, list(range(200)), 5000)
    jump = runs.Jump(0, "b", 60, 0.5)
    follow = runs.following((1152, 1080), 1, [a, b], [jump], [100])
    assert len(follow.path) == 300, "to b's last frame"
    zoom = 1152 / 256  # a room's 256 across fits the camera's 1152 exactly; its 176 rows less than the 1080
    centre = [(x + 1152 / 2 / z, y + 1080 / 2 / z, z) for x, y, z in follow.path]
    assert centre[50] == pytest.approx((50, 100, zoom)), "on a's Link"
    assert centre[100] == pytest.approx((100, 100, zoom)), "a jump starts on the Link it leaves"
    assert centre[130][2] == pytest.approx(zoom * 0.5), "zoomed out to half halfway"
    assert centre[160] == pytest.approx((5060, 100, zoom)), "and lands on b's Link, b in the run for 60 frames"
    zooms = [z for _, _, z in centre[100:161]]
    assert all(z <= zoom + 1e-9 for z in zooms) and min(zooms) == pytest.approx(zoom * 0.5)
    assert follow.shown[129] == 0 and follow.shown[130] == 1, "panels change runs halfway through"
    frames = runs.shown_frames(follow, 320)
    assert (frames[129], frames[130], frames[299], frames[319]) == (129, 30, 199, 199)
    assert runs.first_frame(frames, 150) == 250, "b, shown from 130, comes to 150 at 250"
    assert runs.first_frame([5, 9, 2, 12], 10) == 3


def test_the_sound_follows_the_camera_out_of_one_run_and_into_the_next():
    """Over a 60-frame jump at 100: a's sound full to 100, gone by 130 (the zoom out); b's from 130, full at 160."""
    a, b, c = (run(n, begin, list(range(400)), 0) for n, begin in (("a", 0), ("b", 100), ("c", 250)))
    jumps = [runs.Jump(0, "b", 60, 0.5), runs.Jump(0, "c", 60, 0.5)]
    follow = runs.following((1152, 1080), 1, [a, b, c], jumps, [100, 250])
    la, lb, lc = (follow.loudness(i) for i in range(3))
    assert (la[99], la[100], la[130], la[200]) == (1, 1, 0, 0)
    assert 0 < la[115] < 1 and la[110] > la[120], "fading out as the camera zooms out"
    assert (lb[50], lb[130], lb[160], lb[249], lb[280]) == (0, 0, 1, 1, 0), "in, then out at the next jump"
    assert 0 < lb[145] < 1 and lb[140] < lb[150], "fading in as the camera zooms in"
    assert (lc[279], lc[310], lc[-1]) == (0, 1, 1), "the last run heard to the end"


def test_a_follow_paths_gaps_hold_the_place_next_to_them():
    assert runs.filled([None, (1, 2), None, None, (5, 6), None]) == [(1, 2), (1, 2), (1, 2), (1, 2), (5, 6), (5, 6)]
    assert runs.filled([None, None]) == [(0.0, 0.0), (0.0, 0.0)]
