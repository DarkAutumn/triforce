"""trivideo.scenes: reading a .scene file, the cameras' paths and the shots' frames (no ROM, nothing rendered)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from trivideo import scenes  # noqa: E402

INTRO = Path(__file__).resolve().parents[1] / "scenes" / "introduction.scene"
SIZES = {"overworld-alive": (4096, 1408), "dungeons-alive": (8192, 1408)}


def intro() -> scenes.Spec:
    return scenes.parse(INTRO.read_text(), "introduction", str(INTRO))


def with_definition(definition: str, script: str = "") -> str:
    return definition + ("\n---\n" + script if script else "")


ONE_CAMERA = """
cameras:
  cam:
    canvas: overworld
    fit: height
    moves:
      - pan: right
        speed: 200
shots:
  pan:
    show: cam
    {end}
"""


def one_shot(end: str) -> list[int]:
    spec = scenes.parse(ONE_CAMERA.format(end=end), "t")
    return [len(frames) for frames in scenes.timeline(spec, {"overworld": (4096, 1408)})]


def test_the_introduction_reads_as_written():
    spec = intro()
    assert list(spec.canvases) == ["overworld-alive", "dungeons-alive"]
    overworld, dungeons = spec.canvases.values()
    assert [(i.canvas, i.dim, i.animation_speed) for i in overworld[:2]] == [
        ("overworld", 0.5, 1.0), ("overworld-enemies", 0.5, 0.5)]
    run = overworld[2]
    assert (run.replay, run.mode, run.menus, run.scrolls, run.caves, run.curtains, run.start, run.z) == (
        "replays/2.0.1.2_d3first_single-run_single-network_136843f.tfreplay", "explode", False, False, False, False,
        "first-drawn", 2)
    assert [(i.dim, i.animation_speed) for i in dungeons[:2]] == [(0.5, 1.0), (0.5, 0.5)]
    assert (dungeons[2].replay, dungeons[2].mode, dungeons[2].y) == (run.replay, "explode", -1584)
    assert (dungeons[2].scrolls, dungeons[2].caves, dungeons[2].curtains) == (False, False, False)
    assert spec.music == scenes.Music("overworld", 0.1, True)
    assert [c.size for c in spec.cameras.values()] == [(1920, 1080), (1920, 1080)]
    assert [s.name for s in spec.shots] == ["overworld-pan", "dungeons-pan"]
    assert [(c.seconds, c.file) for c in spec.cues] == [(0.0, None), (9.0, None)]
    assert spec.cues[0].text == "This is The Legend of Zelda, one of the hardest games for the NES."


REPLAY = "replays/2.0.1.2_d3first_single-run_single-network_136843f.tfreplay"


def test_a_replay_item_says_how_it_is_drawn():
    text = f"canvases: {{a: [{{replay: {REPLAY}}}]}}\n" + BASE
    item = scenes.parse(text, "t").canvases["a"][0]
    assert (item.canvas, item.mode, item.menus, item.scrolls, item.start) == (None, "overlay", True, True,
                                                                            "first-drawn")
    text = f"canvases: {{a: [{{replay: {REPLAY}, mode: as-played, start: 17000, x: 100}}]}}\n" + BASE
    item = scenes.parse(text, "t").canvases["a"][0]
    assert (item.mode, item.start, item.x) == ("as-played", 17000, 100)


def test_an_exploded_replay_never_menus_and_may_leave_caves_and_curtains_out():
    text = f"canvases: {{a: [{{replay: {REPLAY}, mode: explode, scrolls: false}}]}}\n" + BASE
    item = scenes.parse(text, "t").canvases["a"][0]
    assert (item.mode, item.menus, item.scrolls, item.caves, item.curtains) == ("explode", False, False, True, True)
    with pytest.raises(scenes.SceneError, match="never shows the menuing"):
        scenes.parse(f"canvases: {{a: [{{replay: {REPLAY}, mode: explode, menus: false}}]}}\n" + BASE, "t")
    text = f"canvases: {{a: [{{replay: {REPLAY}, mode: explode, caves: false, curtains: false}}]}}\n" + BASE
    item = scenes.parse(text, "t").canvases["a"][0]
    assert (item.caves, item.curtains) == (False, False)
    for key in ("caves", "curtains"):
        with pytest.raises(scenes.SceneError, match=f"only an exploded replay .* takes {key}"):
            scenes.parse(f"canvases: {{a: [{{replay: {REPLAY}, mode: overlay, {key}: false}}]}}\n" + BASE, "t")


def test_a_cue_names_its_recording_in_brackets():
    base = "cameras: {c: {canvas: overworld, fit: height}}\nshots: {s: {show: c, for: 1s}}"
    spec = scenes.parse(with_definition(base, "@0:00 [audio/intro0.wav]\nHello."), "t")
    assert spec.cues[0].file == "audio/intro0.wav" and spec.cues[0].text == "Hello."
    with pytest.raises(scenes.SceneError, match="is not a cue line"):
        scenes.parse(with_definition(base, "@0:00 audio/intro0.wav\nHello."), "t")


def test_a_pan_ends_exactly_on_the_edge():
    path = scenes.camera_path(intro().cameras["overworld-cam"], (4096, 1408))
    assert len(path) == 479
    assert path[0] == (0.0, 0.0, 1080 / 1408)
    assert abs(path[-1][0] - (4096 - 1920 * 1408 / 1080)) < 1e-6
    assert all(a[0] < b[0] for a, b in zip(path, path[1:]))


def test_the_introduction_cuts_when_each_pan_reaches_the_right_edge():
    shots = scenes.timeline(intro(), SIZES)
    assert [len(frames) for frames in shots] == [479, 1708]
    for frames, width in zip(shots, (4096, 8192)):
        last = frames[-1][0]
        assert abs(last.x + 1920 / last.zoom - width) < 1e-6


def test_durations():
    assert [scenes.duration(v) for v in ("8.7s", "87f", 2)] == [522, 87, 120]
    for bad in ("1.5f", "0f", "ten", "3m"):
        with pytest.raises(scenes.SceneError):
            scenes.duration(bad)


def test_for_and_until_end_a_shot_whichever_comes_first():
    until = "until: cam.right = overworld.right"
    assert one_shot(until) == [479]
    assert one_shot(f"{until}\n    for: 100f") == [100]
    assert one_shot(f"{until}\n    for: 9999f") == [479]
    assert one_shot("until: [cam.done, cam.right >= 4096]") == [479]
    with pytest.raises(scenes.SceneError, match="not reached within 10 minutes"):
        one_shot("until: [cam.done, cam.left < 0]")


def test_a_shot_places_several_cameras():
    text = """
cameras:
  a: {canvas: overworld, size: [960, 540], fit: height, moves: [{pan: right, over: 10f}]}
  b: {canvas: dungeon1, size: [960, 540], zoom: 2, moves: [{hold: 30f}]}
shots:
  grid:
    show:
      - {camera: a, x: 0, y: 0}
      - {camera: b, x: 960, y: 540, z: 1}
    until: a.done
"""
    spec = scenes.parse(text, "t")
    assert spec.shots[0].show == (scenes.Placement("a", 0, 0, 0), scenes.Placement("b", 960, 540, 1))
    frames = scenes.timeline(spec, {"overworld": (4096, 1408), "dungeon1": (1536, 1056)})[0]
    assert len(frames) == 10, "a.done waits for a's moves, not b's"
    assert [p.camera for p in frames[0]] == ["a", "b"]


def test_a_hold_stays_put():
    hold = ONE_CAMERA.replace("      - pan: right\n        speed: 200", "      - hold: 2s")
    text = hold.format(end="until: cam.done")
    spec = scenes.parse(text, "t")
    path = scenes.camera_path(spec.cameras["cam"], (4096, 1408))
    assert len(path) == 121 and len(set(path)) == 1


def test_tabs_indent_like_spaces():
    spaced = ONE_CAMERA.format(end="for: 1s")
    tabbed = "\n".join(line.replace("  ", "\t") for line in spaced.splitlines())
    a, b = scenes.parse(spaced, "t"), scenes.parse(tabbed, "t")
    assert (a.cameras, a.shots) == (b.cameras, b.shots)


BASE = "cameras: {c: {canvas: overworld, fit: height}}\nshots: {s: {show: c, for: 1s}}"


@pytest.mark.parametrize("definition, script, message", [
    (BASE, "Hello.\n@0:00\nHi.", "before the first cue"),
    (BASE, "@0:75\nHi.", "is not a cue line"),
    (BASE, "@0:00\n@0:05\nHi.", "has no text"),
    (BASE, "@0:05\nHi.\n@0:01\nThere.", "is not after"),
    ("cameras: {c: {canvas: overworld, fit: height, lens: 2}}\n" + BASE.split("\n")[1], "", "unknown key 'lens'"),
    ("cameras: {c: {canvas: overworld, fit: height, zoom: 2}}\n" + BASE.split("\n")[1], "", "exactly one of fit"),
    ("cameras: {c: {canvas: overworld, fit: height, moves: [{pan: right, speed: 1, over: 2s}]}}\n"
     "shots: {s: {show: c, for: 1s}}", "", "exactly one of speed and over"),
    ("cameras: {c: {canvas: overworld, fit: height}}\nshots: {s: {show: d, for: 1s}}", "", "no camera 'd'"),
    ("cameras: {c: {canvas: overworld, fit: height}}\nshots: {s: {show: c}}", "", "needs for: or until:"),
    ("cameras: {c: {canvas: overworld, fit: height}, d: {canvas: overworld, fit: height}}\n"
     "shots: {s: {show: c, until: d.right = overworld.right}}", "", "not a camera this shot shows"),
    ("cameras: {overworld: {canvas: overworld, fit: height}}\nshots: {s: {show: overworld, for: 1s}}", "",
     "is the name of a canvas"),
    ("canvases: {a: [{canvas: b}], b: [{canvas: a}]}\n" + BASE, "", "holds itself"),
    ("canvases: {a: [{canvas: overworld-enemies, animation-speed: 0}]}\n" + BASE, "", "is not above 0"),
    ("canvases: {a: [{replay: " + REPLAY + ", mode: boxed}]}\n" + BASE, "", "is not one of overlay, as-played"),
    ("canvases: {a: [{replay: replays/nope.tfreplay}]}\n" + BASE, "", "no replay replays/nope.tfreplay"),
    ("canvases: {a: [{replay: " + REPLAY + ", animation-speed: 0.5}]}\n" + BASE, "",
     "unknown key 'animation-speed'"),
    ("canvases: {a: [{canvas: overworld, replay: " + REPLAY + "}]}\n" + BASE, "", "an item is"),
    ("music: {song: polka}\n" + BASE, "", "music.song: 'polka' is not one of overworld"),
    ("music: {song: overworld, volume: 2}\n" + BASE, "", "is not between 0 and 1"),
])
def test_errors_say_where(definition, script, message):
    with pytest.raises(scenes.SceneError, match=message) as error:
        scenes.parse(with_definition(definition, script), "t", "/x/t.scene")
    assert str(error.value).startswith("/x/t.scene")
    if script:
        assert str(error.value).split(":")[1].isdigit(), "a script error names its line"
