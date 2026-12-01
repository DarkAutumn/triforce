"""trivideo.scenes: reading a .scene file, the cameras' paths and the shots' frames (no ROM, nothing rendered)."""

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from trivideo import runs, scenes  # noqa: E402

SCENES = Path(__file__).resolve().parents[1] / "scenes"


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


def test_every_scene_file_reads():
    """The scene files are the owner's to change: only that each still reads is the code's business."""
    files = sorted(SCENES.glob("*.scene"))
    assert files
    for path in files:
        spec = scenes.parse(path.read_text(), path.stem, str(path))
        assert spec.shots, path.name


REPLAY = "replays/2.0.1.2_d3first_single-run_single-network_136843f.tfreplay"


def test_a_replay_item_says_how_it_is_drawn():
    text = f"canvases: {{a: [{{replay: {REPLAY}}}]}}\n" + BASE
    item = scenes.parse(text, "t").canvases["a"][0]
    assert (item.canvas, item.mode, item.menus, item.scrolls, item.start, item.hold_rooms) == (
        None, "follow-room", True, True, "first-drawn", False)
    text = f"canvases: {{a: [{{replay: {REPLAY}, mode: as-played, start: 17000, x: 100}}]}}\n" + BASE
    item = scenes.parse(text, "t").canvases["a"][0]
    assert (item.mode, item.start, item.x) == ("as-played", 17000, 100)
    # Its own sound: the parts heard, each on unless named off.
    text = (f"canvases: {{a: [{{replay: {REPLAY}, mode: as-played, sound: {{music: false, low-health-beep: false, "
            f"volume: 0.5}}}}]}}\n" + BASE)
    assert scenes.parse(text, "t").canvases["a"][0].sound == scenes.GameSound(False, True, False, 0.5)
    assert scenes.parse(f"canvases: {{a: [{{replay: {REPLAY}}}]}}\n" + BASE, "t").canvases["a"][0].sound is None
    text = f"canvases: {{a: [{{replay: {REPLAY}, mode: as-played, skip-title-screen: true}}]}}\n" + BASE
    assert scenes.parse(text, "t").canvases["a"][0].start == scenes.GAME_START
    text = f"canvases: {{a: [{{replay: {REPLAY}, skip-title-screen: true, start: 5}}]}}\n" + BASE
    with pytest.raises(scenes.SceneError, match="not both"):
        scenes.parse(text, "t")
    # In the world, the camera on the room or on Link, each room it leaves held or not; `overlay` is no mode now.
    assert (replay_item("mode: follow-link, hold-rooms: true").mode, replay_item("hold-rooms: true").hold_rooms) == (
        "follow-link", True)
    with pytest.raises(scenes.SceneError, match="only a replay in the world .* holds rooms"):
        replay_item("mode: as-played, hold-rooms: true")
    with pytest.raises(scenes.SceneError, match="'overlay' is not one of follow-room, follow-link, as-played"):
        replay_item("mode: overlay")


def replay_item(extra: str) -> scenes.Item:
    return scenes.parse(f"canvases: {{a: [{{replay: {REPLAY}, {extra}}}]}}\n" + BASE, "t").canvases["a"][0]


def test_a_replay_item_may_start_and_stop_at_places_and_play_stretches_faster():
    item = replay_item("name: boss, start: 3x4d-10, until: 4x31#2, play: [{from: 3x3d, to: 4x71, speed: 3, "
                       "sound: {effects: false}}], sound: {music: false, low-health-beep: false}")
    assert (item.name, item.start, item.until) == ("boss", scenes.runs.Position(3, 0x4D, 1, -10),
                                                   scenes.runs.Position(4, 0x31, 2, 0))
    (stretch,) = item.play
    assert (stretch.start, stretch.end, stretch.speed) == (scenes.runs.Position(3, 0x3D), scenes.runs.Position(4, 0x71),
                                                           3)
    # The stretch's sound: the replay's own parts, those it names changed (here nothing heard).
    assert stretch.mix(item.sound) == 0 and item.sound.mix == scenes.runs.EFFECTS
    assert replay_item("start: 17000").start == 17000
    assert replay_item("play: [{from: 3x3d, to: 4x71, speed: 2}]").play[0].mix(None) is None
    assert replay_item("play: [{from: 3x3d, to: 4x71, speed: 0.5}]").play[0].speed == 0.5
    for bad, message in (("name: 'a b'", "letters, digits"), ("until: soon", "is not a place in a run"),
                         ("play: [{from: 3x3d, to: 4x71, speed: 0.01}]", "slower than a game frame a second"),
                         ("play: [{from: 3x3d, to: 4x71}]", "its speed, its sound or both"),
                         ("play: [{from: 3x3d, to: 4x71, sound: {volume: 1}}]", "unknown key 'volume'"),
                         ("mode: explode, until: 3x3d", "an exploded replay .* takes no until")):
        with pytest.raises(scenes.SceneError, match=message):
            replay_item(bad)


PANELS = """
canvases: {world: [{canvas: overworld}, {replay: %s, name: run, x: 0, y: 0}]}
cameras: {cam: {canvas: world, size: [1152, 1080], follow: run}}
panels:
  %s
shots: {s: {show: cam, until: cam.done}}
""" % (REPLAY, "%s")


def test_panels_show_the_run_a_camera_follows_or_a_replays():
    """Times read as written, quoted or not (YAML reads an unquoted 4:57.9 as base-60)."""
    splits = ("[{name: Level 3, level: 3, wr: '2:04.9', boss: manhandla}, {name: Level 4, level: 4, wr: 4:57.9},"
              " {name: Ganon, level: zelda, wr: '27:40.84', boss: ganon}]")
    text = PANELS % (f"times: {{content: splits, follow: cam, x: 1188, y: 36, width: 156, height: 160, scale: 4.5, "
                     f"detail: 6, title: Zelda, splits: {splits}, from: 90s, until: 3x3d}}\n"
                     f"  pad: {{content: controller, follow: run, x: 1260, y: 792, width: 120}}")
    times, pad = scenes.parse(text, "t").panels
    assert (times.name, times.content, times.follow, times.x, times.width, times.scale, times.detail, times.title) == (
        "times", "splits", "cam", 1188, 156, 4.5, 6, "Zelda")
    assert (times.start, times.end) == (5400, scenes.runs.Position(3, 0x3D))
    assert [(s.name, s.level, s.boss) for s in times.splits] == [
        ("Level 3", 3, "manhandla"), ("Level 4", 4, None), ("Ganon", None, "ganon")]
    assert [round(s.wr, 2) for s in times.splits] == [124.9, 297.9, 1660.84]
    assert (pad.content, pad.follow, pad.height, pad.scale, pad.detail) == ("controller", "run", None, 1, 1)
    one = "p: {content: splits, follow: cam, x: 0, y: 0, width: 9, height: 9, splits: [%s]}"
    for bad, message in (
            ("p: {content: controller, follow: nobody, x: 0, y: 0, width: 9}", "neither a camera following a run"),
            ("p: {content: controller, follow: cam, x: 0, y: 0, width: 9, height: 4}", "as tall as its width"),
            ("p: {content: room-names, follow: cam, x: 0, y: 0, width: 9}", "needs its height"),
            ("p: {content: room-names, follow: cam, x: 0, y: 0, width: 9, height: 2, title: T}", "only a splits"),
            ("p: {content: splits, follow: cam, x: 0, y: 0, width: 9, height: 9}", "needs its splits"),
            ("p: {content: minimap, follow: cam, x: 0, y: 0, width: 9}", "is not one of splits"),
            ("p: {content: controller, follow: cam, x: 0, y: 0, width: 9, until: later}", "nor a place in the run"),
            (one % "{name: L, level: 10, wr: 5}", "not a level 1-9 or zelda"),
            (one % "{name: L, level: 3, wr: soon}", "is not a time"),
            (one % "{name: L, level: 3, wr: 5, boss: tingle}", "is not one of"),
            (one % "{name: L, level: 3, wr: 5}, {name: M, level: 4, wr: 4}", "not after the split before it")):
        with pytest.raises(scenes.SceneError, match=message):
            scenes.parse(PANELS % bad, "t")
    if shutil.which("fc-match"):
        with pytest.raises(scenes.SceneError, match="no such font"):
            scenes.parse(PANELS % "p: {content: room-names, follow: cam, x: 0, y: 0, width: 9, height: 2, "
                         "font: Nofont Zz}", "t")


FOLLOWING = """
canvases:
  world:
    - {replay: %s, name: a}
    - {replay: %s, name: b, start: 3x4d-10}
  other: [{replay: %s, name: c}]
cameras:
  cam: {canvas: world, size: [1152, 1080], %s}
shots: {s: {show: cam, until: cam.done}}
"""


def test_a_camera_follows_a_run_and_jumps_between_runs():
    def camera(keys: str) -> scenes.CameraSpec:
        return scenes.parse(FOLLOWING % (REPLAY, REPLAY, REPLAY, keys), "t").cameras["cam"]

    cam = camera("follow: a, jumps: [{at: 3x5c, to: b, over: 2s, zoom-out: 0.4}]")
    assert (cam.follow, cam.zoom, cam.size) == ("a", 1, (1152, 1080))
    assert cam.jumps == (scenes.runs.Jump(scenes.runs.Position(3, 0x5C), "b", 120, 0.4),)
    assert camera("follow: a, zoom: 1.5").zoom == 1.5
    for bad, message in (("follow: nobody", "no replay named 'nobody'"),
                         ("follow: c", "c is on other, not on the camera's canvas world"),
                         ("follow: a, fit: height", "unknown key 'fit'"),
                         ("follow: a, jumps: [{at: 3x5c, to: a}]", "has followed a already"),
                         ("follow: a, jumps: [{at: 3x5c, to: b, zoom-out: 2}]", "zooms in"),
                         ("follow: a, jumps: [{at: 3x5c, to: b, over: 1f}]", "2 frames or more"),
                         ("follow: a, jumps: [{at: never, to: b}]", "is not a place in a run")):
        with pytest.raises(scenes.SceneError, match=message):
            camera(bad)
    text = (f"canvases: {{world: [{{replay: {REPLAY}, name: a, mode: as-played}}]}}\n"
            "cameras: {cam: {canvas: world, follow: a}}\nshots: {s: {show: cam, until: cam.done}}")
    with pytest.raises(scenes.SceneError, match="a is as-played; a camera follows a replay in the world"):
        scenes.parse(text, "t")


def test_a_following_cameras_place_is_the_scenes_frame_not_the_shots():
    text = (f"canvases: {{world: [{{replay: {REPLAY}, name: a}}]}}\n"
            "cameras: {cam: {canvas: world, size: [1152, 1080], follow: a}}\n"
            "shots: {one: {show: cam, for: 3f}, two: {show: cam, until: cam.done}}")
    spec = scenes.parse(text, "t")
    path = [(float(f), 0.0, 4.5) for f in range(10)]
    one, two = scenes.timeline(spec, {}, {"cam": path})
    assert [p[0].x for p in one] == [0, 1, 2]
    assert [p[0].x for p in two] == [3, 4, 5, 6, 7, 8, 9], "the second shot goes on from frame 3, to the path's end"


def test_room_names_are_the_canonical_ones():
    names = scenes.canonical_room_names()
    assert names[(4, 0x32)] == "Breakfast Room"
    assert names[(5, 0x05)] == "Olive Garden"
    assert all(not n.endswith("*") and n == n.strip() for n in names.values())


def test_any_played_replay_may_light_what_it_was_after():
    assert replay_item("mode: as-played, highlights: true").highlights == 6
    assert replay_item("highlights: {detail: 4}").highlights == 4
    assert replay_item("highlights: false").highlights is None
    with pytest.raises(scenes.SceneError, match="an exploded replay .* takes no highlights"):
        replay_item("mode: explode, highlights: true")
    with pytest.raises(scenes.SceneError, match="unknown key"):
        replay_item("highlights: {colour: gold}")
    with pytest.raises(scenes.SceneError, match="finer than 12"):
        replay_item("highlights: {detail: 40}")


def test_a_monster_is_an_item_by_name():
    item = scenes.parse("canvases: {a: [{monster: gleeok, level: 4, x: 8, scale: 3, animation-speed: 0.5}]}\n" + BASE,
                        "t").canvases["a"][0]
    assert (item.monster, item.monster_room, item.scale, item.animation_speed) == ("gleeok", (4, None), 3, 0.5)
    for bad, message in (("{monster: tingle}", "is not one of"), ("{monster: zol, room: 3}", "room needs its level"),
                         ("{monster: zol, replay: x}", "an item is")):
        with pytest.raises(scenes.SceneError, match=message):
            scenes.parse(f"canvases: {{a: [{bad}]}}\n" + BASE, "t")


def test_the_network_shows_its_attention_its_weights_its_danger_and_itself():
    item = replay_item("attention: [{show: entities, from: ox77, until: 3x7b}, {show: map, from: 3x7b}]")
    assert [(a.show, a.start, a.end) for a in item.attention] == [
        ("entities", scenes.runs.Position(0, 0x77), scenes.runs.Position(3, 0x7B)),
        ("map", scenes.runs.Position(3, 0x7B), None)]
    flight = scenes.parse(f"canvases: {{a: [{{weights: {REPLAY}, x: 8, size: [960, 540], from: 2s, over: 30s}}]}}\n"
                          + BASE, "t").canvases["a"][0]
    assert (flight.weights, flight.replay, flight.x, flight.flight) == (REPLAY, None, 8, (960, 540, 120, 1800))
    pad, chart = scenes.parse(PANELS % ("pad: {content: controller, follow: cam, x: 0, y: 0, width: 9, danger: true}"
                                        "\n  chart: {content: network, follow: cam, x: 0, y: 0, width: 1920, "
                                        "height: 1080, from: 3x4a, until: 3x59}"), "t").panels
    assert (pad.danger, chart.content, chart.danger) == (True, "network", False)
    for bad, message in (("attention: [{show: thoughts, from: ox77}]", "is not one of entities, map"),
                         ("attention: [{show: map}]", r"attention\[0\]: from is required"),
                         ("mode: as-played, attention: [{show: map, from: ox77}]", "only a replay in the world")):
        with pytest.raises(scenes.SceneError, match=message):
            replay_item(bad)
    with pytest.raises(scenes.SceneError, match="only a controller shows the danger"):
        scenes.parse(PANELS % "p: {content: hud, follow: cam, x: 0, y: 0, width: 9, height: 9, danger: true}", "t")
    with pytest.raises(scenes.SceneError, match="weights: no replay"):
        scenes.parse("canvases: {a: [{weights: replays/nope.tfreplay}]}\n" + BASE, "t")


def test_an_exploded_replay_never_menus_and_may_leave_things_out():
    text = f"canvases: {{a: [{{replay: {REPLAY}, mode: explode, scrolls: false}}]}}\n" + BASE
    item = scenes.parse(text, "t").canvases["a"][0]
    assert (item.mode, item.menus, item.scrolls, item.caves, item.curtains, item.blank_screens, item.map,
            item.hold) == ("explode", False, False, True, True, False, "world", None)
    with pytest.raises(scenes.SceneError, match="never shows the menuing"):
        scenes.parse(f"canvases: {{a: [{{replay: {REPLAY}, mode: explode, menus: false}}]}}\n" + BASE, "t")
    text = (f"canvases: {{a: [{{replay: {REPLAY}, mode: explode, caves: false, curtains: false, blank-screens: true, "
            f"map: dungeons, hold-short-rooms: {{under: 3s, to: 90f}}}}]}}\n" + BASE)
    item = scenes.parse(text, "t").canvases["a"][0]
    assert (item.caves, item.curtains, item.blank_screens, item.map, item.hold) == (
        False, False, True, "dungeons", (180, 90))
    for key, value in (("caves", "false"), ("curtains", "false"), ("blank-screens", "true"), ("map", "overworld"),
                       ("hold-short-rooms", "{under: 1s, to: 1s}")):
        with pytest.raises(scenes.SceneError, match=f"only an exploded replay .* takes {key}"):
            scenes.parse(f"canvases: {{a: [{{replay: {REPLAY}, mode: follow-room, {key}: {value}}}]}}\n" + BASE, "t")
    for bad, message in (("map: moon", "is not one of world, overworld, dungeons"),
                         ("hold-short-rooms: {under: 1s}", "to is required")):
        with pytest.raises(scenes.SceneError, match=message):
            scenes.parse(f"canvases: {{a: [{{replay: {REPLAY}, mode: explode, {bad}}}]}}\n" + BASE, "t")


def test_a_place_may_measure_canvases():
    text = ("canvases: {a: [{canvas: overworld}, {canvas: dungeons, x: overworld.width + 256, y: overworld.top - 8}]}"
            "\ncameras: {c: {canvas: a, fit: height, moves: [{pan: {right: a.width - 100, top: 0}, over: 3f}]}}"
            "\nshots: {s: {show: c, until: c.done}}")
    spec = scenes.parse(text, "t")
    item = spec.canvases["a"][1]
    sizes = {"overworld": (4096, 1408), "dungeons": (8192, 1408), "a": (12544, 1408)}
    assert (scenes.resolve(item.x, sizes), scenes.resolve(item.y, sizes)) == (4352, -8)
    path = scenes.camera_path(spec.cameras["c"], sizes)
    assert len(path) == 3 and path[0][:2] == (0, 0)
    assert abs(path[-1][0] + 1920 / path[-1][2] - (12544 - 100)) < 1e-6, "the camera's right edge where asked"


def test_a_cue_names_its_recording_in_brackets():
    base = "cameras: {c: {canvas: overworld, fit: height}}\nshots: {s: {show: c, for: 1s}}"
    spec = scenes.parse(with_definition(base, "@0:00 [audio/intro0.wav]\nHello."), "t")
    assert spec.cues[0].file == "audio/intro0.wav" and spec.cues[0].text == "Hello."
    with pytest.raises(scenes.SceneError, match="is not a cue line"):
        scenes.parse(with_definition(base, "@0:00 audio/intro0.wav\nHello."), "t")


def test_a_moment_is_a_time_a_scene_frame_or_a_place_in_the_run():
    assert scenes.moment("1:30.5", "w") == 90.5
    assert scenes.moment("5400f", "w") == 90.0, "a scene frame, 60 a second"
    assert scenes.moment("1.5s", "w") == scenes.moment(1.5, "w") == 1.5
    assert scenes.moment("ox77#2+100", "w") == runs.Position(0, 0x77, 2, 100)
    assert scenes.moment("ox77", "w") == runs.Position(0, 0x77)
    with pytest.raises(scenes.SceneError, match="ox for the overworld"):
        scenes.moment("0x77", "w")
    assert scenes.moment("3x5b#2-0.5s", "w") == runs.Position(3, 0x5B, 2, -30)
    for bad in ("3x5b#0", "ax77", "1:75", "2.5f", -1):
        with pytest.raises(scenes.SceneError):
            scenes.moment(bad, "w")


def test_a_cue_starts_at_a_time_a_scene_frame_or_a_place_in_the_run():
    script = "@0:01.5\nOne.\n@120f [audio/two.wav]\nTwo.\n@3x5b#2+100\nThree."
    one, two, three = scenes.parse(with_definition(BASE, script), "t").cues
    assert (one.seconds, two.seconds, two.file) == (1.5, 2.0, "audio/two.wav")
    assert (three.seconds, three.place) == (None, runs.Position(3, 0x5B, 2, 100)), "a place waits for timed_cues"
    assert three.stamp == "@3x5b#2+100"


def test_a_pan_ends_exactly_on_the_edge():
    spec = scenes.parse(ONE_CAMERA.format(end="for: 1f"), "t")
    path = scenes.camera_path(spec.cameras["cam"], {"overworld": (12288, 1408)})
    assert len(path) == round((12288 - 1920 * 1408 / 1080) / 200 * 60) + 1 == 2936
    assert path[0] == (0.0, 0.0, 1080 / 1408)
    assert abs(path[-1][0] - (12288 - 1920 * 1408 / 1080)) < 1e-6
    assert all(a[0] < b[0] for a, b in zip(path, path[1:]))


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
    path = scenes.camera_path(spec.cameras["cam"], {"overworld": (4096, 1408)})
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
    ("canvases: {a: [{canvas: b}], b: [{canvas: a}]}\n" + BASE, "", "holds or measures itself"),
    ("canvases: {a: [{canvas: overworld, x: b.width}], b: [{canvas: a}]}\n" + BASE, "", "holds or measures itself"),
    ("canvases: {a: [{canvas: overworld, x: nope.width}]}\n" + BASE, "", "no canvas 'nope'"),
    ("canvases: {a: [{canvas: overworld, x: overworld.zoom}]}\n" + BASE, "", "a canvas has left"),
    ("canvases: {a: [{canvas: overworld, x: overworld.width+1}]}\n" + BASE, "", "spaces around"),
    ("cameras: {c: {canvas: overworld, fit: height, start: {left: 0, right: 5}}}\n" + BASE.split("\n")[1], "",
     "one of left and right"),
    ("canvases: {a: [{canvas: overworld-enemies, animation-speed: 0}]}\n" + BASE, "", "is not above 0"),
    ("canvases: {a: [{replay: " + REPLAY + ", mode: boxed}]}\n" + BASE, "", "is not one of follow-room, follow-link"),
    ("canvases: {a: [{replay: replays/nope.tfreplay}]}\n" + BASE, "", "no replay replays/nope.tfreplay"),
    ("canvases: {a: [{replay: " + REPLAY + ", animation-speed: 0.5}]}\n" + BASE, "",
     "unknown key 'animation-speed'"),
    ("canvases: {a: [{canvas: overworld, replay: " + REPLAY + "}]}\n" + BASE, "", "an item is"),
    ("music: {song: overworld}\n" + BASE, "", "background-song"),
    ("background-song: {song: polka}\n" + BASE, "", "background-song.song: 'polka' is not one of overworld"),
    ("background-song: {song: overworld, volume: 2}\n" + BASE, "", "is not between 0 and 1"),
    ("canvases: {a: [{replay: " + REPLAY + ", mode: explode, sound: {effects: true}}]}\n" + BASE, "",
     "an exploded replay plays many moments"),
    ("canvases: {a: [{replay: " + REPLAY + ", sound: {effects: false}}]}\n" + BASE, "",
     "the beep is one of the effects"),
    ("canvases: {a: [{replay: " + REPLAY + ", sound: {songs: false}}]}\n" + BASE, "", "unknown key 'songs'"),
])
def test_errors_say_where(definition, script, message):
    with pytest.raises(scenes.SceneError, match=message) as error:
        scenes.parse(with_definition(definition, script), "t", "/x/t.scene")
    assert str(error.value).startswith("/x/t.scene")
    if script:
        assert str(error.value).split(":")[1].isdigit(), "a script error names its line"
