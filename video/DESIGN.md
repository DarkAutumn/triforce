# The triforce video: design (living document)

What this is: the tooling that turns this project's replays, maps and narration into a YouTube video. This document
starts as the plan of the first design meeting (Nov 27) and is rewritten as pieces get built: every section says
whether it is **planned**, **building** or **built**, and what was built replaces what was planned (the plan is not
kept beside it; git has it).

## Ground rules

- **The branch `video`** (worktree `../triforce-video`) is merged into `main` from time to time and cut again from
  it, so it stays close to training.
- **Code goes where it belongs, not into one video project.**
  - Reimplemented NES / Zelda rendering (drawing the background, sprites and HUD as layers, a room as a still, room
    and world coordinates) goes into the existing crates beside the rest of the reimplemented game (`zcore`,
    `zelda`, ...), tested in those crates' suites like any other change there.
  - Video-only Rust (renders, cameras, the canvas, encoding) is in video-only crates under `video/crates/`, **members
    of the main Cargo workspace** (decided Nov 27): a training change must at least keep them building, since they
    depend on its crates.
  - Video-only Python (the preview GUI, the build of a video) is a library of its own, not part of `triforce`. It
    reaches video-only Rust through **its own small pyo3 module**, never through `triforce._native`.
- **Video tests are their own suite**: the video-only crates', the video Python library's and the Remotion app's
  tests. Training's suites leave them out (`triforce job test rust` excludes the video crates from its `cargo test
  --workspace` once the first one exists); they run when a `video` branch is complete and merges into `main`, so
  training work stays fast.
- **Pinned dependencies.** npm: exact versions, `package-lock.json` committed, `.npmrc` `save-exact=true`, installs
  by `npm ci`; the Remotion agent skills locked to a commit (`skills-lock.json`). Cargo: `Cargo.lock` committed.
- **Renders and canvases are kept by content** (built for stills in phase 2): a render's key is the hash of its
  inputs (renderer version, the ROM's PRG SHA-1, name, parameters; later replay SHA-1s), a composed canvas's the
  hash of its definition, so editing the timeline never re-renders footage that didn't change. They are kept under
  `video/assets/` (gitignored: drawn from the ROM) as `renders/<name>/<key>.png` + `.json` and
  `canvases/<name>/<key>.png` + `.json` (the definition: every item, a render by its key), read back instead of
  drawn again. A change to what a render draws for the same inputs bumps `assets::RENDERER_VERSION`.

## The model: render, canvas, camera, screen (planned; the owner, Nov 27)

```mermaid
flowchart LR
  r1[Render: the overworld<br/>NES pixels, any shape] -->|x, y, scale, z| cv1[Canvas: the world]
  r2[Render: Dungeon 1] -->|x, y, scale, z| cv2[Canvas: the dungeons]
  r3[Render: Dungeon 2] -->|x, y, scale, z| cv2
  cv1 --> cam1[Camera 1<br/>moving rectangle over a canvas]
  cv2 --> cam2[Camera 2]
  cam1 -->|x, y, z, scale| screen[Screen<br/>1920 x 1080, 60 fps]
  cam2 -->|x, y, z, scale| screen
  screen --> yt[YouTube video]
```

- **A render** is pixel-accurate output of exactly what it is told to draw, in NES pixels, at no fixed resolution and
  of no fixed shape. Every pixel outside what it draws is transparent. There are many. It is not only gameplay:
  - rooms, as stills or live from replays ("the overworld" is 16 x 8 rooms; "Dungeon 1" is its rooms where they are,
    not their bounding box), with gameplay stitched across them and no status bar;
  - the game's sprites, animated, at given coordinates and scales (every enemy with its name beside it), drawn from
    the game's own graphics, not from a screen of the game;
  - text fixed in the render ("Dungeon 1" over Dungeon 1's rooms, staying with them as a camera pans past).
  Whether the status bar is part of a render, an element or a render of its own is settled by the first render that
  needs it.
- **A canvas** holds N renders and/or other canvases, each placed with x, y, scale and z; it has any size and shape.
  No recursion: a canvas never contains itself, directly or through another. Example: the dungeons canvas holds one
  render per dungeon at its place in the levels' grids.
- **A camera** is a rectangular viewport into one canvas, with a position and a zoom, and **moves**: keyframed over
  frames (pans, zooms, following Link). It sees what the canvas holds and passes transparency through everywhere
  else; it never fills anything in. Several cameras can look at one canvas (the whole map and a close-up of one room).
  Text can be fixed in a camera (it stays put in the camera's view whatever the camera looks at).
- **The screen** is the singleton: always 1920 x 1080 at 60 frames a second, the final YouTube frame. A scene places
  cameras on it with x, y, z and scale, and screen text with its own z ("Chapter 1: ..."); a higher z is drawn over a
  lower one, and where a camera is transparent what is below shows through. Canvases and the screen are composed in
  Rust, by one compositor the preview GUI and the final render share.
- **Dim and transparency, both**, each a float in [0, 1] on anything placed on a canvas. **Dim** fades it toward a
  colour (black by default; 1 is all that colour). **Transparency** scales its alpha (1 is invisible: what is below
  shows). "Everything but Dungeon 5" can be dimmed, made see-through, or both.
- **Text** has a font, the text, a start frame and a duration, and is fixed at one of four levels: in a render, on a
  canvas (both move and scale with whatever camera looks at them), in a camera, or on the screen.
- **Time is counted in frames, 60 to the second**, everywhere in the spec: one NES frame is one screen frame (the
  NES's 60.0988 played at 60, 0.16% slow; the game audio resampled to match). A time may be written in seconds
  (`2.5s`); the spec converts it to frames (150) and frames are what everything downstream sees.
- **Scaling** (the owner, Nov 27, after zooming the viewer far out: nearest-neighbour shimmered and lost lines):
  **cameras zoom by any amount**, canvas items by whole numbers only (a fractional item scale waits for a shot that
  needs it). A camera's output pixel is the area-weighted average of the picture pixels it covers, in linear light
  with premultiplied alpha (`camera::Camera::shoot` over a `camera::Pyramid` of 2 x 2 halvings): zoomed out it
  averages (no shimmer or moiré, thin lines fade instead of blinking), zoomed in by a fraction NES pixels stay sharp
  blocks with one mixed pixel at a boundary, and a whole-number zoom on whole pixels is exactly nearest-neighbour
  (tested). The viewer's window is a camera and draws through it (a 1600 x 900 shot in about 17 ms).

## Phases (the owner, Nov 27; a checkpoint with him after each)

1. **Rooms from the ROM** (built, at the owner's checkpoint): every room drawn from its tile map and the game's tiles
   (reusable tile helpers, `zelda::graphics`), dungeon rooms lit or unlit (default lit; ignored for rooms always lit),
   the viewer `video-view.py` (pan and zoom as `zelda-map.py`), the renders `overworld` and `dungeons`.
2. **Per-dungeon renders and the canvas** (built, not yet reviewed by the owner): `dungeon1`-`dungeon9`, each the
   bounding box of its rooms, transparent outside them; the canvas `dungeons` (8192 x 1408) of the nine at their
   grid places, z 0, composes byte for byte to part 1's `dungeons` (a test); dim and transparency of all but one
   (`canvas.focus("dungeon5", dim, transparency)`, Rust and Python); renders and composed canvases kept as durable
   artifacts.
3. **Animation and enemies**: every background that animates in the game animated (checked in the running game
   first: `zelda-asm` names none); each room's enemies as renders, still but animated (Keese flapping), at the game's
   start positions for a chosen spawn configuration.
4. **Rooms as canvases, fast**: the overworld a canvas of room renders, each dungeon a canvas of rooms, the dungeons
   canvas of those; enemies as renders at a higher z, toggleable; dim all but one; everything in seconds (Rust blits,
   CUDA allowed).

## The outer definition (planned)

`video/video.yaml`: what the video is, edited by hand, validated by one schema every layer reads. It declares the
renders, the canvases that place them, the cameras over the canvases, and the timeline: segments in order, each with
its scene (cameras on the screen), its time in each render, its audio and its script. A first sketch, to be replaced
by what we build:

```yaml
renders:
  overworld: {kind: worldmap, level: 0, replays: [replays/...golden...tfreplay], menus: cut, scrolls: stitched}
  d1: {kind: worldmap, level: 1, replays: [...]}
canvases:
  world: [{render: overworld, x: 0, y: 0, z: 0, scale: 1}, {render: d1, x: 0, y: 1500, z: 1, scale: 1, dim: 0.5}]
cameras:
  ow-wide: {canvas: world, rect: [0, 0, 4096, 1408]}
  d1: {canvas: world, rect: [...]}
segments:
  - id: d1-intro
    from: {event: room-entered, room: '1:0x73'}    # anchors are game events, not frame numbers
    to:   {event: triforce, level: 1}
    screen:
      - {camera: ow-wide, x: 0, y: 0, z: 0, scale: 3}
      - {camera: d1, x: 1200, y: 100, z: 1, scale: 5}
    audio: {game: {music: continuous, effects: true}, voice: vo/d1-intro.wav}
    script: |
      Dungeon 1 ...
```

- **Anchors are game events** (room entered, route step, death, triforce, item), resolved through each render's
  sidecar (below), so re-rendering with menus cut or scrolls stitched doesn't move every time after it.
- **The script lives with its segment.** Once narration is recorded, whisper's word timestamps are aligned to the
  script; a segment's length can follow its narration, and a callout can be anchored to a word.

## The preview GUI (Python, planned)

What a piece will look like without rendering a video file: a PySide6 tool of its own (not `play-zelda.py`) that plays
a segment, a render, a canvas or a camera live from the spec, jumps to any time or anchor, steps frame by frame, and
shows the screen as the final video would. It draws through the same compositor as the final render, so what it shows
is what the video gets. The first piece of it is `video/video-view.py RENDER` (built in phase 1): one render, pan and
zoom.

## Renders in detail (planned)

The building block is a **layered frame**: for every emulated frame, the background (the playfield from the
nametables and palette), the sprites (OAM and CHR) and the HUD apart, instead of the PPU's one composited picture,
read through the PPU's existing peeks (`Ppu::ppu_bus_peek`, `chr_peek`, the OAM) without changing the machine. From
layers:

- **A room as a still**: the background layer of the room's first playable frame (`$12 == 5`): the room as the game
  draws it, no Link, no monsters. Replaces `screens/` (zelda-map.py's walk-in screenshots) for the video.
- **A room as a living thing**: `zelda-asm/`'s documents name no animated background tiles in a room (no CHR swaps;
  the palette changes named are the flute's pond and the end-of-level flash; to confirm in the game), so "living"
  means the background changes by events: doors and shutters opening, bombed walls, burned bushes, pushed blocks and
  gravestones, dark rooms lit. The background layer of the live game shows these by itself; a still is for rooms no
  replay is in.
- **No sprite flicker**: the game flickers sprites past eight on a line; a layer renderer can draw them all (faithful
  or clean, an option).
- **Stitched scrolls**: rooms laid side by side in world coordinates; the scroll frames (game mode 7, the dungeon door
  walk-throughs) are cut and Link walks across the seam, the room left behind going on as a still. Link's world
  position is continuous across the edge, so the cut is the scroll and nothing else.
- **Menus**: the sub-screen frames (B-item changes, the recorder's frozen frames) found from RAM and cut, kept or
  played fast.
- **Sidecars**: every render writes a JSON index beside its frames: render frame -> (replay, replay frame, room, route
  step, events). The spec's anchors and the timeline's callouts read it.
- **Game audio as stems**: music and effects apart through `zcore::tracks` (as `create-video.py --split-audio`).
  Effects are cut with their frames (short crossfades at the cuts); music is rendered continuous for the segment so a
  cut doesn't jump the song.
- **Frame rate**: the NES runs 60.0988 frames a second, the screen 60. One NES frame per screen frame (0.16% slow)
  and the game audio resampled to the same clock, so picture and sound stay together over long segments.

`crates/theater` (play-zelda's grid and `create-video.py`'s renderer) is the existing art here and is reused where it
fits. `create-video.py` stays until the new path covers what it does (a grid of replays, sound, `--thoughts`,
`--controller`), then is removed.

## Remotion (planned)

Remotion 4.0.547 (`video/remotion/`, scaffolded Blank TypeScript). It is the layer for what a browser draws well:
titles, captions, callouts, charts, transitions, the narration mix. It never emulates and never scales NES pixels
itself; game footage reaches it as finished video.

## Audio (planned)

The narration chain of `~/remotion-arch-install.md` "Reference: default audio processing chain": denoise
(deep-filter), high-pass, EQ for depth (pitch only with the owner's approval), compress, de-ess, loudness to -14 LUFS
/ -1 dBTP; per-clip notes in `video/audio/analysis/`. `video/audio/raw/` is never modified. Tools installed Nov 27:
whisper-cpp (`whisper-cli`, CPU), `ggml-large-v3-turbo` (`~/.local/share/whisper.cpp/models/`), deep-filter 0.5.6,
ffmpeg-normalize, auto-editor, sox, rubberband.

## Directory layout

```
video/
  DESIGN.md       this document (built)
  remotion/       the Remotion app; its agent skills in .claude/skills (built: moved here Nov 27)
  audio/          gitignored: raw/, work/, out/, transcripts/, analysis/ (built)
  assets/         gitignored: renders and composed canvases by key (built: phase 2), later stems, transcripts
  video.yaml      the outer definition (planned)
  crates/         video-only Rust crates: video-render (renders), video-py (the pyo3 module trivideo._video)
                  (built: phase 1)
  py/             the video Python library trivideo (built: phase 1)
  video-view.py   the viewer of one render, pan and zoom (built: phase 1)
```

Building and testing (directly, not through the job queue, until the owner says otherwise):

- `trivideo`: `cd video/py && VIRTUAL_ENV=$PWD/../../.venv ../../.venv/bin/maturin develop --release` (installs
  `trivideo` editable into the checkout's venv; `video-view.py` also finds it by path).
- The viewer: `.venv/bin/python video/video-view.py NAME [--unlit] [--screenshot PATH]`, NAME a render (`overworld`,
  `dungeons`, `dungeon1`-`dungeon9`, `tiles-overworld`, `tiles-dungeon`) or `canvas:dungeons` (with `--focus
  dungeon5 --dim D --transparency T`).
- From Python: `trivideo.render(name, lit=True)`; `c = trivideo.canvas('dungeons')`, `c.focus('dungeon5', dim=0.7,
  transparency=0.3)`, `c.set('dungeon5', z=1, scale=2, dim_color=(0, 0, 64))`, `c.compose()`; `trivideo.assets_dir()`
  (`$TRIVIDEO_ASSETS` overrides it).
- The video suite: `cargo test --profile release-tests -p video-render`. The room decoding itself is tested in
  zelda's suite: `cargo test --profile release-tests -p zelda --features zelda/zcore --test room_graphics` (every
  named state that reaches a room in play: its tile map, attribute bytes, background palette and patterns against
  RAM and the PPU, and the pixels of four rooms a level against the screen).

## Open questions

- How keyframed camera moves are written in the spec (and eased).
- Fonts: the game's own font from its CHR, TTF fonts, or both; how text scales in a render.
- The status bar (first render).
- Where the Remotion agent skills live so Claude Code finds them from the repo root.
- Whether the video suite joins `triforce job test` as a suite (`video`) or runs directly.

## Log

- **Nov 27**: the first design meeting; the branch and worktree; this document. The model of renders, cameras and the
  canvas (the owner). The Remotion app moved from `~/src/triforce-video` into `video/remotion/` (reinstalled with
  `npm ci` from the lockfile, compositions listed and a still rendered); the old directory deleted. Decided: the
  canvas composed in Rust; whole-number nearest-neighbour scaling until fractional is needed; cameras move; text in
  renders, cameras and on the canvas; time in frames at 60 (seconds converted); renders as elements, not only
  gameplay; video crates in the main workspace, out of training's suite; the video Python library's own pyo3 module.
- **Nov 27, later**: the owner's four concepts replace the three (render, canvas, camera, screen: the old canvas is
  the screen, and a canvas now places renders and canvases); dim and transparency both kept; the four phases, each
  ending in a checkpoint with him. Phase 1's plan: rooms decoded from the ROM in Rust (`zelda::graphics`, proven
  against the emulator by `crates/zelda/tests/room_graphics.rs`), no ROM-derived data committed; `dungeons` is two
  16 x 8 grids side by side (levels 1-6, levels 7-9), no cellars; doors closed and secrets unfound in stills.
- **Nov 27, phase 1 built**: `zelda::graphics` (tiles, level blocks and info, the level's rooms as `romdata.Level`
  finds them, the tile map by ports of `RoomLayout_LayOutRoomOW`/`Secret_RestoreStairsOW` and the dungeon walls,
  doors and floor, the attribute bytes, the palette) matches the game in all 1723 named states that reach a room in
  play (all ten levels; 120 in dark rooms, every one unlit) and the screen pixel for pixel in 40; `video-render`
  (`overworld` 4096 x 1408, `dungeons` 8192 x 1408 with 236 rooms, two tile sheets) in about 50 ms; `trivideo` and
  `video-view.py`. `Rom::prg` is public; training's `CARGO_TEST` excludes the video crates.
- **Nov 27, phase 2 built** (the owner: "keep going another phase", phase 1 not yet reviewed): the renders
  `dungeon1`-`dungeon9` and `dungeon_origin`; `canvas::Canvas` (items with x, y, whole-number scale, z, dim toward a
  colour, transparency; composed lowest z first, straight-alpha over, clipped; children held by value, so a canvas
  can't contain itself); `assets::Assets` (the durable artifacts above); the canvas `dungeons` equal to the
  `dungeons` render byte for byte, lit and unlit; `focus` tested to leave Dungeon 5 as it is and dim the rest to
  black or hide it. The canvas from nothing in 0.34 s, from its artifacts in 0.16 s (16 MB on disk).
