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
- **Expensive renders are cached by content**: a render's key is the hash of its inputs (replay SHA-1s, renderer
  version, parameters), so editing the timeline never re-renders footage that didn't change.

## The model: renders, cameras, the canvas (planned)

```mermaid
flowchart LR
  r1[Render: the overworld<br/>replays + stills, NES pixels] --> c1[Camera 1<br/>rectangle over a render]
  r2[Render: Dungeon 1<br/>irregular shape] --> c2[Camera 2]
  c1 -->|x, y, z, scale| canvas[Canvas<br/>1920 x 1080, 60 fps]
  c2 -->|x, y, z, scale| canvas
  canvas --> yt[YouTube video]
```

- **A render** is pixel-accurate output of exactly what it is told to draw, in NES pixels, at no fixed resolution and
  of no fixed shape. Every pixel outside what it draws is transparent. It is not only gameplay: a render is a set of
  elements placed in its own pixel space, on its own clock, for example
  - rooms, as stills or live from replays ("the overworld" is 16 x 8 rooms; "Dungeon 1" is its rooms where they are,
    not their bounding box), with gameplay stitched across them and no status bar;
  - the game's sprites, animated, at given coordinates and scales (every enemy with its name beside it), drawn from
    the game's own graphics, not from a screen of the game;
  - text fixed in the render ("Dungeon 1" over Dungeon 1's rooms, staying with them as a camera pans past).
  Whether the status bar is part of a render, an element or a render of its own is settled by the first render that
  needs it.
- **A camera** is a rectangle over one render, in the render's pixels, and **moves**: its rectangle is keyframed over
  time (pans, zooms, following Link). It sees what the render drew and transparency everywhere else; it never fills
  anything in. Several cameras can look at one render (the whole map and a close-up of one room). Text can be fixed in
  a camera (it stays put in the camera's view whatever the camera looks at).
- **The canvas** is always 1920 x 1080 at 60 frames a second: the final YouTube frame. A scene is a list of cameras
  placed on it with x, y, z and scale, and canvas text with its own z ("Chapter 1: ..."); a higher z is drawn over a
  lower one, and where a camera is transparent what is below shows through (Dungeon 1's camera over the overworld's:
  the overworld shows around the dungeon's rooms). The canvas is composed in Rust, by one compositor the preview GUI
  and the final render share.
- **Text** has a font, the text, a start frame and a duration, and is fixed at one of three levels: in a render (moves
  and scales with whatever camera looks at it), in a camera, or on the canvas.
- **Time is counted in frames, 60 to the second**, everywhere in the spec: one NES frame is one canvas frame (the
  NES's 60.0988 played at 60, 0.16% slow; the game audio resampled to match). A time may be written in seconds
  (`2.5s`); the spec converts it to frames (150) and frames are what everything downstream sees.
- **Scaling** is nearest-neighbour by whole numbers only for now (a fractional scale is refused); fractional scaling is
  built when a shot needs it.

## The outer definition (planned)

`video/video.yaml`: what the video is, edited by hand, validated by one schema every layer reads. It declares the
renders, the cameras over them, and the timeline: segments in order, each with its scene (cameras on the canvas),
its time in each render, its audio and its script. A first sketch, to be replaced by what we build:

```yaml
renders:
  overworld: {kind: worldmap, level: 0, replays: [replays/...golden...tfreplay], menus: cut, scrolls: stitched}
  d1: {kind: worldmap, level: 1, replays: [...]}
cameras:
  ow-wide: {render: overworld, rect: [0, 0, 4096, 1408]}
  d1: {render: d1, rect: [...]}
segments:
  - id: d1-intro
    from: {event: room-entered, room: '1:0x73'}    # anchors are game events, not frame numbers
    to:   {event: triforce, level: 1}
    scene:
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
a segment, a render or a camera live from the spec, jumps to any time or anchor, steps frame by frame, and shows the
canvas as the final video would. It draws through the same compositor as the final render, so what it shows is what
the video gets.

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
- **Frame rate**: the NES runs 60.0988 frames a second, the canvas 60. One NES frame per canvas frame (0.16% slow)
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
  assets/         gitignored: the content-addressed cache of renders, stems, transcripts (built: empty)
  video.yaml      the outer definition (planned)
  crates/         video-only Rust crates (planned)
  py/             the video Python library: preview GUI, build (planned)
```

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
