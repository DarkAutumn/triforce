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
  - Video-only Rust (renders, cameras, the canvas, encoding) is in video-only crates.
  - Video-only Python (the preview GUI, the build of a video) is a library of its own, not part of `triforce`.
- **Video tests are their own suite**: the video-only crates', the video Python library's and the Remotion app's
  tests, run on their own and never by training's suites.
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

- **A render** is pixel-accurate NES output of exactly what it is told to draw, in NES pixels, at no fixed
  resolution and of no fixed shape: "the overworld" is 16 x 8 rooms, "Dungeon 1" is its rooms where they are, not
  their bounding box. Every pixel outside what it draws is transparent. A render has its own clock (frames of its
  replays); a static render is one frame.
- **A camera** is a rectangle over one render, in the render's pixels. It sees what the render drew and transparency
  everywhere else; it never fills anything in. Several cameras can look at one render (the whole map and a close-up
  of one room).
- **The canvas** is always 1920 x 1080 at 60 frames a second: the final YouTube frame. A scene on the canvas is a list
  of cameras, each placed with x, y, z and scale; a higher z is drawn over a lower one, and where a camera is
  transparent the cameras below show through (Dungeon 1's camera over the overworld's: the overworld shows around the
  dungeon's rooms).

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

- Where the canvas is composed (cameras placed and scaled): in Rust, shared by the preview and the final render, with
  Remotion drawing its layers over the result; or as camera videos stacked in Remotion.
- Scaling NES pixels: nearest-neighbour at any scale, or integer scales only.
- Whether cameras move over time (pans, zooms, following Link) and how that is written in the spec.
- The video-only crates: a Cargo workspace of their own (training's `cargo test --workspace` never builds them) or
  members of the main one excluded from its suite.
- How the video Python library reaches video-only Rust: its own pyo3 module, or through `triforce._native`.
- Where the Remotion agent skills live so Claude Code finds them from the repo root.
- Whether the video suite joins `triforce job test` as a suite (`video`) or runs directly.

## Log

- **Nov 27**: the first design meeting; the branch and worktree; this document. The model of renders, cameras and the
  canvas (the owner). The Remotion app moved from `~/src/triforce-video` into `video/remotion/` (reinstalled with
  `npm ci` from the lockfile, compositions listed and a still rendered); the old directory deleted.
