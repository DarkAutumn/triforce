# The triforce video: design (living document)

What this is: the tooling that turns this project's replays, maps and narration into a YouTube video. This document
starts as the plan of the first design meeting (Nov 27) and is rewritten as pieces get built: every section says
whether it is **planned**, **building** or **built**, and what was built replaces what was planned (the plan is not
kept beside it; git has it).

## Ground rules

- **Everything video lives under `video/`** (the branch `video`, worktree `../triforce-video`). The branch is merged
  into `main` from time to time and cut again from it, so it stays close to training.
- **Video tests are their own suite.** Nothing under `video/` is in the Cargo workspace, `pytest tests` or any suite
  of `triforce job test`, and training work never runs them. A change the video work needs in a crate training uses
  (`zcore`, `replay`, `zelda`, ...) goes into that crate with its tests in that crate's suite, as any change would.
  The cost: a training-side change can break the video code unnoticed until the video suite runs; the video suite is
  run after every merge of `main` into `video`.
- **Read-only toward the game crates.** The video code reads machine state (RAM, nametables, palette, CHR, OAM)
  through the existing peek APIs; it adds nothing to `MachineState`, replays or the hot path of the emulator.
- **Pinned dependencies.** npm: exact versions, `package-lock.json` committed, `.npmrc` `save-exact=true`, installs by
  `npm ci`; the Remotion agent skills locked to a commit (`skills-lock.json`). Cargo: `Cargo.lock` committed.
- **Expensive renders are cached by content**: a render's key is the hash of its inputs (replay SHA-1s, renderer
  version, parameters), so editing the timeline never re-renders footage that didn't change.

## The layers

```mermaid
flowchart LR
  spec[video.yaml<br/>the outer definition] --> build[video build]
  replays[(tfreplays)] --> frames
  rom[(ROM)] --> frames
  build --> frames[frame renderer<br/>Rust: layered NES frames,<br/>rooms, world map, stitched scrolls]
  build --> qt[Qt overlays<br/>Python: thoughts, map overlays]
  build --> audio[audio chain<br/>whisper, deep-filter, ffmpeg]
  frames --> assets[(cached assets<br/>video + sidecars)]
  qt --> assets
  audio --> assets
  spec --> remotion[Remotion compositions<br/>timeline, text, transitions, mix]
  assets --> remotion
  remotion --> out[final render]
```

1. **The outer definition** (`video/video.yaml`, planned): what the video is. Segments in order, each with its
   source, its cut, its audio and its script. Edited by hand; validated by one schema read by every layer.
2. **Footage generation** (planned): everything that needs the emulator, done offline into files: a Rust tool
   (below) for game frames and game audio, Python/Qt for what is already drawn with Qt (`triforce/thoughts.py`,
   `zelda-map.py`'s overlays).
3. **Composition** (Remotion, planned): reads the spec and the assets' sidecars, lays out the timeline, and draws
   what the browser draws well: titles, captions, callouts, transitions, charts, the audio mix.
4. **Audio** (planned): narration cleaned by the chain in "Audio" below; game sound as stems.

Remotion never emulates and never composites big game frames per pixel: Chrome is slow at it. Game footage reaches
it as finished video (with alpha where it is an overlay) through `<OffthreadVideo>`.

## Directory layout (planned)

```
video/
  DESIGN.md           this document
  video.yaml          the outer definition (one per video, if there is ever more than one: video/<name>.yaml)
  schema/             the spec's schema (JSON Schema; zod in TS and serde in Rust generated or checked against it)
  remotion/           the Remotion app: package.json, package-lock.json, .npmrc, src/ (compositions, scenes)
  render/             Rust: its own Cargo workspace (path dependencies on ../crates/*), not the repo's
  py/                 Python: the Qt overlay renderer, the `video` command, the audio chain wrappers
  tests/              the video suite (pytest), beside render/'s cargo tests and remotion/'s tests
  assets/             gitignored: the content-addressed cache of renders, stems, transcripts
  audio/              gitignored: raw/ (never modified), work/, out/, transcripts/, analysis/
```

## The outer definition (planned)

A timeline of segments. A first sketch of a segment:

```yaml
- id: d3-first-look
  source:
    kind: replay              # replay | worldmap | room | remotion | footage
    replays: [replays/2.0.0.7_d3first_golden_..._160248f.tfreplay]
    from: {event: room-entered, room: '3:0x7c'}     # anchors are game events, not frame numbers
    to:   {event: triforce, level: 3}
    menus: cut                # cut | keep | fast
    scrolls: stitched         # stitched | game
    speed: 1.0
  layout: {scene: GameAndMap, map: overworld}
  audio:
    game: {music: continuous, effects: true}
    voice: vo/d3-first-look.wav
  script: |
    Dungeon 3 is where the route starts ...
```

- **Anchors are game events** (room entered, route step, death, triforce, item), resolved through the render's
  sidecar (below), so re-rendering with menus cut or scrolls stitched doesn't move every timestamp after it.
- **The script lives with its segment.** Once narration is recorded, whisper's word timestamps are aligned to the
  script text; a segment's length can follow its narration, and callouts can be anchored to a word.
- Remotion reads the spec at `calculateMetadata` time, so the composition's length comes from it.

## The frame renderer (Rust, planned)

The building block is a **layered frame**: for every emulated frame of a replay, the background (playfield from the
nametables and palette), the sprites (OAM and CHR) and the HUD apart, instead of the PPU's one composited picture.
It is read from the machine through the existing peeks (`Ppu::ppu_bus_peek`, `chr_peek`, the OAM), so the core is
untouched. From layers:

- **A room as a still**: the background layer of the room's first playable frame (`$12 == 5`): no Link, no monsters,
  the room as the game draws it. This replaces `screens/` (zelda-map.py's walk-in screenshots) for the video.
- **A room as a living thing**: `zelda-asm/`'s documents name no animated background tiles in a room (no CHR swaps;
  the palette changes named are the flute's pond and the end-of-level flash; to confirm in the game), so "living"
  means the background changes by events: doors and shutters opening, bombed walls,
  burned bushes, pushed blocks and gravestones, the flute's pond, dark rooms lit, the end-of-level flash. The
  background layer of the live game shows all of these by itself; a still is only for rooms no replay is in.
- **No sprite flicker**: the game flickers sprites past eight on a line; a layer renderer can draw them all (an option:
  faithful or clean).
- **Stitched scrolls**: rooms laid out side by side in world coordinates; the scroll frames (game mode 7, the dungeon
  door walk-throughs) are cut and Link walks across the seam on the stitched background, the room left behind going
  on as a still (or as its last live background). Link's world position is continuous across the edge, so the cut is
  the scroll and nothing else.
- **Menus**: the sub-screen frames (B-item changes, the recorder's frozen frames, `menu_frames`) found from RAM and
  cut, kept, or played fast, per segment.
- **The world map**: every room of a level (the overworld is 16 x 8 rooms of 256 x 176 = 4096 x 1408 pixels, a little
  over 4K's width at 1:1) drawn as its still, and each room with gameplay in a set of replays drawn from them,
  synchronised on a common clock.
- **Sidecars**: every render writes beside its video a JSON index: output frame → (replay, replay frame, room, route
  step, events). The spec's anchors and Remotion's callouts read it.
- **Game audio as stems**: music and effects apart through `zcore::tracks` (as `create-video.py --split-audio`).
  Cutting frames cuts sound: effects are cut with their frames (short crossfades at the cuts), music is rendered
  continuous for the segment so a cut doesn't jump the song.
- **Frame rate**: the NES runs 60.0988 frames a second; the video is 60. One NES frame per video frame (0.16% slow,
  invisible) and the game audio resampled to the same clock, so picture and sound stay in sync over long segments.

`crates/theater` (play-zelda's grid, `create-video.py`'s renderer) is the existing art here; what it already does
well is reused rather than written again.

## The Qt overlays (Python, planned)

What is drawn with Qt today and would be costly to redo in the browser: the agent's thoughts (`triforce/thoughts.py`),
`zelda-map.py`'s overlays (deaths, reach, labels, route arrows). Rendered offscreen (`QT_QPA_PLATFORM=offscreen`) to
transparent video or PNG sequences with the same sidecar index, composited in Remotion.

`create-video.py` stays until the new path covers what it does (a grid of replays, sound, `--thoughts`,
`--controller`), then is removed.

## Audio (planned)

The narration chain of `~/remotion-arch-install.md` "Reference: default audio processing chain": denoise
(deep-filter), high-pass, EQ for depth (pitch only with the owner's approval), compress, de-ess, loudness to -14 LUFS
/ -1 dBTP; per-clip notes in `audio/analysis/`. Tools installed Nov 27: whisper-cpp (`whisper-cli`, CPU),
`ggml-large-v3-turbo`, deep-filter 0.5.6, ffmpeg-normalize, auto-editor, sox, rubberband.

## Tests (planned)

The video suite, run on its own: `cargo test` in `video/render`, `pytest video/tests`, the Remotion app's tests and a
smoke render of a still. What is worth testing: the spec's validation (a bad anchor fails with its segment named),
anchor resolution against a sidecar, the layered renderer against the PPU's own frame (background + sprites over
the HUD must equal the game's picture, pixel for pixel, on corpus replays), the stitched-scroll cut (Link's world
position continuous across a seam), render cache keys (a changed input re-renders, an unchanged one doesn't).

## Open questions

- Is `video.yaml` the right outer form, or should the outer definition be TypeScript in the Remotion app?
- Many replays in one room of the world map: one replay per room, ghosts, or a grid inside the room?
- Where the Remotion agent skills live so Claude Code finds them when working from the repo root.
- Whether the video suite joins `triforce job test` as a suite of its own (`video`) or runs directly.

## Log

- **Nov 27**: the design meeting; the branch and worktree; this document. Remotion 4.0.547 scaffolded (Blank,
  TypeScript) at `~/src/triforce-video` with the audio toolchain; to be moved under `video/remotion/`.
