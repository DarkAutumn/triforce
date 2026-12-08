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
  tests. Training's suites leave them out (`triforce job test rust` excludes `video-render` and `video-py` from its
  `cargo test --workspace`); they run when a `video` branch is complete and merges into `main`, so
  training work stays fast.
- **Pinned dependencies.** npm: exact versions, `package-lock.json` committed, `.npmrc` `save-exact=true`, installs
  by `npm ci`; the Remotion agent skills locked to a commit (`skills-lock.json`). Cargo: `Cargo.lock` committed.
- **Renders and canvases are kept by content** (built for stills in phase 2): a render's key is the hash of its
  inputs (renderer version, the ROM's PRG SHA-1, name, parameters; later replay SHA-1s), a composed canvas's the
  hash of its definition, so editing the timeline never re-renders footage that didn't change. They are kept under
  `video/assets/` (gitignored: drawn from the ROM) as `renders/<name>/<key>.png` + `.json` and
  `canvases/<name>/<key>.png` + `.json` (the definition: every item, a render by its key), read back instead of
  drawn again. A change to what a render draws for the same inputs bumps `assets::RENDERER_VERSION`.

## The model: render, canvas, camera, screen (the owner, Nov 27; render, canvas and camera built, the screen planned)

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
3. **Animation and enemies** (built, not yet reviewed by the owner): no background animates in Zelda 1 play, checked
   once in the running game (a probe, not kept: 213 rooms, 80 on the overworld with its water, five idle seconds
   each, the background palette and patterns never change; the one palette change is Ganon's room fading in once, a
   scene). Each room's monsters (`zelda::graphics::monsters::room_monsters`: the room's list,
   `Spawn_AssignPositions`, edge walk-ins and the per-type inits, for a chosen `SpawnConfig`: how Link arrives,
   `SpawnCycle`, `CurEdgeSpawnCell`) stand at their start, animating in place as in the game
   (`zelda::graphics::sprites::idle_animation` over `draw_object`, from the level's sprite patterns and the room's
   sprite palette). Proven against the emulator: every slot's type, start and facing in 1,701 room entries (7,188
   slots, 54 types; `room_monsters`), the sprite patterns and palettes of 1,723 rooms and 764,137 object draws equal
   to the OAM the game wrote (59 types; `room_sprites`). Approximated: facings the game draws at random (a fixed
   default), Manhandla still (it animates by random movement), Keese and Peahat flapping at their top speed. Not
   drawn at the start, as in the game: Leevers, Zoras, Wallmasters, Red Wizzrobes, Ganon, worm segments not out yet.
   In video-render each monster is an animation (`enemies::room_enemies`), kept per room as a durable artifact.
4. **Rooms as canvases, fast** (built, not yet reviewed by the owner): `room-L-RR` renders; the canvases `overworld`
   (its 128 rooms) and `dungeonN` (its rooms in their bounding box), and beside each its monsters as a canvas of
   their own, the same size (`overworld-enemies`, `dungeonN-enemies`, `dungeons-enemies`: one item a room, named as
   the room), laid over the map on a layer above it (since the replays: before, an `enemies` item inside each map);
   `dungeons` the canvas of the nine dungeon canvases (byte for byte the `dungeons` render, as are `dungeonN` and
   `overworld` their renders: tests); `focus(paths, dim, transparency)` at any depth (`dungeon5`, or
   `map/room-0-67` and `enemies/room-0-67` together). A `stage::Stage` (called `Scene` until Nov 28) makes a
   canvas ready for cameras: what never changes is composed once into one picture (so rooms
   join without seams at any zoom), each animation keeps a pyramid a frame, and a shot resamples those layers
   through the camera at frame t (at a whole-number zoom it equals the composed canvas: a test). Measured: all 11
   canvases built from nothing in 0.28 s (364 room renders and 364 rooms' monsters drawn and kept, 13 MB), from
   their artifacts in 0.17 s; a stage in 0.2-0.5 s; a 1920 x 1080 shot of the whole overworld at any frame 17.5 ms,
   of the dungeons zoomed 2.7x 27 ms. The viewer plays at 60 frames a second at 1920 x 1080 (measured: 60 paints a
   second, 5.5 ms a paint on the overworld, 7 ms on the dungeons): a still camera shoots again only the pixels of
   the animations whose frame changed (`Stage::shoot_after`, equal to a full shot: a test); the animations' frame
   lengths are the game's (measured in play: walkers and Octoroks 6 frames, Darknut, Stalfos, Like-Like 8, Vire and
   Rope 10, Tektite 16, Keese about 3).
5. **Replays** (built Nov 27, the owner's ask after phase 4; not yet reviewed): a `TFREPLAY` played on the emulator
   as a **live render** (`canvas::Live`: drawn when a frame is asked for, a picture and where it sits, or nothing),
   in one of two modes (`video_render::replays`):
   - **As played**: the whole 256 x 240 screen, status bar and all, what `play-zelda.py` shows.
   - **Overlay**: only the play area (256 x 176) in the **world** (`video_render::world`: one coordinate space, the
     overworld's 16 x 8 rooms at the top, the dungeons' two grids a room's height below, 8192 x 2992) at the room it
     shows: over the overworld the room 0x77 is replaced by the game while Link is in it, then 0x78 when he walks
     on; a room scroll slides it between the two rooms as the screen does. Where it is comes from RAM: the level and
     `RoomId`, during a scroll the room it started from and the scroll registers as the frame before left them (a
     frame's picture is drawn with what the NMI and the status-bar split hand the PPU: the previous frame's values;
     taken from the frame itself, a horizontal scroll sat 2-4 pixels ahead) and only while the split is on
     (`IsSprite0CheckActive`) past the scroll's submode 0 (horizontal: `CurHScroll` and the odd name table, 0 -> 256
     going right, 508 -> 256 going left; vertical: `VScrollAddr`'s tile row through the stacked name tables, 8 -> 30
     going down, 30 -> 8 going up, the play area's top line showing the row's line 5: the split writes the address
     mid-frame, three lines above the play area, at fine Y 2), held at the room left during a scroll's init (the
     walk out through a dungeon door, a whirlwind setting off), the stairs and the first frames into a cellar or a
     cave; nothing is drawn but in the room modes (no title, file select, level load, menus), nor while a level's
     curtain is still closed. Caves and cellars draw at their room's place.
   Either leaves out of its timeline, on request, the **menuing** (`SubmenuState` != 0 or the Select pause; always
   in an overlay) and the **room scrolls** (game mode 7); its frame `t` is then the `t`-th frame kept. It seeks both
   ways: a mark every 600 replay frames (`replay::Player::mark`, `restore_mark`), so going back costs at most 600
   frames of emulation (the emulator runs about 4,400 frames a second unrendered); another way of drawing the same
   replay (`ReplayRender::reopen`, the viewer's mode and skip switches) takes the marks along and is there at once.
   Proven on the corpus's golden run
   (`golden-d3first-51-networks`, power on to the end, 153,136 frames; `video-render --test replays`): as played is
   the emulator's screen frame by frame, forward and back; the skips leave out exactly the 7,159 menuing frames and
   the scrolls, to the replay's end; the overlay's picture lies on its rooms' renders (up to the palette, which a
   dark room changes) in every frame sampled through the run's first 60,000, mid-scroll ones included, and a
   mid-scroll frame matches the rooms best where it is placed, not 1, 2, 4, 5 or 8 pixels off (2,019 of 2,030; the
   rest repeating floors and dark rooms). An overlay opens at its first frame that shows a room (a power-on replay
   shows none for its first 17,193 frames: the title, the file select, the name). Sound is not
   rendered yet: when it is, the music runs from the render's first frame on the game's own timeline, a skipped menu
   or scroll never making the song jump, and the effects line up with the frames shown.
6. **The monsters a replay meets** (built Nov 27, the owner's ask after the replays; not yet reviewed): a replay's
   **index** (`video_render::visits`, kept as an artifact: one pass over the replay, some 25 seconds) holds every
   frame's flags (menuing, scrolling) and every **visit** (from the frame `Room_EnterCommon` runs to the next
   visit's; the golden run has 256) with the monsters the game spawned in it: each slot typed at the entry, taken on
   the frame its init ran, where the game put it (proven: in 17,678 frames of spawn clouds through the run, every
   cloud stands where its monster was taken). The canvas `replay_enemies` (the world's size) shows, on a replay
   render's own timeline, in each room the monsters of its **next visit**: before the first visit the first's, from
   the end of each visit the next's, none while the replay is in the room, none after its last visit; rooms never
   visited stay empty; cellars and caves (no place of their own) are left out. Each visit's set is an item shown
   for a time (`canvas::Item::during`, which stages honour: a layer comes and goes, and a still camera shoots again
   only where it did). **Spawn clouds** instead: each monster the game would show as its spawn cloud at its fullest,
   held (`zelda::graphics::sprites::spawn_cloud`, `Anim_DrawCloud`: the bomb's dust, image 1 of 3, sprite palette
   1); proven against OAM (132,378 clouds of the named states, `room_sprites` `spawn_clouds_match_the_game`). It is
   its own canvas, a layer apart from the maps' monsters.
7. **A camera that follows Link** (built Nov 27, the owner's ask; not yet reviewed): the replay's index also keeps,
   each frame, the centre of Link's sprite in the world as the overlay draws it (the frame's place plus his position
   the frame before: the sprite DMA, like the scroll, hands the PPU what the frame before left).
   `visits::follow_path` makes a camera's path from it on a render's timeline: Link exactly in the middle, but for
   his jumps; a jump of more than 4 pixels in a frame (a doorway with the room scrolls left out: 16; a knock back) is
   taken out and put back as a glide eased over the 32 frames around it, so the camera keeps moving the way he goes
   and never steps back; a jump of more than 64 (into a cave or a cellar, the screen wrap, a whirlwind) is a cut. A
   moment drawn elsewhere (the first frames into a room draw him where he stood in the room left, up to four
   frames: away by more than a cut and back) is bridged along his walk, or held when he comes back a jump away.
   Proven on the golden run with the menus and
   the scrolls left out (`video-render --test replays`): the index's Link is the render's frame by frame, Link is
   exactly centred in 90% of frames, the camera moves at most 5 pixels a frame (Link's own fastest move and a
   glide's steepest), and through all 154 doorways Link walks straight through, the camera never moves back. A
   camera moving on whole output pixels reuses its last shot shifted (`Camera::shift_from`: each output pixel's
   footprint is taken from the camera's place in output pixels, so the shifted picture is bit for bit the new one,
   a test), and an output pixel inside one source pixel takes it as it is: following Link at 3x, a 1920 x 1080 shot
   with the replay moving costs about 11 ms (40 before) on the busy machine, the viewer about 54 paints a second.

## Scenes (built Nov 28: the format, the screen, the stand-in voice, `video/view.py`)

The video is made of **scenes** (the owner also says segments), one text file each, `video/scenes/<name>.scene`,
edited by hand in any editor: YAML on top (canvases, cameras, panels, shots), a line `---`, then the **script** as
plain prose. The owner, Nov 28: "editable by me [...] crack open notepad and go to work", the script never inside code.

- **Canvas**: as in "The model". `overworld`, `dungeons`, `dungeon1`-`dungeon9` and each one's `-enemies` layer are
  built in (named, never defined); a scene defines only the canvases it composes, as a list of items, each at x, y,
  z, scale, with `dim` and `transparency`: `- canvas: NAME` (with `animation-speed`: 1 the game's, 0.5 half), or
  `- replay: PATH` (relative to the checkout): `mode: follow-room` or `follow-link` (only the play area, over the room
  it is in, in world coordinates, a camera following it on the room or on Link: "Following a run"; until Nov 30 one
  mode, `overlay`, the owner: "confusing"; `hold-rooms: true` holds each room it leaves, "Following a run") or
  `as-played` (the whole screen, a 256 x 240 box at x, y); `menus: false`
  and `scrolls: false` leave the menuing and the room scrolls out; `start` a replay frame, `first-drawn` (the
  default: the first frame that draws anything) or a place in the run (below: `start: 3x4d-10`);
  `skip-title-screen: true` instead of `start` (the owner, Nov 29: "skip the big sit where we wait on the main
  menu"): from the game's start, the first frame past the title and the file menu, just after Start is pressed on
  the file to play (`Moments::started`; the full run's: frame 4073, 108 frames before Link can move). A replay plays
  on the scene's clock (frame t of the scene is its frame t; one a camera jumps to, from the jump's frame: "Following
  a run"). `name:` names it for cameras, jumps and panels; `until:` a place in its run where it stops drawing (the
  owner: "each replay has its own end"); `play:` its stretches played faster, slower or with other sound, `- {from:
  3x3d, to: 4x71, speed: 3, sound: {effects: false}}` (speed 3: every third frame; 0.5: slow motion, each frame shown
  twice, its game sound stretched over both, an octave lower (the owner, Dec 1); at least 1/60, a game frame a second;
  `sound` the parts changed, the rest the replay's own; both back to the replay's own at `to`). view.py's + and -
  play on top of it (0.5 at 30 frames a second: a quarter of the game's). A canvas is the size of the canvases on it; a
  replay draws over them wherever it goes. **An item's x and
  y, and a camera's anchors, may measure canvases** (the owner, Nov 29: "I'd like it expressed that way in the yaml
  too, not a hard value"): a number or a sum of numbers and `<canvas>.<left|top|width|height|right|bottom>` with
  spaces around ` + ` and ` - ` (`x: overworld-alive.width`), worked out once every canvas's size is known; a
  canvas placed by its own size is an error.
- **Explode** (`mode: explode`, the owner Nov 29): every room the replay plays in, all at once in its place, each
  looping its own frames (every visit's, one after another: "display the first then the second, mash those
  together"), each room's loop set so that the first frame of its first visit shows on the scene frame the replay
  reaches it: following Link from room to room plays the game as it was played (a later visit comes round in its
  room's loop, not when the game came back). `map: world | overworld | dungeons`: the canvas is that part of the
  world, its rooms placed from its top-left (`dungeons`: the dungeons' top-left at 0, 0, the size of the built-in
  `dungeons`). Each frame goes where its picture is: `zelda::screen::Tracker` says, in game terms, what a frame's
  picture shows (drawn with what the frame before left: the place, a scroll's slide from the room entered, a
  curtain's columns, whether the play area is blank), the explosion only maps that to the world and applies the
  rules. Never the menuing (`menus` is refused); `scrolls` an option (a scroll's init to the room left, its slide to
  the room entered: a door out of a dungeon stays in the dungeon, a whirlwind or the Lost Woods slide into the room
  they arrive in); a cave's or the stairs' frames to the room they are drawn over, a death's to where Link died, the
  ending's to Zelda's room until the credits. `caves: false` leaves out every picture of a cave or the shortcut cave
  (walking in, played in, a death in one, leaving until the screen goes blank: the owner's "single frame in the
  cave"); the blank screens of going into or out of a cave or cellar (the play area off or black between the two
  places, and a cellar's fade-in while it is black: the one rule still read from the pixels, the fade's colours
  being the level's) always left out unless `blank-screens: true`, the fades themselves kept (the room dimming, the
  cellar fading in); `curtains: false` leaves out the curtains: a level's (the frames drawn while it loads and its
  curtain's init, the room opening from the middle, and the one after, the edges still black), the end of a level's
  (mode `$12` submodes 3-4: the wait, the curtain closing, Link holding the piece over black) and the ending's
  closing on Zelda's room. (First it made the black see-through, read from the curtain's columns in RAM; over the
  dimmed map that still played as a curtain, the room wiped in from the middle: the owner, "There's still curtains
  opening coming out of a dungeon".) Which frames these are is the zelda crate's (`zelda::screen`: every game mode
  and its steps); what is left out is the renderer's.
  `hold-short-rooms: {under: 5s, to: 5s}`: a room whose loop is shorter than `under` holds its last frame until the
  loop lasts `to` (the owner: "The fast looping for short rooms is distracting"); its first visit still lines up.
  `video_render::explode`: the replay played once, rendered (a whole
  game about 45-60 s on the busy machine; 2.0.1.2's run: 206 rooms, 97,783 frames, 4.2 GB of play areas as colour
  indices), kept as `video/assets/explode/<replay SHA-1>/<key>.bin` and `.json` and read back in about a second; the
  key is what it keeps and a hash of the code its result comes from (`explode.rs`, `replays.rs`, `zelda::screen`,
  `world.rs`, `lib.rs`) and the ROM's program, so an edit to the
  code makes it again, and saving one deletes that replay's others of other code or the same options. One in memory
  a process, shared by a scene's maps and its rebuilds (the map and the hold are only how its canvas is cut). Each
  room is a live render the camera skips when it is off screen, and an opaque one: what it covers whole is not drawn
  (the monsters walking under a room being played); frames render side by side (about 20 ms a 1920 x 1080 frame).
- **Panels** (the owner, Nov 30: "the controller and the splits are a new concept. They aren't a camera [...] Panels
  sit on top of cameras", connected to the screen as cameras are, "a 'when' or 'stop' or something to get rid of
  them"): a scene's `panels:`, each by name, on the screen over every camera (a panel's z is over any camera's; `z`
  orders panels), opaque to the game (it is never drawn over or under one), showing the run of `follow`: a camera
  following a run (the run it shows: through a jump, the one it leaves until halfway, then the one it goes to) or a
  replay item's name. `x`, `y` in screen pixels; `width` x `height` in the panel's own pixels, each `scale` screen
  pixels wide (a panel in the game's pixels beside a game zoomed 4.5 takes 4.5: the game's font is drawn in whole
  multiples of its 8 pixels, so the scale keeps its letters as they were), drawn `detail` times finer (`Live::detail`);
  `from` and `until` when it shows (a time from the scene's start, `90s`, or a place in the run it follows; without
  them the whole scene). Until Nov 30 they were keys of an as-played replay item. `content:` what it shows:
  `controller` (as tall as its width makes it), the pad it is played with, the buttons held lit frame for
  frame (`video_render::controller`); `splits` (with `title`, `subtitle`, `splits`), a
  speedrun's splits panel (`video_render::splits`): each split `{name, level (1-9 or zelda), wr, boss}`, the world
  record's time there and the monster drawn beside it, in the split's level's colours; the run's time at a level is
  the first frame of its Triforce piece touched (mode `$12`), Zelda's the first frame of mode `$13`, the timer from
  the first frame Link can be moved (`video_render::moments`, read once per replay and kept under
  `video/assets/moments/`, keyed by its code and the ROM's program); laid out by its width, a navy plate, the
  columns `Time` (the run's, running on the current split), `+/- WR` (the segment's, the owner, Nov 29: "for the
  segment, not the run to that point": our time from the split before against the record's from its split before;
  the segment being run shows nothing until the record's time for it has passed, then counts from `+0.0`; faster
  `-1.2` in gold, slower red: never red against green, the owner is colourblind; the record holder's golds were tried
  and dropped, the owner: "not as interesting as I thought") and `WR`, the current split lit, the running timer (held
  once the last split is taken); the plate,
  title and column heads drawn once, a frame only what changes, and a frame showing what the last showed is that
  picture again (the time moves a tenth every 6 frames); a boss icon scaled and placed by the box of all its
  frames, so it does not pulse; `room-names`, each room with a
  canonical name (`triforce/game.yaml`'s names ending in `*`, the owner's) on a plate once Link plays in it (the
  owner: after the room's scroll, not during it; game mode 5, a level's curtain open): in 0.4 s, held 2.5 s, out
  0.6 s, the next
  named room replacing it (`video_render::names`). A `font` is `game` (the game's own letters, its tiles `$00`-`$2F`
  scaled by whole numbers, a colon and a plus made from its full stop and dash, a slash drawn in their stroke; no
  `%` or `·`; the owner's choice for the full run), a family fontconfig knows (`FiraCode Nerd Font`, `Noto Sans`,
  regular and bold) or a font file (`video_render::text`, `fontdue`).
  A panel shows a list of replay frames, one a scene frame (`Pad`, `Panel`, `RoomNames` take `Arc<[u32]>`: across a
  jump back in a run it goes backwards); the run's own, from its timeline (`ReplayRender::frame_map`), when it follows
  a replay; the splits' timer is the run's, so it counts the frames left out and jumps over them, and jumps with the
  camera from run to run. A panel following a camera shows one replay file's runs (two files: an error).
- **The HUD** (`content: hud`; the owner, Nov 30: "our own nice looking hud up top", "as wide as the gameplay camera
  is", "the same height as the in game's hud would take up at this scale"; a first draft for his feedback): the
  game's status bar is gone with the overlay, so the camera is 1152 x 792 (a room exactly 4.5 both ways) at y 288
  and the HUD panel takes the 1152 x 288 above it (the status bar's 64 rows at 4.5), in screen pixels, every
  picture the game's own at whole multiples (3, the hearts "smaller not scaled up"). Left to right: **the drops**
  (the owner's zelda-autosplit drop tracker, ported as `zelda::drops`: each monster on screen that can drop
  something, once per type and outcome, animating, and what its kill drops next: the table's item and its chance, a
  forced fairy on the 16th kill, the forced help drop on the 10th, bombs if a bomb makes that kill; Gels, Keese,
  Like-Likes, Bubbles and the flying Ghini are never listed; each monster as it stands at a start of its own in the
  room's palette, a Zora surfaced, a Leever up: the owner, "make sure you capture the 'popped up' version of zora");
  **the counters** (the fairy streak `WorldKillCount` /16, the 10th-kill bomb counter `HelpDropCount` /10, the drop
  table's cycle `WorldKillCycle`), gold when the next kill is the forced one; **the items** the run picks up (any
  frame it shows has them), each greyed out until Link has it, the sword the one he holds, the bombs greyed at none,
  the B item (`SelectedItemSlot`) in a yellow box (the owner: yellow, "not gold like we have for in-game
  highlighting"; it replaces the B and A boxes); **RESOURCES**, a box of keys, bombs and rupees in that order (one
  digit each for keys and bombs in these runs, room for three for the rupees: the owner, Nov 30), over **LIFE**, a box
  of the hearts (the game's tiles, two rows of 8, the first 8 below, `Text_FormatHeartRows`' fill: the heart after
  the full ones half at `HeartPartial` $01-$7F, full from $80). Items are `zelda::graphics::sprites::item_sprites`
  (asm:Item_DrawBySlot: each slot's palette, the grade's for the sword, arrow, candle, potion and ring, the magic
  sword's own image; the rupee and the heart in their second palette, orange and red). What it shows of each replay
  frame is read once from the RAM (`hud::states`: one pass, side by side, 64 bytes a frame, kept under the replay's
  assets); the boxes and labels are drawn once, a frame only what changes over them.
- **What a replay carries**:
  `sound: {music: false, effects: true, low-health-beep: false, volume: 1}` (as-played or overlay; each part on unless
  named off; without the key the replay is silent): the game's own sound as it was played, on the frames the replay
  shows (the owner, Nov 29: "sound-effects only, no music, no low health sound" for the full run),
  `video_render::sound`: one pass over the replay with the game's sound drivers run beside the machine
  (`zcore::tracks::Mix`: the songs, the effects, the beep), each kept frame's samples kept (800 a frame: the game's
  60.0988 frames a second played at 60, 0.16% slow), a frame left out leaving its sound out; kept under
  `video/assets/sound/<replay SHA-1>/` by a hash of the code, the ROM, the frames and the mix. `--no-game-sound`
  leaves it out (a screenshot never makes it).
  `highlights: true` (or `{detail: 6}`, at most 12; as played over the screen, an overlay over its play area where it
  is in the world, nothing over the rows above it: `Highlights` cuts the lights at the play area's top and moves them
  to the frame's place): what the run was after, lit over the game in rainbow-gold (the
  owner, Nov 29: the objective and its targets as one, "so it's obvious watching the replay"; gold the main colour, a
  wave of colours travelling through it; "I don't want a gold box"), `video_render::highlight`: each frame's TARGETS
  record (held until the next record or the next ROOM event; reward-only targets left out) found in the picture as
  the replay render draws it, on frames that show play in a room, a cave or a cellar (`highlight::lights`: not over
  the item submenu, a scroll or a curtain). A monster, a dropped item, the room's treasure, the whirlwind, Zelda: a
  gold ring round the sprites the game drew for that thing, a thin dark rim outside it (contrast on sand), the
  sprite left alone. Who is lit is the replay's word alone: a monster is ringed when the run's objective named it at
  that decision (a bomb carrier of a crossing: `zelda::bomb_windows::bomb_carriers`, the observation's `bomb_carrier`
  list; schema 12: the Gibdo in object slot 1 only where the run saw no treasure on it when Link entered), never by
  a rule of the video's own on RAM. The picture of frame f shows the `$0200` table frame f - 1 wrote
  (asm:Nmi_Isr's DMA comes before the frame's update; measured 99.4% against 81.7% for frame f's), so an object's
  sprites are `draw_object` of its
  slot's `obj_view` from the RAM before the frame, kept where that table holds them; a thing drawn alone on its row
  (a dropped item, the room's item on the floor or on its carrier, a cave's ware) the table's sprites there, less
  every object's own and Link's (the carrier is not the key). In a cave slot $13 is the wares' cursor
  (asm:Cave_DrawWares): the ware is the one whose `CaveItemIds` id is the treasure's
  (`zelda::objectives::treasure_item_id`). A bombable wall: a ring on the edge of the hole its bombing opens (where
  the door's bombed face differs from its wall face, `zelda::graphics::layout::door_face`). Stairs, a push block, a
  secret's thing (an Armos, a tree), a dock: turned gold, their white where they have it, else all but their darkest
  lines (on the overworld, the thing apart from its ground: the commonest colour round its square); sprites over the
  square are not the thing. A cave mouth: a ring round its black; a rock wall still to bomb, its 16 x 16 opening's
  edge. A spot with nothing to light (a dock warp's, a stand's, a thing gone): a ring round a disc on it. An exit
  (the owner, Nov 29: "a gold arrow in that direction", on "the other side of the doorway [...] where the bricks
  are"): a solid gold arrow with the dark rim, pointing out, at the middle of the side, its head on the tile row
  outside the door's face (`door_face`: the brick row Link walks through past the doorway) and its stem reaching in to
  the door frame's top line, short of the doorway's opening ("let the stem reach the line of the doorway", then "bring
  it up 5 pixels": 11 game pixels in from the edge on every side), 32 x 11 game pixels; the same place on the
  overworld; a cave's S one over the gap in its bottom wall; in a cellar 16 wide, from the top down to the top of the
  ladder that leads to the record's next room (`zelda::graphics::levels::cellar_ladder_x`: attribute
  A's room the left ladder at X $30, B's the right at $C0; an item cellar's one ladder the left). The Wallmaster's
  lure is not lit (no thing to light). A dimmed or see-through replay's highlights are too.
- **A monster** (the owner: "any monster, any place, any scale", built generically): `- monster: NAME` (a name of
  `trivideo.MONSTER_NAMES`: `manhandla`, `blue-darknut`, `gleeok-four`, ...) with the canvas item keys and `level`
  and `room`: drawn as the game draws it standing there, animating, in that room's patterns and palette; `level`
  alone (or neither) takes the first room the game spawns it in, that level's own rooms first
  (`video_render::enemies::{kind_named, home, monster}`). Manhandla is drawn whole (his centre and four heads, five
  objects of one kind); a monster no room spawns where what makes it stands (`gleeok-head`, Gleeok's flying head:
  the owner, "more understandable than the long-boy", Gleeok's start pose of body and stacked necks); the others as
  their first object. Only monsters a first-quest room's start places and draws are named (a test draws every
  name): not the Zora or an Armos (no object at a room's start), the Lanmolas or the Moldorm (their segments drawn
  only once out), the gel or the red Keese.
- **Background song** (`music:` until the owner, Nov 29: "needs to be changed to something more descriptive"):
  `background-song: {song: overworld, volume: 0.4, loop: true}` under the whole scene, apart from any replay's own
  sound: one of the game's songs (`overworld`, `dungeon`, `level-9`, `title`, `ending`, `ganon`, `zelda`,
  `end-of-level`, `item`), captured once by the game's own sound driver alone (`zcore::tracks::capture`: the driver
  from zeroed RAM on its own 6502, no machine, no replay; it writes, frame for frame, what the machine's music driver
  writes once the game requests the song: a test) and kept as `video/assets/music/<song>-<key>.wav` with its loop
  point: a looping song is captured until its loop has gone round twice and the second time round is the loop (the
  title's first time round starts differently; played on, the driver writes the loop again frame for frame: a test).
  Looping goes round it; once plays it through. `--no-background-song` leaves it out.
- **Camera**: a definition: a canvas, **its own size** in screen pixels, how it frames the canvas (`fit: height |
  width | all` or `zoom`), where it `start`s (`left`, `top-right`, `center`, `[x, y]`, or where its edges go:
  `{left|right: x, top|bottom: y}`, each a number or a sum measuring canvases) and its `moves` (`pan: <anchor>` by
  `speed` or `over` a duration, `hold`), on its own clock. `pan: {right: overworld-alive.width +
  dungeons-alive.width}` takes the camera's right edge there. Or it follows a run ("Following a run").
- **Following a run** (the owner, Nov 30: the full run as highlights, the camera on Link, skipping ahead by zooming
  out, across and back in on the run further on, "This should NOT stop the other runs"; names and keys the lead's):
  a camera with `follow: <replay item>` (on its canvas, at numbers x and y, `follow-room` or `follow-link`) keeps in
  its middle, on the scene's clock, not the shot's: with `follow-room` the room (the owner, Nov 30: "Overlay mode is
  following link, but that's a strange way to watch the game [...] follow the ROOM", the screen wrap's long glide
  across the map gone; `visits::room_path`: the middle of the play area as drawn, which slides through a room scroll
  from the room left to the room entered, so the camera moves in the scroll's own frames and is centred when it
  ends; a cut, a cave's picture over its room or a whirlwind, moves it at once), with `follow-link` Link
  (`visits::follow_path`, the way before); its gaps held. `zoom: 1`
  fits a room's play area (256 x 176) exactly across the camera's narrower way, the other way showing more (a
  1152 x 1080 camera: 4.5 a game pixel, the rooms above and below in view). `jumps:`, each `{at, to, over: 2s,
  zoom-out: 0.5}`: the frame the run followed first shows the place `at`, the camera leaves it for the replay item
  `to`, which enters the scene then (from its own `start`: a run started where the next highlight is); over `over`
  it eases from one room (or Link) to the other (smootherstep), the zoom dipping smoothly to `zoom-out` of itself
  halfway (`zoom * zoom-out^(sin^2(pi s))`); the run left plays on to its own `until`. **A run is heard while the
  camera is on it** (the owner, Nov 30: "the old sound needs to be left behind (fade out as we zoom out, fade in as we
  zoom in)"): through a jump the run left fades out over its first half and the run gone to fades in over its
  second, eased, each at its own level (`runs.Following.loudness`; the level eased sample by sample). `cam.done` is
  its last run's last frame. **Held rooms** (`hold-rooms: true` on a replay in the world; the owner, Nov 30: a room
  scrolled away from "is now the dungeon+enemy canvas under it, with respawned enemies and no hole in the wall"):
  each room the run leaves stays as it left it, its last frame of play there (game mode 5, at rest: `visits::AT_REST`;
  not the walk out through a wall, which draws none of its objects), one z under the run and over the maps and their
  monsters, until the run leaves it again (A, B, A: A's first stay shows under B's and under A's second, which
  replaces it once left); the room a run ends in held from its end (`video_render::held`: the frames from the
  index, their play areas rendered once, side by side, and kept a file each under the replay's assets; a world canvas
  of the pictures, each shown `during` its frames). A **place in a run**: a room, `3x4d` (the level, `x`, the room;
  `o` the overworld), its nth entry `3x5c#2`,
  and frames or seconds after or before it, `4x71+30`, `3x4d-10`, `4x31+0.5s` (the rooms Link comes to play in,
  `Moments::rooms`: not a cave or a cellar). `trivideo.runs` works it all out from data (each run's frames: its
  timeline, its stretches, its end; the jumps' frames; the camera's path; each run's loudness; each panel's frames)
  and `scenes.schedule` from the replays once a scene; a run on an explicit timeline is `ReplayRender::planned`
  (`frames[i]` on frame `delay + i`, nothing before or after), its sound a mix a frame (`video_render::sound`: both
  tracks made all the time where the parts switch, seamless; a stretch's skipped frames' sound left out with them,
  so a fast stretch is best silent).
- **Shot**: the screen's arrangement for a span of time: the cameras it `show`s, each at a screen x, y and z (four
  in a grid, overlapping, ...), and when it ends: `for: 8.7s` or `87f` (frames), `until:` a condition
  (`overworld-cam.right = overworld-alive.right`, `cam.done`, `<`, `>=`, sums with ` + ` / ` - `; a list is AND),
  both: whichever comes first. A scene is its shots in the order written; each shot starts its cameras' clocks at 0.
- **Screen**: the fixed 1920 x 1080 at 60 frames a second; nothing to define. `video_render::screen::render` draws
  a frame's views (camera pictures at their places, by z) and renders frames side by side, one thread a frame.
- **Script**: `@` and a moment starts a cue; the lines under it are its text. `@0:00
  [audio/intro0.wav]` plays that recording (a path under `video/`); without brackets the text is spoken by the
  **stand-in voice**, Kokoro-82M `am_michael` for the whole project (`trivideo.voice.VOICE`), until every cue has its
  recording. Kokoro runs in an environment of its own (`uv run --script trivideo/kokoro_worker.py`: torch and spaCy
  stay out of training's venv); each cue's snippet is kept under `video/assets/voice/<scene>/` by a key of its text
  (or its recording's file, size and time) and every other file there is deleted, so a changed cue leaves nothing
  behind. A cue that is still speaking when the next starts, or a script running past the picture (the last frame
  holds), is a warning.
- **Moments** (the owner, Nov 30: "a frame count with `@1234f` [...] and a room which IS the games being rendered,
  like ox77 [...] With an optional #N for the N'th time we entered that room", "respect the +/-100 format [...] a
  common parsing thing we do that demands a real centralized function"): `scenes.moment` reads every "when" of a
  scene, a cue's `@`, a panel's `from` and `until`, `--range`: a time from the scene's start (`1:30`, `1:30.5`,
  `90s`, a bare number of seconds), a scene frame (`5400f`: the scene's own, 60 a second, not the game's), or a place
  in the run the scene's camera follows (`ox77`, `3x5b#2` its second entry, `ox77#2+100` and `3x4d-10` frames after
  or before it, `4x31+0.5s`): `runs.Position`, resolved by `scenes.scene_frame` to the first scene frame that shows
  the place's replay frame or a later one (one camera following a run; a place in a stretch played faster lands on
  the first frame past it). `0x..` is refused with a hint (ox for the overworld): in the owner's notation it is a
  slip, and the overworld has a room of every number. A place cue's time is resolved when the sound is made
  (`scenes.timed_cues`).
- **Ranges** (the owner, Nov 30: "`--range ox77 3x5b#2` [...] That should hopefully cut rendering time down", "we
  shouldn't process the rest of the frames of the replay unless we have to"): `view.py` and `render.py` take
  `--range FROM TO`, two moments, the frames from FROM up to TO (not included), resolved at every build
  (`scenes.span`). A range ending at a place sets a **horizon**: the replay frame every pass over the replay stops at
  (`video_render::horizon`): its index, its moments, its HUD states, its held rooms (from the index's visits) and its
  sound (its plan's frames). The place is found by reading the run's rooms a minute in, then twice as far each time;
  the horizon is its replay frame and 10 s; while a run the scene draws would stand still inside the range (cut by the
  horizon before it stops of itself), twice as far. A pass made to a horizon is kept as a prefix
  (`<name>-to<N>.<ext>`) that serves any nearer one; the whole pass serves all. In a schedule to a horizon a place
  past it is never reached: an item starting there is left out, an `until` or a stretch's end there is the run's end,
  a jump there (and after it) is not made, a cue there is left out. A range ending at a time or a frame reads the
  whole replay. The first range to 3x5b#2 of the full run with nothing kept (`--range ox77 3x5b#2`: frames 109-8611,
  the horizon replay frame 13,284, 9.7% of the replay): finding the range (moments, index, schedule) 68.0 s → 7.6 s,
  the first frames (HUD states, held rooms) 38.7 s → 6.3 s, the sound (the drawn runs' game sound, two cues spoken)
  316.2 s → 34.9 s.
- **`video/view.py SCENE`** builds the whole scene into memory, then plays it at 60 fps. Everything starts at once:
  each shown canvas is made with its stage in a thread of its own (a replay item's plays to its first drawn frame
  there), the voice and the music in another; then its frames are drawn by lanes as `render.py` draws them
  (`movie.make_lanes`, `_video.render_lanes`: a worker a lane, a scene showing a replay built again for each, the
  frames handed back in order; the owner, Nov 30: "Estimated time for view.py is 9 minutes, render.py took 1:20":
  one set of stages draws a replay's frames one after another, 17 a second at a quarter of the size against 120 with
  16 lanes, the same bytes). It refuses a scene that would
  leave less than 32 GB free (`--scale 0.5`). It pauses at the end; space, Restart (Home, R), -10 s / +10 s (Left,
  Right), a frame either way (comma, period), Loop (L), Mute (M, `--mute`), a slider; + and - play 10 frames a second
  faster or slower (as `play-zelda.py`; below 10 by 5, 2, 1: 1 to 240, the label says the rate; a scene's slow
  stretch slower again by its speed), silent away from 60 (the sound is made for 60 a second; it comes back at 60).
  Saving the scene file builds it again: a script edit alone keeps the frames
  and only redoes the voice; a broken edit keeps the last good build playing and says why. `--screenshot PATH --at
  SECONDS` saves one frame.
- **`video/render.py [SCENE ...]`** (the owner, Nov 30: headless, "write to disk regularly and quickly", never the
  whole scene in memory) writes each scene (every scene without a name) as `video/movies/<scene>.mp4`, a part
  (`--start`, `--max-frames`) as `<scene>.<first>-<end>.mp4`, picture and sound as `view.py` plays them.
  `trivideo.movie` builds the scene and its sound (`trivideo.sound`, shared with `view.py`), then
  `_video.render_movie` (`video_render::movie`) renders it in chunks of 32 frames: one worker thread a **lane** (a set
  of stages), chunks taken in increasing order so a lane asks its stages for frames forward only; a scene showing a
  replay played on the emulator (`Stage::in_order`) is built again for each lane (`scenes.build(reuse=...)`: the
  stages that don't play in order shared), each replay stepping undrawn through the frames other lanes draw: a
  test proves three lanes draw what one does, byte for byte. At most `--memory-gb` of chunks are claimed and not
  yet written; the writer hands them in order to ffmpeg, a child fed raw RGB (`movie::Encoder`): H.264 by NVENC on
  the GPU where it works (`--encoder auto|nvenc|x264`, `--quality` NVENC's `-cq` / x264's `-crf`, 16), BT.709
  limited range 4:2:0 tagged, a keyframe a second, the sound muxed as AAC 256 kbit/s from a WAV beside it, all in
  one pass into a hidden `.<name>.part.mp4` moved to its name when finished (an interrupted or failed render leaves
  nothing). A panic in a lane or in writing ends the render with an error (never a wait for work that won't come);
  Ctrl-C is heard between chunks and while the writer waits (a lane seeking far into a replay), and ffmpeg runs in a
  process group of its own so it is stopped by the render, not the terminal. A cue whose narration can't be made
  fails the scene (`--no-voice` renders without it); the movie's path is printed on stdout, progress
  (`trivideo.progress.Rate`) and reports on stderr; `--jobs` lanes (the CPUs, 16 at most). The game sound's cache
  is keyed by its code and `zcore`'s sound drivers' (`zcore::sound::SOURCE`, `zcore::tracks::SOURCE`).
- Code: `trivideo.scenes` (`parse`, `camera_path`, `timeline`, `build`, `render`), `trivideo.voice` (`speak`,
  `mix`), `trivideo.music`, `trivideo.sound`, `trivideo.movie`, `video_render::screen`, `video_render::movie`,
  `_video.render_frames`, `_video.render_movie`, `_video.song`, `zcore::tracks::song`.
  Tests: `video/tests` (the format, the paths and shots, the voice cache and mix, the movie's frames and file
  names: no ROM, no Kokoro), `video-render`'s `screen::tests` and `movie::tests` (chunks in order, lanes forward
  only, memory bounded, an encoded movie with its sound), `--test replays`' `lanes_draw_a_replay_as_one_does`,
  `zcore`'s `--test tracks` (the songs).

Where it goes next (not built): runs laid over the map so every room always has one playing (`runs:` items
scheduled from each replay's index); text placed by room or on the screen with `from` / `for`; named cues that
times and `until`s can refer to; easing, zooms, a camera following Link, transitions; beside each movie a JSON of
its shot and cue times, which Remotion assembles with titles and captions.

## The network (built Dec 1: the owner's four pieces, "build these things as best you can")

What the network that plays a run was thinking, frame by frame, read back from the run itself: the danger tray under
the controller, a flight over its weights, its whole computation as a chart, its attention over the game.

- **The capture** (`trivideo.network.capture(REPLAY)`, `video/py/trivideo/network_capture.py`): the run played
  again at **the replay's own commit** (META's `commit`: `git archive` of the crates and `triforce/` into
  `video/assets/network/code-<commit>/`, its `_native` built there once; the current code diverges, 2.0.1.2's run at
  frame 12,985 under `video`'s route data), every decision forced to the recorded action through an
  `_native.ExternalQueue` (the policy's logits: the recorded action the only one), so the observations are the run's
  own. It checks that the inputs replayed are the replay's, frame for frame, and that the checkpoint's distribution
  matches the recorded one at every decision (within 0.1 nats above the record's floor of -254/16; 2.0.1.2's run:
  8,723 decisions, at most 0.032), then runs the network once more with hooks: the trunk and its parts, the tile
  grid's three conv maps, the transformer's tokens and Link's attention row (two layers, four heads), the three
  towers' activations, the 48 largest weight x activation edges between each tower's layers, the action's three
  distributions, the hit head's 352 dangers, the value, and the map's **saliency** (gradient x input at the tile
  embedding, summed over channels, of the action taken). The file (`TFNET1`): a JSON header (each array's dtype,
  shape, offset and scale; the layout: the trunk's parts, the action names, the parameter count), then the arrays,
  probabilities as bytes, activations quantized to int8 / uint8 by the array's 99.9th percentile, the rest exact.
  `video/assets/network/<replay sha1>/capture-<code hash>.bin`, 185 MB for 2.0.1.2's run (its replay alone 49 s).
- **The weights** (`network.weights(REPLAY)`, `network_weights.py`, `TFWGT2`; `video_render::weights`): the
  checkpoint's 4,960,772 parameters on one plane, each tensor a block in its true shape (inputs across, outputs down;
  a conv's kernels as 3 x 3 tiles; a matrix more than 4 times longer than wide wrapped into near-square chunks;
  biases and norms as thin strips beside their matrix), the network's parts in three bands as the data flows (WHAT
  IT SEES and ATTENTION, POLICY, VALUE and DANGER): 3856 x 2400, about a screen's shape. The file keeps each weight's
  value (NaN between blocks) and each tensor's 99th percentile of |w|. A scene item `- weights: REPLAY` (`size`,
  `from`, `over`) is a **flight** over it (the owner, Dec 1: the wall "just not visually impressive"): 2 s close
  enough to read the numbers (a weight 128 pixels, its value written on its tile, blue positive, orange negative),
  then a zoom out even in the size's logarithm (eased) to the whole plane, held 3 s; a weight's tile edged from 8
  pixels up, written from 56; zoomed out each pixel the strongest weight under it (a pyramid by the largest |w|,
  not the mean, which went grey), two levels mixed; the tensors' names while their blocks are wide, the parts'
  names at the end; at the bottom the count of the numbers on the screen (127 at the start, 4,960,772 at the end).
  `network-weights.scene` flies it in 40 s.
- **The danger tray** (a `controller` panel with `danger: true`; the owner, Dec 1: the heat on the d-pad was too
  subtle and not to be on the d-pad): the pad grows a tray below it titled DANGER INDICATOR:, three gauges, MOVE
  under the d-pad, the attack (SWORD, or BEAMS when the beams fly) and the B item (whichever it could use; ITEM, dark,
  while none): each a cross of four tiles round a hub, each tile its way's P(Link is hit) in percent (each on its
  own: four dangerous ways all read high), grey to red (as red as it gets at 30%), "--" dark where that way is no
  choice (masked); the recorder, with no direction, in the hub. From the hit head's dangers recorded in the replay's
  DECISIONS (no capture needed; `network::dangers`: each kind and direction at its most dangerous legal duration,
  pressing that way and holding it; first it was the shortest, and the owner saw 0% moving right beside a Darknut in
  3x5b, where the network gave 1% to 4 frames of it and 55% to 16), eased over 6 frames from one decision to the next.
- **The chart** (a panel `content: network`, 1920 x 1080 designed): SEES (the tile grid with the entities on it,
  their types and attention shares, the vector inputs), TILE FILTERS (the three conv maps), ATTENTION (Link to the 12
  tokens, as thick as his attention; the tokens' activations), TRUNK, THINKS (the policy, value and danger towers,
  their activations, the strongest edges), DECIDES (the action kinds, the direction, the duration, the value, the
  352 dangers). Each new decision sweeps into each box in turn, in the order the network computes, a box starting
  a tenth of 18 frames after the one before it and taking half of them, its bright edge inside the box (the owner:
  one line across the whole screen was distracting); the title changes at once.
- **Attention over the game** (a replay item's `attention:` list, in the world only: `- {show: entities|map, from:
  PLACE, until: PLACE}`): `entities` draws a line from Link to each entity he attends to (the last layer's heads
  averaged; at least 8%), as thick as its share, a ring on it, the token matched to its object slot by place
  (`HudState::objects`); `map` lays the decision's saliency over the room as a heat (each decision by its own
  largest, the weakest eighth left out, bilinear between the 8-pixel cells). Either is drawn only while the game is
  in play (mode 5) in the room the decision was made in: from a scroll's first frame nothing (the owner: rings
  stayed on the room left, into the next).
- Code: `trivideo.network` (current code: the commit's export and build, `capture`, `weights`; each result kept by
  its script's hash), `trivideo.network_capture` (run with the commit's code), `trivideo.network_weights`,
  `video_render::network` (`Capture`, `Chart`, `Attention`, `dangers`), `video_render::weights` (`Plane`, `Flight`),
  `controller::Pad::with_danger`. Tests: `network::tests` (a capture read back, scaled, and the decision in force),
  `weights::tests` (a plane read back, its pyramid by the strongest, the count), `controller::tests::
  the_tray_shows_each_ways_danger`, `test_scenes`' parsing.

## The preview GUI (Python, built in part)

What a piece will look like without rendering a video file: a PySide6 tool of its own (not `play-zelda.py`) that plays
a segment, a render, a canvas or a camera live from the spec, jumps to any time or anchor, steps frame by frame, and
shows the screen as the final video would. It draws through the same compositor as the final render, so what it shows
is what the video gets. Built so far, `video/video-view.py`: the world canvas (the overworld and the dungeons, each
map's monsters a layer above it) with a replay over it (z 2): menus and a control panel for the background (the
overworld and the dungeons, each on or off: in the first quest they never overlap), the monsters (all, the
overworld's and the dungeons' apart, and the monsters from the replay, as themselves or as spawn clouds), the replay
(file, mode off / as played / overlay, skip menuing, skip room scrolls, follow the game: in an overlay the camera on
Link along the path above, as played on the screen; zoom to it), playback (play,
step either way, restart) and the frames a second (+ and - by 10, as in `play-zelda.py`); the window's view is the
camera. With a name it shows one render or canvas instead.

## Renders in detail (planned)

The building block is a **layered frame**: for every emulated frame, the background (the playfield from the
nametables and palette), the sprites (OAM and CHR) and the HUD apart, instead of the PPU's one composited picture,
read through the PPU's existing peeks (`Ppu::ppu_bus_peek`, `chr_peek`, the OAM) without changing the machine. From
layers:

- **A room as a still**: the background layer of the room's first playable frame (`$12 == 5`): the room as the game
  draws it, no Link, no monsters. Replaces `screens/` (zelda-map.py's walk-in screenshots; zelda-map.py draws the
  video's renders since Nov 28).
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
- **Game audio as stems**: music and effects as two tracks through `zcore::tracks` (as `create-video.py
  --split-audio`; a replay's `sound:` mixes them into one today). Effects cut with their frames (short crossfades at
  the cuts; today a cut is hard); music rendered continuous for the segment so a cut doesn't jump the song.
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
  scenes/         the video's scenes, one .scene file each (built Nov 28)
  view.py         plays a scene (built Nov 28)
  render.py       writes scenes as movie files, headless (built Nov 30)
  movies/         gitignored: render.py's movies (built Nov 30)
  tests/          the video Python library's tests (built Nov 28)
  crates/         video-only Rust crates: video-render (renders), video-py (the pyo3 module trivideo._video)
                  (built: phase 1)
  py/             the video Python library trivideo (built: phase 1)
  video-view.py   the world viewer: the world and a replay, or one render or canvas (built: phase 1, the GUI phase 5)
```

Building and testing (directly, not through the job queue, until the owner says otherwise):

- `trivideo`: `triforce job build --agent A --task T` builds it after the native module (`maturin develop --release`
  in `video/py`: `trivideo` editable in the checkout's venv; `video-view.py` also finds it by path) and stamps it
  with the sources it was built from (`triforce/build.py`, `video/py/trivideo/_video.build.json`); importing
  `trivideo` says on stderr when the module is not the build of the checkout's `crates/` and `video/crates/` (built
  by hand, or changed since). By hand: `cd video/py && VIRTUAL_ENV=$PWD/../../.venv ../../.venv/bin/maturin develop
  --release` (no stamp: said at every import until `triforce job build`).
- The viewer: `.venv/bin/python video/video-view.py` (the world, the golden replay as an overlay; `--replay PATH`,
  `--mode off|as-played|overlay`, `--skip-menus`, `--skip-scrolls`, `--start N`, `--no-overworld`, `--no-dungeons`,
  `--no-overworld-enemies`, `--no-dungeon-enemies`, `--replay-enemies [--clouds]`, `--no-follow`, `--fps N`), or
  `video-view.py NAME` for one render (`overworld`, `dungeons`, `dungeon1`-`dungeon9`, `room-L-RR`, `tiles-overworld`,
  `tiles-dungeon`) or `canvas:NAME` (a map with its monsters; `--arrival up|down|left|right|level-start|out-of-cave`,
  `--spawn-cycle`, `--edge-cell`, `--no-enemies`, `--focus PATH` (repeatable) `--dim D --transparency T`); both
  take `--unlit`, `--frame N`, `--zoom Z`, `--camera WxH` (default 1920 x 1080, the video's frame) and
  `--screenshot PATH`. Keys:
  space plays and pauses, `.` and `,` step, `r` restarts, `+` / `-` change the frames a second by 10 (`0`: 60), `e`
  the monsters, `m` the monsters from the replay, `c` their spawn clouds, `f` follows the game (Link), `g` zooms to it,
  Home
  fits, the wheel and Page Up / Down zoom, arrows pan.
- From Python: `trivideo.render(name, lit=True)`; `c = trivideo.canvas('dungeons', arrival='left', spawn_cycle=3)`,
  `c.focus('dungeon5', dim=0.7, transparency=0.3)`, `trivideo.canvas('dungeons-enemies')`; `w =
  trivideo.Canvas.empty('world', *trivideo.WORLD_SIZE)`, `w.add('overworld', c, *trivideo.WORLD_OVERWORLD, z=0)`,
  `r = trivideo.replay(path, 'overlay', skip_scrolls=True)`, `w.add('replay', r, z=2)`, `r.position(t)`,
  `r.replay_frame(t)`, `w.remove('replay')`, `w.set('overworld', visible=False)`, `c.compose(t)`, `s = w.stage()`,
  `s.shoot(x, y, zoom, w, h, t)`, `s.live`; `trivideo.replay_enemies(r, clouds=False)` (a canvas for `w.add(...,
  z=1)`; `trivideo.index_progress()` while the index is first made); `trivideo.Stage.of_render(render)`;
  `trivideo.assets_dir()`
  (`$TRIVIDEO_ASSETS` overrides it).
- The scenes: `.venv/bin/python -m pytest -q video/tests` (seconds, no ROM, no Kokoro); `video/view.py SCENE
  --screenshot PATH --at SECONDS` to look at a frame without a window.
- The video suite: `cargo test --profile release-tests -p video-render` (`--test replays` plays the corpus's golden
  run, about 3 minutes). The game ports are tested in zelda's suite
  (`--features zelda/zcore`): `--test room_graphics` (every named state that reaches a room in play: its tile map,
  attribute bytes, background palette and patterns against RAM and the PPU, the pixels of four rooms a level
  against the screen, and no background animating), `--test room_monsters` (the slots, starts and facings the game
  gives a room's monsters), `--test room_sprites` (sprite patterns, palettes and every object's draw against OAM).

## Open questions

- **The third replay mode.** The owner asked for "three render modes" and described two (as played, overlay).
- **Replays index-first?** (the review, Nov 28) A replay render finds its frames by playing (lazily, frame by
  frame); the index (`visits`) already holds every frame's flags and whether it draws. Built from the index, the
  timeline, `first_drawn` and the viewer's end-of-replay walk become lookups, at the cost of reading the whole
  replay (some 25 seconds, once per replay) before the first picture. The owner's call.
- How keyframed camera moves are written in the spec (and eased).
- Fonts: the game's own font from its CHR, TTF fonts, or both; how text scales in a render.
- Where the Remotion agent skills live so Claude Code finds them from the repo root.
- Whether the video suite joins `triforce job test` as a suite (`video`) or runs directly.
- Stills: doors closed and secrets unfound (as built), or as a replay leaves them.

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
- **Nov 27, the camera** (the owner zoomed the viewer far out: "the pixels don't blend together properly"; "Go
  ahead and fix this. Cameras only first (though I guess assume the viewport on video-view IS a camera for now).
  Then go ahead and finish the phases"): area-weighted resampling in linear light over a pyramid, cameras at any
  zoom; the viewer draws through it.
- **Nov 27, phases 3 and 4 built** (above): `zelda::graphics::{monsters, sprites}` (ported by two agents from the
  research in the session's spawn and sprite reports, the lead integrating), video-render `enemies`, `scene`,
  animations in canvases, item visibility, paths and multi-path focus, room renders, the room canvases; the viewer
  plays them.
- **Nov 27, replays built** (the owner: replays as played and as an overlay, a real GUI, "build that and see where
  we get"; then "we should have the option of skipping screen scroll too"): phase 5 above. The monsters became
  canvases of their own (`*-enemies`) so the GUI toggles them as layers; `replay::Player` gained marks to seek back.
- **Nov 27, scrolls placed and the replay's monsters** (the owner: "Scrolling is slightly off, it redraws the room a
  pixel or two to the left"; Background as checkboxes; the monsters a replay meets, each room's next visit's; spawn
  clouds instead): the overlay takes the scroll registers the picture was drawn with; phase 6 above; the background's
  None dropped.
- **Nov 27, the held cloud and the camera on Link** (the owner: "just be the full cloud"; follow should "pan with
  link as he moves around the room [...] smooth transition through doorways without any pixel blips or jumps
  forward/back" with the room scrolls skipped): phase 7 above; the cloud's image 1 held.
- **Nov 28, a review before the merge** (fable, the owner's ask; the fixes): a still camera off the output grid
  reuses its shot again (the shift path had dropped it); `--arrival out-of-cave` no longer panics on the dungeons;
  the scene's last shot is no longer locked across the GIL release; the viewer's mode and skip switches reopen the
  replay with its marks (no replay from power on), `first_drawn` is remembered; the last shot is shifted in place,
  a live picture's pyramid built only when zoomed out; one visibility rule (`zelda::graphics::monsters::
  starts_visible`) for the port and the index (the Lanmola and Moldorm segments: `INDEX_VERSION` 3); replay
  monsters keyed by the replay, the index's and the renderer's versions; the path holds or bridges a moment drawn
  elsewhere instead of a median; dead code, stale docs and pinned golden-run counts gone; unit tests without the ROM
  (timeline, path, index round trip, timed items, a live layer under a moving camera).
- **Nov 28, scenes** (the owner: "start actually building the video"; his steers: scene files editable in Notepad,
  the script as prose, a shot between the scene and the screen, cameras of their own size placed by the shot,
  `for` / `until`, `[recording]` per cue with a stand-in voice until then): "Scenes" above; the first scene
  `introduction`; `video/view.py`. `Scene` (a canvas ready for cameras) renamed `Stage`, so "scene" is the owner's.
  The room between the overworld and the dungeons in `video-view.py`'s world is ours (`world::DUNGEONS`, a room's
  height below the overworld), not the game's.
- **Nov 29, music and the run over the map** (the owner's ask): the game's songs from its own driver alone; the
  introduction under the overworld song at 40%, the overworld map dimmed by half, the newest best whole run
  (2.0.1.2's single run) as an overlay over it, no menuing, no scrolls; replays and music are lines of the scene.
- **Nov 29, songs captured, sound beside the frames, replay indexes in parallel** (the owner's ask): a song is
  captured once (to its loop, the loop its second time round) and kept; a scene's voice and music are made while its
  frames render; a replay's index plays the parts between its recorded keyframes and checkpoints side by side and
  reads their RAM in order (the corpus's golden run: 26.6 s to 8.1 s, the same index byte for byte). A replay
  recorded without states (a single run's: only its END) still plays in one pass.
- **Nov 29, explode** (the owner's ask): "Explode" above; the introduction's run exploded over the dimmed overworld
  and over the dungeons, without scrolls. A live render can now say where its picture is without drawing it
  (`Live::place`) and whether its frames must be asked for in order (`Live::in_order`); a stage of live renders that
  need not be is rendered side by side.
- **Nov 29, what is hidden is not drawn** (the owner: "some things will be covered by other renders or canvases and
  hopefully you can skip animating that too"): a stage's layer knows whether it is opaque (every picture it draws
  opaque, no transparency on it: a room picture, a live render that says so); a shot draws a layer only where no
  opaque layer above it covers all of what it covers there (`stage::drawn`; an opaque layer hides the output pixels
  it covers whole, two pixels in from its edges for the zoomed-out halvings). Shots are the same pixel for pixel
  with and without it, at any zoom and from the last shot (a test). The introduction's monsters dimmed by half with
  the map under them.
- **Nov 29, caves and the curtain** (the owner's ask: "an option to skip caves", "change the black bars from when
  we leave a dungeon into transparency. You have to detect that mode of the black screen widening"): `caves: false`
  and `curtains: false` on an exploded replay ("Explode" above), both on in the introduction; its music at 0.1. The
  curtain's columns were measured on 2.0.1.2's run against the black tile columns of every curtain frame (a
  throwaway probe): a frame shows the columns its previous frame left in RAM. The explosion's cache dropped its
  version number for a hash of its own code (the owner: "Why are you versioning exploding?").
- **Nov 29, one pan; blank screens; short rooms held** (the owner's asks): the introduction is one canvas,
  `world-alive` (the overworld, then the dungeons at `x: overworld-alive.width`), and one camera panning its right
  edge to `overworld-alive.width + dungeons-alive.width` (49 s at 200 a second); exploded replays take `map:` (the
  dungeons' at 0, 0), leave out the blank screens of caves and cellars unless `blank-screens: true` (measured on
  2.0.1.2's run: going into a cave, out of one, into and out of a cellar, each blank in different submodes, so the
  rule is the mode and a single colour), and `hold-short-rooms` (the owner's "hold-ending { when: duration < 5s;
  min-time: 5s }", renamed); the introduction holds rooms under 5 s to 5 s.
- **Nov 29, the screen's states in the zelda crate** (the owner: "whether we are in the middle of curtains, we are
  in the middle of screen transitions, etc, should be in the zelda rust crate code"; the rules stay here):
  `zelda::screen::Screen` reads from RAM what the play area shows (no room, a level's curtain and how far it has
  opened, a room, a scroll, the stairs, inside a cave or cellar, passing into or out of one before or after the
  place entered is laid out, from the modes' init jump tables); the overlay's placement, the index's flags and the
  explosion's rules read it. Fixed with it: going into a cellar (and out of one), the cellar's first frames (the
  room's last) were placed at the room above (the cellar); a cave's frames on the way out; and `curtains: false`
  now leaves the curtain's frames out rather than making its black see-through. Replay indexes go to version 4.
- **Nov 29, every screen state; the picture in game terms** (a senior review; the owner: "We should fully flesh
  out that code instead of just implementing tiny slices we need"; "Why are you versioning exploding?"):
  `zelda::screen::Screen` reads every game mode and its steps from the jump tables (the title, the file menus, a
  level loading, its curtain blank and opening, walking into a room and its fades, play and what holds it, leaving,
  a scroll's direction, whirlwind and phase with how far it has slid, the stairs and where they lead, the passages
  into and out of caves, the shortcut cave and cellars phase by phase, inside one, a death's steps, the end of a
  level and its closing curtain and black hold, the ending's, the continue and save screens), and
  `zelda::screen::Tracker` says what each frame's picture shows: drawn with what the frame before left (the
  place, a scroll's slide from the room entered, a curtain's columns, blank or fading), with the place last played
  in for what RAM cannot say (where Link died, which cave mode `$0A` leaves). The overlay and the explosion only
  map that to the world; `replays::Track` is gone. Checked on real frames by a throwaway probe: the three whole runs
  (2.0.1.2's d3first, 1.9.0.0's d2first golden, the corpus's golden) plus two deaths and the ending played on past
  their replays' ends with no input (to the continue screen; through the credits to the wait for Start), 804,889
  frames, no mode outside the states: every `Blank::Yes` picture one colour (11,263), no other picture of a place
  one colour (705,959); a cellar's fade-in one colour for its first 10 frames of 30 (pixels decide those); every
  curtain's columns black outside (opening 7,904, end of level closing 8,526 and closed 5,376, ending 366); each
  picture lining up with the one before where they overlap in the world, but for 1-line jitters of the vertical
  split (about 380 frames) and palette fades. Fixed with it: a horizontal scroll's last frames (after the name
  table switches back) were placed at the room left; scroll frames go to the room left (init) or entered (slide),
  so a dungeon's door out stays in the dungeon and a whirlwind lands where it arrives; `curtains: false` leaves out
  the end of a level's and the ending's curtains too; deaths are placed where Link died. The explosion's cache and
  the replay index are keyed by a hash of every source their result comes from (the index's `INDEX_VERSION` is
  gone); `ReplayRender` answers where a frame is from the frames drawn lately.
- **Nov 29, the full run** (the owner: the game as played on the left filling the height, a splits panel "that looks
  nice" to its right against the world record and its holder's golds, split at touching the Triforce or Zelda, a
  boss icon a split from the game's graphics, the controller at the bottom right, room names as Link comes in, three
  fonts to choose from; monsters drawn generically): the scene `full-run`, "What an as-played replay carries" and "A
  monster" above. 2.0.1.2's run: Link first moved at frame 4181, the pieces at 14,412 (Level 3, 2:50.2 against the
  record's 2:04.9) to 108,968 (Level 8), Zelda on its last frame (136,842: 36:47.4); 26 entries into named rooms.
  Fixed with it: a shot's `for` past 10 minutes was refused (the limit is `until`'s alone). Open: the record's own
  timing start (ours: the first frame Link can be moved).
  The owner's picks the same day: the game's font; the room-name plate after the room's scroll, not during it; the
  golds dropped, the columns `Time`, `+/- WR`, `WR`; Gleeok as one head (`gleeok-head`).
- **Nov 29, what the run was after, lit** (the owner: replays carry the objective and its targets; "highlight these
  things so it's obvious watching the replay", objective and target conflated, rainbow-gold, "I don't want a gold
  box", the sprite left alone and lit round, the bombable wall's outline before it is bombed, the stairs' white
  turned gold, the whirlwind lit): `highlights:` on an as-played replay, "What an as-played replay carries" above.
  Measured first: a frame shows the sprite table the frame before wrote (99.4% of 3x4b's sprite pixels over 200
  frames, 81.7% for the frame's own), now a test. `zelda::graphics::sprites::obj_view` (an object's view from RAM,
  out of the sprite test) and `zelda::graphics::layout::door_face` (a door face's tiles) moved into the zelda crate
  for it. About 5-9 ms a frame over the 5 of the replay alone (1152 x 1080, busy machine).
- **Nov 29, the full run without its menuing, with its effects** (the owner: "Skip menuing in this full-run, also set
  the sounds to be sound-effects only, no music, No low health sound"; `music:` renamed `background-song:`): a
  replay's `sound:` and its pad, splits and room names on its timeline, "What an as-played replay carries" above.
  The full run's menuing is 8,886 frames (2:28): it plays in 123,884 frames from the Start press to Zelda.
- **Nov 30, the full run as highlights, panels** (the owner: the maps, their monsters and the runs as overlays, a
  camera on Link that zooms out, across and back in to skip ahead, "This should NOT stop the other runs", a speed
  and sound change "between two rooms", "the controller and the splits are a new concept [...] panels"; the names
  the lead's: `follow`, `jumps`, `play`, `until`, `panels`, places in a run as `3x5c#1`, `4x71+30`): "Following a
  run" and "Panels" above. `full-run.scene` is the highlights (the run to 3x5c, a jump to it again from 3x4d-10, the
  leg to Dungeon 4 three times as fast and silent, a jump at 4x71+30 to it again from 4x31-10, to the end), the old
  composition `full-run-as-played.scene` on panels (frames 2720, 7400 and 25200 against the old movie's: the
  differences its compression's; the panels at scale 4.5 and detail 6 draw as the attachments did). Highlights over an
  overlay. The replay items' `controller`, `splits` and `room-names` keys are gone (panels).
- **Nov 30, later: the room followed, rooms held, the sound left behind** (the owner, after watching the clip): `mode:
  overlay` is now `follow-room` (the camera on the room, moving to the next through the scroll's frames; the screen
  wrap no longer glides across the map) and `follow-link` (the way before); `hold-rooms: true` keeps each room as the
  run left it, one z under the run (the highlights scene's runs at z 3, their held rooms at 2); a run is heard only
  while the camera is on it, faded out over a jump's zoom out and in over its zoom in. The index keeps each frame's
  picture place and an at-rest flag (`visits::AT_REST`, a new index); a held room is its last frame of play (mode
  5), Link frozen in it at the way out: the walk out through a wall (mode 6) draws none of the room's objects (3x4c's
  traps were gone from it).
- **Nov 30, later still: our HUD, a first draft** ("The HUD" above): the camera 1152 x 792 under a HUD panel of
  1152 x 288; the drops, counters, items, rupees, keys, bombs and hearts; `zelda::drops` (the owner's drop tracker,
  ported without the bomb assist) and `item_sprites` (asm:Item_DrawBySlot) in the zelda crate; a percent sign added
  to the game font. Stills and a 70-second clip in `video/movies/hud/` for his feedback.
- **Nov 30, evening: room names back, the speed plate, the level loads black** (the owner, watching the render):
  the highlights scene had lost its room names when it was made from the as-played one (a `room-names` panel again,
  over the bottom of the game); a `speed` panel, `3X >>` on a room name's plate at the game's top right while the
  run plays at another speed than the game's (`names::SpeedBadge`, each frame's speed from the plan's stretches; a
  `>` added to the game font; stretches slower than the game are still refused by the scene, the plate already
  says `0.5X >>`); a level load (game modes 2 and 3, about half a second into and out of every dungeon) drew nothing
  in an overlay, so the room the run had left showed under it (after each triforce, Link walking to it again): it
  is drawn where the last picture was, black as the game's screen. The replay's 19 level loads were its only
  mid-run frames with no picture place.
- **Nov 30, night: moments, `--range`, horizons** ("Moments" and "Ranges" above): one parser for every "when"
  (`scenes.moment`: `@1:30.5`, `@5400f`, `@ox77`, `@3x5b#2`, `@ox77#2+100`), cues at places resolved when the sound
  is made; `view.py` and `render.py --range FROM TO`; a range ending at a place reads its replay only to a horizon a
  little past it (`video_render::horizon`: the index, the moments, the HUD states and the sound; prefixes kept),
  the first cold range to 3x5b#2 in about 50 s instead of 7 minutes. `game_started` reads the moments only as far
  as the game's start.
- **Dec 1, the network** ("The network" above; the owner: the danger d-pad, "5 million numbers", the chart as a
  panel, attention as lines and as the map "over a few rooms"): the run's decisions reproduced at its own commit
  (8,723, the inputs exact, the distributions within 0.032 nats), captured once; `network.scene` (the run into
  Dungeon 3 with the lines, the saliency over 3x7b-3x5b, the chart over 3x4a-3x49, the danger pad) and
  `network-weights.scene`. The chart and the attention open the capture from two threads: its cache's lock is taken
  with the GIL released (taken with it held, the two waited on each other).
- **Dec 1, later: the owner's notes on the network** ("The network" above): the danger moved off the d-pad into a
  tray of its own under the pad (move, attack, item; then, his ask, titled DANGER INDICATOR: with each way's
  percent on a tile: "looks great"); the attention's rings gone from a scroll's first frame; the chart's sweep box by
  box inside the boxes; the weights a flight from readable numbers to the whole network instead of a wall.
