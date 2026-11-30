//! Replays as renders, against the emulator playing the corpus's golden run (power on to the end of the game).

use std::collections::HashMap;
use std::sync::Arc;
use video_render::canvas::{Canvas, Content, Item, Live};
use video_render::replays::{ReplayMode, ReplayRender, Skips};
use video_render::{visits, world};
use zcore::Rom;
use zelda::screen::menuing;

const GOLDEN: &str = "../../../corpus/replays/golden-d3first-51-networks.tfreplay";

fn rom() -> Option<Arc<Rom>> {
    Some(Rom::from_ines(&test_rom::bytes()?).expect("valid Zelda ROM"))
}

fn golden() -> Vec<u8> {
    std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(GOLDEN)).expect("the golden replay")
}

/// A player of the golden replay, to compare with.
fn player(rom: &Arc<Rom>) -> replay::Player {
    replay::Player::open(Arc::clone(rom), replay::Replay::parse(golden()).unwrap(), &|_| unreachable!()).unwrap()
}

#[test]
fn as_played_is_the_screen_frame_by_frame_and_seeks_both_ways() {
    let Some(rom) = rom() else { return };
    let start = 20_000;
    let render = ReplayRender::open(Arc::clone(&rom), golden(), ReplayMode::AsPlayed, Skips::default(), start).unwrap();
    assert_eq!(render.size(), (256, 240));
    let mut p = player(&rom);
    p.seek(start).unwrap();
    // Forward one frame at a time, then a jump ahead, then back (through the marks).
    let mut want = Vec::new();
    for t in 0..1500u64 {
        p.step(true).unwrap();
        if t < 40 || t % 250 == 0 {
            want.push((t, p.nes().pixels().unwrap().to_vec()));
        }
    }
    let check = |t: u64, pixels: &[u8]| {
        let frame = render.at(t).unwrap().unwrap();
        assert_eq!((frame.x, frame.y, frame.image.width, frame.image.height), (0, 0, 256, 240));
        for (i, (&index, px)) in pixels.iter().zip(frame.image.rgba.chunks_exact(4)).enumerate() {
            let [r, g, b] = zcore::machine::PALETTE[usize::from(index & 0x3F)];
            assert_eq!(px, [r, g, b, 255], "frame {t} pixel {i}");
        }
    };
    for (t, pixels) in &want {
        check(*t, pixels);
    }
    for (t, pixels) in want.iter().rev() {
        check(*t, pixels);
    }
}

/// Skipping leaves out exactly the menuing (the submenu, the pause) and, asked, the room scrolls: frame `t` of the
/// render is the replay's `t`-th frame kept, to the replay's end.
#[test]
fn skips_leave_out_exactly_the_menu_and_scroll_frames() {
    let Some(rom) = rom() else { return };
    let open = |scrolls| {
        ReplayRender::open(Arc::clone(&rom), golden(), ReplayMode::AsPlayed, Skips { menus: true, scrolls }, 0).unwrap()
    };
    let renders = [open(false), open(true)];
    let mut p = player(&rom);
    let (mut kept, mut menu_frames, mut scroll_frames) = ([0u64; 2], 0, 0);
    let mut f = 0u32;
    while p.step(false).unwrap() {
        let ram = p.nes().ram();
        let scrolling = ram[0x12] == 7;
        if menuing(ram) {
            menu_frames += 1;
        } else {
            scroll_frames += u32::from(scrolling);
            for (i, render) in renders.iter().enumerate() {
                if i == 1 && scrolling {
                    continue;
                }
                if kept[i] % 4999 == 0 {
                    assert_eq!(render.replay_frame(kept[i]).unwrap(), Some(f), "render {i} frame {}", kept[i]);
                }
                kept[i] += 1;
            }
        }
        f += 1;
    }
    for (render, t) in renders.iter().zip(kept) {
        assert_eq!(render.replay_frame(t).unwrap(), None, "{} runs past the replay's end", render.key);
    }
    eprintln!("{f} replay frames, {menu_frames} menuing, {scroll_frames} scrolling; kept {kept:?}");
    assert!(menu_frames > 100 && scroll_frames > 1000, "the run menus {menu_frames} frames, scrolls {scroll_frames}");
}

/// A planned replay (a scene's fast-forward, its end, its later entry) shows replay frame `frames[i]` on frame
/// `delay + i`, the same picture the replay shows there drawn any other way, and nothing before its entry or past
/// its last frame; its frame map is its plan, from its entry.
#[test]
fn a_planned_replay_shows_its_frames_from_its_entry() {
    let Some(rom) = rom() else { return };
    let plain = ReplayRender::open(Arc::clone(&rom), golden(), ReplayMode::Overlay, Skips::default(), 20_000).unwrap();
    let frames = vec![20_000, 20_003, 20_006, 20_100];
    let planned = ReplayRender::open(Arc::clone(&rom), golden(), ReplayMode::Overlay, Skips::default(), 0)
        .unwrap()
        .planned(frames.clone(), 10)
        .unwrap();
    assert!(planned.at(9).unwrap().is_none() && planned.replay_frame(9).unwrap().is_none(), "before its entry");
    for (i, &f) in frames.iter().enumerate() {
        let (a, b) = (planned.at(10 + i as u64).unwrap().unwrap(), plain.at(u64::from(f - 20_000)).unwrap().unwrap());
        assert_eq!((a.x, a.y, &a.image), (b.x, b.y, &b.image), "frame {} shows replay frame {f}", 10 + i);
    }
    assert!(planned.at(14).unwrap().is_none(), "past its last frame");
    let dir = tempfile::tempdir().unwrap();
    let assets = video_render::assets::Assets::new(dir.path(), rom.prg());
    assert_eq!(planned.frame_map(&assets, |_, _| {}).unwrap().frames(), frames);
    assert!(planned.key != plain.key, "a plan is part of what names the picture");
    let backwards = ReplayRender::open(Arc::clone(&rom), golden(), ReplayMode::Overlay, Skips::default(), 0).unwrap();
    assert!(backwards.planned(vec![5, 4], 0).is_err(), "a plan goes forward");
}

/// An overlay's highlights sit on its play area in the world: every lit frame of a stretch of fighting (the d3first
/// run's 3x4b; the corpus's golden run has no TARGETS) lies within the columns of the room drawn then and starts no
/// higher than its top (the HUD's rows are not lit), and they are the as-played lights moved there.
#[test]
fn an_overlays_highlights_sit_on_its_play_area() {
    let Some(rom) = rom() else { return };
    let run = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../replays/2.0.1.2_d3first_single-run_single-network_136843f.tfreplay"))
    .unwrap();
    let detail = 2;
    let open = |mode| {
        let render = ReplayRender::open(Arc::clone(&rom), run.clone(), mode, Skips::default(), 7400).unwrap();
        Arc::new(render.highlighting().unwrap())
    };
    let (overlay, played) = (open(ReplayMode::Overlay), open(ReplayMode::AsPlayed));
    let lit_overlay = video_render::highlight::Highlights::new(Arc::clone(&overlay), detail).unwrap();
    let lit_played = video_render::highlight::Highlights::new(Arc::clone(&played), detail).unwrap();
    assert_eq!(lit_overlay.size(), (world::WIDTH, world::HEIGHT));
    let mut lit = 0;
    for t in 0..600 {
        let (Some(on), Some(screen)) = (lit_overlay.at(t).unwrap(), lit_played.at(t).unwrap()) else { continue };
        let (px, py, w, _) = overlay.place(t).unwrap().expect("a lit frame shows the room");
        let d = detail as i32;
        assert!(on.x >= px * d && on.x + on.image.width as i32 <= (px + w as i32) * d, "frame {t}: in the room");
        assert!(on.y >= py * d, "frame {t}: nothing over the HUD's rows");
        // The same lights: the screen's, less the rows above the play area, moved to the room.
        assert_eq!(on.x - screen.x, px * d, "frame {t}");
        let cut = (on.y - py * d) - (screen.y - 64 * d);
        assert!(cut >= 0, "frame {t}");
        let row = screen.image.width as usize * 4;
        assert_eq!(on.image.rgba[..], screen.image.rgba[cut as usize * row..], "frame {t}");
        lit += 1;
    }
    assert!(lit > 100, "{lit} frames lit");
}

/// The overlay's picture lands where its rooms are: during play and through every room scroll of the run's first
/// part, its pixels are mostly those of the rooms' renders at that place in the world (the rest: sprites, opened
/// doors, found secrets), up to the palette (a dark room, and the rooms around it while the palette fades). A few
/// frames are mostly something else (a cave, a cellar, a level's curtain), none of them mid-scroll.
#[test]
fn the_overlay_lands_on_the_rooms_it_shows() {
    let Some(rom) = rom() else { return };
    let prg = rom.prg().to_vec();
    let dir = tempfile::tempdir().unwrap();
    let assets = video_render::assets::Assets::new(dir.path(), &prg);
    let config = zelda::graphics::monsters::SpawnConfig::default();
    let mut world = Canvas::new(world::WIDTH, world::HEIGHT);
    for (name, at) in [("overworld", world::OVERWORLD), ("dungeons", world::DUNGEONS)] {
        let canvas = assets.canvas(name, true, &config).unwrap();
        world.add(Item::new(name, Content::Canvas(Arc::new(canvas)), at.0 as i32, at.1 as i32)).unwrap();
    }
    let world = world.compose(0).unwrap().image;
    let render = ReplayRender::open(Arc::clone(&rom), golden(), ReplayMode::Overlay, Skips::default(), 0).unwrap();
    assert_eq!(render.size(), (world::WIDTH, world::HEIGHT));
    // A power-on replay shows no room through its title, file select and name entry.
    let first = render.first_drawn(0).unwrap().expect("the run shows a room");
    assert!(first > 1000 && render.at(first - 1).unwrap().is_none() && render.at(first).unwrap().is_some(), "{first}");
    let (mut checked, mut blank, mut scrolling, mut unlike) = (0, 0, 0, 0);
    let mut worst: Vec<(u64, u64, i32, i32, u32, bool)> = Vec::new();
    // Mid-scroll frames placed exactly: their pixels equal the world's at the place given more than at a few pixels
    // off (a frame late, a horizontal scroll is 1-4 pixels off; a vertical split misread, 5 or 8).
    let offsets = [(-4, 0), (-2, 0), (-1, 0), (1, 0), (2, 0), (4, 0), (0, -8), (0, -5), (0, -1), (0, 1), (0, 5), (0, 8)];
    let equal_at = |frame: &video_render::canvas::LiveFrame, dx: i32, dy: i32| {
        let mut same = 0;
        for y in (0..176).step_by(2) {
            for x in (0..256).step_by(2) {
                let (wx, wy) = (frame.x + x + dx, frame.y + y + dy);
                if wx >= 0 && wy >= 0 && wx < world::WIDTH as i32 && wy < world::HEIGHT as i32 {
                    same += usize::from(frame.image.pixel(x as u32, y as u32) == world.pixel(wx as u32, wy as u32));
                }
            }
        }
        same
    };
    let (mut placed, mut misplaced) = (0, Vec::new());
    for t in (0..60_000u64).step_by(3) {
        let Some(frame) = render.at(t).unwrap() else { continue };
        assert_eq!((frame.image.width, frame.image.height), (256, 176));
        // Up to the palette: each colour of the overlay stands for the world colour it lies on most.
        let mut pairs: HashMap<([u8; 4], [u8; 4]), usize> = HashMap::new();
        for y in 0..176 {
            for x in 0..256 {
                let (wx, wy) = (frame.x + x, frame.y + y);
                if wx < 0 || wy < 0 || wx >= world::WIDTH as i32 || wy >= world::HEIGHT as i32 {
                    continue;
                }
                *pairs.entry((frame.image.pixel(x as u32, y as u32), world.pixel(wx as u32, wy as u32))).or_default() += 1;
            }
        }
        let mut best: HashMap<[u8; 4], usize> = HashMap::new();
        let mut colors: HashMap<[u8; 4], usize> = HashMap::new();
        for ((color, _), n) in pairs {
            let b = best.entry(color).or_default();
            *b = (*b).max(n);
            *colors.entry(color).or_default() += n;
        }
        // A picture of one colour nearly all over (a fade to black, a dark room gone dark) says nothing of where.
        if colors.values().max().is_some_and(|&n| n * 5 >= 4 * 256 * 176) {
            blank += 1;
            continue;
        }
        let share = best.values().sum::<usize>() as f64 / (256.0 * 176.0);
        // A position off the room grid is a scroll in progress.
        let between = frame.x % 256 != 0 || frame.y % 176 != 0;
        scrolling += usize::from(between);
        if between {
            let here = equal_at(&frame, 0, 0);
            match offsets.iter().find(|&&(dx, dy)| equal_at(&frame, dx, dy) > here) {
                Some(&off) => misplaced.push((t, off)),
                None => placed += 1,
            }
        }
        if share < 0.5 {
            unlike += 1;
            // Runs of unlike frames: (first t, last t, x, y, least % alike, any mid-scroll).
            let pct = (share * 100.0) as u32;
            match worst.last_mut() {
                Some((_, last, x, y, least, mid)) if *last + 3 == t && (*x, *y) == (frame.x, frame.y) => {
                    *last = t;
                    *least = (*least).min(pct);
                    *mid |= between;
                }
                _ => worst.push((t, t, frame.x, frame.y, pct, between)),
            }
        }
        checked += 1;
    }
    eprintln!("{checked} overlay frames checked, {blank} nearly blank, {scrolling} mid-scroll, {unlike} mostly unlike the rooms: {worst:?}");
    eprintln!("mid-scroll frames best where placed: {placed}; better elsewhere: {}", misplaced.len());
    assert!(checked > 12_000 && scrolling > 500, "{checked} frames, {scrolling} mid-scroll");
    // Some scrolls match as well a few pixels off: rooms of repeating floor, a dark room's palette fading.
    assert!(misplaced.len() * 10 < placed, "{placed} mid-scroll frames placed, better elsewhere: {misplaced:?}");
    // Unlike: caves (black, with their person), cellars, a level's curtain. Never a frame mid-scroll.
    assert!(
        unlike * 50 < checked && worst.iter().all(|w| !w.5),
        "runs of frames mostly unlike the rooms (t from, to, x, y, least % alike, mid-scroll): {worst:?}"
    );
}

/// The replay's index, against the game played again: a flag a frame (menuing, scrolling), a visit each time
/// `Room_EnterCommon` runs (game mode 4's init: walking or scrolling in, out of a cave or a cellar, a level's start),
/// back to back, and each visit's monsters where the game spawned them: every frame a captured monster stands in its
/// spawn cloud, the game has it at the captured place. The index is kept and read back the same.
#[test]
fn the_index_finds_the_visits_and_where_monsters_spawned() {
    let Some(rom) = rom() else { return };
    let dir = tempfile::tempdir().unwrap();
    let assets = video_render::assets::Assets::new(dir.path(), rom.prg());
    let render = ReplayRender::open(Arc::clone(&rom), golden(), ReplayMode::Overlay, Skips::default(), 0).unwrap();
    let index = render.replay_index(&assets, |_, _| {}).unwrap();
    assert_eq!(index.flags.len(), render.replay_frames() as usize);
    assert_eq!(render.replay_index(&assets, |_, _| panic!("indexed again")).unwrap(), index, "read back");
    // To a horizon (a range that ends at a place): the whole index cut there (1000 frames into a visit, its monsters
    // all out), kept as a prefix that serves a nearer horizon without indexing again, and no further one.
    let h = index.visits[index.visits.len() / 2].start + 1000;
    let near_dir = tempfile::tempdir().unwrap();
    let near_assets = video_render::assets::Assets::new(near_dir.path(), rom.prg());
    let open = |h| ReplayRender::open(Arc::clone(&rom), golden(), ReplayMode::Overlay, Skips::default(), 0).unwrap()
        .to_horizon(Some(h));
    assert_eq!(open(h).replay_index(&near_assets, |_, _| {}).unwrap(), index.clone().truncated(h));
    let nearer = open(h - 500).replay_index(&near_assets, |_, _| panic!("indexed again")).unwrap();
    assert_eq!(nearer, index.clone().truncated(h - 500));
    let mut further = false;
    open(h + 500).replay_index(&near_assets, |_, _| further = true).unwrap();
    assert!(further, "a prefix serves no further horizon");
    let visits = &index.visits;
    assert_eq!((visits[0].level, visits[0].room), (0, 0x77), "the run starts in ox77");
    for pair in visits.windows(2) {
        assert!(pair[0].start < pair[0].end && pair[0].end == pair[1].start, "{:?} then {:?}", pair[0], pair[1]);
    }
    let with_monsters = visits.iter().filter(|v| !v.monsters.is_empty()).count();
    assert!(with_monsters * 2 > visits.len(), "{with_monsters} of {} visits have monsters", visits.len());
    // Much of a run is played in rooms at rest (the frames a held room is taken from: the golden run's 48%, its title
    // and caves the rest); never while scrolling.
    let at_rest = index.flags.iter().filter(|&&f| f & visits::AT_REST != 0).count();
    assert!(at_rest * 3 > index.flags.len(), "{at_rest} of {} frames at rest", index.flags.len());
    assert!(index.flags.iter().all(|&f| f & visits::AT_REST == 0 || f & visits::SCROLLING == 0));

    let mut p = player(&rom);
    let (mut checked, mut v) = (0usize, 0usize);
    let mut entries = Vec::new();
    let mut entering = false;
    while p.step(false).unwrap() {
        let f = p.frame() - 1;
        let ram = p.nes().ram();
        let flags = (u8::from(menuing(ram)) * visits::MENUING) | (u8::from(ram[0x12] == 7) * visits::SCROLLING);
        assert_eq!(index.flags[f as usize] & (visits::MENUING | visits::SCROLLING), flags, "frame {f}'s flags");
        let entered = ram[0x12] == 4 && ram[0x11] != 0;
        if entered && !entering {
            entries.push((f, ram[0x10], ram[0xEB]));
        }
        entering = entered;
        // Each visit's monsters: in their clouds (metastate 1-3) they stand where they were taken.
        while v + 1 < visits.len() && visits[v + 1].start <= f {
            v += 1;
        }
        let visit = &visits[v];
        if f < visit.start || f - visit.start > 300 {
            continue;
        }
        for m in &visit.monsters {
            let s = usize::from(m.slot);
            if ram[0x34F + s] == m.kind && (1..=3).contains(&ram[0x405 + s]) && ram[0x492 + s] == 0 {
                assert_eq!(
                    (ram[0x70 + s], ram[0x84 + s]),
                    (m.x, m.y),
                    "frame {f}: level {} room 0x{:02x} slot {s} type ${:02X} in its cloud away from where it was taken",
                    visit.level,
                    visit.room,
                    m.kind
                );
                checked += 1;
            }
        }
    }
    let starts: Vec<(u32, u8, u8)> = visits.iter().map(|v| (v.start, v.level, v.room)).collect();
    assert_eq!(starts, entries, "the visits are the game's room entries");
    let menu_frames = index.flags.iter().filter(|&&f| f & visits::MENUING != 0).count();
    let scroll_frames = index.flags.iter().filter(|&&f| f & visits::SCROLLING != 0).count();
    eprintln!(
        "{} visits, {with_monsters} with monsters; {menu_frames} menuing and {scroll_frames} scrolling frames; \
         {checked} cloud frames at the captured place",
        visits.len()
    );
    assert!(menu_frames > 100 && scroll_frames > 1000 && checked > 1000, "too little of the run to say anything");
}

/// The replay's monsters canvas: at each frame a room shows the monsters of its next visit, none while it is being
/// visited, none after its last visit; rooms never visited have nothing.
#[test]
fn replay_enemies_show_each_rooms_next_visit() {
    let Some(rom) = rom() else { return };
    let dir = tempfile::tempdir().unwrap();
    let assets = video_render::assets::Assets::new(dir.path(), rom.prg());
    let skips = Skips { menus: true, scrolls: true };
    let render = ReplayRender::open(Arc::clone(&rom), golden(), ReplayMode::Overlay, skips, 0).unwrap();
    let index = render.replay_index(&assets, |_, _| {}).unwrap();
    let timeline = render.timeline(&index);
    for clouds in [false, true] {
        let canvas = visits::enemies_canvas(rom.prg(), render.sha1(), &index, &timeline, clouds).unwrap();
        assert!(!canvas.items.is_empty());
        // Every visit of ox77, and the frames between.
        let room = (0u8, 0x77u8);
        let visits: Vec<(usize, &visits::Visit)> =
            index.visits.iter().enumerate().filter(|(_, v)| (v.level, v.room) == room).collect();
        assert!(visits.len() >= 2, "ox77 visited {} times", visits.len());
        let shown = |t: u64| -> Vec<String> {
            canvas.items.iter().filter(|i| i.name.ends_with("room-0-77") && i.shown_at(t)).map(|i| i.name.clone()).collect()
        };
        let mut before = 0u32;
        for &(n, v) in &visits {
            let (from, until) = (timeline.render_frame(before), timeline.render_frame(v.start));
            if from < until && !v.monsters.is_empty() {
                assert_eq!(shown(from), [format!("visit-{n}-room-0-77")], "ox77 before its visit {n}");
                assert_eq!(shown(until - 1), [format!("visit-{n}-room-0-77")]);
            }
            let inside = timeline.render_frame(v.start);
            if inside < timeline.render_frame(v.end) {
                assert!(shown(inside).is_empty(), "ox77 shows monsters while visited ({n}): {:?}", shown(inside));
            }
            before = v.end;
        }
        assert!(shown(timeline.render_frame(before) + 1).is_empty(), "ox77 after its last visit");
        // Nothing but rooms the run visits.
        let visited: std::collections::BTreeSet<String> =
            index.visits.iter().map(|v| video_render::room_name(v.level, v.room)).collect();
        for item in &canvas.items {
            assert!(visited.iter().any(|r| item.name.ends_with(r.as_str())), "{} was never visited", item.name);
        }
        // A stage of it plays like its full shots.
        let stage = video_render::stage::Stage::new(&canvas).unwrap();
        assert!(stage.live);
        let (x, y) = world::room_origin(0, 0x77);
        let camera = video_render::camera::Camera { x: f64::from(x) - 300.0, y: f64::from(y) - 200.0, zoom: 1.5, width: 960, height: 540 };
        let mut last = None;
        for t in [0, 1, 7, 17_000, 17_001, 17_400, 30_000, 17_000] {
            let shot = stage.shoot_after(&camera, t, last).unwrap();
            assert!(shot.image == stage.shoot(&camera, t).unwrap(), "clouds {clouds}: frame {t}");
            last = Some(shot);
        }
    }
}

/// The camera's path that follows Link, on an overlay with the menus and the room scrolls left out: Link where the
/// render draws him (the index agrees with the render, frame by frame), the camera on him while he walks, and
/// through every doorway a glide, never a jump nor a step back.
#[test]
fn the_follow_path_keeps_link_centred_and_glides_through_doorways() {
    let Some(rom) = rom() else { return };
    let dir = tempfile::tempdir().unwrap();
    let assets = video_render::assets::Assets::new(dir.path(), rom.prg());
    let skips = Skips { menus: true, scrolls: true };
    let render = ReplayRender::open(Arc::clone(&rom), golden(), ReplayMode::Overlay, skips, 0).unwrap();
    let index = render.replay_index(&assets, |_, _| {}).unwrap();
    let timeline = render.timeline(&index);
    let path = visits::follow_path(&index, &timeline);
    let raw: Vec<Option<(i32, i32)>> = timeline
        .frames()
        .iter()
        .map(|&f| index.link[f as usize].map(|(x, y)| (i32::from(x), i32::from(y))))
        .collect();
    // The index's Link is the render's.
    for t in (17_000..40_000u64).step_by(97) {
        assert_eq!(render.link_at(t).unwrap(), raw[t as usize], "frame {t}");
    }
    let (mut steps, mut off) = (Vec::new(), Vec::new());
    let mut glides = 0;
    for t in 1..path.len() {
        let (Some(a), Some(b), Some(link)) = (path[t - 1], path[t], raw[t]) else { continue };
        let step = (b.0 - a.0).abs().max((b.1 - a.1).abs());
        if step > visits::FOLLOW_CUT as f32 {
            continue; // a cut: into a cave, the screen wrap
        }
        steps.push(step);
        off.push((b.0 - link.0 as f32).abs().max((b.1 - link.1 as f32).abs()));
        // A doorway: Link's place jumps 16 pixels with the scroll left out; while he keeps going that way, so does
        // the camera (no step back).
        if let (Some(l0), Some(l1)) = (raw[t - 1], raw[t])
            && (l1.0 - l0.0).abs().max((l1.1 - l0.1).abs()) == 16
            && t >= 20
            && t + 20 < path.len()
        {
            let dir = ((l1.0 - l0.0).signum() as f32, (l1.1 - l0.1).signum() as f32);
            let along = |a: (f32, f32), b: (f32, f32)| (b.0 - a.0) * dir.0 + (b.1 - a.1) * dir.1;
            let links: Vec<(f32, f32)> =
                raw[t - 20..t + 20].iter().flatten().map(|&(x, y)| (x as f32, y as f32)).collect();
            if links.windows(2).any(|w| along(w[0], w[1]) < 0.0) {
                continue; // he turns back himself (into a screen wrap)
            }
            let around: Vec<(f32, f32)> = path[t - 20..t + 20].iter().flatten().copied().collect();
            for w in around.windows(2) {
                assert!(along(w[0], w[1]) > -0.01, "frame {t}: the camera steps back through a doorway: {around:?}");
            }
            glides += 1;
        }
    }
    steps.sort_by(f32::total_cmp);
    off.sort_by(f32::total_cmp);
    let q = |v: &[f32], p: f64| v[((v.len() - 1) as f64 * p) as usize];
    eprintln!(
        "{} frames; camera step median {:.2} p99 {:.2} max {:.2}; off Link median {:.2} p90 {:.2} p99 {:.2}; {glides} doorway glides",
        steps.len(),
        q(&steps, 0.5),
        q(&steps, 0.99),
        q(&steps, 1.0),
        q(&off, 0.5),
        q(&off, 0.9),
        q(&off, 0.99)
    );
    assert!(glides > 50, "{glides} doorways");
    // At most Link's own fastest move (a knock back, 4) and a glide's steepest (16 pixels eased over 32 frames).
    assert!(q(&steps, 1.0) <= 5.0, "the camera jumps {} pixels in a frame", q(&steps, 1.0));
    assert!(q(&off, 0.5) == 0.0 && q(&off, 0.9) == 0.0, "Link off the centre while he walks");
}

/// Room scrolls placed from the room entered (`zelda::screen::Tracker`): every slide's last picture is the room
/// entered whole (the vertical split's 5 lines aside), a whirlwind's slide starts one room back from the room it
/// arrives in (the room before it, `WhirlwindPrevRoomId`, not where the flute was played), and a dungeon's door out
/// of the level (its scroll's init, then mode 2) stays in the dungeon's room.
#[test]
fn scrolls_land_in_the_room_entered() {
    use zelda::enums::Direction;
    use zelda::screen::{Frame, Screen, Scroll, ScrollPhase, Tracker};
    let Some(rom) = rom() else { return };
    let mut p = player(&rom);
    let mut tracker = Tracker::default();
    // Each frame read, and the (level, room) it left.
    let mut frames: Vec<(Frame, (u8, u8))> = Vec::new();
    while p.step(false).unwrap() {
        let ram = p.nes().ram();
        frames.push((tracker.after(ram), (ram[0x10], ram[0xEB])));
    }
    use ScrollPhase::{Armed, Moving, Settling, Starting};
    let sliding =
        |s: Screen| matches!(s, Screen::Scroll(Scroll { phase: Armed | Starting | Moving { .. } | Settling, .. }));
    let place = |f: &Frame| f.drawn.place.map(|p| (p.level, p.room));
    let (mut slides, mut whirlwinds, mut door_exits, mut same_room) = (0, 0, 0, 0);
    // The room a scroll leaves: the place of the first picture drawn with it.
    let mut from = None;
    for i in 2..frames.len() {
        let ((before, _), (now, left)) = (frames[i - 1], frames[i]);
        if matches!(now.drawn.screen, Screen::Scroll(_)) && !matches!(before.drawn.screen, Screen::Scroll(_)) {
            from = place(&now);
        }
        if sliding(before.drawn.screen) && !sliding(now.drawn.screen) {
            slides += 1;
            // `now` left mode 4, `RoomId` the room entered.
            assert_eq!(place(&before), Some(left), "frame {i}: the slide's last picture");
            assert!(matches!(before.drawn.offset, (0, 0) | (0, 5)), "frame {i}: {:?}", before.drawn.offset);
            same_room += usize::from(from == Some(left));
        }
        if let Screen::Scroll(Scroll { whirlwind: true, phase: Armed, dir }) = before.drawn.screen
            && !sliding(frames[i - 2].0.drawn.screen)
        {
            whirlwinds += 1;
            let back = match dir {
                Direction::E => (-256, 0),
                Direction::W => (256, 0),
                Direction::S => (0, -176),
                _ => (0, 176),
            };
            assert_eq!(before.drawn.offset, back, "frame {i}: a whirlwind's slide starts a room back");
            assert_ne!(place(&before), from, "frame {i}: a whirlwind arrives away from the flute");
        }
        if now.left == Screen::LevelLoad && matches!(before.left, Screen::Scroll(_)) {
            door_exits += 1;
            let (dungeon, _) = frames[i - 2].1;
            assert!(dungeon > 0, "frame {i}: a door out of a level");
            for f in [&frames[i - 1].0, &frames[i].0] {
                assert_eq!(f.drawn.place.map(|p| p.level), Some(dungeon), "frame {i}: still the dungeon's room");
                assert_eq!(f.drawn.offset, (0, 0));
            }
        }
    }
    eprintln!("{slides} slides, {whirlwinds} whirlwinds, {door_exits} doors out of a level, {same_room} to the same room");
}

/// A movie of a replay drawn by three lanes (each its own replay, asked for frames with gaps, forward only) is the
/// movie drawn by one, byte for byte: the golden run as it was played; and the full run's way (the 2.0.1.2 single
/// run, its menuing left out and its highlights lit over it) across its first menu cut.
#[test]
fn lanes_draw_a_replay_as_one_does() {
    use video_render::camera::Camera;
    use video_render::highlight::Highlights;
    use video_render::movie::{self, Placed};
    use video_render::stage::Stage;
    let Some(rom) = rom() else { return };
    let full_run = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../replays/2.0.1.2_d3first_single-run_single-network_136843f.tfreplay"),
    )
    .unwrap();
    let open = |bytes: &[u8], skips: Skips, start: u32| {
        ReplayRender::open(Arc::clone(&rom), bytes.to_vec(), ReplayMode::AsPlayed, skips, start).unwrap()
    };
    let lane = |bytes: &[u8], skips: Skips, start: u32, lit: bool| {
        let mut canvas = Canvas::new(256, 240);
        let opened = open(bytes, skips, start);
        let render = Arc::new(if lit { opened.highlighting().unwrap() } else { opened });
        if lit {
            let highlights: Arc<dyn Live> = Arc::new(Highlights::new(Arc::clone(&render), 2).unwrap());
            let mut item = Item::new("lit", Content::Live { key: "lit".into(), live: highlights }, 0, 0);
            item.z = 1;
            canvas.add(item).unwrap();
        }
        let live: Arc<dyn Live> = render;
        canvas.add(Item::new("run", Content::Live { key: "run".into(), live }, 0, 0)).unwrap();
        vec![Arc::new(Stage::new(&canvas).unwrap())]
    };
    let frames = |n: u64| -> Vec<Vec<Placed>> {
        (0..n)
            .map(|t| {
                let camera = Camera { x: 0.0, y: 0.0, zoom: 1.0, width: 256, height: 240 };
                vec![Placed { stage: 0, camera, t, x: 0, y: 0, z: 0 }]
            })
            .collect()
    };
    let movie = |frames: &[Vec<Placed>], lanes: &[Vec<Arc<Stage>>]| {
        let mut bytes = Vec::new();
        movie::render(256, 240, frames, lanes, 4, &mut |chunk| {
            bytes.extend_from_slice(chunk);
            Ok(())
        }, &mut || Ok(()))
        .unwrap();
        bytes
    };
    let golden = golden();
    let played = |_| lane(&golden, Skips::default(), 20_000, false);
    let one = movie(&frames(96), &[played(0)]);
    assert_eq!(one.len(), 96 * 256 * 240 * 3);
    assert!(movie(&frames(96), &[played(1), played(2), played(3)]) == one, "three lanes draw what one draws");
    // The full run's first menuing is cut at replay frame 44,620: 256 frames from 44,500 cross it.
    let skips = Skips { menus: true, scrolls: false };
    assert!(open(&full_run, skips, 44_500).replay_frame(255).unwrap().unwrap() > 44_500 + 255, "frames are left out");
    let cut = |_| lane(&full_run, skips, 44_500, true);
    let one = movie(&frames(256), &[cut(0)]);
    assert!(movie(&frames(256), &[cut(1), cut(2), cut(3)]) == one, "three lanes draw what one draws, lit and cut");
}
