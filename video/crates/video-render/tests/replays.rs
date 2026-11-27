//! Replays as renders, against the emulator playing the corpus's golden run (power on to the end of the game).

use std::collections::HashMap;
use std::sync::Arc;
use video_render::canvas::{Canvas, Content, Item, Live};
use video_render::replays::{ReplayMode, ReplayRender, Skips, menuing};
use video_render::world;
use zcore::Rom;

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
    assert!(checked > 12_000 && scrolling > 500, "{checked} frames, {scrolling} mid-scroll");
    // Unlike: caves (black, with their person), cellars, a level's curtain. Never a frame mid-scroll.
    assert!(
        unlike * 50 < checked && worst.iter().all(|w| !w.5),
        "runs of frames mostly unlike the rooms (t from, to, x, y, least % alike, mid-scroll): {worst:?}"
    );
}
