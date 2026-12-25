//! Every pack of dropped bombs in the rooms named, drop by drop, from recorded whole games (RewardHunt2, Dec 24: the
//! bomb drops Link leaves lying). The replay is only played (`replay::Player`), nothing is scored.
//!
//!     cargo run --release -p pool --example drop_scan -- OUT.jsonl ROOMS STOP REPLAY...
//!
//! `ROOMS` is `7:1a,7:29,1:23` (level:room in hex, the dungeon room itself, no cellar); `STOP` one room the same
//! way: a game is played until it enters that room (or ends). One JSON line a drop: `file`, `room`, `entry` (the
//! visit's first frame in the room), `appear` (the frame the pack lay first), `drop` and `link` (pixels then),
//! `bag` (Link's bombs `$658` then), `hearts` (`$66F`), `monsters` (alive then), `since_bomb` (frames since his
//! last bomb was laid, absent before any), `lay` (frames it lay until taken, gone or left), `end` (`taken`: his
//! bombs rose as it went; `left`: he left the room with it lying; `gone`: it vanished unused; `death`), `timer`
//! (its lifetime ticks at the end), `exit` (the visit's last frame in the room), `bag_exit`, and walking distances
//! in tiles over the room as it stood when he left (`Room::wavefront`, his own last tile the exit): `to_drop` (from
//! him to the pack when it fell), `detour` (to the pack and on to the exit, less his straight way to the exit, when
//! it fell), `detour_min` (the least of that over the frames it lay), `to_exit` (his way out when it fell).
//! Absent distances: no walkable way was found.

use replay::{Player, Replay};
use serde_json::json;
use std::io::{BufWriter, Write};
use std::sync::Arc;
use zcore::Rom;
use zelda::Tile;
use zelda::game::GameView;
use zelda::game_map::GameMap;
use zelda::room::Target;

const BOMBS: i16 = 0;
const MODE_PLAY: u8 = 5;

struct Drop {
    slot: i8,
    appear: u32,
    drop: (i32, i32),
    link: (i32, i32),
    bag: u8,
    hearts: u8,
    monsters: usize,
    since_bomb: Option<u32>,
    take: Vec<Tile>,
    tile: Tile,
    /// Link's tile on each frame it lay.
    path: Vec<Tile>,
    timer: u8,
    /// Its lifetime ticks when it lay first (255: the room's own treasure, no drop).
    timer0: u8,
    end: Option<&'static str>,
}

fn room_of(text: &str) -> Result<(u8, u8), String> {
    let (level, room) = text.split_once(':').ok_or(format!("{text}: not level:room"))?;
    Ok((level.parse().map_err(|_| format!("{text}: level"))?, u8::from_str_radix(room, 16).map_err(|_| format!("{text}: room"))?))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        return Err("usage: drop_scan OUT.jsonl ROOMS STOP REPLAY...".into());
    }
    let rooms = args[1].split(',').map(room_of).collect::<Result<Vec<_>, _>>()?;
    let stop = room_of(&args[2])?;
    let rom: Arc<Rom> = Rom::from_ines(&test_rom::bytes().ok_or("no ROM")?).map_err(|e| format!("the ROM: {e}"))?;
    let map = Arc::new(GameMap::builtin());
    let mut out = BufWriter::new(std::fs::File::create(&args[0])?);
    let resolve = |name: &str| -> std::io::Result<Vec<u8>> { Err(std::io::Error::other(format!("no state {name}"))) };
    for file in &args[3..] {
        let replay = Replay::parse(std::fs::read(file)?).map_err(|e| e.to_string())?;
        let mut player = Player::open(rom.clone(), replay, &resolve).map_err(|e| e.to_string())?;
        let mut here: Option<(u8, u8)> = None;
        let (mut entry, mut last_bag, mut last_laid) = (0u32, 0u8, None::<u32>);
        let mut drops: Vec<Drop> = Vec::new();
        let mut last_view: Option<GameView> = None;
        let close = |drops: &mut Vec<Drop>, view: Option<&GameView>, room: (u8, u8), entry: u32, exit: u32, how: &'static str,
                         out: &mut BufWriter<std::fs::File>|
         -> std::io::Result<()> {
            for d in drops.drain(..) {
                let mut line = json!({
                    "file": file, "room": format!("{}x{:02x}", room.0, room.1), "entry": entry, "appear": d.appear,
                    "drop": [d.drop.0, d.drop.1], "link": [d.link.0, d.link.1], "bag": d.bag, "hearts": d.hearts,
                    "monsters": d.monsters, "lay": d.path.len(), "end": d.end.unwrap_or(how), "timer": d.timer,
                    "timer0": d.timer0,
                    "exit": exit,
                });
                let o = line.as_object_mut().expect("an object");
                if let Some(since) = d.since_bomb {
                    o.insert("since_bomb".into(), json!(since));
                }
                if let Some(view) = view {
                    o.insert("bag_exit".into(), json!(view.ram()[0x658]));
                    let goal = view.link.tile();
                    let to_exit = view.room().wavefront(&[Target::Tile(goal)], &[], &[], false);
                    let targets: Vec<Target> = d.take.iter().copied().map(Target::Tile).collect();
                    let to_drop = view.room().wavefront(&targets, &[], &[], false);
                    // From the pack on to the exit: the nearest of its take tiles.
                    let onward = d.take.iter().filter_map(|&t| to_exit.get(t)).min().or(to_exit.get(d.tile));
                    let detour = |at: Tile| Some(to_drop.get(at)? + onward? - to_exit.get(at)?);
                    if let Some(&first) = d.path.first() {
                        if let Some(v) = to_drop.get(first) {
                            o.insert("to_drop".into(), json!(v));
                        }
                        if let Some(v) = to_exit.get(first) {
                            o.insert("to_exit".into(), json!(v));
                        }
                        if let Some(v) = detour(first) {
                            o.insert("detour".into(), json!(v));
                        }
                    }
                    if let Some(v) = d.path.iter().filter_map(|&t| detour(t)).min() {
                        o.insert("detour_min".into(), json!(v));
                    }
                }
                writeln!(out, "{line}")?;
            }
            Ok(())
        };
        loop {
            player.press_resets();
            let frame = player.frame();
            let ram = player.nes().ram();
            let (mode, room) = (ram[0x12], (ram[0x10], ram[0xEB]));
            if mode == MODE_PLAY && room == stop {
                break;
            }
            let inside = mode == MODE_PLAY && rooms.contains(&room);
            if inside {
                if here != Some(room) {
                    if let Some(old) = here {
                        close(&mut drops, last_view.as_ref(), old, entry, frame, "left", &mut out)?;
                    }
                    (here, entry, last_laid) = (Some(room), frame, None);
                    last_bag = ram[0x658];
                }
                let bag = ram[0x658];
                if bag < last_bag {
                    last_laid = Some(frame);
                }
                let mut image = Box::new([0u8; zelda::tables::RAM_SIZE]);
                image[..0x800].copy_from_slice(ram);
                image[0x800..].copy_from_slice(zelda::Nes::prg_ram(player.nes()));
                let view = GameView::new(&image, u64::from(frame), false, map.clone());
                let lying: Vec<_> = view.items.iter().filter(|it| it.id == BOMBS).collect();
                // A pack that is no longer there: taken if his bombs rose on this frame, else gone.
                for d in drops.iter_mut().filter(|d| d.end.is_none()) {
                    match lying.iter().find(|it| it.index == d.slot) {
                        Some(it) => {
                            d.timer = it.timer;
                            d.path.push(view.link.tile());
                        }
                        None => d.end = Some(if bag > last_bag { "taken" } else { "gone" }),
                    }
                }
                for it in &lying {
                    if !drops.iter().any(|d| d.slot == it.index && d.end.is_none()) {
                        drops.push(Drop {
                            slot: it.index,
                            appear: frame,
                            drop: (it.position.x, it.position.y),
                            link: (view.link.position.x, view.link.position.y),
                            bag,
                            hearts: ram[0x66F],
                            monsters: view.active_enemies().count(),
                            since_bomb: last_laid.map(|laid| frame - laid),
                            take: it.take_tiles(view.link_bounds()),
                            tile: it.tile(),
                            path: vec![view.link.tile()],
                            timer: it.timer,
                            timer0: it.timer,
                            end: None,
                        });
                    }
                }
                last_bag = bag;
                last_view = Some(view);
            } else if let Some(old) = here {
                // Between rooms (the scroll, the item screen): the visit ends when the room byte moves, when Link
                // goes down to the room's cellar (a pass of its own after it) or when he dies.
                let death = mode == 0x11;
                if room != old || death || mode == 0x09 || mode == 0x0B {
                    close(&mut drops, last_view.as_ref(), old, entry, frame, if death { "death" } else { "left" }, &mut out)?;
                    here = None;
                }
            }
            if !player.step(false).map_err(|e| e.to_string())? {
                break;
            }
        }
        if let Some(old) = here {
            close(&mut drops, last_view.as_ref(), old, entry, player.frame(), "left", &mut out)?;
        }
        writeln!(out, "{}", json!({"done": file, "frames": player.frame()}))?;
        out.flush()?;
    }
    Ok(())
}
