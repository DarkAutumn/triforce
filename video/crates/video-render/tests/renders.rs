//! The room renders' shapes, the room canvases against the renders, stages against composed canvases, the rooms'
//! monsters, and the durable artifacts.

use std::collections::BTreeSet;
use std::sync::Arc;
use video_render::assets::{Assets, ENEMIES};
use video_render::camera::Camera;
use video_render::canvas::{Canvas, Content, Item};
use video_render::stage::Stage;
use video_render::{RENDER_NAMES, ROOM_H, ROOM_W, Render, dungeon, dungeons, overworld, render};
use zcore::Rom;
use zelda::graphics::monsters::SpawnConfig;

fn prg() -> Option<Vec<u8>> {
    let bytes = test_rom::bytes()?;
    Some(Rom::from_ines(&bytes).expect("valid Zelda ROM").prg().to_vec())
}

/// The listed room containing a pixel, if any; panics if two listed rooms overlap there.
fn room_at(render: &Render, x: u32, y: u32) -> Option<(u8, u8)> {
    let mut hits = render.rooms.iter().filter(|r| (r.x..r.x + ROOM_W).contains(&x) && (r.y..r.y + ROOM_H).contains(&y));
    let first = hits.next().map(|r| (r.level, r.room));
    assert!(hits.next().is_none(), "two rooms at ({x}, {y})");
    first
}

/// Every pixel opaque exactly where the render lists a room.
fn assert_opaque_exactly_in_rooms(render: &Render) {
    for y in 0..render.image.height {
        for x in 0..render.image.width {
            let listed = room_at(render, x, y).is_some();
            assert_eq!(render.image.pixel(x, y)[3], if listed { 255 } else { 0 }, "pixel ({x}, {y}), listed {listed}");
        }
    }
}

fn room_set(render: &Render) -> BTreeSet<(u8, u8, u32, u32)> {
    render.rooms.iter().map(|r| (r.level, r.room, r.x, r.y)).collect()
}

#[test]
fn dungeon_rooms_are_opaque_exactly_where_listed() {
    let Some(prg) = prg() else { return };
    for lit in [true, false] {
        let render = dungeons(&prg, lit).unwrap();
        assert_eq!((render.image.width, render.image.height), (8192, 1408));
        assert_opaque_exactly_in_rooms(&render);
        let levels: BTreeSet<u8> = render.rooms.iter().map(|r| r.level).collect();
        assert_eq!(levels.into_iter().collect::<Vec<_>>(), (1..=9).collect::<Vec<_>>());
    }
    for level in 1..=9 {
        let render = dungeon(&prg, level, true).unwrap();
        assert!(render.rooms.iter().all(|r| r.level == level));
        assert_opaque_exactly_in_rooms(&render);
        // The box is tight: a room touches each of its edges.
        assert!(render.rooms.iter().any(|r| r.x == 0) && render.rooms.iter().any(|r| r.y == 0));
        assert!(render.rooms.iter().any(|r| r.x + ROOM_W == render.image.width));
        assert!(render.rooms.iter().any(|r| r.y + ROOM_H == render.image.height));
    }
}

#[test]
fn the_overworld_is_opaque() {
    let Some(prg) = prg() else { return };
    let render = overworld(&prg);
    assert_eq!((render.image.width, render.image.height, render.rooms.len()), (4096, 1408, 128));
    assert!(render.image.rgba.chunks_exact(4).all(|p| p[3] == 255));
}

#[test]
fn unknown_render_names_the_known_ones() {
    let Some(prg) = prg() else { return };
    let err = render("bogus", &prg, true).unwrap_err().to_string();
    assert_eq!(err, format!("unknown render bogus; known: {}, room-<level>-<room hex>", RENDER_NAMES.join(", ")));
}

/// A map's canvas with its monsters canvas over it: items `map` (z 0) and `enemies` (z 1).
fn with_enemies(assets: &Assets, map: &str) -> Canvas {
    let config = SpawnConfig::default();
    let rooms = assets.canvas(map, true, &config).unwrap();
    let enemies = assets.canvas(&format!("{map}{ENEMIES}"), true, &config).unwrap();
    assert_eq!((rooms.width, rooms.height), (enemies.width, enemies.height));
    let mut canvas = Canvas::new(rooms.width, rooms.height);
    canvas.add(Item::new("map", Content::Canvas(Arc::new(rooms)), 0, 0)).unwrap();
    let mut layer = Item::new("enemies", Content::Canvas(Arc::new(enemies)), 0, 0);
    layer.z = 1;
    canvas.add(layer).unwrap();
    canvas
}

#[test]
fn room_canvases_are_the_room_renders() {
    let Some(prg) = prg() else { return };
    let dir = tempfile::tempdir().unwrap();
    let assets = Assets::new(dir.path(), &prg);
    let config = SpawnConfig::default();
    for lit in [true, false] {
        let composed = assets.canvas("dungeons", lit, &config).unwrap().compose(0).unwrap();
        let whole = dungeons(&prg, lit).unwrap();
        assert!(composed.image == whole.image, "lit {lit}: the dungeons canvas differs from the dungeons render");
        assert_eq!(room_set(&composed), room_set(&whole));
        for level in 1..=9 {
            let canvas = assets.canvas(&format!("dungeon{level}"), lit, &config).unwrap();
            assert!(canvas.compose(0).unwrap().image == dungeon(&prg, level, lit).unwrap().image, "dungeon{level}");
        }
    }
    let canvas = assets.canvas("overworld", true, &config).unwrap();
    assert!(canvas.compose(0).unwrap().image == overworld(&prg).image, "the overworld canvas differs");
}

#[test]
fn focus_leaves_one_dungeon_as_it_is() {
    let Some(prg) = prg() else { return };
    let dir = tempfile::tempdir().unwrap();
    let assets = Assets::new(dir.path(), &prg);
    let whole = dungeons(&prg, true).unwrap();
    let mut canvas = assets.canvas("dungeons", true, &SpawnConfig::default()).unwrap();
    canvas.focus(&["dungeon5"], 1.0, 0.0).unwrap();
    let dimmed = canvas.compose(0).unwrap();
    canvas.focus(&["dungeon5"], 0.0, 1.0).unwrap();
    let hidden = canvas.compose(0).unwrap();
    for room in &whole.rooms {
        let (x, y) = (room.x + 37, room.y + 53); // a pixel inside the room
        let (d, h, w) = (dimmed.image.pixel(x, y), hidden.image.pixel(x, y), whole.image.pixel(x, y));
        if room.level == 5 {
            assert_eq!((d, h), (w, w), "dungeon 5's room 0x{:02x} changed", room.room);
        } else {
            assert_eq!(d, [0, 0, 0, 255], "level {} room 0x{:02x} not dimmed to black", room.level, room.room);
            assert_eq!(h[3], 0, "level {} room 0x{:02x} not transparent", room.level, room.room);
        }
    }
}

#[test]
fn a_stage_at_a_whole_zoom_is_the_composed_canvas() {
    let Some(prg) = prg() else { return };
    let dir = tempfile::tempdir().unwrap();
    let assets = Assets::new(dir.path(), &prg);
    let mut canvas = with_enemies(&assets, "dungeon1");
    let room = assets.canvas("dungeon1-enemies", true, &SpawnConfig::default()).unwrap().items[0].name.clone();
    canvas.focus(&[&format!("map/{room}"), &format!("enemies/{room}")], 0.6, 0.0).unwrap();
    let stage = Stage::new(&canvas).unwrap();
    assert!(stage.period > 1, "dungeon 1's monsters do not move");
    for t in [0, 1, 5, 17, 100] {
        let composed = canvas.compose(t).unwrap().image;
        let camera = Camera { x: 0.0, y: 0.0, zoom: 1.0, width: canvas.width, height: canvas.height };
        assert!(stage.shoot(&camera, t).unwrap() == composed, "frame {t}");
        let camera = Camera { x: 256.0, y: 176.0, zoom: 2.0, width: 600, height: 300 };
        let zoomed = stage.shoot(&camera, t).unwrap();
        for y in 0..300 {
            for x in 0..600 {
                assert_eq!(zoomed.pixel(x, y), composed.pixel(256 + x / 2, 176 + y / 2), "frame {t} ({x}, {y})");
            }
        }
    }
}

#[test]
fn shots_from_the_last_shot_are_the_full_shots() {
    let Some(prg) = prg() else { return };
    let dir = tempfile::tempdir().unwrap();
    let assets = Assets::new(dir.path(), &prg);
    let mut canvas = with_enemies(&assets, "dungeons");
    canvas.focus(&["map/dungeon1", "enemies/dungeon1-enemies"], 0.4, 0.2).unwrap();
    let stage = Stage::new(&canvas).unwrap();
    for camera in [
        Camera { x: -10.0, y: 30.0, zoom: 0.37, width: 960, height: 540 },
        Camera { x: 300.3, y: 200.7, zoom: 2.5, width: 640, height: 360 },
    ] {
        let mut last = None;
        for t in [0, 1, 2, 3, 7, 8, 30, 31, 200, 199] {
            let shot = stage.shoot_after(&camera, t, last).unwrap();
            assert!(shot.image == stage.shoot(&camera, t).unwrap(), "zoom {} frame {t}", camera.zoom);
            last = Some(shot);
        }
    }
    // A camera following something on whole output pixels: each shot from the last, shifted, equals the full shot.
    for zoom in [2.5, 3.0, 0.75] {
        let mut last = None;
        let moves = [(0, 0), (1, 0), (3, -2), (-7, 5), (0, 1), (40, 0), (-2, -40), (700, 0), (0, 0)];
        let (mut gx, mut gy) = (400i64, 900i64); // the camera's place in output pixels
        for (t, (dx, dy)) in moves.into_iter().enumerate() {
            (gx, gy) = (gx + dx, gy + dy);
            let camera = Camera { x: gx as f64 / zoom, y: gy as f64 / zoom, zoom, width: 640, height: 360 };
            let t = t as u64 * 3;
            let shot = stage.shoot_after(&camera, t, last).unwrap();
            assert!(shot.image == stage.shoot(&camera, t).unwrap(), "zoom {zoom} frame {t} moved ({dx}, {dy})");
            last = Some(shot);
        }
    }
}

#[test]
fn every_room_with_a_drawn_monster_shows_it() {
    let Some(prg) = prg() else { return };
    let dir = tempfile::tempdir().unwrap();
    let assets = Assets::new(dir.path(), &prg);
    let mut rooms_with_monsters = 0;
    for level in 0..=9 {
        for room in video_render::level_rooms(&prg, level).unwrap() {
            let (_, monsters) = assets.enemies(level, room, &SpawnConfig::default()).unwrap();
            for m in &monsters {
                let frame = &m.animation.frames[0].render.image;
                assert!(frame.rgba.chunks_exact(4).any(|p| p[3] == 255), "L{level} 0x{room:02x} slot {}", m.monster.slot);
            }
            rooms_with_monsters += usize::from(!monsters.is_empty());
        }
    }
    assert!(rooms_with_monsters > 200, "only {rooms_with_monsters} rooms show a monster");
}

#[test]
fn artifacts_are_kept_and_read_back() {
    let Some(prg) = prg() else { return };
    let dir = tempfile::tempdir().unwrap();
    let assets = Assets::new(dir.path(), &prg);
    let (key, drawn) = assets.render("dungeon3", false).unwrap();
    let png = dir.path().join(format!("renders/dungeon3/{key}.png"));
    assert!(png.is_file() && png.with_extension("json").is_file());
    let (again, read) = Assets::new(dir.path(), &prg).render("dungeon3", false).unwrap();
    assert_eq!((again, &*read), (key.clone(), &*drawn));
    assert_ne!(assets.render_key("dungeon3", true), key, "lit and unlit share a key");
    assert_eq!(assets.render_key("overworld", true), assets.render_key("overworld", false));

    let config = SpawnConfig::default();
    let (ekey, monsters) = assets.enemies(1, 0x73, &config).unwrap();
    let (ekey2, read) = Assets::new(dir.path(), &prg).enemies(1, 0x73, &config).unwrap();
    assert_eq!(ekey, ekey2);
    assert_eq!(monsters.len(), read.len());
    for (a, b) in monsters.iter().zip(&read) {
        assert_eq!((a.monster, a.x, a.y, &*a.animation), (b.monster, b.x, b.y, &*b.animation));
    }
    let other = SpawnConfig { spawn_cycle: 3, ..config };
    assert_ne!(assets.enemies_key(1, 0x73, &other), ekey, "spawn configurations share a key");

    let canvas = assets.canvas("dungeons", false, &config).unwrap();
    let (ckey, composed) = assets.compose("dungeons", &canvas).unwrap();
    assert!(dir.path().join(format!("canvases/dungeons/{ckey}.png")).is_file());
    let (ckey2, read) = assets.compose("dungeons", &canvas).unwrap();
    assert_eq!((ckey2, read), (ckey.clone(), composed));
    let mut focused = canvas.clone();
    focused.focus(&["dungeon5"], 0.5, 0.0).unwrap();
    assert_ne!(assets.compose("dungeons", &focused).unwrap().0, ckey, "a focused canvas shares the plain one's key");
}
