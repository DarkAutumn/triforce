//! The room renders' shapes, the dungeons canvas against the `dungeons` render, and the durable artifacts.

use std::collections::BTreeSet;
use video_render::assets::Assets;
use video_render::{RENDER_NAMES, ROOM_H, ROOM_W, Render, dungeon, dungeons, overworld, render};
use zcore::Rom;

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
    assert_eq!(err, format!("unknown render bogus; known: {}", RENDER_NAMES.join(", ")));
}

#[test]
fn the_dungeons_canvas_is_the_dungeons_render() {
    let Some(prg) = prg() else { return };
    let dir = tempfile::tempdir().unwrap();
    let assets = Assets::new(dir.path(), &prg);
    for lit in [true, false] {
        let canvas = assets.canvas("dungeons", lit).unwrap();
        let composed = canvas.compose().unwrap();
        let whole = dungeons(&prg, lit).unwrap();
        assert!(composed.image == whole.image, "lit {lit}: the canvas differs from the dungeons render");
        assert_eq!(room_set(&composed), room_set(&whole));
    }
}

#[test]
fn focus_leaves_one_dungeon_as_it_is() {
    let Some(prg) = prg() else { return };
    let dir = tempfile::tempdir().unwrap();
    let assets = Assets::new(dir.path(), &prg);
    let whole = dungeons(&prg, true).unwrap();
    let mut canvas = assets.canvas("dungeons", true).unwrap();
    canvas.focus("dungeon5", 1.0, 0.0).unwrap();
    let dimmed = canvas.compose().unwrap();
    canvas.focus("dungeon5", 0.0, 1.0).unwrap();
    let hidden = canvas.compose().unwrap();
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

    let canvas = assets.canvas("dungeons", false).unwrap();
    let (ckey, composed) = assets.compose("dungeons", &canvas).unwrap();
    assert!(dir.path().join(format!("canvases/dungeons/{ckey}.png")).is_file());
    let (ckey2, read) = assets.compose("dungeons", &canvas).unwrap();
    assert_eq!((ckey2, read), (ckey.clone(), composed));
    let mut focused = canvas.clone();
    focused.focus("dungeon5", 0.5, 0.0).unwrap();
    assert_ne!(assets.compose("dungeons", &focused).unwrap().0, ckey, "a focused canvas shares the plain one's key");
}
