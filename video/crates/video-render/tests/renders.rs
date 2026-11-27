//! The room renders' shapes: a dungeon room is opaque exactly where the render lists it, the overworld everywhere.

use video_render::{ROOM_H, ROOM_W, Render, dungeons, overworld, render};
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

#[test]
fn dungeon_rooms_are_opaque_exactly_where_listed() {
    let Some(prg) = prg() else { return };
    for lit in [true, false] {
        let render = dungeons(&prg, lit).unwrap();
        assert_eq!((render.image.width, render.image.height), (8192, 1408));
        for y in 0..render.image.height {
            for x in 0..render.image.width {
                let alpha = render.image.pixel(x, y)[3];
                let listed = room_at(&render, x, y).is_some();
                assert_eq!(alpha, if listed { 255 } else { 0 }, "pixel ({x}, {y}), listed {listed}");
            }
        }
        let levels: std::collections::BTreeSet<u8> = render.rooms.iter().map(|r| r.level).collect();
        assert_eq!(levels.into_iter().collect::<Vec<_>>(), (1..=9).collect::<Vec<_>>());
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
    assert_eq!(err, "unknown render bogus; known: overworld, dungeons, tiles-overworld, tiles-dungeon");
}
