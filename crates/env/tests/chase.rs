//! Schema 9's `chase` and `entity_chase` (`env::observation::chase_blocks`) on hand-built RAM and a watch fed frame
//! by frame (schema 11: the chase target as the watch's belief holds it, `zelda::belief`, never `$4A` or `$60-$62`;
//! `timer_turn` as a player knows it), column by column.

use env::observation::{CHASE_SIZE, ENTITY_CHASE_SIZE, chase_blocks, feature_names};
use zelda::watch::Watch;

fn col(names: &[String], name: &str) -> usize {
    names.iter().position(|n| n == name).unwrap_or_else(|| panic!("no column {name}"))
}

/// 2 KB of RAM in play (mode 5) with Link's corner at (x, y), the chase target on him.
fn ram(x: u8, y: u8) -> Vec<u8> {
    let mut r = vec![0u8; 0x800];
    (r[0x12], r[0x11]) = (5, 1);
    (r[0x70], r[0x84]) = (x, y);
    (r[0x61], r[0x62]) = (x, y);
    r
}

/// A watch that saw a Darknut spawn at `at` walking `before` and arrive at its grid point there facing `after`.
fn decided(r: &[u8], at: (u8, u8), before: u8, after: u8) -> Watch {
    let mut r = r.to_vec();
    let mut w = Watch::default();
    let mut frame = |r: &mut Vec<u8>| {
        r[0x15] = r[0x15].wrapping_add(1);
        w.frame(r);
    };
    frame(&mut r);
    let s = 3;
    (r[0x34F + s], r[0x70 + s], r[0x84 + s], r[0x98 + s], r[0x3BC + s], r[0x394 + s]) =
        (0x0B, at.0, at.1, before, 0x20, 0x0F);
    frame(&mut r);
    (r[0x394 + s], r[0x98 + s]) = (0x10, after);
    frame(&mut r);
    w
}

#[test]
fn the_global_block_reads_the_belief_the_flip_and_the_hotspot() {
    let names = &feature_names().chase;
    assert_eq!(names.len(), CHASE_SIZE);
    let c = |name| col(names, name);
    // A first look: either flag alike; the target favoured on a tie is Link.
    let r = ram(128, 125);
    let (g, _) = chase_blocks(&r, &Watch::default());
    assert!((g[c("other")] - 0.5).abs() < 1e-6 && (g[c("target_belief")] - 0.5).abs() < 1e-6);
    assert_eq!((g[c("target_dx")], g[c("target_dy")]), (0.0, 0.0));
    assert!(g[c("flip_time")] > 0.0 && g[c("flip_time")] < 1.0);
    // Link on the hotspot's square: his mirror 1 px off on X, 5 on Y.
    assert_eq!(g[c("hotspot_dx")], 0.5 / 128.0);
    assert_eq!(g[c("hotspot_dy")], -2.5 / 128.0);
    assert_eq!(g[c("mirror_gap")], 5.0 / 255.0);
    // Link at the upper left; a Darknut spawned below him on his column, its timer known out, turns up at him on its
    // grid point: only flag 0 explains it.
    let r = ram(0x30, 0x5D);
    let w = decided(&r, (0x30, 0x9D), 1, 8);
    let (g, _) = chase_blocks(&r, &w);
    // (A decision is read with a slip of 2%: `zelda::belief`.)
    assert!(g[c("other")] < 0.03 && g[c("target_belief")] > 0.97);
    assert_eq!((g[c("target_dx")], g[c("target_dy")]), (0.0, 0.0));
    // The flag's own bytes and the drawn timer are not read.
    let mut s = r.clone();
    (s[0x4A], s[0x60], s[0x61], s[0x62]) = (7, 1, 0xCF, 0xA2);
    assert_eq!(chase_blocks(&s, &w).0, g);
    // One walking down on the mirror's row turns right, toward the mirror (the timer turn toward Link goes left): only
    // flag 1 explains it, the target Link's corner mirrored when it flipped.
    let w = decided(&r, (0x80, 0x9D), 4, 1);
    let (g, _) = chase_blocks(&r, &w);
    assert!(g[c("other")] > 0.97 && g[c("target_belief")] > 0.97);
    assert_eq!(g[c("target_dx")], (0xCF as f32 - 0x30 as f32) / 255.0);
    assert_eq!(g[c("target_dy")], (0xA2 as f32 - 0x5D as f32) / 255.0);
}

#[test]
fn a_darknut_walking_away_on_links_row_may_turn_straight_back() {
    let names = &feature_names().entity_chase;
    assert_eq!(names.len(), ENTITY_CHASE_SIZE);
    // A Red Darknut in RAM slot 2 walking left on Link's row, 8 px from its next grid point; Link 24 px behind it.
    let mut r = ram(0x78, 0x8D);
    let s = 2;
    r[0x34F + s] = 0x0B;
    (r[0x70 + s], r[0x84 + s]) = (0x60, 0x8D);
    (r[0x98 + s], r[0x3F8 + s]) = (2, 2);
    r[0x3BC + s] = 0x20;
    r[0x394 + s] = 0xF8;
    r[0x478 + s] = 0xFF;
    let (_, per) = chase_blocks(&r, &Watch::default());
    let row = &per[s - 1];
    assert!(per.iter().enumerate().all(|(i, p)| i == s - 1 || p.iter().all(|&v| v == 0.0)));
    assert_eq!(row[col(names, "turns")], 1.0);
    // 8 px at half a pixel a frame; walking left from a fraction of 0 the first sub-step borrows at once: pixels
    // on frames 1, 3, ..., 15.
    assert_eq!(row[col(names, "grid_time")], 15.0 / 64.0);
    assert_eq!(row[col(names, "toward")], 1.0);
    assert_eq!(row[col(names, "toward_E")], 1.0);
    assert_eq!(row[col(names, "reverse")], 1.0);
    assert_eq!(row[col(names, "reverse_link")], 1.0);
    // Its turn timer is not read: just after a turn (the watch's first frame), 16 of its 256 reloads are out by its
    // grid point 15 frames on.
    assert_eq!(row[col(names, "timer_turn")], 16.0 / 256.0);
    r[0x478 + s] = 0;
    assert_eq!(chase_blocks(&r, &Watch::default()).1[s - 1][col(names, "timer_turn")], 16.0 / 256.0);
    r[0x478 + s] = 0xFF;
    assert!(row[col(names, "chance")] >= 129.0 / 256.0);
    // Shadowing 20 px below its row: no turn toward Link, none back along its row.
    let mut r2 = r.clone();
    (r2[0x84], r2[0x62]) = (0x8D + 20, 0x8D + 20);
    let (_, per) = chase_blocks(&r2, &Watch::default());
    let row = &per[s - 1];
    assert_eq!((row[col(names, "toward")], row[col(names, "reverse_link")], row[col(names, "chance")]), (0.0, 0.0, 0.0));
    // Off with the clock: it makes no decision.
    r[0x66C] = 1;
    assert!(chase_blocks(&r, &Watch::default()).1.iter().all(|p| p.iter().all(|&v| v == 0.0)));
}
