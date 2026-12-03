//! `entity_shooter` (`env::observation::shooter_block`, schema 10, a full member since schema 11) and
//! `entity_wizzrobe` (`wizzrobe_block`, schema 11) on hand-built RAM and a watch fed frame by frame
//! (`zelda::watch::Watch`, as `Machine::step` feeds it): Goriyas read the catch's chances, not the timer it drew; a
//! red Goriya's heat; the other shooters on their timers; a blue Wizzrobe's row.

use env::observation::{
    ENTITY_SHOOTER_SIZE, ENTITY_WIZZROBE_SIZE, TREASURE_SLOT, feature_names, shooter_block, wizzrobe_block,
};
use zelda::tables::RAM_SIZE;
use zelda::watch::Watch;

fn col(name: &str) -> usize {
    feature_names().entity_shooter.iter().position(|n| n == name).unwrap_or_else(|| panic!("no column {name}"))
}

fn wcol(name: &str) -> usize {
    feature_names().entity_wizzrobe.iter().position(|n| n == name).unwrap_or_else(|| panic!("no column {name}"))
}

/// A Goriya of `obj_type` in RAM slot `slot` 1 px before a grid point, walking up at q-speed $20.
fn goriya(r: &mut [u8], slot: usize, obj_type: u8, timer: u8) {
    r[0x34F + slot] = obj_type;
    (r[0x70 + slot], r[0x84 + slot]) = (0x40, 0x8D);
    (r[0x98 + slot], r[0x3BC + slot], r[0x394 + slot]) = (8, 0x20, 0x0F);
    r[0x28 + slot] = timer;
}

/// One frame the NMI ran: the frame counter (`$15`) moves (a lag frame runs nothing), then the watch sees the RAM.
fn frame(r: &mut [u8], w: &mut Watch) {
    r[0x15] = r[0x15].wrapping_add(1);
    w.frame(r);
}

/// One frame: the NMI counts every live timer down, then the watch sees the RAM.
fn tick(r: &mut [u8], w: &mut Watch) {
    for slot in 1..=11 {
        r[0x28 + slot] = r[0x28 + slot].saturating_sub(1);
    }
    frame(r, w);
}

#[test]
fn the_goriya_columns_read_the_catchs_chances_not_the_drawn_timer() {
    assert_eq!(feature_names().entity_shooter.len(), ENTITY_SHOOTER_SIZE);
    let mut r = vec![0u8; 0x800];
    (r[0x12], r[0x11]) = (5, 1);                       // play (mode 5)
    (r[0x70], r[0x84]) = (0x60, 0x8D);
    goriya(&mut r, 1, 0x05, 0);
    goriya(&mut r, 2, 0x06, 0);
    goriya(&mut r, 3, 0x05, 0);
    r[0x34F + 4] = 0x0B;                                // a Red Darknut
    // Every Goriya waits for its boomerang, then slots 1 and 2 catch theirs: the catch draws $30 for both.
    let mut w = Watch::default();
    for slot in 1..=3 {
        r[0xAC + slot] = 0x80;
    }
    frame(&mut r, &mut w);
    for slot in 1..=2 {
        (r[0xAC + slot], r[0x28 + slot]) = (0, 0x30);
    }
    frame(&mut r, &mut w);
    // On the next frame both reach their grid point and turn right, at Link 32 px off on their row: the wish is set,
    // seen. Then they stand (q-speed 0: no grid point ahead).
    for slot in 1..=2 {
        (r[0x394 + slot], r[0x98 + slot]) = (0x10, 1);
    }
    tick(&mut r, &mut w);
    assert!(w.slot(1).wish == 1.0 && w.slot(2).wish == 1.0);
    for slot in 1..=3 {
        r[0x3BC + slot] = 0;
    }
    let (loaded, time, will, may, heat) =
        (col("loaded"), col("throw_time"), col("will_throw"), col("may_throw"), col("heat"));
    for _ in 0..46 {
        tick(&mut r, &mut w);
    }
    // RAM's timer reads 1 (a sure throw next frame); the columns know only the catch's chances: $30 at 48 in 256.
    assert_eq!(r[0x28 + 1], 1);
    let block = shooter_block(&r, &w);
    assert_eq!(block[0][loaded], 1.0);
    assert!((block[0][may] - 48.0 / 256.0).abs() < 1e-6, "{}", block[0][may]);
    assert!((block[0][will] - 48.0 / 256.0).abs() < 1e-6);
    assert_eq!(block[0][heat], 0.0);
    // The one still waiting, the Darknut, the treasure slot: no throw to come.
    assert_eq!(block[2], [0.0; ENTITY_SHOOTER_SIZE]);
    assert_eq!(block[3], [0.0; ENTITY_SHOOTER_SIZE]);
    assert_eq!(block[TREASURE_SLOT], [0.0; ENTITY_SHOOTER_SIZE]);
    // 200 frames able: the red one has not thrown, its heat high. The blue one could have thrown under each of $30,
    // $50 and $70 and did not (no game does: here RAM's frozen state hides its throw), so every timer is ruled out and
    // it reads as run out: a sure throw.
    for _ in 0..200 {
        tick(&mut r, &mut w);
    }
    let block = shooter_block(&r, &w);
    assert!(block[1][heat] > 0.6 && block[1][heat] < 1.0, "{}", block[1][heat]);
    assert_eq!((block[0][may], block[0][will], block[0][time]), (1.0, 1.0, 1.0));
    // The red one throws: no heat while its boomerang flies.
    r[0xAC + 2] = 0x80;
    frame(&mut r, &mut w);
    assert_eq!(shooter_block(&r, &w)[1], [0.0; ENTITY_SHOOTER_SIZE]);
}

#[test]
fn the_other_shooters_fill_their_rows_by_their_timers() {
    let mut r = vec![0u8; 0x800];
    (r[0x34F + 1], r[0x451 + 1], r[0x412 + 1]) = (0x03, 0x14, 1);       // a Moblin 4 frames from its arrow
    (r[0x34F + 2], r[0xAC + 2], r[0x28 + 2]) = (0x11, 3, 0xFF);         // a Zora 2 frames from its fireball
    (r[0x34F + 3], r[0xAC + 3]) = (0x24, 0xB8);                         // a red Wizzrobe 8 frames from its shot
    r[0x34F + 4] = 0x23;                                                // a blue Wizzrobe: not covered
    (r[0x34F + 5], r[0x28 + 5]) = (0x3D, 0x70);                         // Aquamentus, its mouth shut
    (r[0x34F + 6], r[0x380 + 6]) = (0x33, 0x10);                        // Gohma, its fireball 16 frames off
    (r[0x34F + 7], r[0x451 + 7]) = (0x09, 0);                           // a blue Octorok walking: 33 frames at least
    let block = shooter_block(&r, &Watch::default());
    let (loaded, time, will) = (col("loaded"), col("throw_time"), col("will_throw"));
    let row = |i: usize| (block[i][loaded], block[i][time], block[i][will]);
    assert_eq!(row(0), (1.0, 1.0 - 4.0 / 112.0, 1.0));
    assert_eq!(row(1), (1.0, 1.0 - 2.0 / 112.0, 1.0));
    assert_eq!(row(2), (1.0, 1.0 - 8.0 / 112.0, 1.0));
    assert_eq!(block[3], [0.0; ENTITY_SHOOTER_SIZE]);
    // Its volley just came (the watch's first frame): every reload is 112 frames or more off.
    assert_eq!(row(4), (1.0, 0.0, 0.0));
    assert_eq!(row(5), (1.0, 1.0 - 16.0 / 112.0, 1.0));
    assert_eq!(row(6), (1.0, 1.0 - 33.0 / 112.0, 0.0));
}

#[test]
fn a_blue_wizzrobe_fills_its_row_and_nothing_else_does() {
    assert_eq!(feature_names().entity_wizzrobe.len(), ENTITY_WIZZROBE_SIZE);
    let mut r = vec![0u8; RAM_SIZE];
    (r[0x70], r[0x84]) = (0x60, 0x8D);
    r[0x34A] = 0x78;
    (r[0x34F + 2], r[0x70 + 2], r[0x84 + 2], r[0x98 + 2]) = (0x23, 0x50, 0x8D, 1);
    r[0x34F + 3] = 0x24;                                // a red Wizzrobe: no row here
    let mut w = Watch::default();
    // Its walking phase begins (its first update: the timer loaded), then it walks 90 frames.
    frame(&mut r, &mut w);
    r[0x28 + 2] = 0xF3;
    frame(&mut r, &mut w);
    for _ in 0..90 {
        tick(&mut r, &mut w);
    }
    let block = wizzrobe_block(&r, &w);
    assert_eq!(block[0], [0.0; ENTITY_WIZZROBE_SIZE]);
    assert_eq!(block[2], [0.0; ENTITY_WIZZROBE_SIZE]);
    let row = block[1];
    assert_eq!((row[wcol("blue")], row[wcol("walking")], row[wcol("standing")]), (1.0, 1.0, 0.0));
    assert_eq!(row[wcol("walked")], 90.0 / 256.0);
    // 90 frames in: 10 of the 32 lengths stand within 16 frames; its own ($F3, long) is not read.
    assert!((row[wcol("stop_soon")] - 10.0 / 32.0).abs() < 1e-6);
    assert_eq!(row[wcol("land_NE")], 1.0);
    assert_eq!((row[wcol("turn_known")], row[wcol("turn_time")]), (0.0, 0.0));
}
