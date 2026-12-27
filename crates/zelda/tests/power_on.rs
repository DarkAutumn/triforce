//! `zelda::power_on` on zcore: the boot is the base movie's inputs, the delay alone moves the RNG, the
//! file-select screen waits as long as the longest delay, only registrable names are taken, and the frame rule
//! is 4 frames (a run's delay is its index in frame rules).

mod common;

use common::{open_core, repo};
use zcore::ZCore;
use zelda::executor::buttons::{LEFT, UP};
use zelda::power_on::{self, IDLE_STATES, IDLE_STEP};
use zelda::{Nes, ZeldaError};

/// zcore that logs every frame's buttons.
struct Logged(ZCore, Vec<u8>);

impl Nes for Logged {
    type State = zcore::MachineState;

    fn run_frame(&mut self, buttons: u8, render: bool) {
        assert!(!render, "the boot renders nothing");
        self.0.run_frame(buttons, render);
        self.1.push(buttons);
    }

    fn ram(&self) -> &[u8; 0x800] {
        self.0.ram()
    }

    fn prg_ram(&self) -> &[u8; 0x2000] {
        self.0.prg_ram()
    }

    fn poke(&mut self, _: u16, _: u8) {
        panic!("the boot writes no memory");
    }

    fn snapshot(&self) -> Self::State {
        self.0.snapshot()
    }

    fn restore(&mut self, state: &Self::State) {
        self.0.restore(state);
    }

    fn poke_state(_: &mut Self::State, _: u16, _: u8) {
        panic!("the boot writes no memory");
    }
}

fn booted(name: &str, delay: u32) -> Option<Logged> {
    let mut nes = Logged(open_core()?, Vec::new());
    let frames = power_on::boot(&mut nes, name, delay).unwrap_or_else(|e| panic!("{name:?} {delay}: {e}"));
    assert_eq!(frames as usize, nes.1.len());
    assert_eq!((nes.peek(0x12), nes.peek(0x10), nes.peek(0xEB)), (5, 0, 0x77), "{name:?} {delay}");
    Some(nes)
}

const RNG: std::ops::RangeInclusive<usize> = 0x18..=0x24;

/// Slot 1's name as the game keeps it (`$0638`: its character codes, digits 0-9, then A-Z from 0x0A, space 0x24).
fn registered(nes: &Logged) -> String {
    nes.ram()[0x638..0x640]
        .iter()
        .map(|&code| match code {
            0x00..=0x09 => (b'0' + code) as char,
            0x0A..=0x23 => (b'A' + code - 0x0A) as char,
            0x24 => ' ',
            _ => '?',
        })
        .collect()
}

#[test]
fn the_boot_is_the_base_movies_inputs() {
    let Some(nes) = booted("LINK", 0) else { return };
    let movie = movie::Movie::load(&repo().join("corpus/movies/power_on_to_start.tfmovie")).unwrap();
    assert!(movie.pokes.is_empty());
    assert_eq!(nes.1, movie.inputs);
    assert_eq!(registered(&nes), "LINK    ");
    // The same game whatever the case of the name.
    let lower = booted("link", 0).unwrap();
    assert!(lower.ram() == nes.ram() && lower.prg_ram() == nes.prg_ram());
}

#[test]
fn the_delay_alone_moves_the_rng() {
    let (Some(a), Some(b), Some(c)) = (booted("LINK", 37), booted("LINK", 37), booted("LINK", 38)) else {
        return;
    };
    assert!(a.ram() == b.ram() && a.prg_ram() == b.prg_ram(), "the same name and delay give the same machine");
    assert_ne!(a.ram()[RNG], c.ram()[RNG], "one more idle frame is another RNG phase");
    assert_eq!(c.1.len(), a.1.len() + 1);
    // The idle is on the file-select screen: the frames after TO_FILE_SELECT, before the first START of the name.
    let to_file_select: u32 = power_on::TO_FILE_SELECT.iter().map(|&(_, frames)| frames).sum();
    let idle = &c.1[to_file_select as usize..][..38];
    assert!(idle.iter().all(|&buttons| buttons == 0));
    assert_eq!(c.1[to_file_select as usize + 38], 0x08);
    // Another name is another game with the same RNG (the name takes other inputs: more or fewer frames).
    let zora = booted("ZORA 64", 37).unwrap();
    assert_eq!(registered(&zora), "ZORA 64 ");
    assert_ne!(zora.1.len(), a.1.len());
}

/// The longest wait a run takes: seed 32766's, 131,064 frames (`run_delay`).
fn longest_delay() -> u32 {
    power_on::run_delay(u64::from(power_on::FRAME_RULES) - 1)
}

#[test]
fn the_file_select_screen_waits_out_the_longest_delay() {
    let Some(core) = open_core() else { return };
    let mut nes = Logged(core, Vec::new());
    power_on::to_file_select(&mut nes).unwrap();
    let longest = longest_delay();
    assert_eq!(longest, 131_064);
    let mut idled = 0;
    while idled < longest {
        let frames = IDLE_STEP.min(longest - idled);
        power_on::idle(&mut nes, frames);
        idled += frames;
        assert_eq!(nes.peek(0x12), 1, "still on the file-select screen after {idled} idle frames");
    }
    power_on::register_and_start(&mut nes, "LINK").unwrap();
    assert_eq!((nes.peek(0x12), nes.peek(0x10), nes.peek(0xEB)), (5, 0, 0x77));
    assert_eq!(registered(&nes), "LINK    ");
}

#[test]
fn only_registrable_names_boot() {
    for (name, problem) in [
        ("ZELDA", "second quest"),
        ("zelda1", "second quest"),
        ("", "1 to 8 characters"),
        ("   ", "all spaces"),
        ("NINELETTR", "1 to 8 characters"),
        ("A-B", "only A-Z, 0-9 and spaces"),
    ] {
        match power_on::name_cells(name) {
            Err(ZeldaError::Boot(reason)) => assert!(reason.contains(problem), "{name:?}: {reason}"),
            other => panic!("{name:?}: {other:?}"),
        }
    }
    // A refused name runs no frame.
    if let Some(core) = open_core() {
        let mut nes = Logged(core, Vec::new());
        assert!(power_on::boot(&mut nes, "ZELDA", 0).is_err());
        assert!(nes.1.is_empty());
    }
    assert_eq!(power_on::name_cells("az09 ").unwrap(), [0, 25, 33, 42, 43]);
    // Every character the board offers a name lands in the save slot as itself.
    if let Some(nes) = booted("Q7 0X9", 0) {
        assert_eq!(registered(&nes), "Q7 0X9  ");
    }
}

/// A person may type ZELDA (`emu-zelda.py --name ZELDA`): the board takes it (`board_cells`, which a run's
/// `name_cells` refuses), and the game starts slot 1 in the second quest (`QuestNumbers` $062D = 1).
#[test]
fn zelda_is_typed_and_starts_the_second_quest() {
    assert!(power_on::name_cells("ZELDA").is_err());
    assert_eq!(power_on::board_cells("zelda").unwrap(), [25, 4, 11, 3, 0]);
    let Some(core) = open_core() else { return };
    let mut nes = Logged(core, Vec::new());
    power_on::to_file_select(&mut nes).unwrap();
    power_on::register_and_start(&mut nes, "ZELDA").unwrap();
    assert_eq!((nes.peek(0x12), nes.peek(0x10), nes.peek(0xEB)), (5, 0, 0x77));
    assert_eq!(registered(&nes), "ZELDA   ");
    assert_eq!(nes.peek(0x062D), 1, "the second quest");
}

/// The idle states cover every run's delay: the longest (131,064) idles less than `IDLE_STEP` frames past the last.
#[test]
fn idle_states_are_named_by_their_frames() {
    assert_eq!([0, 1999, 2000, 30000, 32766, 32768, 130_000, 999_999].map(power_on::nearest_idle),
               [0, 0, 2000, 30000, 32000, 32000, 130_000, 130_000]);
    let longest = longest_delay();
    assert_eq!(power_on::nearest_idle(longest), IDLE_STATES * IDLE_STEP);
    assert!(longest - power_on::nearest_idle(longest) < IDLE_STEP);
    assert_eq!(power_on::idle_state_name(2000), "power_on_v2/idle_02000");
    assert_eq!(power_on::idle_state_name(30000), "power_on_v2/idle_30000");
    assert_eq!(power_on::idle_state_name(130_000), "power_on_v2/idle_130000");
}

/// Walks Link from the first gameplay frame into the sword cave (up, left, up onto the entrance) and waits out
/// the walk down its steps, until the cave mode ($0B) begins.  Returns the frames run.
fn into_the_sword_cave<N: Nes>(nes: &mut N) -> u32 {
    let mut frames = 0;
    let mut walk = |nes: &mut N, buttons: u8, more: &dyn Fn(&N) -> bool| {
        for _ in 0..200 {
            if !more(nes) {
                return;
            }
            nes.run_frame(buttons, false);
            frames += 1;
        }
        panic!("Link is stuck walking {buttons:#04x}");
    };
    walk(nes, UP, &|nes| nes.peek(0x84) > 93);
    walk(nes, LEFT, &|nes| nes.peek(0x70) > 64);
    walk(nes, UP, &|nes| nes.peek(0x12) == 5);
    assert_eq!(nes.peek(0x12), 0x10, "the walk down the cave's steps");
    walk(nes, 0, &|nes| nes.peek(0x12) == 0x10);
    assert_eq!(nes.peek(0x12), 0x0B, "in the cave");
    frames
}

/// The frame rule (`power_on::FRAME_RULE`, 4).  Every delay is another machine at the first controllable
/// frame, but the walk down the first cave's steps moves Link only on frames with `FrameCounter AND 3 = 0`
/// (asm:Mode10Stairs_Update_Full), so the delays fall in classes of exactly 4 consecutive ones that reach the
/// cave on the same frame since power on, with the same random numbers and `FrameCounter`; the next class
/// reaches it 4 frames later, another RNG phase; each class holds one multiple of 4.  Checked at the start of
/// the seeds' cycle, around the corpus golden's delay (16610), across the old cap of 32766 (seeds 8191-8193 wait
/// 32764, 32768 and 32772) and at the cycle's end (seed 32766 waits 131,064).
#[test]
fn the_frame_rule_is_four_frames() {
    let Some(mut nes) = open_core() else { return };
    assert_eq!(power_on::FRAME_RULE, 4);
    let to_file_select = power_on::to_file_select(&mut nes).unwrap();
    let mut at = 0;
    for delays in [0..24, 16_600..16_624, 32_752..32_776, 131_041..131_065] {
        power_on::idle(&mut nes, delays.start - at);
        at = delays.start;
        let file_select = nes.snapshot();
        // (delay, the first controllable frame's RNG and FrameCounter, frames since power on at the cave, its RNG
        // and FrameCounter there)
        let mut arrivals = Vec::new();
        for delay in delays.clone() {
            nes.restore(&file_select);
            power_on::idle(&mut nes, delay - delays.start);
            let started = power_on::register_and_start(&mut nes, "LINK").unwrap();
            let start = (nes.ram()[RNG].to_vec(), nes.peek(0x15));
            let frame = to_file_select + delay + started + into_the_sword_cave(&mut nes);
            arrivals.push((delay, start, frame, nes.ram()[RNG].to_vec(), nes.peek(0x15)));
        }
        nes.restore(&file_select);
        let mut classes: Vec<Vec<u32>> = Vec::new();
        for (i, (delay, start, frame, rng, counter)) in arrivals.iter().enumerate() {
            let Some((_, last_start, last_frame, last_rng, last_counter)) = i.checked_sub(1).map(|i| &arrivals[i])
            else {
                classes.push(vec![*delay]);
                continue;
            };
            assert_ne!(start, last_start, "delay {delay}: another machine at the first controllable frame");
            if frame == last_frame {
                assert!((rng, counter) == (last_rng, last_counter), "delay {delay}: the same time is the same RNG");
                classes.last_mut().unwrap().push(*delay);
            } else {
                assert_eq!(*frame, last_frame + power_on::FRAME_RULE, "delay {delay}: the next frame rule");
                assert_ne!(rng, last_rng, "delay {delay}: another frame rule is another RNG phase");
                classes.push(vec![*delay]);
            }
        }
        let inner = &classes[1..classes.len() - 1];
        assert!(inner.len() >= 4 && inner.iter().all(|class| class.len() == 4), "{classes:?}");
        // The delays runs take (multiples of 4, `run_delay`): each reaches the cave exactly 4 frames after the one
        // before, with another RNG.
        let ruled: Vec<_> = arrivals.iter().filter(|a| a.0 % power_on::FRAME_RULE == 0).collect();
        for pair in ruled.windows(2) {
            let ((delay, _, frame, rng, _), (_, _, last_frame, last_rng, _)) = (pair[1], pair[0]);
            assert_eq!(*frame, last_frame + power_on::FRAME_RULE, "delay {delay}: one frame rule after the last");
            assert_ne!(rng, last_rng, "delay {delay}: another RNG phase");
        }
    }
}

/// FableFrameRule (Nov 28): delay 32768, seed 8192's wait (the first past the old cap of 32766), starts with delay
/// 1's RNG, one register period on, but `FrameCounter` is 3 off mod 4, so it reaches the cave on an RNG phase none
/// of the delays 0..8 reaches: another game than seeds 0, 1 and 2 (the first seeds the cap made it).
#[test]
fn delay_32768_is_another_game_than_the_first_frame_rules() {
    let Some(mut nes) = open_core() else { return };
    power_on::to_file_select(&mut nes).unwrap();
    let file_select = nes.snapshot();
    // (the first controllable frame's RNG and FrameCounter, the cave's RNG and FrameCounter)
    let mut arrive = |delay: u32| {
        nes.restore(&file_select);
        power_on::idle(&mut nes, delay);
        power_on::register_and_start(&mut nes, "LINK").unwrap();
        let start = (nes.ram()[RNG].to_vec(), nes.peek(0x15));
        into_the_sword_cave(&mut nes);
        (start, (nes.ram()[RNG].to_vec(), nes.peek(0x15)))
    };
    let far = arrive(32768);
    let near: Vec<_> = (0..=8).map(&mut arrive).collect();
    assert_eq!(far.0.0, near[1].0.0, "delay 32768 starts with delay 1's RNG (the register's period is 32767)");
    assert_ne!(far.0.1 & 3, near[1].0.1 & 3, "but on another FrameCounter phase");
    for (delay, (_, cave)) in near.iter().enumerate() {
        assert_ne!(&far.1, cave, "delay 32768 reaches the cave as delay {delay} does");
    }
}

/// FrameCap (Nov 28): the seeds' cycle (`FRAME_RULES`, 32767: one start per phase of the register at the cave) is not
/// the game's.  On the file-select screen only the register, `FrameCounter` ($15), `LongTimerCycle` ($26, the
/// 10-frame divider of the long timers) and the menu's sprite rotation (`RollingSpriteIndex`, $341, which every
/// gameplay frame sets anew) move, so a wait one register period (4 x 32767 frames) longer starts the game with the
/// same memory but `FrameCounter` 4 lower and `LongTimerCycle` 2 higher (4 x 32767 is -4 mod 256 and -2 mod 10 on
/// a counter counting down).  The long timers then tick on other frames: the start room's chase timer reloads from
/// the register on other frames, and Link reaches the cave with the same register but another chase state
/// (`IsChasingOtherTarget` $60, the target $61-$62): another game.  The waits 4k repeat the whole memory only every
/// lcm(32767, 64, 5) = 10,485,440 frame rules.
#[test]
fn a_wait_one_register_period_longer_is_another_game() {
    let Some(mut nes) = open_core() else { return };
    power_on::to_file_select(&mut nes).unwrap();
    let file_select = nes.snapshot();
    let (ram, prg_ram) = (*nes.ram(), *nes.prg_ram());
    let mut moved = std::collections::BTreeSet::new();
    for _ in 0..3000 {
        power_on::idle(&mut nes, 1);
        moved.extend((0..0x800).filter(|&a| nes.ram()[a] != ram[a]));
        assert!(nes.prg_ram() == &prg_ram, "the file-select screen writes no PRG-RAM");
    }
    let expected: std::collections::BTreeSet<usize> = [0x15, 0x26, 0x341].into_iter().chain(RNG).collect();
    assert_eq!(moved, expected, "the register, FrameCounter, LongTimerCycle and RollingSpriteIndex move");

    let period = 4 * zelda::rng::PERIOD;
    // (the machine at the first controllable frame, at the cave)
    let mut arrive = |delay: u32| {
        nes.restore(&file_select);
        power_on::idle(&mut nes, delay);
        power_on::register_and_start(&mut nes, "LINK").unwrap();
        let start = (*nes.ram(), *nes.prg_ram());
        into_the_sword_cave(&mut nes);
        (start, (*nes.ram(), *nes.prg_ram()))
    };
    let differ = |a: &[u8; 0x800], b: &[u8; 0x800]| (0..0x800).filter(|&i| a[i] != b[i]).collect::<Vec<_>>();
    let (near, far) = (arrive(4), arrive(4 + period));
    assert_eq!(differ(&near.0.0, &far.0.0), [0x15, 0x26], "the game starts with only the two counters apart");
    assert_eq!(far.0.0[0x15], near.0.0[0x15].wrapping_sub(4));
    assert_eq!(far.0.0[0x26], (near.0.0[0x26] + 2) % 10);
    assert!(near.0.1 == far.0.1 && near.1.1 == far.1.1, "the same PRG-RAM");
    assert_eq!(differ(&near.1.0, &far.1.0), [0x15, 0x26, 0x60, 0x61, 0x62],
               "the cave with the same register but another chase state");
}

/// A power-on run's delay without a fixed one: its index (the run seed) in frame rules, 0, 4, 8, ..., one per
/// phase of the RNG at the first cave up to seed 32766 (131,064 frames); from index 32767 on the delays start
/// again at 0 (the owner, Nov 28: no cap below the register's period).
#[test]
fn a_runs_delay_is_its_index_in_frame_rules() {
    assert_eq!(power_on::FRAME_RULES, 32767);
    assert_eq!([0, 1, 2, 249, 1499, 8191, 8192, 8193, 32766].map(power_on::run_delay),
               [0, 4, 8, 996, 5996, 32764, 32768, 32772, 131_064]);
    assert_eq!([32767, 32768, 32767 * 3 + 5].map(power_on::run_delay), [0, 4, 20]);
    assert!((0..100_000).all(|index| power_on::run_delay(index) <= longest_delay()));
}
