//! Music and sound effects apart (`zcore::tracks`) on the real ROM: the title music, then the file menu's
//! tunes.

use std::sync::Arc;
use zcore::sound::Synth;
use zcore::tracks::{Mix, Track, Tracks};
use zcore::{Rom, ZCore};

const RATE: f64 = 48_000.0;
const START: u8 = 0x08;
const SELECT: u8 = 0x04;

/// The ROM; missing panics (`test_rom`), or None with `TRIFORCE_ALLOW_NO_ROM=1`.
fn rom() -> Option<Arc<Rom>> {
    test_rom::bytes().map(|bytes| Rom::from_ines(&bytes).expect("the ROM is Zelda"))
}

/// The buttons of frame `f`: ten seconds of title music, Start, then Select every half second on the file menu
/// (each move plays a tune on square 1).
fn buttons(f: usize) -> u8 {
    match f {
        600 => START,
        f if f >= 760 && f < 1060 && (f - 760) % 30 == 0 => SELECT,
        _ => 0,
    }
}

fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0, |peak, x| peak.max(x.abs()))
}

#[test]
fn the_tracks_follow_the_game_and_change_nothing_with_everything_on() {
    let Some(rom) = rom() else { return };
    let mut nes = ZCore::power_on(rom);
    nes.set_sound(true);
    let mut synth = Synth::new(RATE);
    let mut all = Tracks::new(&nes, RATE, Mix::ALL, false, false);
    let mut split = Tracks::new(&nes, RATE, Mix::ALL, true, false);
    let (mut plain, mut through, mut pairs) = (Vec::new(), Vec::new(), Vec::new());
    let (mut timed, mut title_music_off_by, mut title_effects_peak) = (0, 0.0f32, 0.0f32);
    let mut menu_effects_peak = 0.0f32;
    for f in 0..1400 {
        all.prepare(&nes);
        split.prepare(&nes);
        nes.run_frame(buttons(f), false);
        let frame = nes.sound().expect("sound is on");
        synth.run(frame, &mut plain);
        all.run(&nes, &mut through);
        split.run(&nes, &mut pairs);

        // The mirror driver wrote what the machine's did, at the same cycles from its first write (no sample
        // plays here, so no DMC fetch moves the machine's CPU).
        let mirror = split.driver_writes(None);
        if let Some(first) = mirror.first() {
            let real: Vec<_> = frame.events().iter().filter(|e| e.register().is_some()).take(mirror.len()).collect();
            let at = real[0].cycle();
            for (write, event) in mirror.iter().zip(real) {
                assert_eq!(write.cycle - first.cycle, event.cycle() - at, "frame {f}");
                assert_eq!(0x4000 + u16::from(write.register), event.register().unwrap(), "frame {f}");
            }
            timed += 1;
        }
        let (game, music, effects) =
            (split.samples(Track::Game), split.samples(Track::Music), split.samples(Track::Effects));
        assert_eq!((music.len(), effects.len()), (game.len(), game.len()));
        if f < 600 {
            let off = game.iter().zip(music).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            title_music_off_by = title_music_off_by.max(off);
            title_effects_peak = title_effects_peak.max(peak(effects));
        } else {
            menu_effects_peak = menu_effects_peak.max(peak(effects));
        }
    }
    // With everything on the sound is the machine's writes through one synth, sample for sample.
    assert!(plain == through, "{} vs {} samples", plain.len(), through.len());
    assert_eq!(pairs.len(), 2 * plain.len());
    let stats = split.stats();
    assert!(stats.driven > 1000 && timed as u64 == stats.driven, "{stats:?}, {timed} timed");
    assert_eq!((stats.mismatched, stats.faults), (0, 0), "{stats:?}");
    assert!(stats.stray.is_empty(), "the driver touched {:04X?}", stats.stray);
    // The title song alone: the music track is the game's sound; the effects track is silent.
    assert_eq!(title_music_off_by, 0.0);
    assert!(title_effects_peak < 1e-6, "{title_effects_peak}");
    assert!(menu_effects_peak > 0.01, "the menu's tunes are effects: {menu_effects_peak}");
}

#[test]
fn switching_while_it_plays_keeps_the_sample_clock() {
    let Some(rom) = rom() else { return };
    let mut nes = ZCore::power_on(rom);
    nes.set_sound(true);
    let mut synth = Synth::new(RATE);
    let mut live = Tracks::new(&nes, RATE, Mix::ALL, false, true);
    let (mut plain, mut out) = (Vec::new(), Vec::new());
    let mixes = [
        Mix { music: false, ..Mix::ALL },
        Mix { effects: false, ..Mix::ALL },
        Mix { beep: false, ..Mix::ALL },
        Mix { music: false, effects: false, beep: true },
        Mix::ALL,
    ];
    for f in 0..1400 {
        if f % 250 == 125 {
            live.set_mix(mixes[(f / 250) % mixes.len()]);
        }
        live.prepare(&nes);
        nes.run_frame(buttons(f), false);
        synth.run(nes.sound().unwrap(), &mut plain);
        live.run(&nes, &mut out);
    }
    assert_eq!(out.len(), plain.len());
    let stats = live.stats();
    assert_eq!((stats.mismatched, stats.faults), (0, 0), "{stats:?}");
}

/// A song played by the driver alone writes, frame by frame, what the machine's music driver writes once the
/// game has requested it: the title song from power on, for the ten seconds before Start.
#[test]
fn a_song_alone_plays_as_the_game_plays_it() {
    use zcore::tracks::SongPlayer;
    let Some(rom) = rom() else { return };
    let mut nes = ZCore::power_on(rom.clone());
    nes.set_sound(true);
    let mut split = Tracks::new(&nes, RATE, Mix::ALL, true, false);
    let mut pairs = Vec::new();
    let mut alone = SongPlayer::new(rom, 0x80, RATE);
    let (mut started, mut compared) = (None, 0);
    let mut out = Vec::new();
    for f in 0..600 {
        split.prepare(&nes);
        nes.run_frame(0, false);
        split.run(&nes, &mut pairs);
        if started.is_none() && nes.ram()[zcore::tracks::CUR_SONG] == 0x80 {
            started = Some(f);
        }
        if started.is_none() {
            continue;
        }
        assert!(alone.frame(&mut out), "frame {f}: the driver faulted");
        let game: Vec<_> = split.driver_writes(Some(Track::Music)).iter().map(|w| (w.register, w.value)).collect();
        let mine: Vec<_> = alone.writes().iter().map(|w| (w.register, w.value)).collect();
        assert_eq!(mine, game, "frame {f} ({} into the song)", f - started.unwrap());
        compared += 1;
    }
    assert!(compared > 500, "the title song started at {started:?}");
    assert!(peak(&out) > 0.05, "the song is heard");
}

/// Every song is captured whole: heard, played without a fault; the six that repeat ($F1 bits, `asm:Song_PlayFrame`)
/// with their loop point, the others ending. Played on, a looping song's driver writes, frame for frame, what it wrote
/// from its loop point: going round the captured loop is the song going on.
#[test]
fn every_song_is_captured_with_its_loop() {
    use zcore::tracks::{SONGS, SongPlayer, capture};
    let Some(rom) = rom() else { return };
    for (name, request) in SONGS {
        let whole = capture(rom.clone(), request, RATE, 36_000);
        assert!(peak(&whole.samples) > 0.02, "{name} is silent");
        let loops = request & 0xF1 != 0;
        assert_eq!(whole.loop_start.is_some(), loops, "{name}: {whole:?}");
        assert!(whole.frames < 36_000 && whole.samples.len() > 48_000, "{name}: {} frames", whole.frames);
        let Some((_, first)) = whole.loop_start else { continue };
        let (first, end) = (first as usize, whole.frames as usize);
        let mut player = SongPlayer::new(rom.clone(), request, RATE);
        let mut writes = Vec::new();
        let mut out = Vec::new();
        for f in 0..end + (end - first) {
            assert!(player.frame(&mut out), "{name}: fault at frame {f}");
            writes.push(player.writes().iter().map(|w| (w.register, w.value)).collect::<Vec<_>>());
        }
        for k in 0..end - first {
            assert_eq!(writes[end + k], writes[first + k], "{name}: frame {k} of the loop, played again");
        }
        println!("{name}: {:.1} s, loops from {:.1} s", whole.frames as f64 / 60.0988, first as f64 / 60.0988);
    }
}
