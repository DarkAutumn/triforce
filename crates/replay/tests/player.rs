//! Playback on zcore: a recording made by driving a machine by hand replays to the same machine, seeks to any
//! frame, a replay that no longer matches its recording is reported where it diverges, a savestate loaded mid-way
//! plays on exactly, and a rewrite's stretches play as the source does there.

use std::sync::Arc;

use replay::{
    Context, Ending, Event, Player, REPLAY_VERSION, RecordOptions, Recorder, Replay, ReplayError, Report, Rewrite,
    Source, StateKind, Watch, Window, cut_states, file_hash, rewrite, rewrite_played, stitch, truncate, verify,
};
use serde_json::{Map, json};
use zcore::tracks::{Mix, Tracks};
use zcore::{Rom, Timing, ZCore, state_file};

const START: u8 = 0x08;

fn rom() -> Option<Arc<Rom>> {
    test_rom::bytes().map(|bytes| Rom::from_ines(&bytes).expect("the Zelda ROM"))
}

fn no_files(name: &str) -> std::io::Result<Vec<u8>> {
    Err(std::io::Error::new(std::io::ErrorKind::NotFound, name.to_owned()))
}

/// The title screen, START to the file-select screen, then nothing.
fn buttons(frame: u32) -> u8 {
    if frame == 130 { START } else { 0 }
}

/// Runs `frames` frames on `nes` into `rec`: a poke of `$0700 + k` every 50 frames, a keyframe every 120.
fn drive(nes: &mut ZCore, rec: &mut Recorder, rom: &Rom, frames: u32) {
    drive_pads(nes, rec, rom, frames, &|_| 0);
}

/// [`drive`] with `pad2(k)` held on controller 2 at frame `k`.
fn drive_pads(nes: &mut ZCore, rec: &mut Recorder, rom: &Rom, frames: u32, pad2: &dyn Fn(u32) -> u8) {
    for _ in 0..frames {
        let k = rec.frames();
        if k % 50 == 10 {
            let addr = 0x0700 + (k / 50) as u16;
            rec.edit(addr, nes.ram()[addr as usize], k as u8 | 1);
            nes.poke(addr, k as u8 | 1);
        }
        nes.run_frame_pads(buttons(k), pad2(k), false);
        rec.frame_pads(buttons(k), pad2(k));
        if rec.frames() % 120 == 0 {
            rec.state(StateKind::Keyframe, Context::default(), &state_file::encode(rom, &nes.snapshot(), 0));
        }
    }
}

fn finish(nes: &ZCore, rec: Recorder, rom: &Rom) -> Vec<u8> {
    rec.finish(0, Ending::default(), Context::default(), &state_file::encode(rom, &nes.snapshot(), 0))
}

/// 400 frames from power on.
fn power_on_replay(rom: &Arc<Rom>) -> (Vec<u8>, ZCore) {
    let mut nes = ZCore::power_on(rom.clone());
    let mut rec = Recorder::new(Arc::new(RecordOptions::default()));
    rec.set_source(Source::PowerOn { name: "LINK".into(), delay: 0 });
    drive(&mut nes, &mut rec, rom, 400);
    // One more edit after the last frame.
    rec.edit(0x6100, nes.prg_ram()[0x100], 0x5A);
    nes.poke(0x6100, 0x5A);
    (finish(&nes, rec, rom), nes)
}

#[test]
fn a_power_on_recording_verifies_and_plays_to_the_recorded_machine() {
    let Some(rom) = rom() else { return };
    let (bytes, nes) = power_on_replay(&rom);
    let replay = Replay::parse(bytes).unwrap();
    assert_eq!(
        verify(rom.clone(), replay.clone(), &no_files),
        Ok(Report { frames: 400, edits: 9, states: 4 })
    );

    let mut player = Player::open(rom, replay, &no_files).unwrap();
    assert_eq!((player.frame(), player.frames()), (0, 400));
    while player.step(false).unwrap() {}
    assert_eq!(player.frame(), 400);
    assert_ne!(player.nes().prg_ram()[0x100], 0x5A);
    player.finish().unwrap();
    assert_eq!(player.nes().ram()[..], nes.ram()[..]);
    assert_eq!(player.nes().prg_ram()[..], nes.prg_ram()[..]);
    assert!(!player.step(false).unwrap());
}

#[test]
fn seeking_lands_on_the_machine_that_playing_there_reaches() {
    let Some(rom) = rom() else { return };
    let replay = Replay::parse(power_on_replay(&rom).0).unwrap();
    let at = |frame: u32| {
        let mut player = Player::open(rom.clone(), replay.clone(), &no_files).unwrap();
        for _ in 0..frame {
            assert!(player.step(false).unwrap());
        }
        player.nes().snapshot()
    };
    let mut player = Player::open(rom.clone(), replay.clone(), &no_files).unwrap();
    // Forward past two keyframes, back before the first, onto a keyframe, onto an edit's frame, to the end.
    for frame in [300, 70, 240, 210, 400, 0, 119] {
        player.seek(frame).unwrap();
        assert_eq!(player.frame(), frame);
        assert!(state_file::machines_equal(&player.nes().snapshot(), &at(frame)), "frame {frame}");
    }
    // Playing on after a seek applies the edits that follow it (frame 360's among them).
    player.seek(250).unwrap();
    while player.step(true).unwrap() {}
    assert!(player.nes().pixels().is_some());
    assert!(state_file::machines_equal(&player.nes().snapshot(), &at(400)));
    assert!(player.seek(401).is_err());
}

/// A mark taken while playing is a point to come back to: restored after playing on (past an edit) or after a seek
/// elsewhere, playing on from it reaches the machine playing straight through reaches, frame for frame.
#[test]
fn a_restored_mark_plays_on_as_playing_straight() {
    let Some(rom) = rom() else { return };
    let replay = Replay::parse(power_on_replay(&rom).0).unwrap();
    let mut straight = Player::open(rom.clone(), replay.clone(), &no_files).unwrap();
    let mut player = Player::open(rom.clone(), replay.clone(), &no_files).unwrap();
    player.seek(330).unwrap();
    let mark = player.mark();
    assert_eq!(mark.frame(), 330);
    while player.step(false).unwrap() {}
    for back in [true, false] {
        if back {
            player.restore_mark(&mark);
        } else {
            player.seek(20).unwrap();
            player.restore_mark(&mark);
        }
        straight.seek(330).unwrap();
        assert_eq!(player.frame(), 330);
        while straight.step(false).unwrap() {
            assert!(player.step(false).unwrap());
            assert!(state_file::machines_equal(&player.nes().snapshot(), &straight.nes().snapshot()));
        }
        assert!(!player.step(false).unwrap());
    }
}

/// The recording `bytes` with its META's console timing written over (the names are equally long).
fn named(bytes: &[u8], timing: &str) -> Replay {
    let mine = format!("\"timing\":\"{}\"", Timing::default().name()).into_bytes();
    let at = bytes.windows(mine.len()).position(|w| w == mine).expect("META names the timing");
    let mut bytes = bytes.to_vec();
    bytes[at..at + mine.len()].copy_from_slice(format!("\"timing\":\"{timing}\"").as_bytes());
    Replay::parse(bytes).unwrap()
}

/// A replay plays on the console it names, whatever the process powers on: here the clocks at the first frame tell
/// the two apart. One that names none is of `V1`; a name this build doesn't know is refused; two consoles' runs
/// don't join.
#[test]
fn a_replay_plays_in_the_timing_it_names() {
    let Some(rom) = rom() else { return };
    let (bytes, _) = power_on_replay(&rom);
    for timing in [Timing::V1, Timing::V2] {
        let mut player = Player::open(rom.clone(), named(&bytes, timing.name()), &no_files).unwrap();
        assert_eq!(player.nes().timing(), timing);
        assert!(player.step(false).unwrap());
        let mut nes = ZCore::power_on_as(rom.clone(), timing);
        nes.run_frame(0, false);
        assert!(state_file::machines_equal(&player.nes().snapshot(), &nes.snapshot()), "{timing:?}");
    }
    let cut = truncate(&named(&bytes, "V2"), 1).unwrap();
    assert_eq!(Replay::parse(cut).unwrap().meta().unwrap()["timing"], "V2", "a cut keeps the name");

    let old = Replay::parse(std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/replays/v7-up-a-continue.tfreplay")).unwrap());
    assert_eq!(Player::open(rom.clone(), old.unwrap(), &no_files).unwrap().nes().timing(), Timing::V1);
    let unknown = Player::open(rom.clone(), named(&bytes, "V9"), &no_files).map(|_| ());
    assert!(matches!(&unknown, Err(ReplayError::Source(why)) if why.contains("V9")), "{unknown:?}");

    let mut second = Recorder::new(Arc::new(RecordOptions { embed_start: true, ..RecordOptions::default() }));
    let first = Replay::parse(bytes).unwrap();
    let mut player = Player::open(rom.clone(), first.clone(), &no_files).unwrap();
    while player.step(false).unwrap() {}
    player.finish().unwrap();
    let start = state_file::encode(&rom, &player.nes().snapshot(), 0);
    second.set_source(Source::Embedded);
    second.state(StateKind::Start, Context::default(), &start);
    let second = second.finish(0, Ending::default(), Context::default(), &start);
    let same = |a: &[u8], b: &[u8]| state_file::same_machine(&rom, a, b).unwrap();
    assert!(stitch(&first, &named(&second, Timing::default().name()), &same).is_ok());
    let other = if Timing::default() == Timing::V1 { "V2" } else { "V1" };
    let refused = stitch(&first, &named(&second, other), &same);
    assert!(matches!(&refused, Err(e) if e.to_string().contains("timing")), "{:?}", refused.map(|_| ()));
}

/// A RESET event (version 3) presses the console's RESET before its frame's edits: a recording with one between
/// two stretches of play and one after its last frame verifies, plays to the recorded machine (the title screen
/// again, the game's own reset code having run) and seeks across the press both ways.
#[test]
fn a_reset_is_pressed_where_it_was_recorded() {
    let Some(rom) = rom() else { return };
    let mut nes = ZCore::power_on(rom.clone());
    let mut rec = Recorder::new(Arc::new(RecordOptions::default()));
    rec.set_source(Source::PowerOn { name: "LINK".into(), delay: 0 });
    drive(&mut nes, &mut rec, &rom, 200);
    assert_eq!(nes.ram()[0x12], 1, "on the file-select screen");
    nes.reset();
    rec.event(Event::Reset);
    drive(&mut nes, &mut rec, &rom, 200);
    assert_eq!(nes.ram()[0x12], 0, "the title screen again");
    nes.reset();
    rec.event(Event::Reset);
    let bytes = finish(&nes, rec, &rom);
    let replay = Replay::parse(bytes).unwrap();
    assert_eq!(replay.version(), REPLAY_VERSION);
    let resets: Vec<u32> =
        replay.events().map(|e| e.unwrap()).filter(|e| e.event == Event::Reset).map(|e| e.frame).collect();
    assert_eq!(resets, [200, 400]);
    assert_eq!(verify(rom.clone(), replay.clone(), &no_files).unwrap().frames, 400);

    let at = |frame: u32| {
        let mut player = Player::open(rom.clone(), replay.clone(), &no_files).unwrap();
        for _ in 0..frame {
            assert!(player.step(false).unwrap());
        }
        player.nes().snapshot()
    };
    let mut player = Player::open(rom.clone(), replay.clone(), &no_files).unwrap();
    for frame in [300, 150, 201, 240, 199, 360] {
        player.seek(frame).unwrap();
        assert!(state_file::machines_equal(&player.nes().snapshot(), &at(frame)), "frame {frame}");
    }
    while player.step(false).unwrap() {}
    player.finish().unwrap();
    assert_eq!(player.nes().ram()[..], nes.ram()[..]);
    assert!(state_file::machines_equal(&player.nes().snapshot(), &nes.snapshot()));
}

#[test]
fn a_named_state_must_be_the_recorded_file_and_an_embedded_one_needs_none() {
    let Some(rom) = rom() else { return };
    let mut nes = ZCore::power_on(rom.clone());
    for _ in 0..300 {
        nes.run_frame(0, false);
    }
    let state = state_file::encode(&rom, &nes.snapshot(), 0);
    let record = |embed: bool| {
        let mut nes = ZCore::power_on(rom.clone());
        nes.restore(&state_file::decode(&rom, &state).unwrap().machine);
        let mut rec = Recorder::new(Arc::new(RecordOptions::default()));
        if !embed {
            rec.set_source(Source::File { name: "title".into(), file_hash: file_hash(&state) });
        }
        drive(&mut nes, &mut rec, &rom, 100);
        if embed {
            // Given once the run is under way (as the pool does, after the load ran its first frames).
            rec.embed_start(Some("title"), Context::default(), &state);
        }
        drive(&mut nes, &mut rec, &rom, 30);
        Replay::parse(finish(&nes, rec, &rom)).unwrap()
    };

    let named = record(false);
    let found = |name: &str| {
        assert_eq!(name, "title");
        Ok(state.clone())
    };
    assert_eq!(verify(rom.clone(), named.clone(), &found), Ok(Report { frames: 130, edits: 3, states: 2 }));
    let Err(ReplayError::Source(missing)) = verify(rom.clone(), named.clone(), &no_files) else { panic!() };
    assert!(missing.starts_with("state file title: "), "{missing}");
    nes.run_frame(0, false);
    let other = state_file::encode(&rom, &nes.snapshot(), 0);
    assert_eq!(
        verify(rom.clone(), named, &|_| Ok(other.clone())),
        Err(ReplayError::Source("state file title changed since the replay was recorded".into()))
    );

    let embedded = record(true);
    assert_eq!(embedded.meta().unwrap()["source"]["name"], "title");
    assert_eq!(verify(rom, embedded, &no_files), Ok(Report { frames: 130, edits: 3, states: 3 }));
}

#[test]
fn a_replay_that_leaves_its_recording_says_where() {
    let Some(rom) = rom() else { return };
    let (bytes, _) = power_on_replay(&rom);
    let replay = Replay::parse(bytes.clone()).unwrap();

    // Another button on one frame: the next keyframe is not the recorded machine.  (Frame 200 is in the
    // second run of the INPUTS section; find its buttons byte by rebuilding the replay with it changed.)
    let mut nes = ZCore::power_on(rom.clone());
    let mut rec = Recorder::new(Arc::new(RecordOptions::default()));
    rec.set_source(Source::PowerOn { name: "LINK".into(), delay: 0 });
    drive(&mut nes, &mut rec, &rom, 200);
    for _ in 0..2 {
        rec.frame(START);                               // recorded, never run: REGISTER YOUR NAME opens
        nes.run_frame(0, false);
    }
    drive(&mut nes, &mut rec, &rom, 198);
    let pressed = Replay::parse(finish(&nes, rec, &rom)).unwrap();
    let error = verify(rom.clone(), pressed, &no_files).unwrap_err();
    let ReplayError::Diverged { frame, what } = &error else { panic!("{error}") };
    assert!(*frame > 200, "{error}");
    assert!(what.contains("the recording saw") || what.contains("differs from the recorded"), "{error}");

    // An edit whose `prev` is not what the machine holds.
    let edits = replay.sections().take_while(|&(kind, ..)| kind < replay::section::EDITS);
    let offset = 48 + 32 * replay.sections().count() + edits.map(|(.., len)| len).sum::<usize>();
    let mut wrong = bytes;
    assert_eq!(wrong[offset..offset + 3], [10, 0x00, 0x07]);        // frame 10, $0700
    wrong[offset + 3] ^= 0xFF;
    let error = verify(rom, Replay::parse(wrong).unwrap(), &no_files).unwrap_err();
    assert_eq!(error.to_string(), "diverged at frame 10: $0700 holds 0x00, the recording saw 0xff");
}

/// The machine states a window of frames `from..to` cuts between ([`replay::cut_states`]): before input `from`
/// (after its RESET), after input `to - 1` (before frame `to`'s RESET).
fn window_states(rom: &Arc<Rom>, replay: &Replay, from: u32, to: u32) -> (Vec<u8>, Vec<u8>) {
    let mut cuts = cut_states(rom.clone(), replay.clone(), &no_files, &[from, to]).unwrap();
    let start = cuts.remove(&from).unwrap().0;
    (start, cuts.remove(&to).unwrap().1)
}

/// `cut` plays, frame by frame and machine for machine, what `source` plays over each of `parts` in turn.
fn plays_like(rom: &Arc<Rom>, source: &Replay, cut: Replay, parts: &[(u32, u32)]) {
    let mut cut = Player::open(rom.clone(), cut, &no_files).unwrap();
    for &(from, to) in parts {
        let mut there = Player::open(rom.clone(), source.clone(), &no_files).unwrap();
        there.seek(from).unwrap();
        while there.frame() < to {
            assert!(cut.step(false).unwrap());
            assert!(there.step(false).unwrap());
            assert_eq!(cut.nes().ram()[..], there.nes().ram()[..], "frame {}", there.frame());
            assert_eq!(cut.nes().prg_ram()[..], there.nes().prg_ram()[..]);
        }
    }
    assert!(!cut.step(false).unwrap());
}

/// A window of frames `from..to` is a replay of its own: it starts from the machine there (a RESET at `from` already
/// pressed), carries the edits, keyframes and events of those frames and the ROOM event in force, verifies, and
/// plays the frames the source plays there, machine for machine.
#[test]
fn a_window_plays_the_frames_it_was_cut_from() {
    let Some(rom) = rom() else { return };
    let mut nes = ZCore::power_on(rom.clone());
    let mut rec = Recorder::new(Arc::new(RecordOptions::default()));
    rec.set_source(Source::PowerOn { name: "LINK".into(), delay: 0 });
    rec.event(Event::Room { level: 7, room: 0x1b, in_cave: false, step: None, policy: None });
    drive(&mut nes, &mut rec, &rom, 200);
    nes.reset();
    rec.event(Event::Reset);
    drive(&mut nes, &mut rec, &rom, 200);
    let replay = Replay::parse(finish(&nes, rec, &rom)).unwrap();

    // Edits at 210, 260 and 310, a keyframe at 240, the RESET at `from`; and edits at 60 and 110, a keyframe at 120.
    for (from, to, report) in [
        (200, 360, Report { frames: 160, edits: 3, states: 3 }),
        (60, 125, Report { frames: 65, edits: 2, states: 3 }),
    ] {
        let (start, end) = window_states(&rom, &replay, from, to);
        let ending = Ending { kind: replay::ENDING_OTHER, result: "left".into(), ..Ending::default() };
        let about = Map::from_iter([("visit".to_owned(), json!(1))]);
        let window = Window { from, to, start: &start, end: Some(&end), about };
        let spec = Rewrite { windows: vec![window], ending: Some(ending), ..Rewrite::default() };
        let clip = Replay::parse(rewrite(&replay, &spec).unwrap()).unwrap();
        assert_eq!(verify(rom.clone(), clip.clone(), &no_files), Ok(report), "{from}..{to}");
        assert_eq!(clip.ending_name(), "other");
        let meta = clip.meta().unwrap();
        assert_eq!(meta["kind"], "clip");
        assert_eq!(meta["clip"], json!({"visit": 1, "from": from, "to": to, "kind": null}));
        assert_eq!(meta["ending"]["result"], "left");
        let events: Vec<_> = clip.events().map(|e| e.unwrap()).map(|e| (e.frame, e.event)).collect();
        assert_eq!(events, [(0, Event::Room { level: 7, room: 0x1b, in_cave: false, step: None, policy: None })]);
        plays_like(&rom, &replay, clip, &[(from, to)]);
    }
}

/// 400 frames from power on that save a state at frame 150, load it at frame 250 and again at frame 350 (a
/// LOADED state, then a LOAD of it alone); with `wrong`, the second load restores another machine than it says.
fn loading_replay(rom: &Arc<Rom>, wrong: bool) -> (Vec<u8>, ZCore) {
    let mut nes = ZCore::power_on(rom.clone());
    let mut rec = Recorder::new(Arc::new(RecordOptions::default()));
    rec.set_source(Source::PowerOn { name: "LINK".into(), delay: 0 });
    drive(&mut nes, &mut rec, rom, 150);
    let saved = nes.snapshot();
    let blob = state_file::encode(rom, &saved, 0);
    drive(&mut nes, &mut rec, rom, 100);
    let other = nes.snapshot();
    nes.restore(&saved);
    let first = rec.load_state(Context::default(), &blob);
    drive(&mut nes, &mut rec, rom, 100);
    nes.restore(if wrong { &other } else { &saved });
    rec.reload(first);
    drive(&mut nes, &mut rec, rom, 50);
    (finish(&nes, rec, rom), nes)
}

/// A LOAD (version 4) restores its state where it was recorded and the inputs and edits after it play on top: the
/// recording verifies, plays to the recorded machine and seeks across the loads both ways; a load of another
/// machine than the recorded one is found.
#[test]
fn a_savestate_loaded_mid_replay_plays_on_from_it() {
    let Some(rom) = rom() else { return };
    let (bytes, nes) = loading_replay(&rom, false);
    let replay = Replay::parse(bytes).unwrap();
    assert_eq!(replay.version(), REPLAY_VERSION);
    let kinds: Vec<_> = replay.states().map(|s| (s.frame, s.kind)).collect();
    assert_eq!(kinds, [
        (120, StateKind::Keyframe),
        (240, StateKind::Keyframe),
        (250, StateKind::Loaded),
        (360, StateKind::Keyframe),
        (400, StateKind::End),
    ]);
    assert_eq!(verify(rom.clone(), replay.clone(), &no_files), Ok(Report { frames: 400, edits: 8, states: 5 }));

    let at = |frame: u32| {
        let mut player = Player::open(rom.clone(), replay.clone(), &no_files).unwrap();
        for _ in 0..frame {
            assert!(player.step(false).unwrap());
        }
        player.nes().snapshot()
    };
    let mut player = Player::open(rom.clone(), replay.clone(), &no_files).unwrap();
    for frame in [300, 260, 251, 250, 249, 380, 355, 350, 0, 360, 400] {
        player.seek(frame).unwrap();
        assert!(state_file::machines_equal(&player.nes().snapshot(), &at(frame)), "frame {frame}");
    }
    player.finish().unwrap();
    assert!(state_file::machines_equal(&player.nes().snapshot(), &nes.snapshot()));

    let wrong = Replay::parse(loading_replay(&rom, true).0).unwrap();
    let error = verify(rom, wrong, &no_files).unwrap_err();
    assert!(matches!(error, ReplayError::Diverged { frame: 360.., .. }), "{error}");
}

/// Rewrites of a replay with loads: stretches across them (the LOADED state kept where it is; stored again where a
/// stretch first loads it), several stretches joined by loads with their ENDs found by playing, the replay with
/// only what watching needs, and two stretches stitched back together: each verifies and plays as the source does.
#[test]
fn rewrites_of_a_replay_with_loads_play_as_it_does() {
    let Some(rom) = rom() else { return };
    let replay = Replay::parse(loading_replay(&rom, false).0).unwrap();
    for (from, to, states) in [(200, 380, 5), (300, 400, 4), (250, 260, 3)] {
        let (start, end) = window_states(&rom, &replay, from, to);
        let window = Window { from, to, start: &start, end: Some(&end), about: Map::new() };
        let cut = Replay::parse(rewrite(&replay, &Rewrite { windows: vec![window], ..Rewrite::default() }).unwrap()).unwrap();
        assert_eq!(verify(rom.clone(), cut.clone(), &no_files).unwrap().states, states, "{from}..{to}");
        plays_like(&rom, &replay, cut, &[(from, to)]);
    }

    let parts = [(60, 125), (200, 260), (340, 400)];
    let starts: Vec<Vec<u8>> = parts.iter().map(|&(from, to)| window_states(&rom, &replay, from, to).0).collect();
    let windows: Vec<Window<'_>> = parts
        .iter()
        .zip(&starts)
        .map(|(&(from, to), start)| Window { from, to, start, end: None, about: Map::new() })
        .collect();
    let spec = Rewrite { windows, ..Rewrite::watching() };
    let compiled = Replay::parse(rewrite_played(rom.clone(), &replay, &spec).unwrap()).unwrap();
    assert_eq!(compiled.frames(), 65 + 60 + 60);
    let loads = compiled.events().filter(|e| matches!(e.as_ref().unwrap().event, Event::Load { .. })).count();
    assert_eq!(loads, 2 + 1 + 1, "the two joins, the load at 250, the load at 350 (of the state the second part stored)");
    assert!(verify(rom.clone(), compiled.clone(), &no_files).is_ok());
    plays_like(&rom, &replay, compiled, &parts);

    let watch = Replay::parse(rewrite(&replay, &Rewrite::watching()).unwrap()).unwrap();
    assert_eq!(verify(rom.clone(), watch, &no_files), Ok(Report { frames: 400, edits: 8, states: 2 }));

    let halves = [(0, 250), (250, 400)].map(|(from, to)| {
        let (start, end) = window_states(&rom, &replay, from, to);
        let window = Window { from, to, start: &start, end: Some(&end), about: Map::new() };
        Replay::parse(rewrite(&replay, &Rewrite { windows: vec![window], ..Rewrite::default() }).unwrap()).unwrap()
    });
    let same = |a: &[u8], b: &[u8]| state_file::same_machine(&rom, a, b).unwrap();
    let joined = Replay::parse(stitch(&halves[0], &halves[1], &same).unwrap()).unwrap();
    assert!(verify(rom.clone(), joined.clone(), &no_files).is_ok());
    plays_like(&rom, &replay, joined, &[(0, 400)]);
}

/// The machine after playing `frame` inputs of `replay` from its start, frame by frame (no seek).
fn stepped(rom: &Arc<Rom>, replay: &Replay, frame: u32) -> zcore::MachineState {
    let mut player = Player::open(rom.clone(), replay.clone(), &no_files).unwrap();
    for _ in 0..frame {
        assert!(player.step(false).unwrap());
    }
    player.nes().snapshot()
}

/// 400 frames from power on: a state saved at frame 150; at frame 250 RESET pressed, then that state loaded (the
/// RESET's machine never runs); RESET alone at frame 350; one edit after the last frame.
fn resetting_replay(rom: &Arc<Rom>) -> Replay {
    let mut nes = ZCore::power_on(rom.clone());
    let mut rec = Recorder::new(Arc::new(RecordOptions::default()));
    rec.set_source(Source::PowerOn { name: "LINK".into(), delay: 0 });
    drive(&mut nes, &mut rec, rom, 150);
    let saved = nes.snapshot();
    drive(&mut nes, &mut rec, rom, 100);
    nes.reset();
    rec.event(Event::Reset);
    nes.restore(&saved);
    rec.load_state(Context::default(), &state_file::encode(rom, &saved, 0));
    drive(&mut nes, &mut rec, rom, 100);
    nes.reset();
    rec.event(Event::Reset);
    drive(&mut nes, &mut rec, rom, 50);
    rec.edit(0x6100, nes.prg_ram()[0x100], 0x5A);
    nes.poke(0x6100, 0x5A);
    Replay::parse(finish(&nes, rec, rom)).unwrap()
}

/// Windows whose first frame has a RESET and a LOAD (the window starts after the RESET and plays the LOAD), or a
/// RESET alone in a later window of a compilation, and a window to the last frame (its END the machine before the
/// edit after that frame, which it leaves out): each verifies and plays as the source does; a compilation seeks
/// across its joins, onto them and a frame either side, forward and back, to the machine stepping there reaches.
#[test]
fn windows_at_resets_loads_and_the_end_play_as_the_source_does() {
    let Some(rom) = rom() else { return };
    let replay = resetting_replay(&rom);
    for (from, to) in [(250, 300), (300, 400)] {
        let (start, end) = window_states(&rom, &replay, from, to);
        let window = Window { from, to, start: &start, end: Some(&end), about: Map::new() };
        let cut = Replay::parse(rewrite(&replay, &Rewrite { windows: vec![window], ..Rewrite::default() }).unwrap()).unwrap();
        assert!(verify(rom.clone(), cut.clone(), &no_files).is_ok(), "{from}..{to}");
        let events: Vec<_> = cut.events().map(|e| e.unwrap()).map(|e| (e.frame, e.event)).collect();
        if from == 250 {
            // The RESET at `from` is before the START; the LOAD after it is played.
            assert_eq!(events, [(0, Event::Load { state: 1, edits: 0, states: 1 })]);
        } else {
            assert_eq!(events, [(50, Event::Reset)]);
            // The END is the machine after the last input, before the edit after it, which the window leaves out.
            assert!(cut.edits().all(|e| e.unwrap().frame < 100));
            let end = state_file::decode(&rom, cut.end_state().blob).unwrap().machine;
            assert!(state_file::machines_equal(&end, &stepped(&rom, &replay, 400)));
        }
        plays_like(&rom, &replay, cut, &[(from, to)]);
    }

    let parts = [(60, 125), (250, 300), (350, 400)];
    let starts: Vec<Vec<u8>> = parts.iter().map(|&(from, to)| window_states(&rom, &replay, from, to).0).collect();
    let windows: Vec<Window<'_>> = parts
        .iter()
        .zip(&starts)
        .map(|(&(from, to), start)| Window { from, to, start, end: None, about: Map::new() })
        .collect();
    let compiled = Replay::parse(rewrite_played(rom.clone(), &replay, &Rewrite { windows, ..Rewrite::watching() }).unwrap());
    let compiled = compiled.unwrap();
    assert!(verify(rom.clone(), compiled.clone(), &no_files).is_ok());
    let events: Vec<_> = compiled.events().map(|e| e.unwrap()).map(|e| (e.frame, e.event)).collect();
    assert!(!events.iter().any(|(_, e)| *e == Event::Reset), "every RESET is at a window's first frame: {events:?}");
    plays_like(&rom, &replay, compiled.clone(), &parts);

    // The joins are at 65 and 115.
    let mut player = Player::open(rom.clone(), compiled.clone(), &no_files).unwrap();
    for frame in [65, 64, 66, 115, 116, 114, 150, 65, 10, 0, 165, 66] {
        player.seek(frame).unwrap();
        assert_eq!(player.frame(), frame);
        assert!(state_file::machines_equal(&player.nes().snapshot(), &stepped(&rom, &compiled, frame)), "frame {frame}");
    }
}

/// A replay cut at a keyframe right before a LOAD (the LOAD goes), continued from that machine by a run that
/// makes the same load at its first frame and later loads its START again, stitches back into a replay that
/// verifies and plays as the source and the continuation do.
#[test]
fn a_cut_before_a_load_continues_and_stitches() {
    let Some(rom) = rom() else { return };
    let mut nes = ZCore::power_on(rom.clone());
    let mut rec = Recorder::new(Arc::new(RecordOptions::default()));
    rec.set_source(Source::PowerOn { name: "LINK".into(), delay: 0 });
    drive(&mut nes, &mut rec, &rom, 150);
    let (saved, blob) = (nes.snapshot(), state_file::encode(&rom, &nes.snapshot(), 0));
    drive(&mut nes, &mut rec, &rom, 90);
    let keyframe = nes.snapshot();
    nes.restore(&saved);
    rec.load_state(Context::default(), &blob);
    drive(&mut nes, &mut rec, &rom, 60);
    let source = Replay::parse(finish(&nes, rec, &rom)).unwrap();
    let kinds: Vec<_> = source.states().map(|s| (s.frame, s.kind)).collect();
    assert_eq!(kinds, [(120, StateKind::Keyframe), (240, StateKind::Keyframe), (240, StateKind::Loaded), (300, StateKind::End)]);
    let cut = Replay::parse(truncate(&source, 1).unwrap()).unwrap();
    assert!(!cut.has_loads());
    assert!(verify(rom.clone(), cut.clone(), &no_files).is_ok());

    let mut nes = ZCore::power_on(rom.clone());
    nes.restore(&keyframe);
    let mut rec = Recorder::new(Arc::new(RecordOptions::default()));
    let start = state_file::encode(&rom, &keyframe, 0);
    rec.state(StateKind::Start, Context::default(), &start);
    nes.restore(&saved);
    rec.load_state(Context::default(), &blob);
    drive(&mut nes, &mut rec, &rom, 30);
    nes.restore(&keyframe);
    rec.reload(0);
    drive(&mut nes, &mut rec, &rom, 30);
    let rest = Replay::parse(finish(&nes, rec, &rom)).unwrap();
    assert!(verify(rom.clone(), rest.clone(), &no_files).is_ok());

    let same = |a: &[u8], b: &[u8]| state_file::same_machine(&rom, a, b).unwrap();
    let joined = Replay::parse(stitch(&cut, &rest, &same).unwrap()).unwrap();
    let loads: Vec<_> = joined
        .events()
        .map(|e| e.unwrap())
        .filter_map(|e| match e.event {
            Event::Load { state, .. } => Some((e.frame, joined.states().nth(state as usize).unwrap().kind)),
            _ => None,
        })
        .collect();
    assert_eq!(loads, [(240, StateKind::Loaded), (270, StateKind::Checkpoint)]);
    assert!(verify(rom.clone(), joined.clone(), &no_files).is_ok());
    plays_like(&rom, &source, Replay::parse(truncate(&joined, 1).unwrap()).unwrap(), &[(0, 240)]);
    let mut player = Player::open(rom.clone(), joined, &no_files).unwrap();
    player.seek(300).unwrap();
    player.finish().unwrap();
    assert!(state_file::machines_equal(&player.nes().snapshot(), &nes.snapshot()));
}

/// What watching needs leaves the keyframes out; a keyframe loaded again is stored as a LOADED state where it is
/// first loaded, and the next load of it refers to that one.
#[test]
fn a_watching_rewrite_keeps_a_reloaded_keyframe() {
    let Some(rom) = rom() else { return };
    let mut nes = ZCore::power_on(rom.clone());
    let mut rec = Recorder::new(Arc::new(RecordOptions::default()));
    rec.set_source(Source::PowerOn { name: "LINK".into(), delay: 0 });
    drive(&mut nes, &mut rec, &rom, 240);
    let keyframe = nes.snapshot();
    drive(&mut nes, &mut rec, &rom, 10);
    for _ in 0..2 {
        nes.restore(&keyframe);
        rec.reload(1);
        drive(&mut nes, &mut rec, &rom, 50);
    }
    let replay = Replay::parse(finish(&nes, rec, &rom)).unwrap();
    let watch = Replay::parse(rewrite(&replay, &Rewrite::watching()).unwrap()).unwrap();
    let states: Vec<_> = watch.states().map(|s| (s.frame, s.kind)).collect();
    assert_eq!(states, [(250, StateKind::Loaded), (350, StateKind::End)]);
    let loads: Vec<_> = watch.events().map(|e| e.unwrap()).filter(|e| matches!(e.event, Event::Load { .. })).collect();
    let edits = |frame: u32| replay.edits().filter(|e| e.as_ref().unwrap().frame < frame).count() as u32;
    assert_eq!(loads.iter().map(|e| (e.frame, e.event.clone())).collect::<Vec<_>>(), [
        (250, Event::Load { state: 0, edits: edits(250), states: 0 }),
        (300, Event::Load { state: 0, edits: edits(300), states: 1 }),
    ]);
    assert!(verify(rom.clone(), watch.clone(), &no_files).is_ok());
    plays_like(&rom, &replay, watch, &[(0, 350)]);
}

/// Sound kept beside the player ([`Player::step_watched`], as `tf replay sound` keeps its tracks) is the player's own
/// sound across a compilation's joins when it picks up at each LOAD ([`Watch::Loaded`]), and not when it does not.
#[test]
fn sound_beside_the_player_picks_up_at_a_load() {
    let Some(rom) = rom() else { return };
    let replay = resetting_replay(&rom);
    let parts = [(60, 125), (250, 300), (300, 340)];
    let starts: Vec<Vec<u8>> = parts.iter().map(|&(from, to)| window_states(&rom, &replay, from, to).0).collect();
    let windows: Vec<Window<'_>> = parts
        .iter()
        .zip(&starts)
        .map(|(&(from, to), start)| Window { from, to, start, end: None, about: Map::new() })
        .collect();
    let compiled = rewrite_played(rom.clone(), &replay, &Rewrite { windows, ..Rewrite::watching() }).unwrap();
    let mut player = Player::open(rom.clone(), Replay::parse(compiled).unwrap(), &no_files).unwrap();
    player.set_sound(Some(48_000.0));
    let mut beside = Tracks::new(player.nes(), 48_000.0, Mix::ALL, false, false);
    let mut deaf = Tracks::new(player.nes(), 48_000.0, Mix::ALL, false, false);
    let (mut heard, mut missed) = (Vec::new(), Vec::new());
    while player
        .step_watched(false, &mut |nes, watch| match watch {
            Watch::Loaded => beside.resume(nes),
            Watch::Before => {
                beside.prepare(nes);
                deaf.prepare(nes);
            }
            Watch::After => {
                beside.run(nes, &mut heard);
                deaf.run(nes, &mut missed);
            }
        })
        .unwrap()
    {}
    let own = std::mem::take(player.audio());
    assert!(own.iter().any(|&s| s != 0.0), "the title screen has music");
    assert_eq!(heard, own);
    assert_ne!(missed, own);
}

/// Controller 2 (version 7): its buttons reach the game (`ButtonsDown+1`, `$FB`, holds Up+A as `$88`: A in bit 7,
/// Up in bit 3) and play back from the replay's INPUTS2, so a keyframe taken while they are held verifies; the same
/// recording without them leaves the machine there.  A window and a cut where they were held keep them.
#[test]
fn controller_2_plays_back() {
    let Some(rom) = rom() else { return };
    const UP_A: u8 = 0x11;
    let pad2 = |k: u32| if (200..250).contains(&k) { UP_A } else { 0 };
    let mut nes = ZCore::power_on(rom.clone());
    let options = Arc::new(RecordOptions::default());
    let (mut rec, mut plain) = (Recorder::new(options.clone()), Recorder::new(options));
    for r in [&mut rec, &mut plain] {
        r.set_source(Source::PowerOn { name: "LINK".into(), delay: 0 });
    }
    for k in 0..400 {
        nes.run_frame_pads(buttons(k), pad2(k), false);
        rec.frame_pads(buttons(k), pad2(k));
        plain.frame(buttons(k));
        assert_eq!(nes.ram()[0xFB], if pad2(k) == UP_A { 0x88 } else { 0 }, "frame {k}");
        if (k + 1) % 120 == 0 {
            let blob = state_file::encode(&rom, &nes.snapshot(), 0);
            rec.state(StateKind::Keyframe, Context::default(), &blob);
            plain.state(StateKind::Keyframe, Context::default(), &blob);
        }
    }
    let replay = Replay::parse(finish(&nes, rec, &rom)).unwrap();
    assert_eq!((replay.version(), replay.uses_pad2()), (REPLAY_VERSION, true));
    assert_eq!(verify(rom.clone(), replay.clone(), &no_files), Ok(Report { frames: 400, edits: 0, states: 4 }));
    let plain = Replay::parse(finish(&nes, plain, &rom)).unwrap();
    assert!(!plain.uses_pad2());
    let error = verify(rom.clone(), plain, &no_files).unwrap_err();
    assert_eq!(error.to_string(), "diverged at frame 240: machine state differs from the recorded keyframe");

    let mut player = Player::open(rom.clone(), replay.clone(), &no_files).unwrap();
    player.seek(210).unwrap();
    assert_eq!((player.buttons2(), player.nes().ram()[0xFB]), (UP_A, 0x88));
    let mark = player.mark();
    player.seek(300).unwrap();
    assert_eq!(player.buttons2(), 0);
    player.restore_mark(&mark);
    assert_eq!(player.buttons2(), UP_A);

    // A window from before the hold, and one starting inside it (its START holds controller 2's register).
    for (from, to, runs) in [(190, 260, vec![(0, 10), (UP_A, 50), (0, 10)]), (210, 260, vec![(UP_A, 40), (0, 10)])] {
        let (start, end) = window_states(&rom, &replay, from, to);
        let window = Window { from, to, start: &start, end: Some(&end), about: Map::new() };
        let spec = Rewrite { windows: vec![window], ..Rewrite::watching() };
        let clip = Replay::parse(rewrite(&replay, &spec).unwrap()).unwrap();
        assert_eq!(clip.runs2().collect::<Vec<_>>(), runs, "{from}..{to}");
        assert!(verify(rom.clone(), clip.clone(), &no_files).is_ok(), "{from}..{to}");
        plays_like(&rom, &replay, clip, &[(from, to)]);
    }
    let cut = Replay::parse(truncate(&replay, 1).unwrap()).unwrap();
    assert_eq!(cut.runs2().collect::<Vec<_>>(), [(0, 200), (UP_A, 40)]);
    assert!(verify(rom.clone(), cut, &no_files).is_ok());
}
