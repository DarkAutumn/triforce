//! The feed thread and the playback screen on real replays (recorded here from power on).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use replay::{Context, ENDING_DEATH, ENDING_STUCK, ENDING_WIN, Ending, Event, Player, RecordOptions, Recorder, Replay, Source};
use theater::screen::{FRAME_BYTES, TIMINGS_KEPT};
use theater::{Entry, Feed, Finished, Producer, Queue, Queues, Resolver, Ring, Screen, Status, overlay};
use zcore::tracks::Mix;
use zcore::{Rom, ZCore, state_file};

fn rom() -> Option<Arc<Rom>> {
    Some(Rom::from_ines(&test_rom::bytes()?).unwrap())
}

/// A run from power on: `frames` frames of `button`, the models "taking over" at frame `control`, then one
/// room per entry of `steps` (its route step).
fn recording(rom: &Arc<Rom>, frames: u32, button: u8, control: u32, steps: &[Option<u16>], ending: u8) -> Vec<u8> {
    let mut nes = ZCore::power_on(rom.clone());
    let mut rec = Recorder::new(Arc::new(RecordOptions::default()));
    rec.set_source(Source::PowerOn { name: "LINK".into(), delay: 0 });
    for frame in 0..frames {
        if frame == control {
            rec.event(Event::Control);
            for &step in steps {
                rec.event(Event::Room { level: 0, room: 0x77, in_cave: false, step, policy: None });
            }
        }
        nes.run_frame(button, false);
        rec.frame(button);
    }
    let ending = Ending { kind: ending, ..Default::default() };
    rec.finish(7, ending, Context::default(), &state_file::encode(rom, &nes.snapshot(), 0))
}

fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn an_entry_is_read_from_the_replay_alone() {
    let Some(rom) = rom() else { return };
    let data = recording(&rom, 200, 0, 50, &[Some(3), None, Some(11), Some(4)], ENDING_STUCK);
    let entry = Entry::read(&rom, 42, Arc::from(data.clone())).unwrap();
    assert_eq!((entry.seed, entry.ending, entry.progress), (42, ENDING_STUCK, 12));
    assert_eq!((entry.start, entry.frames), (50, 150), "the frames before the models took over don't count");
    let replay = Replay::parse(data).unwrap();
    let end = state_file::decode(&rom, replay.end_state().blob).unwrap().machine;
    assert_eq!(entry.hearts, theater::hearts(end.peek(0x66F), end.peek(0x670)).0);
    // A run that never was on the route, or never handed over, still reads.
    let entry = Entry::read(&rom, 1, Arc::from(recording(&rom, 20, 0, 99, &[], ENDING_DEATH))).unwrap();
    assert_eq!((entry.progress, entry.start, entry.frames), (0, 0, 20));
    assert!(Entry::read(&rom, 1, Arc::from(b"not a replay".as_slice())).is_err());
}

/// Simulations a test scripts: runs arrive through a channel.
struct Scripted {
    runs: mpsc::Receiver<Finished>,
    paused: Arc<AtomicBool>,
    polls: usize,
}

/// A finished run as the producer hands it over (`clips`: the switch it started with).
fn finished(seed: i64, data: Vec<u8>, clips: Option<bool>) -> Finished {
    Finished { seed, data, clips }
}

impl Producer for Scripted {
    fn poll(&mut self, timeout: Duration) -> Result<Vec<Finished>, String> {
        self.polls += 1;
        match self.runs.recv_timeout(timeout) {
            Ok(run) => Ok(std::iter::once(run).chain(self.runs.try_iter()).collect()),
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(Vec::new()),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err("the simulations crashed".into()),
        }
    }

    fn set_paused(&mut self, paused: bool) {
        self.paused.store(paused, Ordering::Release);
    }
}

#[test]
fn the_feed_fills_the_queues_and_pauses_the_simulations_while_nothing_is_wanted() {
    let Some(rom) = rom() else { return };
    let (send, runs) = mpsc::channel();
    let paused = Arc::new(AtomicBool::new(false));
    let producer = Scripted { runs, paused: paused.clone(), polls: 0 };
    let dir = std::env::temp_dir().join(format!("theater-feed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut feed = Feed::start(producer, rom.clone(), Queues::new(1, 1, 0), Some(dir.clone()));
    assert!(feed.stats().running && feed.pop(Queue::Random).is_none());

    let win = recording(&rom, 60, 0, 10, &[Some(5)], ENDING_WIN);
    send.send(finished(3, win.clone(), Some(true))).unwrap();
    send.send(finished(5, recording(&rom, 30, 0, 10, &[Some(1)], ENDING_STUCK), None)).unwrap();
    wait_for("two runs", || feed.stats().runs == 2);
    let stats = feed.stats();
    assert_eq!((stats.len, stats.capacity, stats.endings), ([1, 1, 1, 0, 1], 1, [0, 1, 0, 1, 0, 0]));
    assert!(stats.running && !paused.load(Ordering::Acquire), "died has room");
    send.send(finished(4, recording(&rom, 40, 0, 10, &[Some(2)], ENDING_DEATH), Some(false))).unwrap();
    wait_for("the pause", || paused.load(Ordering::Acquire));
    let stats = feed.stats();
    assert_eq!((stats.len, stats.running, stats.budget, stats.primed), ([1, 1, 1, 1, 1], false, 0, true));
    // The death was played with the clips switch off: `died` holds it; `random` and `best` took the win.
    assert_eq!(stats.without_clips, [0, 0, 0, 1, 0]);

    // The stuck queue never asks for a run: watching its one run leaves the simulations paused.
    assert_eq!(feed.pop(Queue::Stuck).unwrap().seed, 5);
    std::thread::sleep(Duration::from_millis(100));
    assert!(paused.load(Ordering::Acquire) && !feed.stats().running);

    // Every run was saved under its seed and ending, whatever the queues did with it.
    let mut saved: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    saved.sort();
    assert_eq!(saved, ["00000003-win.tfreplay", "00000004-death.tfreplay", "00000005-stuck.tfreplay"]);
    assert_eq!(std::fs::read(dir.join("00000003-win.tfreplay")).unwrap(), win);

    // A pop is wanted again: the simulations resume.  `best` holds the win; `random` the first run.
    let best = feed.pop(Queue::Best).unwrap();
    assert_eq!((best.seed, &best.data[..], best.progress, best.start, best.clips), (3, &win[..], 6, 10, Some(true)));
    wait_for("the resume", || !paused.load(Ordering::Acquire));
    assert!(feed.stats().running && feed.stats().budget == 1);
    assert_eq!(feed.pop(Queue::Random).unwrap().seed, 3, "random kept a copy of the first run");

    // A replay that can't be read stops the feed with the reason; the producer comes back on close.
    send.send(finished(9, b"garbage".to_vec(), None)).unwrap();
    wait_for("the error", || feed.stats().error.is_some());
    let stats = feed.stats();
    assert!(!stats.running && stats.error.unwrap().starts_with("seed 9: its replay can't be read"));
    let producer = feed.close().unwrap();
    assert!(producer.polls >= 3 && feed.close().is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_failing_producer_stops_the_feed() {
    let Some(rom) = rom() else { return };
    let (send, runs) = mpsc::channel();
    let feed = Feed::start(Scripted { runs, paused: Arc::default(), polls: 0 }, rom, Queues::new(2, 1, 0), None);
    drop(send);
    wait_for("the error", || feed.stats().error.is_some());
    assert_eq!(feed.stats().error.as_deref(), Some("the simulations crashed"));
}

#[test]
fn a_run_played_elsewhere_is_filed_like_the_producers() {
    let Some(rom) = rom() else { return };
    let (_send, runs) = mpsc::channel();
    let dir = std::env::temp_dir().join(format!("theater-file-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let feed = Feed::start(Scripted { runs, paused: Arc::default(), polls: 0 }, rom.clone(), Queues::new(2, 1, 0),
                           Some(dir.clone()));
    // A live run whose clips switch went off while it played: queued, counted and saved like a simulated one.
    let death = recording(&rom, 40, 0, 10, &[Some(2)], ENDING_DEATH);
    feed.file(finished(1_000_007, death.clone(), Some(false))).unwrap();
    let stats = feed.stats();
    assert_eq!((stats.runs, stats.len[3], stats.without_clips[3]), (1, 1, 1));
    assert_eq!(std::fs::read(dir.join("01000007-death.tfreplay")).unwrap(), death);
    let entry = feed.pop(Queue::Died).unwrap();
    assert_eq!((entry.seed, entry.clips), (1_000_007, Some(false)));
    // A replay that can't be read is the caller's error; the feed goes on.
    assert!(feed.file(finished(8, b"garbage".to_vec(), None)).unwrap_err().starts_with("seed 8: its replay can't be read"));
    assert!(feed.stats().error.is_none() && feed.stats().running);
    let _ = std::fs::remove_dir_all(&dir);
}

fn no_files() -> Resolver {
    Arc::new(|name: &str| Err(std::io::Error::other(format!("no state file {name}"))))
}

/// The frame a bare player shows after `frames` frames of `data`.
fn frame_at(rom: &Arc<Rom>, data: &[u8], frames: u32) -> Vec<u8> {
    let mut player = Player::open(rom.clone(), Replay::parse(data.to_vec()).unwrap(), &|_| unreachable!()).unwrap();
    for frame in 0..frames {
        assert!(player.step(frame + 1 == frames).unwrap());
    }
    let mut out = vec![0; FRAME_BYTES];
    assert!(player.nes().rgb((&mut out[..]).try_into().unwrap()));
    out
}

#[test]
fn a_cell_plays_a_replay_from_its_start_frame_to_its_end() {
    let Some(rom) = rom() else { return };
    // Past the title screen's first frames, START pressed: the picture changes over the run.
    let data = recording(&rom, 240, 0x08, 0, &[], ENDING_WIN);
    let screen = Screen::new(rom.clone(), 2, 0.0, no_files());
    assert_eq!((screen.cells(), screen.state(0).status, screen.frame_counter(0)), (2, Status::Idle, 0));
    let mut out = vec![0; FRAME_BYTES];
    assert!(screen.frame(0, 0, &mut out).is_none());

    let show = screen.play(0, Arc::from(data.clone()), 100, false);
    wait_for("the end", || screen.state(0).status == Status::Finished);
    let state = screen.state(0);
    assert_eq!((state.show, state.frame, state.frames, state.error), (show, 240, 240, None));
    // The first 100 frames ran unseen: 140 were shown, and the last one is the replay's last.
    assert_eq!((screen.played(0), screen.frame_counter(0)), (140, 140));
    assert_eq!(screen.frame(0, 0, &mut out), Some(140));
    assert!(out == frame_at(&rom, &data, 240), "the cell's last frame is the replay's");
    assert!(screen.frame(0, 140, &mut out).is_none(), "nothing newer");
    assert_eq!((screen.state(1).status, screen.played(1)), (Status::Idle, 0), "the other cell is its own");

    // Played again, the counters go on; a start past the end shows nothing and finishes.
    let again = screen.play(0, Arc::from(data.clone()), 0, false);
    assert!(again > show);
    wait_for("the second end", || screen.state(0).status == Status::Finished);
    assert_eq!((screen.played(0), screen.state(0).show), (380, again));
    screen.play(1, Arc::from(data.clone()), 9999, false);
    wait_for("the empty show", || screen.state(1).status == Status::Finished);
    assert_eq!((screen.played(1), screen.state(1).frame), (0, 240));

    // Held: the replay loads to its start and waits there, the last picture still up, until it is released.
    let before = screen.frame_counter(0);
    let held = screen.play(0, Arc::from(data), 100, true);
    wait_for("the held replay", || screen.state(0).status == Status::Ready);
    std::thread::sleep(Duration::from_millis(50));
    let state = screen.state(0);
    assert_eq!((state.show, state.status, state.frame, state.frames), (held, Status::Ready, 100, 240));
    assert_eq!(screen.frame_counter(0), before, "nothing new is shown while it is held");
    screen.release(0);
    wait_for("the released replay's end", || screen.state(0).status == Status::Finished);
    assert_eq!(screen.frame_counter(0), before + 140);
}

#[test]
fn one_cell_is_heard_and_its_sound_moves_with_set_sound() {
    let Some(rom) = rom() else { return };
    // The title screen from power on: its music starts within the first seconds.
    let data = recording(&rom, 420, 0, 0, &[], ENDING_WIN);
    let screen = Screen::new(rom.clone(), 2, 0.0, no_files());
    let ring = Arc::new(Ring::new(48_000));
    let drain = |ring: &Ring| {
        let mut out = vec![0.0; ring.len()];
        ring.pop(&mut out);
        out
    };

    // Nobody is heard: a cell plays and the ring stays empty.
    screen.play(0, Arc::from(data.clone()), 0, false);
    wait_for("the unheard replay", || screen.state(0).status == Status::Finished);
    assert!(ring.is_empty());

    // Cell 1 is heard; cell 0 plays too and adds nothing.  420 frames at 48 kHz are about 7 seconds, of
    // which the ring (never emptied here) keeps the newest: a few targets of title music.
    screen.set_sound(Some((1, ring.clone())));
    screen.play(0, Arc::from(data.clone()), 0, false);
    wait_for("cell 0", || screen.state(0).status == Status::Finished);
    assert!(ring.is_empty(), "cell 0 is not the one heard");
    screen.play(1, Arc::from(data.clone()), 0, false);
    wait_for("cell 1", || screen.state(1).status == Status::Finished);
    let heard = drain(&ring);
    assert!(heard.len() >= ring.target());
    let loudness = (heard.iter().map(|x| x * x).sum::<f32>() / heard.len() as f32).sqrt();
    assert!(loudness > 0.01, "the title music, rms {loudness}");

    // The picture is the same heard or not.
    let (mut with, mut without) = (vec![0; FRAME_BYTES], vec![0; FRAME_BYTES]);
    screen.frame(1, 0, &mut with).unwrap();
    screen.frame(0, 0, &mut without).unwrap();
    assert!(with == without);

    // The music off: the title has nothing else, so the heard cell plays silence (as many samples).
    screen.set_mix(Mix { music: false, ..Mix::ALL });
    screen.play(1, Arc::from(data.clone()), 0, false);
    wait_for("cell 1 without music", || screen.state(1).status == Status::Finished);
    let quiet = drain(&ring);
    assert!(quiet.len() >= ring.target() && quiet.iter().all(|x| x.abs() < 1e-3), "{}", quiet.len());
    screen.set_mix(Mix::ALL);

    // Sound off: the cell plays on in silence.
    screen.set_sound(None);
    screen.play(1, Arc::from(data), 0, false);
    wait_for("cell 1 again", || screen.state(1).status == Status::Finished);
    assert!(ring.is_empty());
    screen.close();
}

#[test]
fn the_controller_is_drawn_into_the_frames_while_it_is_on() {
    let Some(rom) = rom() else { return };
    // START held all the way: the pad's START is lit in the last frame, its A is not.
    let data = recording(&rom, 60, overlay::START, 0, &[], ENDING_WIN);
    let plain = frame_at(&rom, &data, 60);
    let mut drawn = plain.clone();
    overlay::draw_controllers(&mut drawn, overlay::START, 0);
    assert!(drawn != plain);

    let screen = Screen::new(rom.clone(), 1, 0.0, no_files());
    let mut out = vec![0; FRAME_BYTES];
    screen.play(0, Arc::from(data.clone()), 0, false);
    wait_for("the plain replay", || screen.state(0).status == Status::Finished);
    screen.frame(0, 0, &mut out).unwrap();
    assert!(out == plain, "off unless asked for");

    screen.set_controller(true);
    screen.play(0, Arc::from(data), 0, false);
    wait_for("the replay with the controller", || screen.state(0).status == Status::Finished);
    screen.frame(0, 0, &mut out).unwrap();
    assert!(out == drawn);
    screen.close();
}

#[test]
fn a_cell_is_paced_paused_replaced_and_cleared() {
    let Some(rom) = rom() else { return };
    let long = recording(&rom, 3000, 0, 0, &[], ENDING_STUCK);
    let short = recording(&rom, 20, 0, 0, &[], ENDING_DEATH);
    let screen = Screen::new(rom.clone(), 1, 100.0, no_files());

    // 100 frames per second: about 30 frames in 0.3 s, far from the 3000 an unpaced cell would have run.
    screen.play(0, Arc::from(long.clone()), 0, false);
    wait_for("the first frame", || screen.played(0) > 0);
    std::thread::sleep(Duration::from_millis(300));
    let played = screen.played(0);
    assert!((1..=60).contains(&played), "{played} frames in 0.3 s at 100 fps (a busy machine may show fewer)");
    assert_eq!(screen.state(0).status, Status::Playing);

    // Paused: no frame; resumed: it plays on.
    screen.set_paused(true);
    std::thread::sleep(Duration::from_millis(50));
    let held = screen.played(0);
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(screen.played(0), held, "nothing plays while paused");
    screen.set_paused(false);
    wait_for("the resume", || screen.played(0) > held);

    // Another replay takes the cell at once; the frame numbers go on.
    let before = screen.frame_counter(0);
    let show = screen.play(0, Arc::from(short), 0, false);
    screen.set_fps(0.0);
    wait_for("the short replay's end", || screen.state(0).status == Status::Finished);
    let state = screen.state(0);
    assert_eq!((state.show, state.frames, state.frame), (show, 20, 20));
    assert!(screen.frame_counter(0) >= before + 20);

    // Cleared: idle, its last frame still up; a cleared cell plays nothing more.
    screen.play(0, Arc::from(long), 0, false);
    wait_for("the long replay again", || screen.state(0).status == Status::Playing);
    screen.clear(0);
    assert_eq!(screen.state(0).status, Status::Idle);
    std::thread::sleep(Duration::from_millis(50));
    let (played, counter) = (screen.played(0), screen.frame_counter(0));
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!((screen.played(0), screen.frame_counter(0), screen.state(0).status), (played, counter, Status::Idle));
    let mut out = vec![0; FRAME_BYTES];
    assert_eq!(screen.frame(0, 0, &mut out), Some(counter));
    screen.close();
    screen.close();
}

#[test]
fn the_timed_cell_keeps_a_timing_per_frame_it_publishes() {
    let Some(rom) = rom() else { return };
    let data = recording(&rom, 120, 0, 0, &[], ENDING_WIN);
    let screen = Screen::new(rom.clone(), 2, 0.0, no_files());
    let play = |cell: usize, start: u32| {
        screen.play(cell, Arc::from(data.clone()), start, false);
        wait_for("the replay's end", || screen.state(cell).status == Status::Finished);
    };

    // No cell timed: nothing kept.
    play(0, 0);
    assert!(screen.timings(0).is_empty());

    // Cell 0 timed and heard: a timing for each frame it published, numbered as the frames, its sound queued.
    let ring = Arc::new(Ring::new(48_000));
    screen.set_sound(Some((0, ring.clone())));
    screen.set_timing(Some(0));
    let before = screen.frame_counter(0);
    play(0, 20);
    play(1, 0);
    let timings = screen.timings(0);
    let frames: Vec<u64> = timings.iter().map(|timing| timing.frame).collect();
    assert_eq!(frames, (before + 1..=before + 100).collect::<Vec<_>>());
    assert!(timings.iter().all(|timing| timing.step > Duration::ZERO && timing.render > Duration::ZERO));
    assert!(timings.iter().all(|timing| timing.sound.is_some_and(|sound| sound > Duration::ZERO)));
    assert!(screen.timings(0).is_empty(), "taken");
    assert!(screen.timings(1).is_empty(), "cell 1 is not timed");

    // Not heard: no sound.  Another cell timed: what cell 0 kept goes, and it keeps no more.
    screen.set_sound(None);
    play(0, 110);
    let timings = screen.timings(0);
    assert_eq!(timings.len(), 10);
    assert!(timings.iter().all(|timing| timing.sound.is_none()));
    play(0, 110);
    screen.set_timing(Some(1));
    assert!(screen.timings(0).is_empty());
    play(0, 0);
    assert!(screen.timings(0).is_empty());
    assert_eq!(screen.timings(1).len(), 0, "cell 1 played nothing since");

    // A cell keeps the newest TIMINGS_KEPT until they are taken.
    let long = recording(&rom, TIMINGS_KEPT as u32 + 50, 0, 0, &[], ENDING_WIN);
    screen.play(1, Arc::from(long.clone()), 0, false);
    wait_for("the long replay's end", || screen.state(1).status == Status::Finished);
    let timings = screen.timings(1);
    assert_eq!(timings.len(), TIMINGS_KEPT);
    assert_eq!(timings.last().map(|timing| timing.frame), Some(screen.frame_counter(1)), "the newest");

    // Moved off a cell while it plays and back: it keeps only its frames since, in order.
    let start = screen.frame_counter(1);
    screen.play(1, Arc::from(long), 0, false);
    wait_for("the long replay under way", || screen.frame_counter(1) > start + 100);
    screen.set_timing(Some(0));
    let moved = screen.frame_counter(1);
    screen.set_timing(Some(1));
    wait_for("the long replay's second end", || screen.state(1).status == Status::Finished);
    let timings = screen.timings(1);
    // (A frame under way at the move may still be kept: its number is `moved` at most.)
    assert!(timings.first().is_some_and(|timing| timing.frame >= moved), "nothing from before the move");
    assert!(timings.windows(2).all(|pair| pair[1].frame > pair[0].frame), "in order");
    assert_eq!(timings.last().map(|timing| timing.frame), Some(screen.frame_counter(1)));
    screen.set_timing(None);
    play(1, 0);
    assert!(screen.timings(1).is_empty());
    screen.close();
}

#[test]
fn a_replay_that_cannot_play_fails_its_cell_and_no_other() {
    let Some(rom) = rom() else { return };
    let screen = Screen::new(rom.clone(), 1, 0.0, no_files());
    screen.play(0, Arc::from(b"not a replay".as_slice()), 0, false);
    wait_for("the failure", || screen.state(0).status == Status::Failed);
    assert!(screen.state(0).error.unwrap().contains("TFREPLAY"));

    // A replay that names a state file the resolver doesn't have.
    let mut rec = Recorder::new(Arc::new(RecordOptions::default()));
    rec.set_source(Source::File { name: "nowhere".into(), file_hash: 1 });
    let end = state_file::encode(&rom, &ZCore::power_on(rom.clone()).snapshot(), 0);
    let named = rec.finish(0, Ending::default(), Context::default(), &end);
    screen.play(0, Arc::from(named), 0, false);
    wait_for("the second failure", || screen.state(0).status == Status::Failed);
    assert!(screen.state(0).error.unwrap().contains("no state file nowhere"));

    // The cell still plays the next replay.
    screen.play(0, Arc::from(recording(&rom, 10, 0, 0, &[], ENDING_WIN)), 0, false);
    wait_for("the recovery", || screen.state(0).status == Status::Finished);
    assert_eq!(screen.state(0).error, None);
}
