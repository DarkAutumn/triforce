//! Playing a replay on zcore, and checking that it still lands on the machine states it recorded.

use std::sync::Arc;

use zcore::state_file::{self, StateFormatError};
use zcore::tracks::{Mix, Tracks};
use zcore::{MachineState, Rom, ZCore};

use crate::format::{Edit, Event, ReplayError, Source, StateKind, file_hash, format_error};
use crate::reader::Replay;

/// Resolves a [`Source::File`] name to the state file's bytes.
pub type Resolve<'a> = &'a dyn Fn(&str) -> std::io::Result<Vec<u8>>;

#[derive(Debug, Clone, Copy)]
struct Entry {
    frame: u32,
    edits: u32,
    kind: StateKind,
}

/// A replay being played.  Before input frame `k` runs, a RESET event tagged `k` presses the console's RESET
/// button (`ZCore::reset`), then the EDITS records tagged `k` are applied; a state recorded at frame `k` is the
/// machine after that frame's RESET.
pub struct Player {
    nes: ZCore,
    replay: Replay,
    origin: MachineState,
    inputs: Vec<u8>,
    edits: Vec<Edit>,
    /// The frames of the RESET events, in order.
    resets: Vec<u32>,
    states: Vec<Entry>,
    frame: u32,
    edit: usize,
    /// The next RESET to press.
    reset: usize,
    /// The next STATES entry [`verify`] compares.
    state: usize,
    /// The controller byte of the last frame run.
    buttons: u8,
    /// The sound of the frames run since [`Player::set_sound`] turned it on, not yet taken.
    sound: Option<Tracks>,
    audio: Vec<f32>,
    /// Which parts are heard, whether as two tracks, whether every track is kept ready ([`Player::set_mix`]).
    mix: Mix,
    split: bool,
    warm: bool,
}

/// What [`verify`] played and compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Report {
    pub frames: u32,
    pub edits: u32,
    pub states: u32,
}

fn state_error(what: &str, error: StateFormatError) -> ReplayError {
    ReplayError::Source(format!("{what}: {error}"))
}

impl Player {
    /// A machine at the replay's start.  Refuses a ROM other than the recorded one and a state file whose
    /// content changed since the recording.
    pub fn open(rom: Arc<Rom>, replay: Replay, resolve: Resolve<'_>) -> Result<Player, ReplayError> {
        if replay.rom_sha1() != rom.payload_sha1() {
            return Err(ReplayError::Source("the replay was recorded on a different ROM".into()));
        }
        let mut nes = ZCore::power_on(rom.clone());
        match replay.source()? {
            Source::PowerOn { .. } => {}
            Source::File { name, file_hash: recorded } => {
                let bytes = resolve(&name)
                    .map_err(|e| ReplayError::Source(format!("state file {name}: {e}")))?;
                if file_hash(&bytes) != recorded {
                    return Err(ReplayError::Source(format!(
                        "state file {name} changed since the replay was recorded"
                    )));
                }
                let file = state_file::decode(&rom, &bytes)
                    .map_err(|e| state_error(&format!("state file {name}"), e))?;
                nes.restore(&file.machine);
            }
            Source::Embedded => {
                let start = replay.start_state().expect("parse checked the START state");
                let file = state_file::decode(&rom, start.blob)
                    .map_err(|e| state_error("the START state", e))?;
                nes.restore(&file.machine);
            }
        }
        let mut edits = Vec::with_capacity(replay.edits().remaining() as usize);
        for edit in replay.edits() {
            let edit = edit?;
            if !matches!(edit.addr, 0x0000..0x0800 | 0x6000..0x8000) {
                return format_error(format!(
                    "EDITS section: ${:04X} is outside $0000-$07FF/$6000-$7FFF",
                    edit.addr
                ));
            }
            edits.push(edit);
        }
        let mut resets = Vec::new();
        for record in replay.events() {
            let record = record?;
            if record.event == Event::Reset {
                resets.push(record.frame);
            }
        }
        let states = replay
            .states()
            .map(|s| Entry { frame: s.frame, edits: s.edits, kind: s.kind })
            .collect();
        Ok(Player {
            origin: nes.snapshot(),
            nes,
            inputs: replay.inputs(),
            edits,
            resets,
            states,
            replay,
            frame: 0,
            edit: 0,
            reset: 0,
            state: 0,
            buttons: 0,
            sound: None,
            audio: Vec::new(),
            mix: Mix::ALL,
            split: false,
            warm: false,
        })
    }

    /// Input frames run so far.
    pub fn frame(&self) -> u32 {
        self.frame
    }

    /// Input frames of the replay.
    pub fn frames(&self) -> u32 {
        self.replay.frames()
    }

    pub fn replay(&self) -> &Replay {
        &self.replay
    }

    /// The machine.
    pub fn nes(&self) -> &ZCore {
        &self.nes
    }

    /// The controller byte of the last frame run (0 before the first).
    pub fn buttons(&self) -> u8 {
        self.buttons
    }

    /// Turns sound on at `rate` samples per second, or off (None).  The sound starts from what the machine's
    /// program last wrote (`zcore::sound::Synth::resume`); each frame run from now on adds its samples to
    /// [`Player::audio`].  Playback is the same with or without it.
    pub fn set_sound(&mut self, rate: Option<f64>) {
        self.nes.set_sound(rate.is_some());
        self.audio.clear();
        self.sound = rate.map(|rate| Tracks::new(&self.nes, rate, self.mix, self.split, self.warm));
    }

    /// Which parts of the sound are heard (music, effects, the low-hearts beep; `zcore::tracks`), from the next
    /// frame on.  Switching while sound is on is seamless only after [`Player::set_split`] with `warm`.
    pub fn set_mix(&mut self, mix: Mix) {
        self.mix = mix;
        if let Some(tracks) = &mut self.sound {
            tracks.set_mix(mix);
        }
    }

    /// The parts heard ([`Player::set_mix`]).
    pub fn mix(&self) -> Mix {
        self.mix
    }

    /// From the next [`Player::set_sound`] on: `split`, [`Player::audio`] holds (music, effects) pairs instead
    /// of mono samples; `warm`, both tracks are made all the time, so that [`Player::set_mix`] takes effect at
    /// once and seamlessly (a player that switches while it plays).
    pub fn set_split(&mut self, split: bool, warm: bool) {
        (self.split, self.warm) = (split, warm);
    }

    /// Whether [`Player::audio`] holds (music, effects) pairs.
    pub fn split(&self) -> bool {
        self.split
    }

    /// Nudges the sample rate (a player keeping a sound device's buffer level).  Nothing with sound off.
    pub fn tune(&mut self, rate: f64) {
        if let Some(tracks) = &mut self.sound {
            tracks.set_rate(rate);
        }
    }

    /// The samples (`-1.0..=1.0`: mono, or (music, effects) pairs with [`Player::set_split`]) of the frames
    /// run with sound on; the caller drains what it takes.
    pub fn audio(&mut self) -> &mut Vec<f32> {
        &mut self.audio
    }

    fn peek(&self, addr: u16) -> u8 {
        match addr {
            0x0000..0x0800 => self.nes.ram()[usize::from(addr)],
            _ => self.nes.prg_ram()[usize::from(addr) - 0x6000],
        }
    }

    /// Compares the machine with every STATES entry recorded at this exact point.
    fn compare_states(&mut self) -> Result<(), ReplayError> {
        while let Some(entry) = self.states.get(self.state).copied() {
            if entry.frame != self.frame || entry.edits as usize != self.edit {
                break;
            }
            let recorded = self.replay.states().nth(self.state).expect("indexed at open");
            let file = state_file::decode(self.nes.rom(), recorded.blob)
                .map_err(|e| state_error(&format!("the {} state at frame {}", entry.kind.name(), entry.frame), e))?;
            if !state_file::machines_equal(&file.machine, &self.nes.snapshot()) {
                return Err(ReplayError::Diverged {
                    frame: self.frame,
                    what: format!("machine state differs from the recorded {}", match entry.kind {
                        StateKind::End => "end state",
                        StateKind::Start => "start state",
                        _ => "keyframe",
                    }),
                });
            }
            self.state += 1;
        }
        Ok(())
    }

    /// Presses RESET where a RESET event is tagged with the current frame (once: the next [`Player::step`] does
    /// not press it again).  The machine is then the one a state recorded at this frame holds, before the
    /// frame's edits: what [`crate::clip`] starts from.
    pub fn press_resets(&mut self) {
        while self.resets.get(self.reset) == Some(&self.frame) {
            self.nes.reset();
            self.reset += 1;
        }
    }

    /// Presses RESET where a RESET event is tagged with the current frame, then applies the frame's edits, each
    /// after checking the byte it replaces.
    fn apply_edits(&mut self, compare: bool) -> Result<(), ReplayError> {
        self.press_resets();
        loop {
            if compare {
                self.compare_states()?;
            }
            let Some(edit) = self.edits.get(self.edit).copied().filter(|e| e.frame == self.frame) else {
                return Ok(());
            };
            let have = self.peek(edit.addr);
            if have != edit.prev {
                return Err(ReplayError::Diverged {
                    frame: self.frame,
                    what: format!(
                        "${:04X} holds {have:#04x}, the recording saw {:#04x}",
                        edit.addr, edit.prev
                    ),
                });
            }
            self.nes.poke(edit.addr, edit.value);
            self.edit += 1;
        }
    }

    fn advance(&mut self, render: bool, compare: bool, watch: &mut dyn FnMut(&ZCore, bool)) -> Result<bool, ReplayError> {
        let Some(&buttons) = self.inputs.get(self.frame as usize) else {
            return Ok(false);
        };
        self.apply_edits(compare)?;
        if let Some(tracks) = &mut self.sound {
            tracks.prepare(&self.nes);
        }
        watch(&self.nes, false);
        self.nes.run_frame(buttons, render);
        self.buttons = buttons;
        if let Some(tracks) = &mut self.sound {
            tracks.run(&self.nes, &mut self.audio);
        }
        watch(&self.nes, true);
        self.frame += 1;
        Ok(true)
    }

    /// Runs one input frame (after its edits).  False once every frame has run.
    pub fn step(&mut self, render: bool) -> Result<bool, ReplayError> {
        self.advance(render, false, &mut |_, _| {})
    }

    /// [`Player::step`], calling `watch(nes, false)` once the frame's edits are applied and `watch(nes, true)`
    /// once it ran: for sound kept beside the machine (`zcore::tracks::Tracks::prepare` and `run`).
    pub fn step_watched(&mut self, render: bool, watch: &mut dyn FnMut(&ZCore, bool)) -> Result<bool, ReplayError> {
        self.advance(render, false, watch)
    }

    /// Moves to `frame` (that many inputs run, its own edits not yet applied): from the nearest recorded
    /// state at or before it when that is closer than playing on from here.
    pub fn seek(&mut self, frame: u32) -> Result<(), ReplayError> {
        if frame > self.frames() {
            return format_error(format!("frame {frame} is past the replay's {} frames", self.frames()));
        }
        let nearest = self
            .states
            .iter()
            .rposition(|s| s.frame <= frame && s.kind != StateKind::End);
        let ahead = nearest.is_some_and(|i| self.states[i].frame > self.frame);
        if frame < self.frame || ahead {
            match nearest {
                Some(index) => {
                    let recorded = self.replay.states().nth(index).expect("indexed at open");
                    let file = state_file::decode(self.nes.rom(), recorded.blob)
                        .map_err(|e| state_error(&format!("the state at frame {}", recorded.frame), e))?;
                    self.nes.restore(&file.machine);
                    self.frame = recorded.frame;
                    self.edit = recorded.edits as usize;
                    self.reset = self.resets.partition_point(|&r| r <= recorded.frame);
                }
                None => {
                    self.nes.restore(&self.origin);
                    self.frame = 0;
                    self.edit = 0;
                    self.reset = 0;
                }
            }
        }
        // The frames on the way are not heard: sound picks up where the seek lands.
        let mut sound = self.sound.take();
        while self.frame < frame {
            self.advance(false, false, &mut |_, _| {})?;
        }
        if let Some(tracks) = &mut sound {
            tracks.resume(&self.nes);
        }
        self.sound = sound;
        Ok(())
    }

    /// Where the player stands now (the machine and how far through the inputs, edits and RESETs), to come back
    /// to with [`Player::restore_mark`]: seeking backward without replaying from the last recorded state.
    pub fn mark(&self) -> PlayerMark {
        PlayerMark {
            machine: self.nes.snapshot(),
            frame: self.frame,
            edit: self.edit,
            reset: self.reset,
            buttons: self.buttons,
        }
    }

    /// Returns to a [`Player::mark`] of this replay; sound picks up where it lands, as after a seek.
    pub fn restore_mark(&mut self, mark: &PlayerMark) {
        self.nes.restore(&mark.machine);
        self.frame = mark.frame;
        self.edit = mark.edit;
        self.reset = mark.reset;
        self.buttons = mark.buttons;
        self.state = self.states.partition_point(|s| s.frame < mark.frame);
        if let Some(tracks) = &mut self.sound {
            tracks.resume(&self.nes);
        }
    }

    /// Applies the edits tagged after the last frame.  Call once every frame has run.
    pub fn finish(&mut self) -> Result<(), ReplayError> {
        if self.frame != self.frames() {
            return format_error(format!("finish at frame {} of {}", self.frame, self.frames()));
        }
        self.apply_edits(false)
    }
}

/// A point of a replay's playback ([`Player::mark`]).
#[derive(Clone)]
pub struct PlayerMark {
    machine: MachineState,
    frame: u32,
    edit: usize,
    reset: usize,
    buttons: u8,
}

impl PlayerMark {
    /// Input frames run at the mark.
    pub fn frame(&self) -> u32 {
        self.frame
    }
}

/// Plays the whole replay, comparing the machine with every recorded state on the way (START, keyframes,
/// checkpoints) and with the END after the last frame and edit.
pub fn verify(rom: Arc<Rom>, replay: Replay, resolve: Resolve<'_>) -> Result<Report, ReplayError> {
    let mut player = Player::open(rom, replay, resolve)?;
    while player.advance(false, true, &mut |_, _| {})? {}
    player.apply_edits(true)?;
    if let Some(missed) = player.states.get(player.state) {
        return Err(ReplayError::Diverged {
            frame: missed.frame,
            what: format!(
                "the recorded {} state (after {} edits) is at no point of the replay",
                missed.kind.name(),
                missed.edits
            ),
        });
    }
    Ok(Report {
        frames: player.frame,
        edits: player.edit as u32,
        states: player.states.len() as u32,
    })
}
