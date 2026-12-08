//! A session's `TFZSTATE` files: the machine and the executor's flags as the emulator's format holds them
//! (`zcore::state_file`), and beside the machine the session's watch ([`crate::watch`], the `WTCH` section of a
//! version 7 file; the owner, Dec 3: "The observation's per-frame memory is saved in state files"). Every state
//! store writes and reads through here, so a state saved from a live session carries what a player watching had seen
//! by then, and a state loaded gives it back: play resumed from the file (`Session::restore`) observes frame for
//! frame what the session that saved it went on to observe.
//!
//! A watch that never saw a frame is not written: the file then says, truthfully, that it carries none. A file
//! without the section (version 6; one the emulator alone wrote, `zcore::state_file::encode`: a replay's cut states,
//! the power-on idle states, `tf`'s) gives a snapshot never watched, as every file did before version 7; a file whose
//! section is of a version this build does not read ([`watch::SECTION_VERSION`]) is refused by name, never loaded
//! as unwatched (missing is an error). `total_frames` and `steps` are the session's own counts and no part of a
//! file: 0 in a decoded snapshot.

use crate::SessionSnapshot;
use crate::watch::{self, Watch};
use zcore::state_file::{self, StateFile, StateFormatError};
use zcore::{MachineState, Rom};

/// Executor flags of a state file (bit 0 `was_in_cave`, bit 1 `just_exited_cave`).
pub fn flags<S>(snapshot: &SessionSnapshot<S>) -> u8 {
    snapshot.was_in_cave as u8 | (snapshot.just_exited_cave as u8) << 1
}

/// `snapshot` as a state file: the machine, the flags, and the watch if it saw a frame.
pub fn encode(rom: &Rom, snapshot: &SessionSnapshot<MachineState>) -> Vec<u8> {
    if snapshot.watch == Watch::default() {
        return state_file::encode(rom, &snapshot.machine, flags(snapshot));
    }
    state_file::encode_with(rom, &snapshot.machine, flags(snapshot), &[(watch::SECTION, &snapshot.watch.encode())])
}

/// A state file's bytes as a snapshot.
pub fn decode(rom: &Rom, bytes: &[u8]) -> Result<SessionSnapshot<MachineState>, StateFormatError> {
    snapshot(state_file::decode(rom, bytes)?)
}

/// A decoded state file as a snapshot: the machine, the file's flags, the watch its section holds (the module doc:
/// never watched without one). A section of another version, or of this build's that is no whole watch, is refused.
pub fn snapshot(file: StateFile) -> Result<SessionSnapshot<MachineState>, StateFormatError> {
    let watch = match file.section(watch::SECTION) {
        Some(bytes) => Watch::decode(bytes).map_err(StateFormatError)?,
        None => Watch::default(),
    };
    Ok(SessionSnapshot {
        machine: file.machine,
        was_in_cave: file.flags & 1 != 0,
        just_exited_cave: file.flags & 2 != 0,
        total_frames: 0,
        steps: 0,
        watch,
    })
}

/// What a state file says of its watch: the version of its section (None: it carries none), and whether this build
/// reads that version (a file whose section it does not read is refused by [`snapshot`]).
pub fn watch_version(file: &StateFile) -> Option<(u16, bool)> {
    let version = Watch::section_version(file.section(watch::SECTION)?)?;
    Some((version, version == watch::SECTION_VERSION))
}
