//! `TFZSTATE`, the on-disk machine state (start states, curriculum tracks, saved games, the states a replay embeds):
//!
//! | Field | Encoding |
//! |---|---|
//! | magic | `b"TFZSTATE"` |
//! | version | `u16` LE, [`OLDEST_VERSION`] to [`VERSION`] |
//! | ROM payload SHA-1 | 20 bytes |
//! | executor flags | `u8`: bit 0 `was_in_cave`, bit 1 `just_exited_cave` |
//! | zstd length | `u32` LE |
//! | body | zstd (level 3, with the zstd content checksum) of the `postcard` encoding of [`MachineState`], then (version 7) the sections |
//!
//! **Sections** (version 7; the owner, Dec 3: "The observation's per-frame memory is saved in state files (a format
//! bump; every state is re-walked for the new route anyway)"). After the machine the body holds zero or more
//! sections, each `tag` (4 printable ASCII bytes), `length` (`u32` LE) and `length` bytes; a tag at most once, all of
//! them together at most [`MAX_SECTIONS`] bytes. A section is what a layer above the emulator keeps **beside** the
//! machine and wants back when the state is loaded: this crate carries it as opaque bytes and knows none of them
//! (`zelda::watch` writes `WTCH`, what a player watching the room remembers, with a version of its own). A reader
//! that does not know a tag ignores its section.
//!
//! **Why beside the machine and not in it.** [`MachineState`] is the emulated console, byte for byte: replay
//! verification, [`machines_equal`] and [`same_machine`] compare it, and the emulator alone must be able to produce
//! it (`tf replay verify`, `tf replay clip`, [`crate::ZCore::snapshot`]). What is derived from the frames the machine
//! ran (the watch; sound is the same kind of thing and is not stored at all) is no part of the console: in the
//! machine it would make two states of the same console differ by who watched them, and tie the emulator's layout
//! to the game model's. So a section never takes part in a comparison of machines, a state the emulator wrote has
//! none, and a state with sections and the same state without them are the same machine.
//!
//! **Versions.** A layout change of [`MachineState`] bumps the version and keeps a decoder for the one before
//! (replays embed states; AGENTS.md "Versioning"). Version 7 changed no byte of the machine: a version 6 file is a
//! version 7 file that can hold no section, and loads bit for bit (bytes after its machine are refused, as they
//! always were). Versions before 6 are refused (power-on RAM changed: regenerate states with `python -m
//! triforce.entry_states`). This build writes version 7.
//!
//! Decoding refuses a damaged file: a bad checksum (the sections lie under the body's checksum; files written
//! before the checksum have none and still load), bytes after the body, bytes after the machine that are no whole
//! section, a tag twice or not printable, an oversized body or oversized sections, and a state that fails
//! [`MachineState::validate`].

use crate::machine::{MachineState, Rom};

/// File magic.
pub const MAGIC: &[u8; 8] = b"TFZSTATE";
/// The format version this build writes (2: the PPU I/O latch decay, FQ-13; 3: the hardware DMC reader,
/// FQ-11/FQ-12; 4: no instruction-start PPUSTATUS snapshot or FCEUmm NMI request, FQ-03..FQ-05;
/// 5: no dead frames after reset, FQ-01; 6: power-on RAM $00, so every earlier state is stale; 7: sections beside
/// the machine, whose layout is version 6's).
pub const VERSION: u16 = 7;
/// The oldest version this build reads.
pub const OLDEST_VERSION: u16 = 6;
/// The most bytes a file's sections take together (tags and lengths included).
pub const MAX_SECTIONS: usize = 1 << 16;
const HEADER: usize = 8 + 2 + 20 + 1 + 4;
const SECTION_HEADER: usize = 4 + 4;

/// A section's name: 4 printable ASCII bytes.
pub type Tag = [u8; 4];

/// A state file that can't be loaded for this ROM and build.
#[derive(Debug)]
pub struct StateFormatError(pub String);

impl std::fmt::Display for StateFormatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for StateFormatError {}

/// What a layer above the emulator saved beside the machine (the module doc): opaque here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    /// Its name.
    pub tag: Tag,
    /// What its writer put there.
    pub bytes: Vec<u8>,
}

/// A decoded state file.
#[derive(Clone)]
pub struct StateFile {
    /// The machine.
    pub machine: MachineState,
    /// Executor flags (bit 0 `was_in_cave`, bit 1 `just_exited_cave`).
    pub flags: u8,
    /// The version the file was written as.
    pub version: u16,
    /// The file's sections, in its order (none in a version 6 file).
    pub sections: Vec<Section>,
}

impl StateFile {
    /// The section named `tag`, if the file has it.
    pub fn section(&self, tag: Tag) -> Option<&[u8]> {
        self.sections.iter().find(|s| s.tag == tag).map(|s| &s.bytes[..])
    }
}

/// Encode `machine` for `rom`, with no section: the machine alone, as the emulator knows it.
pub fn encode(rom: &Rom, machine: &MachineState, flags: u8) -> Vec<u8> {
    encode_with(rom, machine, flags, &[])
}

/// Encode `machine` for `rom` with `sections` beside it (each tag once and printable, at most [`MAX_SECTIONS`]
/// bytes together: a writer's bug otherwise, which panics).
pub fn encode_with(rom: &Rom, machine: &MachineState, flags: u8, sections: &[(Tag, &[u8])]) -> Vec<u8> {
    let mut raw = postcard::to_allocvec(machine).expect("MachineState serializes");
    let start = raw.len();
    for (at, (tag, bytes)) in sections.iter().enumerate() {
        assert!(tag.iter().all(u8::is_ascii_graphic), "section tag {tag:?} is not printable ASCII");
        assert!(sections[..at].iter().all(|(other, _)| other != tag), "section {tag:?} twice");
        raw.extend_from_slice(tag);
        raw.extend_from_slice(&u32::try_from(bytes.len()).expect("section under 4 GiB").to_le_bytes());
        raw.extend_from_slice(bytes);
    }
    assert!(raw.len() - start <= MAX_SECTIONS, "sections of {} bytes, at most {MAX_SECTIONS}", raw.len() - start);
    write(rom, VERSION, flags, &raw)
}

/// The file of `version` whose body decompresses to `raw`.
fn write(rom: &Rom, version: u16, flags: u8, raw: &[u8]) -> Vec<u8> {
    let mut c = zstd::bulk::Compressor::new(3).expect("zstd compressor");
    c.set_parameter(zstd::zstd_safe::CParameter::ChecksumFlag(true)).expect("zstd checksum flag");
    let z = c.compress(raw).expect("zstd compress");
    let mut out = Vec::with_capacity(HEADER + z.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&rom.payload_sha1());
    out.push(flags);
    out.extend_from_slice(
        &u32::try_from(z.len())
            .expect("state under 4 GiB")
            .to_le_bytes(),
    );
    out.extend_from_slice(&z);
    out
}

/// A file's header, checked, and its compressed body.
struct Header<'a> {
    version: u16,
    rom: [u8; 20],
    flags: u8,
    body: &'a [u8],
}

fn header(bytes: &[u8]) -> Result<Header<'_>, StateFormatError> {
    let err = |m: &str| Err(StateFormatError(m.to_owned()));
    if bytes.starts_with(&[0x1f, 0x8b]) {
        return err(
            "legacy stable-retro state; regenerate it with python -m triforce.entry_states",
        );
    }
    if bytes.len() < HEADER || &bytes[..8] != MAGIC {
        return err("not a TFZSTATE file");
    }
    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if !(OLDEST_VERSION..=VERSION).contains(&version) {
        return Err(StateFormatError(format!(
            "TFZSTATE version {version}; this build reads {OLDEST_VERSION} to {VERSION}"
        )));
    }
    let len = u32::from_le_bytes(bytes[31..35].try_into().expect("4 bytes")) as usize;
    let Some(body) = bytes.get(HEADER..HEADER + len) else {
        return err("truncated TFZSTATE file");
    };
    if bytes.len() != HEADER + len {
        return err("trailing bytes after the TFZSTATE body");
    }
    Ok(Header { version, rom: bytes[10..30].try_into().expect("20 bytes"), flags: bytes[30], body })
}

/// The sections that follow the machine in a version 7 body.
fn sections(mut rest: &[u8]) -> Result<Vec<Section>, StateFormatError> {
    let err = |m: &str| Err(StateFormatError(m.to_owned()));
    if rest.len() > MAX_SECTIONS {
        return err("oversized sections after the machine state");
    }
    let mut out: Vec<Section> = Vec::new();
    while !rest.is_empty() {
        let Some((head, tail)) = rest.split_at_checked(SECTION_HEADER) else {
            return err("trailing bytes after the machine state: no whole section");
        };
        let tag: Tag = head[..4].try_into().expect("4 bytes");
        let len = u32::from_le_bytes(head[4..].try_into().expect("4 bytes")) as usize;
        if !tag.iter().all(u8::is_ascii_graphic) {
            return err("a section's tag is not printable ASCII");
        }
        if out.iter().any(|s| s.tag == tag) {
            return Err(StateFormatError(format!("section {} twice", String::from_utf8_lossy(&tag))));
        }
        let Some((bytes, tail)) = tail.split_at_checked(len) else {
            return Err(StateFormatError(format!("truncated section {}", String::from_utf8_lossy(&tag))));
        };
        out.push(Section { tag, bytes: bytes.to_vec() });
        rest = tail;
    }
    Ok(out)
}

fn body(h: &Header<'_>) -> Result<StateFile, StateFormatError> {
    let err = |m: &str| Err(StateFormatError(m.to_owned()));
    let extra = if h.version >= 7 { MAX_SECTIONS } else { 0 };
    let cap = 4 * std::mem::size_of::<MachineState>() + extra;
    let raw = zstd::bulk::decompress(h.body, cap)
        .map_err(|e| StateFormatError(format!("bad zstd body: {e}")))?;
    let (machine, rest): (MachineState, _) = postcard::take_from_bytes(&raw)
        .map_err(|e| StateFormatError(format!("bad state body: {e}")))?;
    // Version 6 is the machine alone; from version 7 whole sections may follow it.
    let sections = if h.version >= 7 {
        sections(rest)?
    } else if rest.is_empty() {
        Vec::new()
    } else {
        return err("trailing bytes after the machine state");
    };
    machine.validate().map_err(StateFormatError)?;
    Ok(StateFile { machine, flags: h.flags, version: h.version, sections })
}

/// Decode a state file written for `rom`.
pub fn decode(rom: &Rom, bytes: &[u8]) -> Result<StateFile, StateFormatError> {
    let h = header(bytes)?;
    if h.rom != rom.payload_sha1() {
        return Err(StateFormatError("state was saved with a different ROM".to_owned()));
    }
    body(&h)
}

/// Decode a state file whatever ROM it was written for: the ROM's payload SHA-1 it names, and the file (what a tool
/// that only describes a file needs: its version, its flags, its sections).
pub fn inspect(bytes: &[u8]) -> Result<([u8; 20], StateFile), StateFormatError> {
    let h = header(bytes)?;
    Ok((h.rom, body(&h)?))
}

/// Whether two machine states are equal in every emulated byte (their `postcard` encodings match).
pub fn machines_equal(a: &MachineState, b: &MachineState) -> bool {
    let encode = |m: &MachineState| postcard::to_allocvec(m).expect("MachineState serializes");
    encode(a) == encode(b)
}

/// Whether two state files written for `rom` hold the same machine (their executor flags, their versions and
/// their sections may differ; so may their bytes: zstd output is not part of the format).
pub fn same_machine(rom: &Rom, a: &[u8], b: &[u8]) -> Result<bool, StateFormatError> {
    Ok(machines_equal(&decode(rom, a)?.machine, &decode(rom, b)?.machine))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::ZCore;

    fn rom() -> Option<std::sync::Arc<Rom>> {
        test_rom::bytes().map(|b| Rom::from_ines(&b).expect("Zelda ROM"))
    }

    /// A state 600 frames in (mid-title), encoded.
    fn sample(rom: &std::sync::Arc<Rom>) -> MachineState {
        let mut nes = ZCore::power_on(rom.clone());
        for _ in 0..600 {
            nes.run_frame(0, false);
        }
        nes.snapshot()
    }

    fn refusal(rom: &Rom, bytes: &[u8]) -> String {
        decode(rom, bytes).err().expect("refused").0
    }

    /// Every single-bit flip of the body either is refused or decodes to the identical state, sections included.
    #[test]
    fn flipped_bits_are_refused() {
        let Some(rom) = rom() else { return };
        let noise: Vec<u8> = (0..700u32).map(|k| (k.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        let with: [(Tag, &[u8]); 2] = [(*b"ABCD", &noise), (*b"EFGH", &[])];
        for sections in [&[][..], &with[..]] {
            let good = encode_with(&rom, &sample(&rom), 0, sections);
            let file = decode(&rom, &good).unwrap();
            let want = postcard::to_allocvec(&file.machine).unwrap();
            let body = good.len() - HEADER;
            for k in 0..200 {
                let pos = HEADER + k * body / 200;
                let mut bad = good.clone();
                bad[pos] ^= 1 << (k % 8);
                if let Ok(s) = decode(&rom, &bad) {
                    assert_eq!(postcard::to_allocvec(&s.machine).unwrap(), want, "flip at {pos} loaded another state");
                    assert_eq!(s.sections, file.sections, "flip at {pos} loaded other sections");
                }
            }
            let mut long = good.clone();
            long.push(0);
            assert!(refusal(&rom, &long).contains("trailing"));
        }
    }

    /// States that postcard accepts but that would hang or panic the machine are refused.
    #[test]
    fn invalid_states_are_refused() {
        let Some(rom) = rom() else { return };
        let base = sample(&rom);
        let mutants: [fn(&mut MachineState); 12] = [
            |m| m.state.ppu.vblank_scanline = 1,
            |m| m.state.apu.frame_counter.step = 9,
            |m| m.state.cpu.start_cycles = 7,
            |m| m.state.ppu.cycle = 400,
            // What the shortcuts of `zcore::ppu::span` and the DMC's timer count on.
            |m| m.state.apu.dmc.bits_remaining = 0,
            |m| m.state.apu.dmc.bits_remaining = 9,
            |m| m.state.ppu.is_visible_scanline ^= true,
            |m| m.state.ppu.mask_min_draw_bg_cycle ^= 8,
            |m| m.state.ppu.mask_min_draw_spr_cycle ^= 8,
            // The PPU's addresses have 15 bits: rendering would take fine Y from the 16th.
            |m| m.state.ppu.scroll.v |= 0x8000,
            |m| m.state.ppu.scroll.t |= 0x8000,
            |m| m.state.ppu.scroll.delay_v |= 0x8000,
        ];
        for (i, f) in mutants.iter().enumerate() {
            let mut m = base;
            f(&mut m);
            let e = decode(&rom, &encode(&rom, &m, 0)).err().unwrap_or_else(|| panic!("mutant {i} decoded"));
            assert!(e.0.contains("invalid machine state"), "{i}: {e}");
        }
        let mut m = base;
        m.state.memory.break_page_for_test();
        let e = decode(&rom, &encode(&rom, &m, 0)).err().expect("a page past the arena is refused");
        assert!(e.0.contains("memory page outside the arena"), "{e}");
        assert!(decode(&rom, &encode(&rom, &base, 0)).is_ok());
    }

    /// Sections come back as written, in order, and are no part of the machine: the file with them and the file
    /// without hold the same machine.
    #[test]
    fn sections_round_trip_beside_the_machine() {
        let Some(rom) = rom() else { return };
        let machine = sample(&rom);
        let plain = encode(&rom, &machine, 0b01);
        let file = decode(&rom, &plain).unwrap();
        assert_eq!((file.version, file.flags, file.sections.len()), (VERSION, 0b01, 0));
        assert_eq!(file.section(*b"WTCH"), None);

        let with = encode_with(&rom, &machine, 0b10, &[(*b"WTCH", &[1, 2, 3]), (*b"NONE", &[])]);
        let file = decode(&rom, &with).unwrap();
        assert_eq!((file.version, file.flags), (VERSION, 0b10));
        assert_eq!(
            file.sections,
            [Section { tag: *b"WTCH", bytes: vec![1, 2, 3] }, Section { tag: *b"NONE", bytes: vec![] }]
        );
        assert_eq!((file.section(*b"WTCH"), file.section(*b"NONE")), (Some(&[1u8, 2, 3][..]), Some(&[][..])));
        assert!(machines_equal(&file.machine, &machine));
        assert!(same_machine(&rom, &plain, &with).unwrap());
        // The emulator's own encoding of the machine it decoded: the machine's bytes are the same.
        assert!(same_machine(&rom, &with, &encode(&rom, &file.machine, 0)).unwrap());
        // A tool that only describes the file reads it without the ROM.
        let (sha, described) = inspect(&with).unwrap();
        assert_eq!((sha, described.sections), (rom.payload_sha1(), file.sections));
    }

    /// What follows the machine must be whole sections, each tag once and printable, within [`MAX_SECTIONS`].
    #[test]
    fn damaged_sections_are_refused() {
        let Some(rom) = rom() else { return };
        let machine = postcard::to_allocvec(&sample(&rom)).unwrap();
        let after = |extra: &[u8]| write(&rom, VERSION, 0, &[&machine[..], extra].concat());
        let section = |tag: &[u8; 4], len: u32, bytes: &[u8]| [&tag[..], &len.to_le_bytes()[..], bytes].concat();
        assert_eq!(decode(&rom, &after(&section(b"WTCH", 2, &[7, 8]))).unwrap().section(*b"WTCH"), Some(&[7u8, 8][..]));
        assert!(refusal(&rom, &after(&[0; 3])).contains("no whole section"));
        assert!(refusal(&rom, &after(&section(b"WTCH", 9, &[7, 8]))).contains("truncated section WTCH"));
        let twice = [section(b"WTCH", 1, &[7]), section(b"WTCH", 1, &[8])].concat();
        assert!(refusal(&rom, &after(&twice)).contains("section WTCH twice"));
        assert!(refusal(&rom, &after(&section(b"W\0CH", 0, &[]))).contains("not printable"));
        let big = vec![0u8; MAX_SECTIONS - SECTION_HEADER];
        assert!(decode(&rom, &after(&section(b"WTCH", big.len() as u32, &big))).is_ok());
        let big = vec![0u8; MAX_SECTIONS - SECTION_HEADER + 1];
        let e = refusal(&rom, &after(&section(b"WTCH", big.len() as u32, &big)));
        assert!(e.contains("oversized") || e.contains("bad zstd body"), "{e}");
    }

    /// A version 6 file is the machine alone: it loads as it always did, bytes after its machine are refused (a
    /// version 6 file never has a section), and versions outside 6-7 are refused by name.
    #[test]
    fn version_6_files_load_and_hold_no_section() {
        let Some(rom) = rom() else { return };
        let machine = sample(&rom);
        let raw = postcard::to_allocvec(&machine).unwrap();
        let old = write(&rom, 6, 0b11, &raw);
        let file = decode(&rom, &old).unwrap();
        assert_eq!((file.version, file.flags, file.sections.len()), (6, 0b11, 0));
        assert!(machines_equal(&file.machine, &machine));
        // Its bytes are today's but for the version: the machine's layout did not change.
        let mut new = encode(&rom, &machine, 0b11);
        assert_eq!(new[8..10], VERSION.to_le_bytes());
        new[8..10].copy_from_slice(&6u16.to_le_bytes());
        assert_eq!(new, old);
        let section = [&b"WTCH"[..], &1u32.to_le_bytes()[..], &[7][..]].concat();
        let e = refusal(&rom, &write(&rom, 6, 0, &[&raw[..], &section].concat()));
        assert_eq!(e, "trailing bytes after the machine state");
        for version in [5u16, 8] {
            let e = refusal(&rom, &write(&rom, version, 0, &raw));
            assert_eq!(e, format!("TFZSTATE version {version}; this build reads 6 to 7"));
        }
    }

    /// The corpus movies' start states are version 6 files written by the build that made them
    /// (`corpus/states/`): each still decodes, to the machine today's writer writes back.
    #[test]
    fn the_corpus_states_of_version_6_still_load() {
        let Some(rom) = rom() else { return };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/states");
        let mut seen = 0;
        for entry in std::fs::read_dir(&dir).expect("corpus/states") {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|x| x != "tfzstate") {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let file = decode(&rom, &bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert_eq!((file.version, file.sections.len()), (6, 0), "{}", path.display());
            let again = encode(&rom, &file.machine, file.flags);
            assert_eq!(again[8..10], VERSION.to_le_bytes());
            assert!(same_machine(&rom, &bytes, &again).unwrap(), "{}", path.display());
            seen += 1;
        }
        assert!(seen >= 6, "{seen} corpus states");
    }
}
