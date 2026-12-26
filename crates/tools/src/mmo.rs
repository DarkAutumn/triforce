//! `tf replay to-mmo`: a power-on run as a movie of Mesen 2's own (`.mmo`), which can play no `.fm2`.
//!
//! An `.mmo` is a zip of `GameSettings.txt`, every setting that touches the emulation (`mmo_settings.txt`, what
//! MesenCE 2.2.1 itself writes for an NES-001 with two pads and memory zeroed), and `Input.txt`, one line a frame:
//! `|system|port 1|port 2`, a port's buttons as the characters `UDLRSsBA` (`S` is START, `s` SELECT), `.` for one that
//! is up. Mesen reads the pads at vertical blank, as zcore does, and a console of [`zcore::Timing::V2`](::zcore::Timing)
//! starts and runs as Mesen's: such a run plays there line for line.

use std::path::Path;

use ::zcore::Timing;
use anyhow::{Context, Result, ensure};

use crate::fm2::Run;
use crate::rom::RomInfo;

const SETTINGS: &str = include_str!("mmo_settings.txt");
/// A port's characters with their bits in the controller byte.
const BUTTONS: [(u8, u8); 8] =
    [(0x10, b'U'), (0x20, b'D'), (0x40, b'L'), (0x80, b'R'), (0x08, b'S'), (0x04, b's'), (0x02, b'B'), (0x01, b'A')];

fn input_lines(pads: &[[u8; 2]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pads.len() * 22);
    for pad in pads {
        out.extend_from_slice(b"|..");
        for port in pad {
            out.push(b'|');
            out.extend(BUTTONS.map(|(bit, name)| if port & bit != 0 { name } else { b'.' }));
        }
        out.push(b'\n');
    }
    out
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0, |crc: u32, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| if crc & 1 != 0 { crc >> 1 ^ 0xEDB8_8320 } else { crc >> 1 })
    })
}

/// A zip of these files, stored.
fn zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let (mut out, mut directory) = (Vec::new(), Vec::new());
    for &(name, bytes) in files {
        let size = u32::try_from(bytes.len()).expect("a movie is far below 4 GiB").to_le_bytes();
        // Version 2.0, no flags, stored, 1980-01-01 00:00.
        let mut entry = vec![20, 0, 0, 0, 0, 0, 0, 0, 0x21, 0];
        entry.extend_from_slice(&crc32(bytes).to_le_bytes());
        entry.extend_from_slice(&size);
        entry.extend_from_slice(&size);
        entry.extend_from_slice(&(name.len() as u16).to_le_bytes());
        entry.extend_from_slice(&[0; 2]);
        directory.extend_from_slice(b"PK\x01\x02\x14\0");
        directory.extend_from_slice(&entry);
        directory.extend_from_slice(&[0; 10]);
        directory.extend_from_slice(&(out.len() as u32).to_le_bytes());
        directory.extend_from_slice(name.as_bytes());
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&entry);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(bytes);
    }
    let start = out.len() as u32;
    out.extend_from_slice(&directory);
    let count = (files.len() as u16).to_le_bytes();
    out.extend_from_slice(b"PK\x05\x06\0\0\0\0");
    out.extend_from_slice(&count);
    out.extend_from_slice(&count);
    out.extend_from_slice(&(directory.len() as u32).to_le_bytes());
    out.extend_from_slice(&start.to_le_bytes());
    out.extend_from_slice(&[0; 2]);
    out
}

/// `tf replay to-mmo`.
pub fn write(rom: &RomInfo, file: &Path, out: &Path) -> Result<()> {
    let bytes = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
    let run = Run::read(bytes, rom.payload_sha1).with_context(|| format!("{} can't be an .mmo", file.display()))?;
    ensure!(
        run.timing == Some(Timing::V2),
        "{} was recorded in {}: only a run of the console's second timing plays on Mesen line for line \
         (TRIFORCE_ZCORE_TIMING=2 records one)",
        file.display(),
        run.timing.map_or("a timing it does not name", Timing::name)
    );
    ensure!(run.resets.is_empty(), "{} presses RESET, which to-mmo does not write", file.display());
    let movie = zip(&[("GameSettings.txt", SETTINGS.as_bytes()), ("Input.txt", &input_lines(&run.pads))]);
    crate::formats::write_atomic(out, &movie)?;
    println!("{}: {} frames", out.display(), run.pads.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_names_the_buttons() {
        assert_eq!(input_lines(&[[0x00, 0x00], [0x18, 0x84]]), b"|..|........|........\n|..|U...S...|...R.s..\n");
    }

    #[test]
    fn a_stored_zip() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        let file = zip(&[("a", b"xyz"), ("bc", b"")]);
        // Two local headers of 30 bytes, two of the directory of 46, the end of 22, the names twice, the bytes once.
        assert_eq!(file.len(), 2 * 30 + 2 * 46 + 22 + 2 * 3 + 3);
        assert_eq!(&file[30..34], b"axyz");
        assert_eq!(file[file.len() - 6..file.len() - 2], 66u32.to_le_bytes());
    }
}
