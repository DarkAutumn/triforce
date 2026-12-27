//! `tf replay to-fm2` and `from-fm2`: power-on runs as FCEUX `.fm2` movies and back.
//!
//! An `.fm2` (text, version 3) is a header of `key value` lines, then one line a frame,
//! `|commands|port 1|port 2|port 3|`: a port's buttons as the eight characters `RLDUTSBA` (`T` is START), `.` for one
//! that is up, and the commands as bits, of which 1 is the console's RESET button and 2 its power switch, pressed
//! before the frame. Both formats start a frame at vertical blank, so a line and an input frame are the same thing.
//! What an `.fm2` can't say is refused, not dropped: a start other than power on, memory edits, savestates loaded.

use std::fmt::Write;
use std::path::Path;
use std::sync::Arc;

use ::zcore::{Rom, Timing, ZCore, state_file};
use anyhow::{Context, Result, bail, ensure};
use serde_json::json;
use tfreplay::{Ending, Event, RecordOptions, Recorder, Replay, Source};

use crate::formats::{MOVIE_MAGIC, Movie};
use crate::rom::RomInfo;

/// The MD5 of the ROM without its header (`rom::PAYLOAD_SHA1`'s bytes), as an `.fm2` names it.
const ROM_CHECKSUM: &str = "base64:2aFjHVwy01WUuUhIYqJsug==";
/// A port's characters, from bit 7 of the controller byte (Right) to bit 0 (A).
const BUTTONS: &[u8; 8] = b"RLDUTSBA";
/// The comment `to-fm2` names the console's timing by: the format has no word for it.
const TIMING_COMMENT: &str = "zcore timing ";
const COMMAND_RESET: u32 = 1;
const COMMAND_POWER: u32 = 2;

/// A run from power on: both controllers' bytes a frame, and the frames RESET is pressed before.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Run {
    pub pads: Vec<[u8; 2]>,
    pub resets: Vec<u32>,
    /// The console's timing it was recorded in, where the file says.
    pub timing: Option<Timing>,
}

impl Run {
    /// The run of a `TFREPLAY` or `TFMOVIE` file of our ROM.
    pub fn read(bytes: Vec<u8>, rom: [u8; 20]) -> Result<Run> {
        let (run, sha1) = if bytes.starts_with(MOVIE_MAGIC) {
            let movie = Movie::decode(&bytes)?;
            (Run::of_movie(&movie)?, movie.rom_sha1)
        } else {
            let replay = Replay::parse(bytes)?;
            (Run::of_replay(&replay)?, replay.rom_sha1())
        };
        ensure!(sha1 == rom, "it was recorded for a different ROM");
        Ok(run)
    }

    fn of_movie(movie: &Movie) -> Result<Run> {
        ensure!(movie.base().is_none() && movie.origin().is_none(), "it does not start at power on, as an .fm2 does");
        ensure!(movie.pokes.is_empty(), "it holds {} memory edits, which an .fm2 can't", movie.pokes.len());
        Ok(Run { pads: movie.inputs.iter().map(|&pad| [pad, 0]).collect(), resets: Vec::new(), timing: None })
    }

    fn of_replay(replay: &Replay) -> Result<Run> {
        ensure!(matches!(replay.source()?, Source::PowerOn { .. }), "it does not start at power on, as an .fm2 does");
        let edits = replay.edits().remaining();
        ensure!(edits == 0, "it holds {edits} memory edits, which an .fm2 can't");
        ensure!(!replay.has_loads(), "it loads savestates, which an .fm2 can't");
        let mut resets = Vec::new();
        for record in replay.events() {
            let record = record?;
            if record.event == Event::Reset {
                ensure!(record.frame < replay.frames() && resets.last() != Some(&record.frame),
                    "its RESET at frame {} has no .fm2 line of its own", record.frame);
                resets.push(record.frame);
            }
        }
        let timing = match replay.meta()?.get("timing") {
            None => Some(Timing::V1),
            Some(name) => name.as_str().and_then(Timing::from_name),
        };
        Ok(Run { pads: replay.inputs().into_iter().zip(replay.inputs2()).map(|(one, two)| [one, two]).collect(), resets, timing })
    }

    pub fn to_fm2(&self) -> String {
        let mut out = format!(
            "version 3\nemuVersion 0\npalFlag 0\nromFilename zelda\nromChecksum {ROM_CHECKSUM}\n\
             guid 00000000-0000-0000-0000-000000000000\nfourscore 0\nport0 1\nport1 1\nport2 0\nFDS 0\nNewPPU 0\n\
             RAMInitOption 2\ncomment written by tf replay to-fm2\n"
        );
        if let Some(timing) = self.timing {
            writeln!(out, "comment {TIMING_COMMENT}{}", timing.name()).expect("a String takes it");
        }
        let mut resets = self.resets.iter().peekable();
        for (frame, pads) in self.pads.iter().enumerate() {
            let command = if resets.next_if(|&&r| r as usize == frame).is_some() { COMMAND_RESET } else { 0 };
            writeln!(out, "|{command}|{}|{}||", port_text(pads[0]), port_text(pads[1])).expect("a String takes it");
        }
        out
    }

    /// Reads a movie of our ROM; anything this console can't play is refused with its line.
    pub fn from_fm2(text: &str) -> Result<Run> {
        let mut run = Run::default();
        let mut rom = None;
        for (index, line) in text.lines().enumerate() {
            let at = || format!("line {}", index + 1);
            if let Some(line) = line.strip_prefix('|') {
                run.push(line).with_context(at)?;
                continue;
            }
            let (key, value) = line.split_once(' ').unwrap_or((line, ""));
            let wanted = match key {
                "version" => "3",
                "palFlag" | "FDS" | "fourscore" | "binary" => "0",
                "romChecksum" => {
                    rom = Some(value);
                    continue;
                }
                "comment" => {
                    if let Some(name) = value.strip_prefix(TIMING_COMMENT) {
                        let timing = Timing::from_name(name);
                        run.timing = Some(timing.with_context(|| format!("{}: no console timing {name}", at()))?);
                    }
                    continue;
                }
                "savestate" | "saveram" => bail!("{}: the movie starts from a {key}, not at power on", at()),
                _ => continue,
            };
            ensure!(value == wanted, "{}: {key} {value}: only {key} {wanted} is read", at());
        }
        ensure!(rom == Some(ROM_CHECKSUM), "the movie is for the ROM {}, ours is {ROM_CHECKSUM}", rom.unwrap_or("(none named)"));
        Ok(run)
    }

    /// Adds the frame of an input line (its first `|` taken off).
    fn push(&mut self, line: &str) -> Result<()> {
        let frame = u32::try_from(self.pads.len())?;
        let mut fields = line.split('|');
        match fields.next().unwrap_or("").parse::<u32>().context("commands")? {
            0 => {}
            // FCEUX marks a recording from power on so; the run starts there anyway.
            COMMAND_POWER if frame == 0 => {}
            COMMAND_RESET => self.resets.push(frame),
            other => bail!("command {other} at frame {frame}: only RESET (1), and power on (2) at the start, are read"),
        }
        let mut port = || port_byte(fields.next().unwrap_or(""));
        self.pads.push([port()?, port()?]);
        ensure!(fields.all(str::is_empty), "input on a third port");
        Ok(())
    }

    /// The run played on zcore, on the console it names (none: this process's), and recorded: a `TFREPLAY` that verifies.
    fn record(&self, rom: &Arc<Rom>, meta: serde_json::Value) -> Vec<u8> {
        let timing = self.timing.unwrap_or_default();
        let mut nes = ZCore::power_on_as(rom.clone(), timing);
        let mut recorder = Recorder::new(Arc::new(RecordOptions { meta, ..RecordOptions::default() }));
        recorder.name_timing(timing.name());
        recorder.set_source(Source::PowerOn { name: String::new(), delay: 0 });
        let mut resets = self.resets.iter().peekable();
        for &[one, two] in &self.pads {
            if resets.next_if_eq(&&recorder.frames()).is_some() {
                nes.reset();
                recorder.event(Event::Reset);
            }
            nes.run_frame_pads(one, two, false);
            recorder.frame_pads(one, two);
        }
        let end = state_file::encode(rom, &nes.snapshot(), 0);
        recorder.finish(-1, Ending::default(), tfreplay::Context::default(), &end)
    }
}

fn port_text(pad: u8) -> String {
    BUTTONS.iter().enumerate().map(|(i, &c)| if pad & (0x80 >> i) != 0 { char::from(c) } else { '.' }).collect()
}

/// A port's controller byte: any character but `.` and space is a button down (as FCEUX reads it); an empty port
/// presses nothing.
fn port_byte(text: &str) -> Result<u8> {
    ensure!(text.is_empty() || text.len() == 8, "{text:?} is not a controller's eight buttons");
    Ok(text.bytes().fold(0, |pad, c| pad << 1 | u8::from(!matches!(c, b'.' | b' '))))
}

/// `tf replay to-fm2`.
pub fn write(rom: &RomInfo, file: &Path, out: &Path) -> Result<()> {
    let bytes = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
    let run = Run::read(bytes, rom.payload_sha1).with_context(|| format!("{} can't be an .fm2", file.display()))?;
    crate::formats::write_atomic(out, run.to_fm2().as_bytes())?;
    println!("{}: {} frames, {} resets", out.display(), run.pads.len(), run.resets.len());
    Ok(())
}

/// `tf replay from-fm2`: a `TFREPLAY`, or a `TFMOVIE` when `out` ends in `.tfmovie`.
pub fn read(rom: &RomInfo, file: &Path, out: &Path) -> Result<()> {
    let text = std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
    let run = Run::from_fm2(&text).with_context(|| format!("reading {}", file.display()))?;
    let name = file.file_name().context("a movie file")?.to_string_lossy();
    let source = json!({"fm2": name});
    let bytes = if out.extension().is_some_and(|e| e == "tfmovie") {
        ensure!(run.resets.is_empty(), "{name} presses RESET, which a TFMOVIE does not record");
        ensure!(run.pads.iter().all(|pads| pads[1] == 0), "{name} presses controller 2, which a TFMOVIE does not record");
        let mut movie = Movie::new(rom.payload_sha1, json!({"name": crate::out_name(out)?, "tags": [], "source": source}));
        movie.inputs = run.pads.iter().map(|pads| pads[0]).collect();
        movie.encode()
    } else {
        run.record(&Rom::from_ines(&rom.bytes)?, json!({"kind": "movie", "movie": source}))
    };
    crate::formats::write_atomic(out, &bytes)?;
    println!("{}: {} frames, {} resets", out.display(), run.pads.len(), run.resets.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run() -> Run {
        Run { pads: vec![[0, 0], [0x08, 0], [0x81, 0x11], [0xFF, 0x42]], resets: vec![0, 3], timing: Some(Timing::V1) }
    }

    #[test]
    fn a_run_reads_back_from_its_fm2() {
        let text = run().to_fm2();
        let lines: Vec<&str> = text.lines().filter(|l| l.starts_with('|')).collect();
        assert_eq!(lines, ["|1|........|........||", "|0|....T...|........||", "|0|R......A|...U...A||", "|1|RLDUTSBA|.L....B.||"]);
        assert_eq!(Run::from_fm2(&text).unwrap(), run());
    }

    /// FCEUX's own first line (power on), ports left empty and CRLF line ends.
    #[test]
    fn fceux_habits_are_read() {
        let text = format!("version 3\r\nromChecksum {ROM_CHECKSUM}\r\n|2|........|||\r\n|0|.L.....A|||\r\n");
        assert_eq!(Run::from_fm2(&text).unwrap(), Run { pads: vec![[0, 0], [0x41, 0]], ..Run::default() });
    }

    #[test]
    fn what_this_console_cannot_play_is_refused() {
        let movie = |header: &str, input: &str| format!("version 3\nromChecksum {ROM_CHECKSUM}\n{header}\n|0|........|........||\n{input}\n");
        for (header, input, why) in [
            ("savestate base64:AA==", "", "starts from a savestate"),
            ("saveram base64:AA==", "", "starts from a saveram"),
            ("palFlag 1", "", "line 3: palFlag 1"),
            ("fourscore 1", "", "line 3: fourscore 1"),
            ("binary 1", "", "line 3: binary 1"),
            ("romChecksum base64:AAAA", "", "for the ROM base64:AAAA"),
            ("", "|2|........|........||", "command 2 at frame 1"),
            ("", "|4|........|........||", "command 4 at frame 1"),
            ("", "|0|.......|........||", "not a controller's eight buttons"),
            ("", "|0|........|........|1|", "a third port"),
        ] {
            let error = format!("{:#}", Run::from_fm2(&movie(header, input)).unwrap_err());
            assert!(error.contains(why), "{header} {input}: {error}");
        }
        assert!(format!("{:#}", Run::from_fm2("version 3\n").unwrap_err()).contains("(none named)"));
    }

    #[test]
    fn a_movie_with_a_base_or_pokes_does_not_cross() {
        let mut movie = Movie::new([0; 20], json!({"name": "m"}));
        movie.inputs = vec![1, 2];
        assert_eq!(Run::of_movie(&movie).unwrap().pads, [[1, 0], [2, 0]]);
        movie.push_poke(0x10, 1).unwrap();
        assert!(format!("{:#}", Run::of_movie(&movie).unwrap_err()).contains("1 memory edits"));
        movie.pokes.clear();
        movie.meta["base"] = json!("power_on_to_start");
        assert!(format!("{:#}", Run::of_movie(&movie).unwrap_err()).contains("power on"));
    }
}
