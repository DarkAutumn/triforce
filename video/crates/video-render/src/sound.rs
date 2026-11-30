//! A replay's game sound for a video (`video/DESIGN.md` "Scenes"): what the game sounded on the frames a render
//! keeps (its [`Timeline`]: frames left out leave their sound out with them), [`SAMPLES_PER_FRAME`] a frame, the
//! parts a [`Mix`] keeps (the songs, the effects, the low-hearts beep; `zcore::tracks`, the game's own sound drivers
//! run beside the machine).

use crate::visits::Timeline;
use anyhow::{Context, bail};
use replay::{Player, Replay};
use std::path::Path;
use std::sync::Arc;
use zcore::Rom;
use zcore::tracks::Mix;

/// Samples a video frame: 48 kHz at the video's 60 frames a second.
pub const SAMPLES_PER_FRAME: usize = 800;
/// CPU cycles an NES frame takes on average (29,780 and 29,781 by turns with the picture on).
const FRAME_CYCLES: f64 = 29_780.5;

/// What the sound is made by: this code and the game's sound drivers' (a change to either makes it again).
const SOURCES: [&str; 3] = [include_str!("sound.rs"), zcore::sound::SOURCE, zcore::tracks::SOURCE];

/// The game's sound on the replay frames `frames` shows (the file's `bytes`), `mix`'s parts of it: mono, 16-bit,
/// [`SAMPLES_PER_FRAME`] a kept frame on average. The game's 60.0988 frames a second are played at the video's 60
/// (0.16% slower, unheard), so frame t's sound starts at sample `t * SAMPLES_PER_FRAME`, within a sample.
pub fn read(rom: Arc<Rom>, bytes: Vec<u8>, frames: &Timeline, mix: Mix) -> anyhow::Result<Vec<i16>> {
    let frames = frames.frames();
    let Some(&first) = frames.first() else { return Ok(Vec::new()) };
    let replay = Replay::parse(bytes).context("read the replay")?;
    let mut player = Player::open(rom, replay, &|name| {
        Err(std::io::Error::other(format!("the replay starts from state file {name}, which videos do not read")))
    })
    .context("play the replay")?;
    // Silent to the first frame kept; the sound starts from what the game last wrote (`Synth::resume`).
    while player.frame() < first {
        if !player.step(false)? {
            bail!("the replay ends at frame {}, before {first}", player.frame());
        }
    }
    player.set_mix(mix);
    player.set_sound(Some(SAMPLES_PER_FRAME as f64 * zcore::sound::CPU_HZ / FRAME_CYCLES));
    let mut out = Vec::with_capacity(frames.len() * SAMPLES_PER_FRAME);
    let mut kept = frames.iter().copied().peekable();
    while let Some(&next) = kept.peek() {
        let at = player.frame();
        if !player.step(false)? {
            break;
        }
        let audio = player.audio();
        if at == next {
            out.extend(audio.iter().map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16));
            kept.next();
        }
        audio.clear();
    }
    Ok(out)
}

/// [`read`], kept under `dir` as `<replay SHA-1>/sound-<key>.pcm` (raw 16-bit little-endian; made the first time,
/// read back after). `key`: a hash of this code, the ROM's program, the frames and the mix.
pub fn kept(rom: Arc<Rom>, bytes: Vec<u8>, frames: &Timeline, mix: Mix, dir: &Path) -> anyhow::Result<Vec<i16>> {
    let sha1 = sha1_smol::Sha1::from(&bytes).digest().to_string();
    let mut key = sha1_smol::Sha1::from(SOURCES.concat());
    key.update(rom.prg());
    for f in frames.frames() {
        key.update(&f.to_le_bytes());
    }
    key.update(&[u8::from(mix.music), u8::from(mix.effects), u8::from(mix.beep)]);
    let path = dir.join(&sha1).join(format!("sound-{}.pcm", key.digest()));
    if let Ok(raw) = std::fs::read(&path) {
        let (samples, rest) = raw.as_chunks::<2>();
        if rest.is_empty() {
            return Ok(samples.iter().map(|b| i16::from_le_bytes(*b)).collect());
        }
    }
    let made = read(rom, bytes, frames, mix)?;
    std::fs::create_dir_all(path.parent().context("a folder")?)?;
    let tmp = path.with_extension(format!("pcm.{}.tmp", std::process::id()));
    std::fs::write(&tmp, made.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>())?;
    std::fs::rename(&tmp, &path)?;
    Ok(made)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visits::MENUING;

    fn run() -> Option<(Arc<Rom>, Vec<u8>)> {
        let rom = Rom::from_ines(&test_rom::bytes()?).unwrap();
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../replays/2.0.1.2_d3first_single-run_single-network_136843f.tfreplay");
        Some((rom, std::fs::read(path).unwrap()))
    }

    fn loudness(samples: &[i16]) -> f64 {
        (samples.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / samples.len().max(1) as f64).sqrt()
    }

    /// The run's start (ox77 and its cave: the sword's fanfare) and the overworld after it (its song playing): 800
    /// samples a frame kept; the effects alone are not silent, and much quieter than the song with them; a frame
    /// left out leaves its 800 out.
    #[test]
    fn a_render_hears_the_frames_it_keeps() {
        let Some((rom, bytes)) = run() else { return };
        let hear = |frames: &Timeline, mix| read(Arc::clone(&rom), bytes.clone(), frames, mix).unwrap();
        let effects = Mix { music: false, effects: true, beep: false };
        let all = hear(&Timeline::every(4073, 4673), Mix::ALL);
        assert!(all.len().abs_diff(600 * SAMPLES_PER_FRAME) <= 2, "{} samples", all.len());
        assert!(loudness(&hear(&Timeline::every(4073, 4673), effects)) > 1.0, "the sword's fanfare is heard");
        let window = Timeline::every(4800, 5400);
        let (song, quiet) = (hear(&window, Mix::ALL), hear(&window, effects));
        assert!(loudness(&quiet) < loudness(&song) * 0.5, "{} against {}", loudness(&quiet), loudness(&song));
        let mut flags = vec![0; 4673];
        flags[4200..4300].iter_mut().for_each(|f| *f = MENUING);
        let cut = hear(&Timeline::new(&flags, 4073, MENUING), Mix::ALL);
        assert!(cut.len().abs_diff(500 * SAMPLES_PER_FRAME) <= 2, "{} samples", cut.len());
        assert_eq!(cut[..120 * SAMPLES_PER_FRAME], all[..120 * SAMPLES_PER_FRAME], "the same up to the cut");
    }
}
