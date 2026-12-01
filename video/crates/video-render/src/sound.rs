//! A replay's game sound for a video (`video/DESIGN.md` "Scenes"): what the game sounded on the frames a render
//! keeps (its [`Timeline`]: frames left out leave their sound out with them), [`SAMPLES_PER_FRAME`] a frame, the
//! parts a [`Mix`] keeps (the songs, the effects, the low-hearts beep; `zcore::tracks`, the game's own sound drivers
//! run beside the machine), one mix for the whole or one a frame (a scene turning parts off for a while).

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

/// The game's sound on the replay frames `frames` shows (the file's `bytes`), `mixes`' parts of it (one for the whole,
/// else one a frame: frame i's part of the sound is `mixes[i]`'s, switched seamlessly): mono, 16-bit,
/// [`SAMPLES_PER_FRAME`] a kept frame on average. The game's 60.0988 frames a second are played at the video's 60
/// (0.16% slower, unheard), so frame t's sound starts at sample `t * SAMPLES_PER_FRAME`, within a sample. A frame shown
/// several times in a row (slow motion) has its sound stretched over all of them, lower (as a tape played slower).
pub fn read(rom: Arc<Rom>, bytes: Vec<u8>, frames: &Timeline, mixes: &[Mix]) -> anyhow::Result<Vec<i16>> {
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
    anyhow::ensure!(
        mixes.len() == 1 || mixes.len() == frames.len(),
        "{} mixes for {} frames: one for the whole, or one a frame",
        mixes.len(),
        frames.len()
    );
    // Both tracks made all the time where the parts switch, so a switch is heard at once and seamlessly.
    player.set_split(false, mixes.windows(2).any(|w| w[0] != w[1]));
    player.set_mix(mixes[0]);
    player.set_sound(Some(SAMPLES_PER_FRAME as f64 * zcore::sound::CPU_HZ / FRAME_CYCLES));
    let mut out = Vec::with_capacity(frames.len() * SAMPLES_PER_FRAME);
    let sample = |s: f32| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    let mut i = 0;
    while let Some(&next) = frames.get(i) {
        let at = player.frame();
        if at == next && mixes.len() > 1 && player.mix() != mixes[i] {
            player.set_mix(mixes[i]);
        }
        if !player.step(false)? {
            break;
        }
        let audio = player.audio();
        if at == next {
            let times = frames[i..].iter().take_while(|&&f| f == next).count();
            if times == 1 {
                out.extend(audio.iter().map(|&s| sample(s)));
            } else {
                out.extend(stretched(audio, times).map(sample));
            }
            i += times;
        }
        audio.clear();
    }
    Ok(out)
}

/// `audio` stretched to `times` its length, each new sample between the two it falls between.
fn stretched(audio: &[f32], times: usize) -> impl Iterator<Item = f32> + '_ {
    let last = audio.len().saturating_sub(1);
    (0..audio.len() * times).map(move |j| {
        let x = j as f32 / times as f32;
        let (k, t) = (x as usize, x.fract());
        audio[k] + (audio[(k + 1).min(last)] - audio[k]) * t
    })
}

/// [`read`], kept under `dir` as `<replay SHA-1>/sound-<key>.pcm` (raw 16-bit little-endian; made the first time,
/// read back after). `key`: a hash of this code, the ROM's program, the frames and the mixes.
pub fn kept(rom: Arc<Rom>, bytes: Vec<u8>, frames: &Timeline, mixes: &[Mix], dir: &Path) -> anyhow::Result<Vec<i16>> {
    let sha1 = sha1_smol::Sha1::from(&bytes).digest().to_string();
    let mut key = sha1_smol::Sha1::from(SOURCES.concat());
    key.update(rom.prg());
    for f in frames.frames() {
        key.update(&f.to_le_bytes());
    }
    for mix in mixes {
        key.update(&[u8::from(mix.music), u8::from(mix.effects), u8::from(mix.beep)]);
    }
    let path = dir.join(&sha1).join(format!("sound-{}.pcm", key.digest()));
    if let Ok(raw) = std::fs::read(&path) {
        let (samples, rest) = raw.as_chunks::<2>();
        if rest.is_empty() {
            return Ok(samples.iter().map(|b| i16::from_le_bytes(*b)).collect());
        }
    }
    let made = read(rom, bytes, frames, mixes)?;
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
        let hear = |frames: &Timeline, mix| read(Arc::clone(&rom), bytes.clone(), frames, &[mix]).unwrap();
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

    /// The overworld's song with the music off for 200 of its 600 frames: as loud as the song before and after,
    /// quiet in between, and 800 samples a frame all the same.
    #[test]
    fn a_mix_a_frame_turns_parts_off_for_a_while() {
        let Some((rom, bytes)) = run() else { return };
        let effects = Mix { music: false, effects: true, beep: false };
        let mixes: Vec<Mix> = (0..600).map(|i| if (200..400).contains(&i) { effects } else { Mix::ALL }).collect();
        let heard = read(rom, bytes, &Timeline::every(4800, 5400), &mixes).unwrap();
        assert!(heard.len().abs_diff(600 * SAMPLES_PER_FRAME) <= 2, "{} samples", heard.len());
        let part = |from: usize, to: usize| loudness(&heard[from * SAMPLES_PER_FRAME..to * SAMPLES_PER_FRAME]);
        let (before, off, after) = (part(20, 200), part(210, 400), part(410, 590));
        assert!(off < before * 0.5 && off < after * 0.5, "{before} {off} {after}");
    }

    /// Slow motion: the song's frames each shown twice give twice the samples, the frames after it heard as before.
    #[test]
    fn a_frame_shown_twice_is_heard_twice_as_long() {
        let Some((rom, bytes)) = run() else { return };
        let plain = Timeline::every(4800, 5100);
        let slow: Vec<u32> = (4800..4900).flat_map(|f| [f, f]).chain(4900..5100).collect();
        let heard = |t: &Timeline| read(Arc::clone(&rom), bytes.clone(), t, &[Mix::ALL]).unwrap();
        let (plain, slow) = (heard(&plain), heard(&Timeline::of_frames(slow)));
        assert!(slow.len().abs_diff(400 * SAMPLES_PER_FRAME) <= 2, "{} samples", slow.len());
        let tail = 200 * SAMPLES_PER_FRAME;
        assert_eq!(slow[slow.len() - tail..], plain[plain.len() - tail..], "after the slow stretch, the same");
    }

    #[test]
    fn stretching_fills_between_the_samples() {
        assert_eq!(stretched(&[0.0, 1.0, 2.0], 2).collect::<Vec<_>>(), [0.0, 0.5, 1.0, 1.5, 2.0, 2.0]);
    }
}
