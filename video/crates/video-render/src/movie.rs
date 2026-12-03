//! A scene written as a movie (`video/DESIGN.md` "Scenes", `video/render.py`): its frames rendered a chunk at a time
//! by lanes and handed on in order to an encoder that writes them to disk as they come, so a scene of any length
//! needs only the chunks in flight in memory.
//!
//! A lane is one set of stages a worker thread draws with. Workers take chunks in increasing order, so a lane asks
//! its stages for frames forward only: a stage holding a replay played on the emulator (`Stage::in_order`) skips
//! the frames other lanes draw by stepping through them undrawn, and a scene showing one is given a lane each
//! (the scene built again). The encoder is ffmpeg as a child process fed raw frames: NVENC on the GPU where it
//! works, else x264.

use crate::camera::{Camera, default_threads};
use crate::screen::{self, View};
use crate::stage::Stage;
use anyhow::{Context, anyhow, bail};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

/// Frames a piece of work: a lane renders this many, then takes the next piece.
pub const CHUNK: usize = 32;

/// One camera on the screen at one frame: its stage by index into a lane's stages (`screen::View` with the stage
/// named, so that each lane draws it with its own).
#[derive(Clone, Copy, Debug)]
pub struct Placed {
    pub stage: usize,
    pub camera: Camera,
    pub t: u64,
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

/// What the workers and the writer share.
struct Shared {
    next_claim: usize,
    next_write: usize,
    done: BTreeMap<usize, Vec<u8>>,
    free: Vec<Vec<u8>>,
    failed: Option<anyhow::Error>,
    most_held: usize,
}

fn lock(shared: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Longest the writer waits for the next chunk before it calls `idle` (which may stop the render: Ctrl-C).
const IDLE: std::time::Duration = std::time::Duration::from_millis(200);

/// Render `frames` and hand them to `sink` in order, a chunk at a time (RGB8, `width * height * 3` bytes a frame).
/// One worker thread a lane; at most `ahead` chunks are claimed and not yet written. `idle` is called whenever no
/// chunk has come for a while (a lane seeking far into a replay); an error from it or from `sink`, or one a lane
/// meets (a panic too), stops the render and is returned. The most chunks held at once.
pub fn render(
    width: u32,
    height: u32,
    frames: &[Vec<Placed>],
    lanes: &[Vec<Arc<Stage>>],
    ahead: usize,
    sink: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
    idle: &mut dyn FnMut() -> anyhow::Result<()>,
) -> anyhow::Result<usize> {
    if lanes.is_empty() {
        bail!("a movie needs a lane");
    }
    if width == 0 || height == 0 {
        bail!("a movie needs a size, not {width} x {height}");
    }
    if frames.is_empty() {
        return Ok(0);
    }
    let ahead = ahead.max(1);
    let frame_bytes = width as usize * height as usize * 3;
    let chunks = frames.len().div_ceil(CHUNK);
    let threads = (default_threads() / lanes.len()).max(1);
    let shared = Mutex::new(Shared {
        next_claim: 0,
        next_write: 0,
        done: BTreeMap::new(),
        free: Vec::new(),
        failed: None,
        most_held: 0,
    });
    let changed = Condvar::new();
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        for lane in lanes {
            let (shared, changed, stop) = (&shared, &changed, &stop);
            scope.spawn(move || {
                loop {
                    let mut s = lock(shared);
                    while !stop.load(Ordering::Relaxed) && s.next_claim < chunks && s.next_claim >= s.next_write + ahead
                    {
                        s = changed.wait(s).unwrap_or_else(PoisonError::into_inner);
                    }
                    if stop.load(Ordering::Relaxed) || s.next_claim >= chunks {
                        return;
                    }
                    let c = s.next_claim;
                    s.next_claim += 1;
                    s.most_held = s.most_held.max(s.next_claim - s.next_write);
                    let mut buffer = s.free.pop().unwrap_or_default();
                    drop(s);
                    let (first, last) = (c * CHUNK, ((c + 1) * CHUNK).min(frames.len()));
                    buffer.resize((last - first) * frame_bytes, 0);
                    let size = (width, height, threads);
                    let chunk = &frames[first..last];
                    let drawn = caught("a lane", || draw_chunk(chunk, first, lane, size, stop, &mut buffer));
                    let mut s = lock(shared);
                    match drawn {
                        Err(e) => {
                            s.failed.get_or_insert(e);
                            stop.store(true, Ordering::Relaxed);
                            changed.notify_all();
                            return;
                        }
                        Ok(()) if stop.load(Ordering::Relaxed) => return,
                        Ok(()) => {
                            s.done.insert(c, buffer);
                            changed.notify_all();
                        }
                    }
                }
            });
        }
        // The writer: each chunk in order, as soon as it is drawn.
        loop {
            let next = {
                let mut s = lock(&shared);
                loop {
                    if s.failed.is_some() || s.next_write >= chunks {
                        break None;
                    }
                    let next = s.next_write;
                    if let Some(buffer) = s.done.remove(&next) {
                        break Some(Some(buffer));
                    }
                    let (guard, waited) = changed.wait_timeout(s, IDLE).unwrap_or_else(PoisonError::into_inner);
                    s = guard;
                    if waited.timed_out() {
                        break Some(None);
                    }
                }
            };
            let written = match next {
                None => break,
                Some(None) => caught("waiting for the frames", || idle()),
                Some(Some(buffer)) => caught("writing the movie", || sink(&buffer)).map(|()| {
                    let mut s = lock(&shared);
                    s.free.push(buffer);
                    s.next_write += 1;
                    changed.notify_all();
                }),
            };
            if let Err(e) = written {
                lock(&shared).failed.get_or_insert(e);
                break;
            }
        }
        // Workers waiting to claim leave (the flag set under the lock: none can miss it).
        let _s = lock(&shared);
        stop.store(true, Ordering::Relaxed);
        changed.notify_all();
    });
    let s = shared.into_inner().unwrap_or_else(PoisonError::into_inner);
    match s.failed {
        Some(e) => Err(e),
        None => Ok(s.most_held),
    }
}

/// `f`'s result, a panic in it an error naming `what` (a panic must not leave the others waiting for its work).
fn caught(what: &str, f: impl FnOnce() -> anyhow::Result<()>) -> anyhow::Result<()> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|panic| {
        let message = panic
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "?".to_owned());
        Err(anyhow!("{what} panicked: {message}"))
    })
}

/// Draw `frames` (the first of them movie frame `first`) with `lane`'s stages into `out`, a frame after another
/// (`size`: the screen's width, height and the threads a picture is drawn on); stopping, unfinished, when `stop` is
/// set.
fn draw_chunk(
    frames: &[Vec<Placed>],
    first: usize,
    lane: &[Arc<Stage>],
    (width, height, threads): (u32, u32, usize),
    stop: &AtomicBool,
    out: &mut [u8],
) -> anyhow::Result<()> {
    let frame_bytes = width as usize * height as usize * 3;
    for (f, (placed, bytes)) in (first..).zip(frames.iter().zip(out.chunks_mut(frame_bytes))) {
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        let views = placed
            .iter()
            .map(|p| {
                let stage = lane
                    .get(p.stage)
                    .ok_or_else(|| anyhow!("frame {f} shows stage {}, the lane has {}", p.stage, lane.len()))?;
                Ok(View { stage: Arc::clone(stage), camera: p.camera, t: p.t, x: p.x, y: p.y, z: p.z })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        screen::frame(width, height, &views, bytes, threads)?;
    }
    Ok(())
}

/// The video codec a movie is encoded with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    /// H.264 on the GPU (NVIDIA's NVENC).
    Nvenc,
    /// H.264 on the CPU.
    X264,
}

impl Codec {
    /// ffmpeg's name of it: `h264_nvenc`, `libx264`.
    pub fn name(self) -> &'static str {
        match self {
            Codec::Nvenc => "h264_nvenc",
            Codec::X264 => "libx264",
        }
    }
}

/// How a movie is encoded: `quality` is NVENC's `-cq` or x264's `-crf` (lower is better; 16 is near lossless).
#[derive(Clone, Copy, Debug)]
pub struct Encoding {
    pub codec: Codec,
    pub quality: u8,
}

/// The colour conversion: an odd size padded to even, full-range RGB to limited-range BT.709 4:2:0.
const PICTURE_FILTER: &str = "pad=ceil(iw/2)*2:ceil(ih/2)*2,\
    scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p";

/// A movie being written: an ffmpeg child fed raw RGB frames, 60 a second, into a hidden part file beside `path`
/// that becomes `path` when it is finished (dropped unfinished, the part file is removed and `path` is untouched).
pub struct Encoder {
    child: Child,
    stdin: Option<ChildStdin>,
    stderr: Option<std::thread::JoinHandle<String>>,
    path: PathBuf,
    part: PathBuf,
    finished: bool,
}

impl Encoder {
    /// Whether this machine's ffmpeg encodes with NVENC (asked once a process).
    pub fn nvenc_works() -> bool {
        static WORKS: OnceLock<bool> = OnceLock::new();
        *WORKS.get_or_init(|| {
            Command::new("ffmpeg")
                .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
                .args(["color=black:s=256x144:r=60:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        })
    }

    /// Start a `width` x `height` movie at `path` (MP4, H.264 by `encoding`), with `sound` (any file ffmpeg reads)
    /// as its AAC track.
    pub fn start(
        path: &Path,
        width: u32,
        height: u32,
        sound: Option<&Path>,
        encoding: Encoding,
    ) -> anyhow::Result<Encoder> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("make {}", dir.display()))?;
        }
        let stem = path.file_stem().context("a movie's path names a file")?.to_string_lossy();
        let part = path.with_file_name(format!(".{stem}.part.mp4"));
        let mut command = Command::new("ffmpeg");
        command
            .args(["-hide_banner", "-loglevel", "error", "-y"])
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{width}x{height}"), "-r", "60"])
            .args(["-i", "pipe:0"]);
        if let Some(sound) = sound {
            command.arg("-i").arg(sound);
        }
        command.args(["-map", "0:v:0"]);
        if sound.is_some() {
            command.args(["-map", "1:a:0"]);
        }
        command.args(["-vf", PICTURE_FILTER]);
        let quality = encoding.quality.to_string();
        match encoding.codec {
            Codec::Nvenc => command.args(["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq"])
                .args([quality.as_str(), "-b:v", "0", "-bf", "2"]),
            Codec::X264 => command.args(["-c:v", "libx264", "-preset", "medium", "-crf", quality.as_str()]),
        };
        command.args(["-g", "60", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"])
            .args(["-color_range", "tv"]);
        if sound.is_some() {
            command.args(["-c:a", "aac", "-b:a", "256k"]);
        }
        command.args(["-movflags", "+faststart", "-f", "mp4"]).arg(&part);
        // A process group of its own: a terminal's Ctrl-C reaches the render alone, which stops ffmpeg (`Drop`).
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| anyhow!("ffmpeg could not be started ({e}); it must be on the PATH"))?;
        let stdin = child.stdin.take();
        let mut said = child.stderr.take().context("ffmpeg's error output")?;
        let stderr = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = said.read_to_string(&mut text);
            text
        });
        Ok(Encoder { child, stdin, stderr: Some(stderr), path: path.to_owned(), part, finished: false })
    }

    /// Whole frames (`width * height * 3` bytes each), in order.
    pub fn write(&mut self, rgb: &[u8]) -> anyhow::Result<()> {
        let stdin = self.stdin.as_mut().context("the movie is finished")?;
        if let Err(e) = stdin.write_all(rgb) {
            drop(self.stdin.take());
            let _ = self.child.wait();
            let said = self.said();
            let why = if said.is_empty() { e.to_string() } else { said };
            bail!("ffmpeg stopped while writing {}: {why}", self.part.display());
        }
        Ok(())
    }

    /// Ends the movie: the file is at `path` when this returns.
    pub fn finish(mut self) -> anyhow::Result<()> {
        drop(self.stdin.take());
        let status = self.child.wait().context("wait for ffmpeg")?;
        let said = self.said();
        if !status.success() {
            bail!("ffmpeg failed writing {}: {said}", self.part.display());
        }
        std::fs::rename(&self.part, &self.path)
            .with_context(|| format!("move {} to {}", self.part.display(), self.path.display()))?;
        self.finished = true;
        Ok(())
    }

    /// What ffmpeg said on its error output (once it has ended).
    fn said(&mut self) -> String {
        self.stderr.take().and_then(|h| h.join().ok()).unwrap_or_default().trim().to_owned()
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        if !self.finished {
            drop(self.stdin.take());
            let _ = self.child.kill();
            let _ = self.child.wait();
            let _ = std::fs::remove_file(&self.part);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Image;
    use crate::canvas::{Canvas, Content, Item, Live, LiveFrame};

    /// A stage of a picture whose colours vary pixel by pixel.
    fn varied(w: u32, h: u32) -> Arc<Stage> {
        let mut image = Image::new(w, h);
        for (i, px) in image.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = (i as u32).wrapping_mul(2654435761);
            *px = [v as u8, (v >> 8) as u8, (v >> 16) as u8, 255];
        }
        Arc::new(Stage::of_image(image, Vec::new()))
    }

    /// Frame `f` of a 24 x 12 screen: one camera moving 0.37 a frame over stage 0.
    fn moving(n: usize) -> Vec<Vec<Placed>> {
        (0..n)
            .map(|f| {
                let camera = Camera { x: f as f64 * 0.37, y: 1.5, zoom: 1.25, width: 24, height: 12 };
                vec![Placed { stage: 0, camera, t: f as u64, x: 0, y: 0, z: 0 }]
            })
            .collect()
    }

    #[test]
    fn chunks_come_out_in_order_and_whole() {
        let stage = varied(80, 30);
        let frames = moving(100);
        let mut got = Vec::new();
        let mut calls = Vec::new();
        let lanes = vec![vec![Arc::clone(&stage)]; 3];
        render(24, 12, &frames, &lanes, 4, &mut |chunk| {
            calls.push(chunk.len() / (24 * 12 * 3));
            got.extend_from_slice(chunk);
            Ok(())
        }, &mut || Ok(()))
        .unwrap();
        assert_eq!(calls, [32, 32, 32, 4]);
        let views: Vec<Vec<View>> = frames
            .iter()
            .map(|f| {
                let view = |p: &Placed| View { stage: Arc::clone(&stage), camera: p.camera, t: p.t, x: 0, y: 0, z: 0 };
                f.iter().map(view).collect()
            })
            .collect();
        let mut want = vec![0; 100 * 24 * 12 * 3];
        screen::render(24, 12, &views, &mut want).unwrap();
        assert!(got == want, "the movie's frames are the screen's");
    }

    /// A live render that must be asked for its frames in order: its pixel's red is the frame.
    #[derive(Debug, Default)]
    struct Clock {
        last: Mutex<Option<u64>>,
    }

    impl Live for Clock {
        fn size(&self) -> (u32, u32) {
            (1, 1)
        }

        fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
            let mut last = self.last.lock().unwrap();
            if let Some(l) = *last
                && t < l
            {
                bail!("asked for frame {t} after {l}");
            }
            *last = Some(t);
            let mut image = Image::new(1, 1);
            image.rgba.copy_from_slice(&[t as u8, 0, 0, 255]);
            Ok(Some(LiveFrame { image: Arc::new(image), x: 0, y: 0 }))
        }
    }

    #[test]
    fn a_lane_asks_its_stage_forward_only() {
        let clock = || {
            let mut canvas = Canvas::new(1, 1);
            let live = Arc::new(Clock::default());
            canvas.add(Item::new("clock", Content::Live { key: "clock".into(), live }, 0, 0)).unwrap();
            let stage = Stage::new(&canvas).unwrap();
            assert!(stage.in_order);
            vec![Arc::new(stage)]
        };
        let lanes = vec![clock(), clock(), clock()];
        let frames: Vec<Vec<Placed>> = (0..200u64)
            .map(|t| {
                let camera = Camera { x: 0.0, y: 0.0, zoom: 1.0, width: 1, height: 1 };
                vec![Placed { stage: 0, camera, t, x: 0, y: 0, z: 0 }]
            })
            .collect();
        let mut got = Vec::new();
        render(1, 1, &frames, &lanes, 4, &mut |chunk| {
            got.extend_from_slice(chunk);
            Ok(())
        }, &mut || Ok(()))
        .unwrap();
        let reds: Vec<u8> = got.as_chunks::<3>().0.iter().map(|p| p[0]).collect();
        assert_eq!(reds, (0..200u64).map(|t| t as u8).collect::<Vec<_>>());
    }

    #[test]
    fn no_more_than_ahead_chunks_are_held() {
        let stage = varied(20, 20);
        let frames = moving(320);
        let lanes = vec![vec![Arc::clone(&stage)]; 2];
        let held = render(24, 12, &frames, &lanes, 3, &mut |_| {
            std::thread::sleep(std::time::Duration::from_millis(5));
            Ok(())
        }, &mut || Ok(()))
        .unwrap();
        assert!((1..=3).contains(&held), "{held} chunks held at once");
    }

    #[test]
    fn a_failing_sink_stops_the_render() {
        let stage = varied(20, 20);
        let lanes = vec![vec![stage]; 3];
        let mut calls = 0;
        let failed = render(24, 12, &moving(400), &lanes, 4, &mut |_| {
            calls += 1;
            if calls == 2 { bail!("no more") } else { Ok(()) }
        }, &mut || Ok(()));
        assert_eq!(failed.unwrap_err().to_string(), "no more");
        assert_eq!(calls, 2);
    }

    #[test]
    fn a_stage_the_lane_lacks_is_an_error() {
        let lanes = vec![vec![varied(4, 4)]];
        let mut frames = moving(3);
        frames[2][0].stage = 1;
        let err = render(24, 12, &frames, &lanes, 2, &mut |_| Ok(()), &mut || Ok(())).unwrap_err();
        assert_eq!(err.to_string(), "frame 2 shows stage 1, the lane has 1");
    }

    /// A live render that panics at frame 40, or sleeps on frame 0.
    #[derive(Debug)]
    struct Trouble {
        sleep_first: bool,
    }

    impl Live for Trouble {
        fn size(&self) -> (u32, u32) {
            (1, 1)
        }

        fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
            if self.sleep_first && t == 0 {
                std::thread::sleep(std::time::Duration::from_millis(700));
            }
            assert!(self.sleep_first || t != 40, "frame 40 breaks");
            Ok(None)
        }

        fn in_order(&self) -> bool {
            false
        }
    }

    fn trouble(sleep_first: bool) -> Vec<Vec<Arc<Stage>>> {
        let mut canvas = Canvas::new(1, 1);
        let live = Arc::new(Trouble { sleep_first });
        canvas.add(Item::new("trouble", Content::Live { key: "trouble".into(), live }, 0, 0)).unwrap();
        vec![vec![Arc::new(Stage::new(&canvas).unwrap())]; 2]
    }

    fn one_pixel(n: u64) -> Vec<Vec<Placed>> {
        let camera = Camera { x: 0.0, y: 0.0, zoom: 1.0, width: 1, height: 1 };
        (0..n).map(|t| vec![Placed { stage: 0, camera, t, x: 0, y: 0, z: 0 }]).collect()
    }

    /// A panic in a lane or in the sink is an error the render returns, not a wait for work that never comes.
    #[test]
    fn a_panic_ends_the_render_with_an_error() {
        let err = render(1, 1, &one_pixel(200), &trouble(false), 3, &mut |_| Ok(()), &mut || Ok(())).unwrap_err();
        assert_eq!(err.to_string(), "a lane panicked: frame 40 breaks");
        let mut calls = 0;
        let mut sink = |_: &[u8]| {
            calls += 1;
            assert!(calls < 2, "the second chunk breaks");
            Ok(())
        };
        let lanes = vec![vec![varied(4, 4)]; 2];
        let err = render(24, 12, &moving(200), &lanes, 3, &mut sink, &mut || Ok(())).unwrap_err();
        assert_eq!(err.to_string(), "writing the movie panicked: the second chunk breaks");
    }

    /// While no chunk comes the writer calls `idle` now and then; its error stops the render (Ctrl-C).
    #[test]
    fn idle_is_asked_while_a_lane_is_slow_and_may_stop_it() {
        let mut idled = 0;
        render(1, 1, &one_pixel(10), &trouble(true), 2, &mut |_| Ok(()), &mut || {
            idled += 1;
            Ok(())
        })
        .unwrap();
        assert!(idled >= 2, "idle asked {idled} times in 0.7 s");
        let err = render(1, 1, &one_pixel(10), &trouble(true), 2, &mut |_| Ok(()), &mut || bail!("interrupted"));
        assert_eq!(err.unwrap_err().to_string(), "interrupted");
    }

    fn ffmpeg_here() -> bool {
        let ran = Command::new("ffmpeg").arg("-version").stdout(Stdio::null()).stderr(Stdio::null()).status();
        ran.is_ok_and(|s| s.success())
    }

    fn probe(path: &Path, stream: &str, entries: &str) -> Vec<String> {
        let out = Command::new("ffprobe")
            .args(["-v", "error", "-count_frames", "-select_streams", stream, "-show_entries", entries])
            .args(["-of", "default=nw=1"])
            .arg(path)
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).lines().map(str::to_owned).collect()
    }

    #[test]
    fn a_movie_has_its_frames_and_sound() {
        if !ffmpeg_here() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let sound = dir.path().join("s.wav");
        let made = Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.75", "-ar", "48000", "-ac", "2"])
            .arg(&sound)
            .status()
            .unwrap();
        assert!(made.success());
        let out = dir.path().join("out.mp4");
        let mut encoder =
            Encoder::start(&out, 63, 35, Some(&sound), Encoding { codec: Codec::X264, quality: 16 }).unwrap();
        let frame: Vec<u8> = (0..63 * 35).flat_map(|_| [200, 60, 30]).collect();
        encoder.write(&frame.repeat(20)).unwrap();
        encoder.write(&frame.repeat(25)).unwrap();
        encoder.finish().unwrap();
        let video = probe(&out, "v:0", "stream=width,height,nb_read_frames");
        for want in ["width=64", "height=36", "nb_read_frames=45"] {
            assert!(video.iter().any(|l| l == want), "{want} in {video:?}");
        }
        assert!(probe(&out, "a:0", "stream=codec_name").iter().any(|l| l == "codec_name=aac"));
        assert!(!dir.path().join(".out.part.mp4").exists());
        // Dropped unfinished: no part file, the finished movie untouched.
        let before = std::fs::read(&out).unwrap();
        let mut dropped = Encoder::start(&out, 63, 35, None, Encoding { codec: Codec::X264, quality: 16 }).unwrap();
        dropped.write(&frame).unwrap();
        drop(dropped);
        assert!(!dir.path().join(".out.part.mp4").exists());
        assert!(std::fs::read(&out).unwrap() == before);
    }
}
