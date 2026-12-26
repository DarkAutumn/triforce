//! `tf`: movie, replay, state-file, zcore self-diff, trace, corpus and benchmark tooling for zcore.
//!
//! The heavy subcommands (`ladder-golden`, `ladder-diff`, `corpus check`, `replay verify` and `replay clip` of a
//! folder or of more than one file, `bench` of movies or recordings, `asmc-record`) run as jobs of the machine's queue
//! (`require_job`):
//! `triforce job run --agent A --task T --subtask S --desc '...' --timeout 40m -- target/release/tf ladder-diff`.

mod asmc;
mod clip;
mod corpus;
mod fm2;
mod mmo;
use movie as formats;
mod replay;
mod rom;
mod script;
mod sound;
mod split_audit;
mod zcore;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use formats::Movie;
use rand::{RngExt, SeedableRng};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "tf", about = "triforce zcore movie, regression and benchmark tools")]
struct Cli {
    /// ROM path (default: $TRIFORCE_ROM, else roms/zelda.nes).
    #[arg(long, global = true)]
    rom: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Create or inspect movies.
    Movie {
        #[command(subcommand)]
        cmd: MovieCmd,
    },
    /// Write all-domain zcore goldens (the regression baseline for `ladder-diff`). A job (`triforce job run`).
    LadderGolden {
        /// Movies to replay (default: every corpus movie).
        movies: Vec<PathBuf>,
        #[arg(short, long)]
        out: PathBuf,
        /// Only the corpus movies tagged `short` (the committed `corpus/golden/` set).
        #[arg(long)]
        short: bool,
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Replay the movie of every golden in DIR on zcore; exit 0 or print each movie's first divergence. A job
    /// (`triforce job run`).
    LadderDiff {
        /// Golden directory (default: the committed corpus/golden).
        dir: Option<PathBuf>,
        /// As `tf replay verify --unseen`.
        #[arg(long)]
        unseen: Option<PathBuf>,
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Print every instruction zcore runs in records FRAME..FRAME+COUNT-1 of a movie (diff two builds' output).
    Trace {
        movie: PathBuf,
        /// 1-based record number of the first traced frame.
        #[arg(long)]
        frame: usize,
        #[arg(long, default_value_t = 1)]
        count: usize,
    },
    /// Corpus manifest and coverage gate.
    Corpus {
        #[command(subcommand)]
        cmd: CorpusCmd,
    },
    /// zcore frames per second on one core, render on and off: random input on the start screen, or with
    /// `--movie`/`--agent` timed windows spread evenly over each corpus movie's whole length (then a job:
    /// `triforce job run`).
    Bench {
        #[arg(long, default_value_t = 20_000)]
        frames: usize,
        /// Corpus movie names to replay instead (e.g. chain-d2-500); repeatable.
        #[arg(long = "movie")]
        movies: Vec<String>,
        /// Replay every corpus movie tagged `agent` (chain runs of the trained models, `tf movie import`).
        #[arg(long)]
        agent: bool,
        /// Replay every `*.tfreplay` recording in this directory (`scripts/record_bench_runs.py`).
        #[arg(long)]
        recordings: Option<PathBuf>,
        /// With movies: timed windows per movie, evenly spaced from its first to its last frame.
        #[arg(long, default_value_t = 10)]
        windows: usize,
        /// With movies: frames per timed window.
        #[arg(long, default_value_t = 500)]
        window_frames: usize,
        /// Window-start states, made by an untimed replay the first time (keyed by the state format and a digest
        /// of the run's origin, inputs and pokes).
        #[arg(long, default_value = "target/bench-cache")]
        cache: PathBuf,
        /// Only this render mode ("on" or "off"); default both.
        #[arg(long)]
        render: Option<String>,
    },
    /// Inspect or check TFREPLAY files (`crates/replay`).
    Replay {
        #[command(subcommand)]
        cmd: ReplayCmd,
    },
    /// Inspect TFZSTATE files (`zcore::state_file`).
    State {
        #[command(subcommand)]
        cmd: StateCmd,
    },
    /// Record real calls of chosen routines (RAM before, the external calls they make, hardware accesses, RAM
    /// after) for the pseudo-C proof (`scripts/asmc/prove.py` writes SPEC and reads OUT). A job.
    AsmcRecord {
        spec: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Audit the split swing's mask and executor on recorded games (docs/split-swing-design.md 2.2-2.3): the
    /// counterfactual at every decision, the merged report, or the splits a replay took. Replays play as a job.
    SplitAudit {
        #[command(subcommand)]
        cmd: split_audit::AuditCmd,
    },
}

#[derive(Subcommand)]
enum StateCmd {
    /// One line a state file: its format version (6: the machine alone; 7: sections beside it), its executor
    /// flags, its sections with their sizes, and the watch it carries (`zelda::watch`, the observation's memory
    /// of the frames before the save; "no watch": play from the file starts unwatched).
    Info {
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
}

#[derive(Subcommand)]
enum MovieCmd {
    /// Record a script on zcore.
    Script {
        script: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Record random holds starting from the end of a base corpus movie.
    Random {
        #[arg(long, default_value = "power_on_to_start")]
        base: String,
        #[arg(long)]
        seed: u64,
        #[arg(long)]
        frames: usize,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Print movie information.
    Info { movie: PathBuf },
    /// Strip a base movie's frames from the front of a power-on movie and mark it `base`.
    Rebase {
        movie: PathBuf,
        #[arg(long, default_value = "power_on_to_start")]
        base: String,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Turn a chain-run recording (a `.tfreplay` that embeds its start state, `scripts/record_bench_runs.py`)
    /// into a corpus movie that starts from a copy of its origin state (`corpus/states/`).
    Import {
        recording: PathBuf,
        /// Output movie (normally `corpus/movies/chain-<segment>-<seed>.tfmovie`).
        #[arg(short, long)]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum ReplayCmd {
    /// Print a replay's header, start, ending and sections.
    Info { file: PathBuf },
    /// Play replays on zcore, comparing the machine with every state they recorded; exit 1 if any fails. A folder
    /// stands for its `*.tfreplay` files; a folder or more than one file is a job (`triforce job run`). The files
    /// play on `--jobs` threads (default: every core), each reported in name order once all have played.
    Verify {
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// With `TRIFORCE_ZCORE_UNITS=check` (every frame on both engines, the whole state): where to write the units
        /// none of these replays came through.
        #[arg(long)]
        unseen: Option<PathBuf>,
        /// Where a replay recorded from a named state file finds it (default: triforce/states).
        #[arg(long)]
        states_dir: Option<PathBuf>,
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// A run from power on as an FCEUX movie (`.fm2`): one line a frame, both controllers, the RESET button. FILE
    /// is a TFREPLAY or a TFMOVIE; one with memory edits, savestates loaded or another start is refused.
    ToFm2 {
        file: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// A run from power on as a movie of Mesen 2's own (`.mmo`), with its settings: Mesen plays no `.fm2`. A run
    /// recorded in the console's second timing (every run since 2.1.0.0) plays there line for line. FILE as
    /// `to-fm2`'s; one of the first timing, or that presses RESET, is refused.
    ToMmo {
        file: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// An FCEUX movie (`.fm2`, text) of our ROM from power on, played on zcore and written as a TFREPLAY (or, with
    /// an output named `*.tfmovie`, as a TFMOVIE, which has neither controller 2 nor RESET). Emulators boot a
    /// frame or so apart: a movie that goes wrong at once wants an input line added or taken away at its start.
    /// An `.fm2` names no timing of the console: one made of a run of 2.0.6.1 or older (`to-fm2`) wants
    /// `TRIFORCE_ZCORE_TIMING=1`.
    FromFm2 {
        file: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// List what the agent was steered to (TARGETS, version 2): one line per objective change, with the room it
    /// was in ("8:0x4c frame 140213: MOVE {bomb-wall N (15, 2)} -> 8:0x3c"); `--masks` adds the mask's changes,
    /// `--decisions` every decision (the chosen action, its probability, how it was drawn, the likeliest others).
    Targets {
        file: PathBuf,
        /// Only this room (`8:0x4c`, a cave `0:0x77:cave`).
        #[arg(long)]
        room: Option<String>,
        #[arg(long)]
        masks: bool,
        #[arg(long)]
        decisions: bool,
    },
    /// Each visit to one room as a replay of its own (`tfreplay::rewrite`): it starts from the machine state at the
    /// visit's first frame (an embedded START) and ends at its last; META `clip` names the source file, the room,
    /// the visit, the frames and how it ended (death, left for another room, the replay's end). A visit runs
    /// while `$10`/`$EB` (and caves/cellars by `$12`) say the room, and ends at a death there (the dying mode,
    /// `$12` = `$11`). `--playable` keeps only its first to last frame in mode 5 (in a cave or cellar its own
    /// mode); a visit never playable is skipped. Files `<stem>_<L>x<RR>_v<N>.tfreplay` in `--out`. A folder
    /// stands for its `*.tfreplay` files; a folder or more than one file is a job (`triforce job run`).
    Clip {
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// The room: `L:RR`, the room in hex (`7:1b`; `0:77` the overworld; `0:77:cave` its cave or cellar).
        #[arg(long)]
        room: String,
        /// Which visit, from 1, or `all`.
        #[arg(long, default_value = "all")]
        visit: String,
        /// Only the frames Link can act in: from the visit's first frame in mode 5 to its last.
        #[arg(long)]
        playable: bool,
        #[arg(long)]
        out: PathBuf,
        /// Where a replay recorded from a named state file finds it (default: triforce/states).
        #[arg(long)]
        states_dir: Option<PathBuf>,
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// A replay's sound as music and sound effects (`zcore::tracks`): `full.wav` (the game's sound),
    /// `music.wav`, `effects.wav` and `effects-no-beep.wav` in `--out`, 48 kHz mono; `--check` prints, as JSON,
    /// the checks that the tracks follow the game's sound driver (docs/architecture.md "Sound").  A job
    /// (`triforce job run`).
    Sound {
        file: PathBuf,
        /// Where the WAV files go (none without it).
        #[arg(long)]
        out: Option<PathBuf>,
        /// The first frame heard (the sound takes the game over there, as `play-zelda.py` does).
        #[arg(long, default_value_t = 0)]
        from: u32,
        /// Frames to play (default: to the end).
        #[arg(long)]
        frames: Option<u32>,
        #[arg(long)]
        check: bool,
        /// Where a replay recorded from a named state file finds it (default: triforce/states).
        #[arg(long)]
        states_dir: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum CorpusCmd {
    /// Rebuild corpus/manifest.toml from corpus/movies/*.tfmovie.
    Sync,
    /// Coverage gate: manifest up to date, ≥ 1M frames, and (replayed) gameplay in the overworld and Dungeons 1-3.
    /// A job (`triforce job run`).
    Check {
        #[arg(long)]
        jobs: Option<usize>,
    },
}

fn jobs(j: Option<usize>) -> usize {
    j.unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4))
}

fn main() {
    let cli = Cli::parse();
    if heavy(&cli.cmd) {
        require_job();
    }
    match run(cli) {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("error: {e:#}");
            std::process::exit(2);
        }
    }
}

/// The subcommands that replay many movies or replays: jobs of the machine's queue.
fn heavy(cmd: &Cmd) -> bool {
    match cmd {
        Cmd::LadderGolden { .. } | Cmd::LadderDiff { .. } | Cmd::Corpus { cmd: CorpusCmd::Check { .. } } => true,
        Cmd::Replay { cmd: ReplayCmd::Verify { files, .. } | ReplayCmd::Clip { files, .. } } => {
            files.len() > 1 || files.iter().any(|f| f.is_dir())
        }
        Cmd::Replay { cmd: ReplayCmd::Sound { .. } } => true,
        Cmd::Bench { movies, agent, recordings, .. } => !movies.is_empty() || *agent || recordings.is_some(),
        Cmd::AsmcRecord { .. } => true,
        Cmd::SplitAudit { cmd } => cmd.heavy(),
        _ => false,
    }
}

/// A heavy subcommand runs inside a job of the machine's queue (`triforce job`, which sets `$TRIFORCE_JOB_ID` for the
/// command and its children) or with a terminal on stdin and stdout (the owner at a shell); otherwise it prints the
/// `triforce job run` form of the command and exits 2, as the Python tools do (`triforce.jobs.require_job`).
fn require_job() {
    use std::io::IsTerminal;
    let in_job = std::env::var_os("TRIFORCE_JOB_ID").is_some_and(|id| !id.is_empty());
    if in_job || (std::io::stdin().is_terminal() && std::io::stdout().is_terminal()) {
        return;
    }
    let quote = |arg: String| {
        if !arg.is_empty() && arg.chars().all(|c| c.is_ascii_alphanumeric() || "-_./:=,@+%".contains(c)) {
            arg
        } else {
            format!("'{}'", arg.replace('\'', r"'\''"))
        }
    };
    let command: Vec<String> = std::env::args().map(quote).collect();
    eprintln!("triforce: tf runs under the machine's job queue (AGENTS.md \"The job queue\"):\n  triforce job run --agent \
               AGENT --task TASK --subtask SUBTASK --desc '...' --timeout 40m -- {}", command.join(" "));
    std::process::exit(2);
}

fn check_movie_rom(movie: &Movie, rom: &rom::RomInfo, path: &Path) -> Result<()> {
    ensure!(movie.rom_sha1 == rom.payload_sha1, "{} was recorded for a different ROM", path.display());
    Ok(())
}

/// With `TRIFORCE_ZCORE_UNITS=check`: how many of the units this process came through; the others go to `unseen`.
fn units_played(unseen: Option<&Path>) -> Result<()> {
    use ::zcore::{Engine, units::judge};
    if Engine::default() == Engine::Check {
        let (all, never) = (judge::places().len(), judge::unseen());
        println!("{} of {all} units ran, {} never", all - never.len(), never.len());
        if let Some(path) = unseen {
            std::fs::write(path, never.iter().map(|p| format!("{p:X?}\n")).collect::<String>())?;
        }
    }
    Ok(())
}

fn run(cli: Cli) -> Result<i32> {
    let rom = rom::load(cli.rom.as_deref())?;
    match cli.cmd {
        Cmd::Movie { cmd } => movie_cmd(cmd, &rom),
        Cmd::LadderGolden { movies, out, short, jobs: j } => corpus::ladder_golden(&rom, &movies, short, &out, jobs(j)),
        Cmd::LadderDiff { dir, unseen, jobs: j } => {
            let code = corpus::ladder_diff(&rom, &dir.unwrap_or_else(corpus::golden_dir), jobs(j))?;
            units_played(unseen.as_deref())?;
            Ok(code)
        }
        Cmd::Trace { movie, frame, count } => trace(&rom, &movie, frame, count),
        Cmd::Corpus { cmd } => match cmd {
            CorpusCmd::Sync => corpus::sync(),
            CorpusCmd::Check { jobs: j } => corpus::check(&rom, jobs(j)),
        },
        Cmd::Replay { cmd } => replay_cmd(cmd, &rom),
        Cmd::State { cmd: StateCmd::Info { files } } => state_info(&files),
        Cmd::AsmcRecord { spec, out } => asmc::record(&rom.bytes, &spec, &out),
        Cmd::SplitAudit { cmd } => split_audit::run(cmd, &rom.bytes),
        Cmd::Bench { frames, mut movies, agent, recordings, windows, window_frames, cache, render } => {
            if agent {
                movies.extend(corpus::Manifest::load()?.movie.into_iter()
                    .filter(|e| e.tags.iter().any(|t| t == "agent")).map(|e| e.name));
            }
            let mut runs = movies.iter().map(|m| BenchRun::from_movie(m)).collect::<Result<Vec<_>>>()?;
            if let Some(dir) = recordings {
                let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)?.filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().is_some_and(|e| e == "tfreplay")).collect();
                paths.sort();
                for p in paths {
                    runs.push(BenchRun::from_recording(&p)?);
                }
            }
            let w = Windows { count: windows.max(1), frames: window_frames.max(1), cache };
            bench(&rom, frames, &runs, &w, render.as_deref())
        }
    }
}

/// The movie name `--out` gives (its file stem): a path without a file name (`dir/..`) is an error.
fn out_name(out: &Path) -> Result<String> {
    Ok(out
        .file_stem()
        .with_context(|| format!("--out {} needs a file name", out.display()))?
        .to_string_lossy()
        .into_owned())
}

fn movie_cmd(cmd: MovieCmd, rom: &rom::RomInfo) -> Result<i32> {
    match cmd {
        MovieCmd::Script { script: path, out } => {
            let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
            let mut directives = script::parse(&text)?;
            let name = out_name(&out)?;
            let mut b = zcore::Zcore::open(&rom.bytes)?;
            let mut movie = Movie::new(
                rom.payload_sha1,
                serde_json::json!({"name": name, "tags": [], "source": {"script": path.file_name().unwrap().to_string_lossy()}}),
            );
            if let Some(script::Directive::Base(p)) = directives.first().cloned() {
                let base = Movie::load(&corpus::movie_path(&p))?;
                check_movie_rom(&base, rom, &corpus::movie_path(&p))?;
                replay::play_movie(&mut b, &base)?;
                movie.meta["base"] = serde_json::json!(p);
                directives.remove(0);
            }
            script::record(&mut b, &mut movie, &directives)?;
            movie.save(&out)?;
            println!("{}: {} frames, {} pokes", out.display(), movie.inputs.len(), movie.pokes.len());
            Ok(0)
        }
        MovieCmd::Random { base, seed, frames, out } => {
            let name = out_name(&out)?;
            let p = Movie::load(&corpus::movie_path(&base))?;
            check_movie_rom(&p, rom, &corpus::movie_path(&base))?;
            let mut b = zcore::Zcore::open(&rom.bytes)?;
            replay::play_movie(&mut b, &p)?;
            let mut movie = Movie::new(
                rom.payload_sha1,
                serde_json::json!({"name": name, "base": base, "tags": ["random"], "source": {"seed": seed}}),
            );
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let end = movie.inputs.len() + frames;
            while movie.inputs.len() < end {
                let hold = rng.random_range(4..=32usize);
                let mut buttons: u8 = rng.random();
                if buttons & 0x08 != 0 && !rng.random_bool(0.02) {
                    buttons &= !0x08;
                }
                for _ in 0..hold.min(end - movie.inputs.len()) {
                    script::step(&mut b, &mut movie, buttons);
                }
            }
            movie.save(&out)?;
            println!("{}: {} frames", out.display(), movie.inputs.len());
            Ok(0)
        }
        MovieCmd::Info { movie: path } => {
            let m = Movie::load(&path)?;
            println!("name:   {}", m.name());
            println!("frames: {}", m.inputs.len());
            println!("pokes:  {}", m.pokes.len());
            println!("rom:    {}", rom::hex(&m.rom_sha1));
            println!("meta:   {}", m.meta);
            Ok(0)
        }
        MovieCmd::Rebase { movie: path, base, out } => {
            let m = Movie::load(&path)?;
            ensure!(m.base().is_none(), "{} already has base {:?}", path.display(), m.base());
            let b = Movie::load(&corpus::movie_path(&base))?;
            ensure!(b.base().is_none(), "base {base} must start from power-on");
            let n = b.inputs.len();
            ensure!(m.inputs.len() >= n && m.inputs[..n] == b.inputs[..], "{} does not start with {base}", path.display());
            let prefix_pokes: Vec<_> = m.pokes.iter().filter(|p| (p.frame as usize) < n).copied().collect();
            let base_pokes: Vec<_> = b.pokes.iter().filter(|p| (p.frame as usize) < n).copied().collect();
            ensure!(prefix_pokes == base_pokes, "{} pokes differ from {base} inside the base", path.display());
            let mut r = m.clone();
            r.inputs.drain(..n);
            r.pokes = m
                .pokes
                .iter()
                .filter(|p| p.frame as usize >= n)
                .map(|p| formats::Poke { frame: p.frame - n as u32, ..*p })
                .collect();
            r.meta["base"] = serde_json::json!(base);
            r.save(&out)?;
            println!("{}: {} frames after {base}", out.display(), r.inputs.len());
            Ok(0)
        }
        MovieCmd::Import { recording, out } => import(rom, &recording, &out),
    }
}

/// A recorded run (a TFREPLAY that embeds its start state): the name of the state it started from, that
/// state's bytes, one controller byte per frame, the pokes (`(frame, addr, value)`) and what it says of itself.
struct Recording {
    origin: String,
    state: Vec<u8>,
    inputs: Vec<u8>,
    pokes: Vec<(usize, u16, u8)>,
    meta: serde_json::Value,
    replay: tfreplay::Replay,
}

fn read_recording(path: &Path) -> Result<Recording> {
    let replay = read_replay(path)?;
    ensure!(!replay.uses_pad2(), "{} presses controller 2, which a TFMOVIE does not record", path.display());
    let state = replay
        .start_state()
        .with_context(|| format!("{} does not carry its start state (record it with --state embed)", path.display()))?
        .blob
        .to_vec();
    let meta = replay.meta()?;
    let origin = meta.get("source").and_then(|s| s.get("name")).and_then(|n| n.as_str()).unwrap_or("state");
    let origin = Path::new(origin).file_stem().context("origin name")?.to_string_lossy().into_owned();
    let pokes = replay.edits().map(|e| e.map(|e| (e.frame as usize, e.addr, e.value))).collect::<Result<_, _>>()?;
    let source = serde_json::json!({
        "segment": meta.get("segment"), "seed": meta.get("seed"), "ending": meta.get("ending"),
    });
    Ok(Recording { origin, state, inputs: replay.inputs(), pokes, meta: source, replay })
}

/// `tf movie import`: the recording as a TFMOVIE whose `origin` is a copy of its start state in
/// `<out dir>/../states/<state stem>-<digest>.tfzstate` (shared by recordings from the same state).
fn import(rom: &rom::RomInfo, path: &Path, out: &Path) -> Result<i32> {
    let r = read_recording(path)?;
    // The recording must still play to the machine states it recorded: otherwise the core no longer
    // reproduces the run (the old agent movies desynced this way) and nothing is written.
    let no_files = |name: &str| Err(std::io::Error::new(std::io::ErrorKind::NotFound, name.to_owned()));
    tfreplay::verify(::zcore::Rom::from_ines(&rom.bytes)?, r.replay, &no_files)
        .with_context(|| format!("{}: the recording desyncs", path.display()))?;
    let mut b = zcore::Zcore::open(&rom.bytes)?;
    b.load_state(&r.state).with_context(|| format!("the start state of {} does not load on this core", path.display()))?;
    let name = out.file_stem().context("output name")?.to_string_lossy().into_owned();
    let origin = format!("{}-{:016x}", r.origin, formats::digest8(&r.state));
    let movies_dir = out.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let state_path = formats::origin_path(movies_dir, &origin);
    if !state_path.exists() {
        formats::write_atomic(&state_path, &r.state)?;
    }
    let mut tags = vec![serde_json::json!("agent"), serde_json::json!("chain")];
    if let Some(segment) = r.meta.get("segment").filter(|s| !s.is_null()) {
        tags.push(segment.clone());
    }
    let mut movie = Movie::new(
        rom.payload_sha1,
        serde_json::json!({"name": name, "origin": origin, "tags": tags, "source": r.meta}),
    );
    movie.inputs = r.inputs;
    let mut pokes = r.pokes;
    pokes.sort_by_key(|&(f, _, _)| f);
    for (f, addr, value) in pokes {
        ensure!(f <= movie.inputs.len(), "poke at frame {f} after the last frame");
        ensure!(formats::poke_addr_allowed(addr), "poke address ${addr:04X} is outside RAM and PRG-RAM");
        movie.pokes.push(formats::Poke { frame: f as u32, addr, value });
    }
    replay::play_movie_in(&mut b, &movie, movies_dir)?;
    let ends = format!("{}:0x{:02x}", b.ram()[0x10], b.ram()[0xEB]);
    movie.save(out)?;
    println!(
        "{}: {} frames, {} pokes, from {origin}; replay ends in {ends}",
        out.display(),
        movie.inputs.len(),
        movie.pokes.len()
    );
    Ok(0)
}

fn read_replay(path: &Path) -> Result<tfreplay::Replay> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    tfreplay::Replay::parse(bytes).with_context(|| path.display().to_string())
}

/// A state file by the name a replay recorded: an absolute or existing path as is, else `<dir>/<name>.state`
/// (as the native state store resolves names).
fn state_path(dir: &Path, name: &str) -> PathBuf {
    let path = Path::new(name);
    if path.is_absolute() || path.exists() {
        path.to_path_buf()
    } else if name.ends_with(".state") {
        dir.join(name)
    } else {
        dir.join(format!("{name}.state"))
    }
}

/// Controller 2's presses (`tf replay info`): each run of held buttons as `UP+A at frames 1234-1240`, the first
/// eight, then how many more.
fn pad2_text(replay: &tfreplay::Replay) -> String {
    let (mut frame, mut held, mut runs) = (0u32, 0u32, Vec::new());
    for (buttons, count) in replay.runs2() {
        if buttons != 0 {
            held += count;
            let names: Vec<&str> =
                tfreplay::BUTTONS.iter().rev().filter(|&&(_, bit)| buttons & bit != 0).map(|&(name, _)| name).collect();
            runs.push(format!("{} at frames {frame}-{}", names.join("+"), frame + count - 1));
        }
        frame += count;
    }
    let more = runs.len().saturating_sub(8);
    runs.truncate(8);
    if more > 0 {
        runs.push(format!("{more} more"));
    }
    format!("{held} frames held: {}", runs.join(", "))
}

/// What the replay's start wrote into the RNG register (`$18-$24`): the frame-0 EDITS read back as a phase of
/// the game's sequence (`zelda::rng::phase_of`), checked against META `rng_phase`.
fn rng_start(replay: &tfreplay::Replay, meta: &serde_json::Map<String, serde_json::Value>) -> String {
    let addrs = zelda::rng::ADDR..zelda::rng::ADDR + zelda::rng::LEN as u16;
    let mut bytes = [None; zelda::rng::LEN];
    for edit in replay.edits().filter_map(Result::ok).filter(|e| e.frame == 0 && addrs.contains(&e.addr)) {
        bytes[usize::from(edit.addr - zelda::rng::ADDR)] = Some(edit.value);
    }
    let recorded = meta.get("rng_phase").and_then(serde_json::Value::as_u64);
    let written = bytes.iter().filter(|b| b.is_some()).count();
    if written < zelda::rng::LEN {
        return format!("{written} of {} bytes written at frame 0", zelda::rng::LEN);
    }
    let bytes = bytes.map(Option::unwrap_or_default);
    match (zelda::rng::phase_of(&bytes), recorded) {
        (Some(phase), Some(meta)) if u64::from(phase) == meta => format!("phase {phase} (META and frame-0 edits)"),
        (Some(phase), Some(meta)) => format!("phase {phase} in the frame-0 edits, META says {meta}"),
        (Some(phase), None) => format!("phase {phase} (frame-0 edits)"),
        (None, _) => "13 bytes written at frame 0, a value the game never holds (before natural RNG)".to_owned(),
    }
}

/// How the models of a recording acted (META `models[].act`; before round 23 `deterministic`: argmax or sample):
/// one mode for all ("sample (every model, 24)"), else each mode with its models ("argmax: ow-start, trap-room;
/// sample: goriya"); None when no model says.
fn act_summary(meta: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    let models = meta.get("models")?.as_array()?;
    let mut modes: std::collections::BTreeMap<&str, Vec<&str>> = std::collections::BTreeMap::new();
    for model in models {
        let act = model.get("act").and_then(serde_json::Value::as_str).or_else(|| {
            model.get("deterministic").and_then(serde_json::Value::as_bool).map(|d| if d { "argmax" } else { "sample" })
        });
        if let Some(act) = act {
            modes.entry(act).or_default().push(model.get("name").and_then(serde_json::Value::as_str).unwrap_or("?"));
        }
    }
    match modes.len() {
        0 => None,
        1 => modes.iter().next().map(|(act, names)| format!("{act} (every model, {})", names.len())),
        _ => Some(modes.iter().map(|(act, names)| format!("{act}: {}", names.join(", "))).collect::<Vec<_>>().join("; ")),
    }
}

/// `tf replay targets`: the objective's changes (and with `masks` the mask's, with `decisions` every decision),
/// each with the room it happened in (the ROOM events), in frame order; `only`: one room's lines.
fn replay_targets(replay: &tfreplay::Replay, only: Option<&str>, masks: bool, decisions: bool) -> Result<()> {
    let meta = replay.meta()?;
    let names = tfreplay::Names::of(&meta);
    let models: Vec<String> = meta.get("models").and_then(serde_json::Value::as_array).map_or_else(Vec::new, |m| {
        m.iter().map(|m| m.get("name").and_then(serde_json::Value::as_str).unwrap_or("?").to_owned()).collect()
    });
    let rooms: Vec<(u32, String)> = replay
        .events()
        .filter_map(Result::ok)
        .filter_map(|e| match e.event {
            tfreplay::Event::Room { level, room, in_cave, .. } => {
                Some((e.frame, tfreplay::room_text(&tfreplay::RoomRef { level, room, in_cave })))
            }
            _ => None,
        })
        .collect();
    let room_at = |frame: u32| -> String {
        let i = rooms.partition_point(|(at, _)| *at <= frame);
        if i == 0 { "-".to_owned() } else { rooms[i - 1].1.clone() }
    };
    let mut lines: Vec<(u32, u8, String)> = Vec::new();
    for t in replay.targets() {
        let t = t?;
        let targets: Vec<String> = t.targets.iter().map(|x| names.target_text(x)).collect();
        let next: Vec<String> = t.next_rooms.iter().map(tfreplay::room_text).collect();
        let mut text = format!("{} {{{}}}", names.objective(usize::from(t.objective)), targets.join(", "));
        if !next.is_empty() {
            text += &format!(" -> {}", next.join(" "));
        }
        if !t.retreats.is_empty() {
            let back: Vec<String> = t.retreats.iter().map(tfreplay::room_text).collect();
            text += &format!(" (retreat {})", back.join(" "));
        }
        if let Some(step) = t.step {
            text += &format!("  [step {step}{}]", ["", " clips", " plain"][usize::from(t.way.min(2))]);
        }
        let flags = tfreplay::Names::target_flags(&t);
        if !flags.is_empty() {
            text += &format!(" ({})", flags.join(", "));
        }
        lines.push((t.frame, 0, text));
    }
    if masks {
        for m in replay.masks() {
            let m = m?;
            lines.push((m.frame, 1, format!("mask {}", names.mask_text(&m))));
        }
    }
    if decisions {
        for d in replay.decisions()? {
            let d = d?;
            let choices = names.choices(&d);
            let [k, di, u] = d.action.map(usize::from);
            let chosen = choices.iter().find(|c| (c.kind, c.direction, c.duration) == (k, di, u));
            let label = chosen.map_or_else(|| names.action_text(k, di, u), |c| c.label.clone());
            let p = chosen.map_or(String::new(), |c| format!(" p {:.2}", c.p));
            let danger = chosen.and_then(|c| c.danger).map_or(String::new(), |h| format!(" hit {h:.2}"));
            let draw = d.draw.map_or(String::new(), |i| format!(" {}", names.draw(usize::from(i))));
            let others: Vec<String> = choices.iter().take(3).map(|c| format!("{} {:.2}", c.label, c.p)).collect();
            let low = if d.low { " low" } else { "" };
            let policy = models.get(usize::from(d.policy)).cloned().unwrap_or_else(|| format!("#{}", d.policy));
            let mut text =
                format!("{policy} {label}{p}{danger}{draw}{low} value {:.2}; top: {}", d.value, others.join(", "));
            if let Some(f) = d.foresight {
                let vetoed: Vec<String> = f.vetoed().map(|j| names.joint_text(usize::from(j))).collect();
                let outcome = ["?", "safe", "replaced", "unsafe"].get(usize::from(f.outcome)).copied().unwrap_or("?");
                text += &format!("; foresight {outcome} after {} trials, vetoed [{}]", f.trials, vetoed.join(", "));
            }
            lines.push((d.frame, 2, text));
        }
    }
    lines.sort_by_key(|&(frame, order, _)| (frame, order));
    for (frame, _, text) in lines {
        let room = room_at(frame);
        if only.is_none_or(|r| r == room) {
            println!("{room} frame {frame}: {text}");
        }
    }
    Ok(())
}

/// `tf state info`: a line a file (`describe_state`).
fn state_info(files: &[PathBuf]) -> Result<i32> {
    for path in files {
        let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
        let (_, file) = ::zcore::state_file::inspect(&bytes).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        println!("{}: {}", path.display(), describe_state(&file));
    }
    Ok(0)
}

/// A state file in a line: "TFZSTATE 7, flags 0, sections WTCH 612, watch 1".
fn describe_state(file: &::zcore::state_file::StateFile) -> String {
    let sections: Vec<String> =
        file.sections.iter().map(|s| format!("{} {}", String::from_utf8_lossy(&s.tag), s.bytes.len())).collect();
    let sections = if sections.is_empty() { "no sections".to_owned() } else { format!("sections {}", sections.join(" ")) };
    let read = zelda::watch::SECTION_VERSION;
    let watch = match file.section(zelda::watch::SECTION).and_then(zelda::watch::Watch::section_version) {
        Some(version) if version == read => format!("watch {version}"),
        Some(version) => format!("watch {version} (refused: this build reads {read})"),
        None => "no watch".to_owned(),
    };
    format!("TFZSTATE {}, flags {}, {sections}, {watch}", file.version, file.flags)
}

fn replay_cmd(cmd: ReplayCmd, rom: &rom::RomInfo) -> Result<i32> {
    match cmd {
        ReplayCmd::Info { file } => {
            let replay = read_replay(&file)?;
            let meta = replay.meta()?;
            let source = match replay.source()? {
                tfreplay::Source::PowerOn { name, delay } => format!("power-on {name} {delay}"),
                tfreplay::Source::File { name, file_hash } => format!("state {name} ({file_hash:016x})"),
                tfreplay::Source::Embedded => match meta.get("source").and_then(|s| s.get("name")) {
                    Some(name) => format!("embedded state {}", name.as_str().unwrap_or("?")),
                    None => "embedded checkpoint".to_owned(),
                },
            };
            println!("version:  {}", replay.version());
            println!("timing:   {}", replay.meta()?.get("timing").and_then(|t| t.as_str()).unwrap_or("V1"));
            println!("frames:   {}", replay.frames());
            println!("ending:   {}", replay.ending_name());
            println!("source:   {source}");
            println!("rom:      {}", rom::hex(&replay.rom_sha1()));
            println!("triforce: {}", meta.get("triforce").and_then(|v| v.as_str()).unwrap_or("?"));
            if let Some(act) = act_summary(&meta) {
                println!("act:      {act}");
            }
            if let Some(ending) = meta.get("ending") {
                println!("result:   {ending}");
            }
            if let Some(segments) = meta.get("segments").and_then(|s| s.as_array()) {
                println!("segments: {}", segments.len());
            }
            if let Some(clip) = meta.get("clip") {
                println!("clip:     {clip}");
            }
            println!("rng:      {}", rng_start(&replay, &meta));
            for (index, model) in meta.get("models").and_then(|m| m.as_array()).into_iter().flatten().enumerate() {
                let text = |key: &str| model.get(key).and_then(|v| v.as_str()).unwrap_or("-").to_owned();
                let outputs: Vec<&str> = model.get("outputs").and_then(|o| o.as_array()).into_iter().flatten()
                    .filter_map(|o| o.as_str()).collect();
                let arch = model.get("architecture").and_then(|a| a.get("name")).and_then(|n| n.as_str());
                println!("model {index:2}: {} = {}/{} sha1 {} {} act {} outputs [{}]", text("name"), text("family"),
                         text("run"), text("checkpoint_sha1"), arch.unwrap_or("-"), text("act"), outputs.join(", "));
            }
            let mut states = [0usize; tfreplay::STATE_KINDS.len()];
            for state in replay.states() {
                states[state.kind as usize] += 1;
            }
            let kinds: Vec<String> = tfreplay::STATE_KINDS.iter().zip(states).filter(|&(_, n)| n > 0)
                .map(|(name, n)| format!("{n} {}", name.to_uppercase())).collect();
            println!("states:   {}", kinds.join(", "));
            let control = replay.events().filter_map(|e| e.ok())
                .find(|e| e.event == tfreplay::Event::Control).map(|e| e.frame);
            if let Some(control) = control {
                let before = replay.edits().filter_map(|e| e.ok()).filter(|e| e.frame < control).count();
                println!("control:  frame {control} ({before} edits before it)");
            }
            if replay.uses_pad2() {
                println!("pad 2:    {}", pad2_text(&replay));
            }
            for (kind, count, len) in replay.sections() {
                let name = tfreplay::section::NAMES.get(kind as usize).copied().unwrap_or("?");
                println!("  {kind:2} {name:10} {count:9} records {len:10} bytes");
            }
            Ok(0)
        }
        ReplayCmd::Targets { file, room, masks, decisions } => {
            replay_targets(&read_replay(&file)?, room.as_deref(), masks, decisions)?;
            Ok(0)
        }
        ReplayCmd::ToFm2 { file, out } => {
            fm2::write(rom, &file, &out)?;
            Ok(0)
        }
        ReplayCmd::ToMmo { file, out } => {
            mmo::write(rom, &file, &out)?;
            Ok(0)
        }
        ReplayCmd::FromFm2 { file, out } => {
            fm2::read(rom, &file, &out)?;
            Ok(0)
        }
        ReplayCmd::Sound { file, out, from, frames, check, states_dir } => {
            let rom = ::zcore::Rom::from_ines(&rom.bytes)?;
            let dir = states_dir.unwrap_or_else(|| rom::workspace_root().join("triforce/states"));
            let resolve = |name: &str| std::fs::read(state_path(&dir, name));
            let report = sound::sound(rom, read_replay(&file)?, &resolve, out.as_deref(), from, frames, check)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(0)
        }
        ReplayCmd::Verify { files, unseen, states_dir, jobs: j } => {
            let rom = ::zcore::Rom::from_ines(&rom.bytes)?;
            let dir = states_dir.unwrap_or_else(|| rom::workspace_root().join("triforce/states"));
            let resolve = |name: &str| std::fs::read(state_path(&dir, name));
            let files = replay_files(&files)?;
            let results = corpus::par_map(&files, jobs(j), |file| {
                read_replay(file).and_then(|replay| Ok(tfreplay::verify(rom.clone(), replay, &resolve)?))
            });
            let (mut failed, mut frames, mut states) = (0, 0, 0);
            for (file, result) in files.iter().zip(results) {
                match result {
                    Ok(r) => {
                        println!("{}: ok, {} frames, {} edits, {} states", file.display(), r.frames, r.edits, r.states);
                        frames += r.frames as u64;
                        states += r.states as u64;
                    }
                    Err(e) => {
                        failed += 1;
                        println!("{}: {e:#}", file.display());
                    }
                }
            }
            let engine = ::zcore::Engine::default().name();
            // The replays' lines alone are the output.
            eprintln!("{} replays on {engine}: {failed} failed, {frames} frames and {states} states agreed", files.len());
            units_played(unseen.as_deref())?;
            Ok(i32::from(failed > 0))
        }
        ReplayCmd::Clip { files, room, visit, playable, out, states_dir, jobs: j } => {
            let rom = ::zcore::Rom::from_ines(&rom.bytes)?;
            let dir = states_dir.unwrap_or_else(|| rom::workspace_root().join("triforce/states"));
            let resolve = |name: &str| std::fs::read(state_path(&dir, name));
            let visit = match visit.as_str() {
                "all" => None,
                n => Some(n.parse::<usize>().ok().filter(|&n| n >= 1)
                    .with_context(|| format!("--visit {n}: a visit number from 1, or all"))?),
            };
            let options = clip::Options { room: clip::Room::parse(&room)?, visit, playable, out };
            let files = replay_files(&files)?;
            let results = corpus::par_map(&files, jobs(j), |file| clip::clip_file(&rom, file, &options, &resolve));
            let (mut failed, mut written) = (false, 0);
            for (file, result) in files.iter().zip(results) {
                match result {
                    Ok(clipped) => {
                        written += clipped.written;
                        for line in clipped.lines {
                            println!("{}: {line}", file.display());
                        }
                    }
                    Err(e) => {
                        failed = true;
                        println!("{}: {e:#}", file.display());
                    }
                }
            }
            println!("{written} clips of {} written to {}", options.room.text(), options.out.display());
            Ok(i32::from(failed))
        }
    }
}

/// The replays of `tf replay verify`'s arguments: a file as given, a folder's `*.tfreplay` files in name order.
fn replay_files(args: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for arg in args {
        if arg.is_dir() {
            let mut found: Vec<PathBuf> = std::fs::read_dir(arg)
                .with_context(|| format!("reading {}", arg.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "tfreplay"))
                .collect();
            found.sort();
            files.extend(found);
        } else {
            files.push(arg.clone());
        }
    }
    Ok(files)
}

/// One line per instruction of records `frame..frame + count`, prefixed with the record number, so
/// two zcore builds' output can be compared with `diff`.
fn trace(rom: &rom::RomInfo, movie_path: &Path, frame: usize, count: usize) -> Result<i32> {
    ensure!(frame >= 1, "--frame is a 1-based record number");
    let movie = Movie::load(movie_path)?;
    check_movie_rom(&movie, rom, movie_path)?;
    let last = (frame + count.max(1) - 1).min(movie.inputs.len());
    ensure!(frame <= last, "movie has only {} frames", movie.inputs.len());
    let mut b = zcore::Zcore::open(&rom.bytes)?;
    b.set_render(false);
    replay::play_base(&mut b, &movie)?;
    let index = movie.poke_index();
    let mut next = 0;
    for k in 0..last {
        replay::apply_pokes(&mut b, &movie, &index, &mut next, k);
        if k + 1 < frame {
            b.run_frame(movie.inputs[k]);
            continue;
        }
        for r in b.trace_frame(movie.inputs[k]) {
            println!(
                "{:6} PC:{:04X} OP:{:02X} A:{:02X} X:{:02X} Y:{:02X} P:{:02X} SP:{:02X} SL:{:3} DOT:{:3} CYC:{}",
                k + 1,
                r.pc,
                r.opcode,
                r.a,
                r.x,
                r.y,
                r.p,
                r.sp,
                r.scanline,
                r.dot,
                r.cycle
            );
        }
    }
    Ok(0)
}

/// Timed windows of a movie bench.
struct Windows {
    count: usize,
    frames: usize,
    cache: PathBuf,
}

impl Windows {
    /// First frames of the windows of a movie `len` frames long: evenly spaced, the last ending on its last frame.
    fn starts(&self, len: usize) -> Vec<usize> {
        if len <= self.count * self.frames {
            return vec![0];
        }
        let span = len - self.frames;
        (0..self.count).map(|i| if self.count == 1 { 0 } else { i * span / (self.count - 1) }).collect()
    }
}

/// A gameplay run to bench: where it starts, one controller byte per frame, and the pokes made before frame k.
struct BenchRun {
    name: String,
    origin: Origin,
    inputs: Vec<u8>,
    /// `(frame, addr, value)`, frames non-decreasing: written before input `frame` runs.
    pokes: Vec<(usize, u16, u8)>,
    /// Digest of everything the run's frames depend on (origin, inputs, pokes): part of the window cache key, so
    /// a re-recorded run with the same name misses the old run's cached states.
    digest: u64,
}

enum Origin {
    /// A corpus movie: power on and play its base movie.
    Base(Movie),
    /// A recording (`scripts/record_bench_runs.py`): a TFZSTATE start state.
    State(Vec<u8>),
}

impl BenchRun {
    fn from_movie(name: &str) -> Result<BenchRun> {
        let movie = Movie::load(&corpus::movie_path(name))?;
        let pokes = movie.pokes.iter().map(|p| (p.frame as usize, p.addr, p.value)).collect();
        let inputs = movie.inputs.clone();
        let chain = formats::movie_chain_hash(&corpus::movie_path(name), &corpus::corpus_dir().join("movies"))?;
        let digest = formats::digest8(&chain);
        Ok(BenchRun { name: name.to_owned(), origin: Origin::Base(movie), inputs, pokes, digest })
    }

    /// A recording: a `.tfreplay` that embeds its start state (`scripts/record_bench_runs.py`).
    fn from_recording(path: &Path) -> Result<BenchRun> {
        let Recording { state: origin, inputs, pokes, .. } = read_recording(path)?;
        let name = path.file_stem().context("recording name")?.to_string_lossy().into_owned();
        let mut bytes = origin.clone();
        bytes.extend_from_slice(&inputs);
        for &(f, a, v) in &pokes {
            bytes.extend_from_slice(&(f as u64).to_le_bytes());
            bytes.extend_from_slice(&a.to_le_bytes());
            bytes.push(v);
        }
        let digest = formats::digest8(&bytes);
        Ok(BenchRun { name, origin: Origin::State(origin), inputs, pokes, digest })
    }

    /// A machine at the run's frame 0.
    fn start(&self, rom: &rom::RomInfo) -> Result<zcore::Zcore> {
        let mut b = zcore::Zcore::open(&rom.bytes)?;
        b.set_render(false);
        match &self.origin {
            Origin::Base(movie) => replay::play_base(&mut b, movie)?,
            Origin::State(bytes) => b.load_state(bytes)?,
        }
        Ok(b)
    }

    /// Runs frames `from..to`, making the pokes due before each.
    fn play(&self, b: &mut zcore::Zcore, from: usize, to: usize) {
        let mut p = self.pokes.partition_point(|&(f, _, _)| f < from);
        for k in from..to {
            while p < self.pokes.len() && self.pokes[p].0 == k {
                b.poke(self.pokes[p].1, self.pokes[p].2);
                p += 1;
            }
            b.run_frame(self.inputs[k]);
        }
    }
}

/// The state at `start` of `run`, from the cache or else by replaying every window start of the run once and
/// caching them.
fn window_state(rom: &rom::RomInfo, run: &BenchRun, starts: &[usize], start: usize, w: &Windows)
    -> Result<Vec<u8>> {
    // Keyed by the state format and the machine's layout, so a cached start never decodes into another build's,
    // and by the run's digest, so a changed run with the same name never starts from the old run's states.
    let key = format!("v{}-{}", ::zcore::state_file::VERSION, std::mem::size_of::<::zcore::MachineState>());
    let path = |s: usize| w.cache.join(format!("{key}-{}-{:016x}-{s}.tfzstate", run.name, run.digest));
    if let Ok(bytes) = std::fs::read(path(start)) {
        let mut probe = zcore::Zcore::open(&rom.bytes)?;
        if probe.load_state(&bytes).is_ok() {
            return Ok(bytes);
        }
    }
    std::fs::create_dir_all(&w.cache)?;
    let mut b = run.start(rom)?;
    let mut k = 0usize;
    for &s in starts {
        run.play(&mut b, k, s);
        k = s;
        std::fs::write(path(s), b.save_state())?;
    }
    Ok(std::fs::read(path(start))?)
}

/// The same seeded random input from the end of `power_on_to_start`, once drawing every frame and
/// once drawing none; or timed windows spread over the given runs, reported overall and by the level
/// (overworld 0, dungeons 1-9) at each window's start.
fn bench(rom: &rom::RomInfo, frames: usize, runs: &[BenchRun], w: &Windows, only: Option<&str>) -> Result<i32> {
    let modes: Vec<bool> = match only {
        Some("on") => vec![true],
        Some("off") => vec![false],
        None => vec![true, false],
        Some(other) => anyhow::bail!("--render must be on or off, got {other:?}"),
    };
    for render in modes {
        let mode = if render { "on" } else { "off" };
        if runs.is_empty() {
            let movie = Movie::load(&corpus::movie_path("power_on_to_start"))?;
            let mut b = zcore::Zcore::open(&rom.bytes)?;
            replay::play_movie(&mut b, &movie)?;
            b.set_render(render);
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
            let t = std::time::Instant::now();
            for _ in 0..frames {
                b.run_frame(rng.random::<u8>() & !0x0C);
            }
            let dt = t.elapsed().as_secs_f64();
            println!("zcore: {:.0} frames/s (render {mode}, 1 core)", frames as f64 / dt);
            continue;
        }
        // level -> (frames, seconds)
        let mut by_level: std::collections::BTreeMap<u8, (usize, f64)> = Default::default();
        for run in runs {
            let starts = w.starts(run.inputs.len());
            for &start in &starts {
                let state = window_state(rom, run, &starts, start, w)?;
                let mut b = zcore::Zcore::open(&rom.bytes)?;
                b.load_state(&state)?;
                b.set_render(render);
                let level = b.ram()[0x10];
                let end = (start + w.frames).min(run.inputs.len());
                let t = std::time::Instant::now();
                run.play(&mut b, start, end);
                let entry = by_level.entry(level).or_default();
                entry.0 += end - start;
                entry.1 += t.elapsed().as_secs_f64();
            }
        }
        let (total, seconds) = by_level.values().fold((0, 0.0), |(f, s), &(a, b)| (f + a, s + b));
        let levels: Vec<String> = by_level.iter()
            .map(|(l, (f, s))| format!("L{l} {:.0} ({f} frames)", *f as f64 / s)).collect();
        println!("zcore: {:.0} frames/s (render {mode}, {} runs, {total} frames in windows, 1 core) | {}",
                 total as f64 / seconds, runs.len(), levels.join(", "));
    }
    Ok(0)
}
