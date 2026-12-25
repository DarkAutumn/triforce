//! Scores a recorded whole game with reward play's scorer (`docs/reward-play.md`): the frames of a `.tfreplay` from
//! power on are played into [`RewardPlay`] as a person's would be, so every step is paid by the training env's own
//! code under the route's tasks, and each step goes to a JSON-lines file.
//!
//!     cargo run --release -p pool --example reward_score -- ROOT REPLAY OUT.jsonl [--replay-out RP.tfreplay --meta META.json]
//!
//! `ROOT` is the checkout whose tasks, routes and tables score the game (a frozen worktree: only read). The replay's
//! EDITS (a chain's cheated items: reward play itself grants nothing) are written at their frames with
//! [`RewardPlay::poke`], after the step the frame doesn't continue is closed and before the frame plays, so the game
//! follows its recording; the last line says whether the machine ended where the replay's END state does.
//!
//! Lines: `{"header": ...}` (the replay, its source, frames, edits and cheats), one object a step (`i` index, `s`
//! and `e` its first frame and the frame after it, `a` the action, `f` frames, `ex` exact, `mk` masked, `in` inside,
//! `mm` mismatch, `t` the paid terms, `tot` their clamped total, `n` the network's play of the label where the step is
//! not exact: frames, total, terms, same end; `end` the episode's ending and outcome, `err`, `fam` the family, `ep`
//! the episode, `rs` and `ns` the route step before and after, `room`, `hp` hearts and containers after, `wg` what
//! training would grant, `pre` and `post` RAM facts before and after: hearts byte `$66F`, partial `$670`, bombs,
//! keys, rupees, room kills `$34F`, kill streak `$627`, Link's x and y, the Bubble's sword-block timer `$4C`; `en`
//! monsters alive after, `obj` the objective after, `it` the dropped items lying after as [id, timer], `ob` the
//! objective's [own bombs, bag drops, bombs ahead], `phi` the walking potential after (absent off the wavefront),
//! `notes` the reading's), then `{"footer": ...}`.
//!
//! `--replay-out RP.tfreplay --meta META.json`: the scored game also as a reward-play replay, which
//! `reward-play.py --replay RP.tfreplay` plays back with its panels: the recording reward play made (INPUTS, EDITS,
//! REWARDS, DECISIONS, TARGETS, MASKS), `META.json`'s keys (the base object `triforce.replay.meta('human', ...)`
//! makes) and META `reward_play` (the steps, as `triforce.reward_play.PlaySession.meta` writes them).

use env::config::GameData;
use env::{EnvError, StateStore};
use pool::zelda::reward_play::{RewardPlay, StepReport, action_text, room_name};
use pool::zelda::{PoolNes, PoolStore};
use replay::{Context, Ending, Replay, Source};
use serde_json::{Value, json};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use zcore::{MachineState, Rom, ZCore};
use zelda::SessionSnapshot;

/// The RAM facts kept beside each step: `$66F`, `$670`, bombs, keys, rupees, room kills, kill streak, Link's x, y,
/// the Bubble's sword-block timer (asm:SwordBlockedLongTimer).
const FACTS: [usize; 10] = [0x66F, 0x670, 0x658, 0x66E, 0x66D, 0x34F, 0x627, 0x70, 0x84, 0x4C];
/// RAM of the controller bytes: no game state (`reward_play::PADS`).
const PADS: std::ops::RangeInclusive<u16> = 0xF8..=0xFB;

type Facts = [u8; FACTS.len()];

fn state_error(e: impl std::fmt::Display) -> EnvError {
    EnvError::State(e.to_string())
}

/// `ROOT/triforce/states/<name>.state`, read only.
#[derive(Clone)]
struct Store {
    rom: Arc<Rom>,
    root: PathBuf,
}

impl StateStore<MachineState> for Store {
    fn load(&self, name: &str) -> Result<SessionSnapshot<MachineState>, EnvError> {
        self.decode(&self.bytes(name)?)
    }

    fn save(&self, _: &Path, _: &SessionSnapshot<MachineState>) -> Result<(), EnvError> {
        Err(state_error("read-only store"))
    }

    fn bytes(&self, name: &str) -> Result<Vec<u8>, EnvError> {
        let path = self.root.join(format!("triforce/states/{name}.state"));
        std::fs::read(&path).map_err(|e| state_error(format!("{}: {e}", path.display())))
    }

    fn encode(&self, snapshot: &SessionSnapshot<MachineState>) -> Result<Vec<u8>, EnvError> {
        Ok(zelda::state_file::encode(&self.rom, snapshot))
    }

    fn decode(&self, bytes: &[u8]) -> Result<SessionSnapshot<MachineState>, EnvError> {
        zelda::state_file::decode(&self.rom, bytes).map_err(state_error)
    }

    fn power_on(&self) -> Result<MachineState, EnvError> {
        Ok(ZCore::power_on(self.rom.clone()).snapshot())
    }
}

fn facts(ram: &[u8; 0x800]) -> Facts {
    FACTS.map(|addr| ram[addr])
}

fn terms(terms: &[(&'static str, f64)]) -> Value {
    Value::Object(terms.iter().map(|&(name, value)| (name.to_owned(), json!(value))).collect())
}

fn line(play: &RewardPlay<ZCore, Store>, r: &StepReport, pre: Facts) -> Value {
    let state = play.env().session().state();
    let mut out = json!({
        "i": r.index, "s": r.start, "e": r.end, "a": action_text(&r.action), "f": r.reading.frames,
        "ex": r.exact, "t": terms(&r.terms), "tot": r.total, "fam": r.family, "ep": r.episode, "rs": r.route_step,
        "ns": r.next_step, "room": room_name(r.room), "hp": [r.health.0, r.health.1], "pre": pre,
        "post": facts(zelda::Nes::ram(play.nes())), "en": state.active_enemies().count(),
        "obj": play.env().objective().map(|a| a.objective.kind.name()),
    });
    let o = out.as_object_mut().expect("an object");
    if r.masked {
        o.insert("mk".into(), json!(true));
    }
    if r.inside {
        o.insert("in".into(), json!(true));
    }
    if r.mismatch {
        o.insert("mm".into(), json!(true));
    }
    if let Some(n) = &r.network {
        o.insert("n".into(), json!([n.frames, n.total, terms(&n.terms), n.same_end]));
    }
    if let Some((ending, outcome)) = &r.ending {
        o.insert("end".into(), json!([ending, outcome]));
    }
    if let Some(error) = &r.error {
        o.insert("err".into(), json!(error));
    }
    if !r.reading.notes.is_empty() {
        o.insert("notes".into(), json!(r.reading.notes));
    }
    let g = &r.would_grant;
    if g.bombs != 0 || g.keys != 0 || g.rupees != 0 {
        o.insert("wg".into(), json!([g.bombs, g.keys, g.rupees]));
    }
    let items: Vec<Value> = state.items.iter().map(|it| json!([it.id, it.timer])).collect();
    if !items.is_empty() {
        o.insert("it".into(), json!(items));
    }
    if let Some(a) = play.env().objective() {
        o.insert("ob".into(), json!([a.objective.own_bombs, a.objective.bag_drops, a.objective.bombs_ahead]));
        if let Some(phi) = env::critic::potential(state, a.wavefront.as_deref()) {
            o.insert("phi".into(), json!(phi));
        }
    }
    out
}

/// The step as META `reward_play.steps` keeps it (`triforce.reward_play.Step.compact`).
fn compact(r: &StepReport) -> Value {
    let mut flags: Vec<String> = vec![if r.exact { "exact" } else { "near" }.into()];
    for (flag, on) in [("masked", r.masked), ("inside", r.inside), ("mismatch", r.mismatch)] {
        if on {
            flags.push(flag.into());
        }
    }
    if r.network.as_ref().is_some_and(|n| n.same_end) {
        flags.push("same end".into());
    }
    flags.extend(r.reading.notes.iter().map(|&note| note.to_owned()));
    let g = &r.would_grant;
    for (item, n) in [("bombs", g.bombs), ("keys", g.keys), ("rupees", g.rupees)] {
        if n > 0 {
            flags.push(format!("training grants {item}"));
        }
    }
    if let Some(error) = &r.error {
        flags.push(format!("error: {error}"));
    }
    let round = |v: f64| (v * 1e6).round() / 1e6;
    let net = r.network.as_ref().map(|n| json!([n.frames, round(n.total), terms(&n.terms)]));
    json!([r.index, r.start, r.end, action_text(&r.action), r.reading.frames, flags, net, room_name(r.room),
           r.route_step, r.family, r.episode, round(r.total), r.ending.as_ref().map(|(ending, _)| ending)])
}

fn option(args: &[String], name: &str) -> Option<PathBuf> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(PathBuf::from)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        return Err("usage: reward_score ROOT REPLAY OUT.jsonl [--replay-out RP.tfreplay --meta META.json]".into());
    }
    let (root, path, out_path) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]), PathBuf::from(&args[2]));
    let route = "d3first";
    let replay_out = option(&args, "--replay-out");
    let base_meta = match (&replay_out, option(&args, "--meta")) {
        (Some(_), Some(meta)) => Some(serde_json::from_str::<Value>(&std::fs::read_to_string(meta)?)?),
        (Some(_), None) => return Err("--replay-out needs --meta META.json".into()),
        _ => None,
    };
    let mut kept: Vec<Value> = Vec::new();
    let started = std::time::Instant::now();
    let rom = Rom::from_ines(&test_rom::bytes().ok_or("no ROM")?).map_err(|e| format!("the ROM: {e}"))?;
    let data = GameData::load(&root).map_err(|e| e.0)?;
    let replay = Replay::parse(std::fs::read(&path)?).map_err(|e| e.to_string())?;
    let Source::PowerOn { name, delay } = replay.source().map_err(|e| e.to_string())? else {
        return Err("the replay does not start from power on".into());
    };
    let (inputs, inputs2) = (replay.inputs(), replay.inputs2());
    let edits = replay.edits().collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    let cheats = replay.cheats().collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    let machine = || {
        (PoolNes::new(ZCore::power_on(rom.clone()), None), PoolStore(Store { rom: rom.clone(), root: root.clone() }))
    };
    let mut play = RewardPlay::new(data, route, machine(), Some(machine()))?;
    play.power_on(&name, delay)?;
    let first = play.frames();

    let mut out = BufWriter::new(std::fs::File::create(&out_path)?);
    let header = json!({"header": {
        "replay": path.display().to_string(), "root": root.display().to_string(), "route": route, "name": name,
        "delay": delay, "frames": replay.frames(), "first": first, "ending": replay.ending_name(),
        "edits": edits.iter().map(|e| json!([e.frame, e.addr, e.prev, e.value])).collect::<Vec<_>>(),
        "cheats": cheats.iter().map(|c| json!([c.frame, c.item, c.count])).collect::<Vec<_>>(),
    }});
    writeln!(out, "{header}")?;

    // The RAM facts before each frame played here (index: frame - first), after the frame's edits.
    let mut before: Vec<Facts> = Vec::with_capacity(inputs.len());
    let pre_of = |before: &[Facts], start: u32| before.get((start - first) as usize).copied().unwrap_or([0; FACTS.len()]);
    let (mut next_edit, mut bad_edits, mut steps, mut errors) = (0, 0u32, 0u64, 0u64);
    while next_edit < edits.len() && edits[next_edit].frame < first {
        next_edit += 1;
        bad_edits += 1;
    }
    for frame in first..replay.frames() {
        let pad = inputs[frame as usize];
        let pad2 = inputs2.get(frame as usize).copied().unwrap_or(0);
        if let Some(report) = play.close_before(pad) {
            steps += 1;
            errors += u64::from(report.error.is_some());
            writeln!(out, "{}", line(&play, &report, pre_of(&before, report.start)))?;
            if replay_out.is_some() {
                kept.push(compact(&report));
            }
        }
        while next_edit < edits.len() && edits[next_edit].frame == frame {
            let edit = edits[next_edit];
            if zelda::Nes::peek(play.nes(), edit.addr) != edit.prev {
                bad_edits += 1;
            }
            play.poke(edit.addr, edit.value);
            next_edit += 1;
        }
        before.push(facts(zelda::Nes::ram(play.nes())));
        play.play(pad, pad2);
    }
    if let Some(report) = play.flush() {
        steps += 1;
        errors += u64::from(report.error.is_some());
        writeln!(out, "{}", line(&play, &report, pre_of(&before, report.start)))?;
        if replay_out.is_some() {
            kept.push(compact(&report));
        }
    }
    if let (Some(target), Some(Value::Object(base))) = (&replay_out, base_meta) {
        let mut rec = play.nes().recorder().ok_or("nothing is recorded")?.clone();
        for (key, value) in base {
            rec.set_meta(&key, value);
        }
        rec.set_meta("reward_play", json!({
            "route": route, "hybrid": false, "reward_route": "d3first", "steps": kept, "marks": [],
            "scored_from": path.display().to_string(),
            "fields": ["index", "start", "end", "action", "frames", "flags", "network", "room", "route_step",
                       "family", "episode", "total", "ending"],
        }));
        let (end, step, _) = play.state_file(|_| {})?;
        let ending = Ending {
            kind: replay.ending(),
            result: String::new(),
            outcome: String::new(),
            reason: format!("scored copy of {}", path.display()),
        };
        let context = Context { step: step.and_then(|s| u16::try_from(s).ok()), ..Context::default() };
        std::fs::write(target, rec.finish(0, ending, context, &end))?;
    }

    let end = zelda::state_file::decode(&rom, replay.end_state().blob).map_err(|e| e.to_string())?;
    let differ: Vec<u16> = (0x0000..0x0800u16)
        .filter(|addr| !PADS.contains(addr) && end.machine.peek(*addr) != zelda::Nes::peek(play.nes(), *addr))
        .collect();
    let now = play.now();
    let seconds = started.elapsed().as_secs_f64();
    let footer = json!({"footer": {
        "frames": play.frames(), "steps": steps, "errors": errors, "unscored": now.unscored,
        "edits_applied": next_edit, "bad_edits": bad_edits, "end_ram_match": differ.is_empty(),
        "end_ram_differ": differ.len(), "end_ram_first": differ.iter().take(8).collect::<Vec<_>>(),
        "seconds": seconds, "frames_per_second": f64::from(replay.frames() - first) / seconds,
    }});
    writeln!(out, "{footer}")?;
    out.flush()?;
    eprintln!("{}: {footer}", path.display());
    Ok(())
}
