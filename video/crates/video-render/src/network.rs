//! The network that plays a run, seen deciding (`video/DESIGN.md` "The network"): a capture's per-decision arrays
//! (`video/py/trivideo/network_capture.py`: what it saw, its activations, its attention, the map's saliency, what it
//! chose) read back, and the renders drawn from them: the chart of the whole network ([`Chart`]), Link's attention
//! over the game ([`Attention`]: lines to the entities it attends to, or the map's saliency) and the danger it saw in
//! each choice ([`dangers`], drawn by `crate::controller::Pad`). Its weights are `crate::weights`.

use crate::Image;
use crate::canvas::{Live, LiveFrame};
use crate::hud::HudState;
use crate::replays::ReplayRender;
use crate::text::Font;
use anyhow::{Context, ensure};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use zelda::enums::ActionKind;

/// A replay's META as JSON text.
pub fn replay_meta(bytes: &[u8]) -> anyhow::Result<String> {
    let replay = replay::Replay::parse(bytes.to_vec()).context("read the replay")?;
    Ok(Value::Object(replay.meta().context("read the replay's META")?).to_string())
}

/// One gauge of the danger tray (`crate::controller::Pad::with_danger`): the kind of action it shows and P(Link is
/// hit) doing it N, S, W, E (None: not a choice then, masked), or as a whole for a kind with no direction (the
/// recorder).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Gauge {
    pub kind: Option<ActionKind>,
    pub ways: [Option<f32>; 4],
    pub whole: Option<f32>,
}

/// The danger the network saw at a decision, by the hit head recorded in the replay: moving, attacking (the sword,
/// or its beams when they fly) and using the B item (whichever it could use), each way at its most dangerous legal
/// duration (pressing that way and holding it: a 4-frame step beside a Darknut is safe where 16 frames of it are not).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Danger {
    /// The decision's replay frame.
    pub frame: u32,
    /// Move, attack, item.
    pub gauges: [Gauge; 3],
}

/// The B items' action kinds.
const ITEMS: [ActionKind; 6] = [
    ActionKind::Bomb,
    ActionKind::Boomerang,
    ActionKind::Arrow,
    ActionKind::Recorder,
    ActionKind::Food,
    ActionKind::Candle,
];

/// The danger the network saw at each decision of a replay (the file's `bytes`) that has a hit head's output.
pub fn dangers(bytes: &[u8]) -> anyhow::Result<Vec<Danger>> {
    let replay = replay::Replay::parse(bytes.to_vec()).context("read the replay")?;
    let mut out = Vec::new();
    for decision in replay.decisions().context("read the replay's decisions")? {
        let decision = decision.context("read a decision")?;
        if decision.danger.is_none() {
            continue;
        }
        // Joint index (kind * 8 + direction) * 4 + duration: a kind and direction's danger is its legal durations'
        // highest.
        let mut table = [[None::<f32>; 8]; 11];
        for (j, p) in decision.dangers() {
            let (kind, direction) = (usize::from(j / 32), usize::from(j / 4 % 8));
            if let Some(cell) = table.get_mut(kind).and_then(|row| row.get_mut(direction)) {
                *cell = Some(cell.map_or(p, |q| q.max(p)));
            }
        }
        let open = |kind: ActionKind| table[kind.index()].iter().any(Option::is_some);
        let gauge = |kind: ActionKind| {
            let row = table[kind.index()];
            let whole = (!zelda::actions::is_directional(kind)).then(|| row.iter().flatten().next().copied()).flatten();
            Gauge { kind: Some(kind), ways: [row[0], row[1], row[2], row[3]], whole }
        };
        let attack = if open(ActionKind::Beams) { ActionKind::Beams } else { ActionKind::Sword };
        let item = ITEMS.into_iter().find(|&k| open(k)).map_or_else(Gauge::default, gauge);
        out.push(Danger { frame: decision.frame, gauges: [gauge(ActionKind::Move), gauge(attack), item] });
    }
    Ok(out)
}

/// One array of a capture: its element type, its shape (decisions first) and its scale (a quantized one's value is
/// `q / 127 * scale` for int8, `q / 255 * scale` for uint8).
#[derive(Clone, Debug)]
struct Array {
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    scale: Option<f32>,
}

impl Array {
    fn element(&self) -> usize {
        match self.dtype.as_str() {
            "|u1" | "|i1" => 1,
            "<u2" => 2,
            _ => 4,
        }
    }

    /// Elements a decision.
    fn row(&self) -> usize {
        self.shape[1..].iter().product()
    }
}

/// A capture of a run's decisions (`network_capture.py capture`).
pub struct Capture {
    data: Vec<u8>,
    arrays: HashMap<String, Array>,
    /// The replay frame of each decision, increasing.
    pub frames: Vec<u32>,
    /// The header's `layout`: the trunk's parts, the action names, the parameter count.
    pub layout: Value,
}

impl std::fmt::Debug for Capture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Capture({} decisions)", self.frames.len())
    }
}

const MAGIC: &[u8] = b"TFNET1\n";

impl Capture {
    pub fn open(path: &Path) -> anyhow::Result<Capture> {
        let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Capture::parse(raw).with_context(|| format!("read {}", path.display()))
    }

    pub fn parse(raw: Vec<u8>) -> anyhow::Result<Capture> {
        ensure!(raw.starts_with(MAGIC), "not a network capture");
        let at = MAGIC.len();
        let length = u32::from_le_bytes(raw[at..at + 4].try_into()?) as usize;
        let header: Value = serde_json::from_slice(&raw[at + 4..at + 4 + length])?;
        let base = at + 4 + length;
        let mut arrays = HashMap::new();
        for a in header["arrays"].as_array().context("no arrays")? {
            let array = Array {
                dtype: a["dtype"].as_str().context("dtype")?.to_owned(),
                shape: a["shape"]
                    .as_array()
                    .context("shape")?
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|n| n as usize)
                    .collect(),
                offset: base + a["offset"].as_u64().context("offset")? as usize,
                scale: a["scale"].as_f64().map(|s| s as f32),
            };
            let end = array.offset + array.shape.iter().product::<usize>() * array.element();
            ensure!(end <= raw.len(), "{} runs past the file", a["name"]);
            arrays.insert(a["name"].as_str().context("name")?.to_owned(), array);
        }
        let decisions = header["decisions"].as_u64().context("decisions")? as usize;
        let mut capture = Capture { data: raw, arrays, frames: Vec::new(), layout: header["layout"].clone() };
        capture.frames = (0..decisions).map(|i| capture.u32s("frame", i)[0]).collect();
        ensure!(capture.frames.windows(2).all(|w| w[0] < w[1]), "the decisions' frames go forward");
        Ok(capture)
    }

    fn array(&self, name: &str) -> &Array {
        self.arrays.get(name).unwrap_or_else(|| panic!("the capture has no {name}"))
    }

    fn bytes(&self, name: &str, i: usize) -> &[u8] {
        let a = self.array(name);
        let n = a.row() * a.element();
        &self.data[a.offset + i * n..a.offset + (i + 1) * n]
    }

    /// The shape of one decision's row of `name`.
    pub fn shape(&self, name: &str) -> &[usize] {
        &self.array(name).shape[1..]
    }

    /// Decision `i`'s row of `name` as values (quantized ones scaled back).
    pub fn values(&self, name: &str, i: usize) -> Vec<f32> {
        let a = self.array(name);
        let raw = self.bytes(name, i);
        let scale = a.scale.unwrap_or(1.0);
        match a.dtype.as_str() {
            "|i1" => raw.iter().map(|&q| f32::from(q as i8) / 127.0 * scale).collect(),
            "|u1" => {
                let top = if a.scale.is_some() { scale } else { 255.0 };
                raw.iter().map(|&q| f32::from(q) / 255.0 * top).collect()
            }
            "<u2" => raw.as_chunks::<2>().0.iter().map(|b| f32::from(u16::from_le_bytes(*b))).collect(),
            "<f4" => raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            "<u4" => raw.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b) as f32).collect(),
            other => panic!("{other} is not a capture's element type"),
        }
    }

    /// Decision `i`'s row of `name`, values in 0..1 of the array's scale (-1..1 for a signed one): what colours
    /// show.
    pub fn levels(&self, name: &str, i: usize) -> Vec<f32> {
        let a = self.array(name);
        let raw = self.bytes(name, i);
        match a.dtype.as_str() {
            "|i1" => raw.iter().map(|&q| f32::from(q as i8) / 127.0).collect(),
            "|u1" => raw.iter().map(|&q| f32::from(q) / 255.0).collect(),
            _ => self.values(name, i),
        }
    }

    /// Decision `i`'s row of an exact byte array (tile classes, types, positions, the action).
    pub fn u8s(&self, name: &str, i: usize) -> &[u8] {
        self.bytes(name, i)
    }

    fn u32s(&self, name: &str, i: usize) -> Vec<u32> {
        self.bytes(name, i).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
    }

    /// The decision in force at replay frame `f`: the last one made on or before it.
    pub fn at(&self, f: u32) -> Option<usize> {
        self.frames.partition_point(|&d| d <= f).checked_sub(1)
    }

    /// How many decisions.
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }
}

// --- Drawing ---------------------------------------------------------------------------------------------------------

type Rgb = [u8; 3];

/// `colour` laid over pixel (x, y) of `image` with `alpha` (0-1; straight alpha).
fn blend(image: &mut Image, x: i32, y: i32, colour: Rgb, alpha: f32) {
    if x < 0 || y < 0 || x >= image.width as i32 || y >= image.height as i32 || alpha <= 0.0 {
        return;
    }
    let i = ((y as u32 * image.width + x as u32) * 4) as usize;
    let p = &mut image.rgba[i..i + 4];
    let a = alpha.min(1.0);
    let under = f32::from(p[3]) / 255.0;
    let out = a + under * (1.0 - a);
    for k in 0..3 {
        let c = (f32::from(colour[k]) * a + f32::from(p[k]) * under * (1.0 - a)) / out.max(1e-6);
        p[k] = c.round().clamp(0.0, 255.0) as u8;
    }
    p[3] = (out * 255.0).round() as u8;
}

/// A rectangle (x, y, width, height) filled with `colour` at `alpha`.
fn rect(image: &mut Image, (x, y, w, h): (f32, f32, f32, f32), colour: Rgb, alpha: f32) {
    let (x0, y0) = (x.round() as i32, y.round() as i32);
    let (x1, y1) = ((x + w).round().max(x.round() + 1.0) as i32, (y + h).round().max(y.round() + 1.0) as i32);
    for py in y0.max(0)..y1.min(image.height as i32) {
        for px in x0.max(0)..x1.min(image.width as i32) {
            blend(image, px, py, colour, alpha);
        }
    }
}

/// A line from `a` to `b`, `width` pixels wide with smooth edges and round ends.
fn line(image: &mut Image, a: (f32, f32), b: (f32, f32), width: f32, colour: Rgb, alpha: f32) {
    let r = width / 2.0;
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let length2 = (dx * dx + dy * dy).max(1e-6);
    let (x0, x1) = ((a.0.min(b.0) - r - 1.0).floor() as i32, (a.0.max(b.0) + r + 1.0).ceil() as i32);
    let (y0, y1) = ((a.1.min(b.1) - r - 1.0).floor() as i32, (a.1.max(b.1) + r + 1.0).ceil() as i32);
    for py in y0.max(0)..y1.min(image.height as i32) {
        for px in x0.max(0)..x1.min(image.width as i32) {
            let (qx, qy) = (px as f32 + 0.5 - a.0, py as f32 + 0.5 - a.1);
            let t = ((qx * dx + qy * dy) / length2).clamp(0.0, 1.0);
            let (ex, ey) = (qx - t * dx, qy - t * dy);
            let cover = (r + 0.5 - (ex * ex + ey * ey).sqrt()).clamp(0.0, 1.0);
            if cover > 0.0 {
                blend(image, px, py, colour, alpha * cover);
            }
        }
    }
}

/// A ring round (cx, cy), `radius` to its middle, `width` thick.
fn ring(image: &mut Image, (cx, cy): (f32, f32), radius: f32, width: f32, colour: Rgb, alpha: f32) {
    let reach = radius + width;
    for py in (cy - reach).floor() as i32..=(cy + reach).ceil() as i32 {
        for px in (cx - reach).floor() as i32..=(cx + reach).ceil() as i32 {
            let d = ((px as f32 + 0.5 - cx).powi(2) + (py as f32 + 0.5 - cy).powi(2)).sqrt();
            let cover = (width / 2.0 + 0.5 - (d - radius).abs()).clamp(0.0, 1.0);
            if cover > 0.0 {
                blend(image, px, py, colour, alpha * cover);
            }
        }
    }
}

/// A disc round (cx, cy).
fn disc(image: &mut Image, (cx, cy): (f32, f32), radius: f32, colour: Rgb, alpha: f32) {
    for py in (cy - radius - 1.0).floor() as i32..=(cy + radius + 1.0).ceil() as i32 {
        for px in (cx - radius - 1.0).floor() as i32..=(cx + radius + 1.0).ceil() as i32 {
            let d = ((px as f32 + 0.5 - cx).powi(2) + (py as f32 + 0.5 - cy).powi(2)).sqrt();
            let cover = (radius + 0.5 - d).clamp(0.0, 1.0);
            if cover > 0.0 {
                blend(image, px, py, colour, alpha * cover);
            }
        }
    }
}

fn lerp(a: [f32; 3], b: [f32; 3], s: f32) -> Rgb {
    std::array::from_fn(|k| (a[k] + (b[k] - a[k]) * s.clamp(0.0, 1.0)).round() as u8)
}

/// A signed level (-1..1) as a colour: blue for positive, orange for negative, black at 0 (the weights picture's).
fn signed(v: f32) -> Rgb {
    let s = v.abs().min(1.0).sqrt();
    if v >= 0.0 { lerp([0.0; 3], [38.0, 140.0, 255.0], s) } else { lerp([0.0; 3], [255.0, 140.0, 26.0], s) }
}

/// An unsigned level (0..1): black, blue, white.
fn level(v: f32) -> Rgb {
    let v = v.clamp(0.0, 1.0);
    const MID: [f32; 3] = [38.0, 120.0, 255.0];
    if v < 0.6 { lerp([0.0; 3], MID, v / 0.6) } else { lerp(MID, [255.0; 3], (v - 0.6) / 0.4) }
}

/// A saliency level (0..1): purple, orange, white (never red against green).
fn heat(v: f32) -> Rgb {
    let v = v.clamp(0.0, 1.0);
    if v < 0.5 {
        lerp([90.0, 20.0, 140.0], [255.0, 130.0, 20.0], v / 0.5)
    } else {
        lerp([255.0, 130.0, 20.0], [255.0, 250.0, 220.0], (v - 0.5) / 0.5)
    }
}

// --- Attention over the game -----------------------------------------------------------------------------------------

/// What [`Attention`] draws over a stretch of the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Show {
    /// Lines from Link to the entities he attends to.
    Entities,
    /// How much each part of the room moved the action taken (the map's saliency).
    Map,
}

/// Where the play area's rows start on the screen (the status bar's 64 rows above).
const PLAY_TOP: f32 = 64.0;
/// The entities' lines over the game.
const LINE: Rgb = [64, 224, 255];
/// The least share of Link's attention (of the most any entity gets) that draws a line.
const LEAST: f32 = 0.08;

/// Link's attention drawn over an overlay replay's play area (`video/DESIGN.md` "The network"), in the stretches of
/// the run `windows` names (replay frames `from..until`): the entities he attends to, each a line from Link as thick
/// and bright as its share of the last attention layer's Link row (its heads averaged, Link's own share left out),
/// following the entity frame by frame (each token matched to its object slot at the decision, `HudState::objects`);
/// or the map's saliency, a heat over the room. Each decision holds until the next.
pub struct Attention {
    replay: Arc<ReplayRender>,
    capture: Arc<Capture>,
    states: Arc<Vec<HudState>>,
    windows: Vec<(Show, u32, u32)>,
    detail: u32,
    /// The saliency picture of the last decision drawn.
    heat: Mutex<Option<(usize, Arc<Image>)>>,
}

impl std::fmt::Debug for Attention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Attention({:?}, {} windows)", self.replay, self.windows.len())
    }
}

impl Attention {
    pub fn new(
        replay: Arc<ReplayRender>,
        capture: Arc<Capture>,
        states: Arc<Vec<HudState>>,
        windows: Vec<(Show, u32, u32)>,
        detail: u32,
    ) -> Attention {
        Attention { replay, capture, states, windows, detail: detail.max(1), heat: Mutex::new(None) }
    }

    fn shown(&self, f: u32) -> Option<Show> {
        self.windows.iter().find(|(_, from, until)| (*from..*until).contains(&f)).map(|(show, _, _)| *show)
    }

    /// Decision `i`'s attention on each of its entity tokens: the last layer's Link row, its heads averaged.
    pub fn shares(&self, i: usize) -> Vec<f32> {
        let a = self.capture.levels("attention", i);
        let [layers, heads, tokens] = self.capture.shape("attention") else { return Vec::new() };
        let last = (layers - 1) * heads * tokens;
        (1..*tokens).map(|j| (0..*heads).map(|h| a[last + h * tokens + j]).sum::<f32>() / *heads as f32).collect()
    }

    /// Each attended entity at replay frame `f` of decision `i`: its centre in the play area and its share (of the
    /// most any entity gets).
    pub fn targets(&self, i: usize, f: u32) -> Vec<((f32, f32), f32)> {
        let shares = self.shares(i);
        let most = shares.iter().copied().fold(0.0f32, f32::max);
        if most <= 0.0 {
            return Vec::new();
        }
        let xy = self.capture.u8s("entity_xy", i);
        let present = self.capture.u8s("entity_present", i);
        let then = self.states.get(self.capture.frames[i] as usize).copied().unwrap_or_default();
        let now = self.states.get(f as usize).copied().unwrap_or_default();
        let mut out = Vec::new();
        for (j, share) in shares.iter().enumerate() {
            let share = share / most;
            if present.get(j) != Some(&1) || share < LEAST {
                continue;
            }
            let (tx, ty) = (f32::from(xy[2 * j]), f32::from(xy[2 * j + 1]));
            // The object slot at the token's place when the decision was made; where it is now while it holds the
            // same object, else where the token saw it.
            let slot = (1..then.objects.len())
                .filter(|&s| then.objects[s][0] != 0)
                .map(|s| {
                    let [_, x, y] = then.objects[s];
                    (s, (f32::from(x) - tx).abs() + (f32::from(y) - PLAY_TOP - ty).abs())
                })
                .filter(|(_, d)| *d <= 6.0)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(s, _)| s);
            let (x, y) = match slot {
                Some(s) if now.objects[s][0] == then.objects[s][0] => {
                    (f32::from(now.objects[s][1]), f32::from(now.objects[s][2]) - PLAY_TOP)
                }
                _ => (tx, ty),
            };
            out.push(((x + 8.0, y + 9.0), share));
        }
        out
    }

    /// Link's centre in the play area at replay frame `f`.
    fn link(&self, f: u32) -> (f32, f32) {
        let now = self.states.get(f as usize).copied().unwrap_or_default();
        (f32::from(now.objects[0][1]) + 8.0, f32::from(now.objects[0][2]) - PLAY_TOP + 9.0)
    }

    fn saliency(&self, i: usize) -> Arc<Image> {
        let mut kept = self.heat.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((at, image)) = kept.as_ref()
            && *at == i
        {
            return Arc::clone(image);
        }
        // Each decision's own scale: where it looked most is full, the rest by its share of that.
        let s = self.capture.levels("saliency", i);
        let most = s.iter().copied().fold(1e-6f32, f32::max);
        let s: Vec<f32> = s.iter().map(|v| v / most).collect();
        let [rows, cols] = self.capture.shape("saliency") else { return Arc::new(Image::new(1, 1)) };
        let (rows, cols) = (*rows, *cols);
        let d = self.detail as f32;
        let mut image = Image::new(256 * self.detail, 176 * self.detail);
        let cell = 256.0 / cols as f32;
        let at = |r: usize, c: usize| s[r.min(rows - 1) * cols + c.min(cols - 1)];
        for py in 0..image.height {
            for px in 0..image.width {
                // Bilinear between the cells' centres.
                let gx = ((px as f32 + 0.5) / d / cell - 0.5).max(0.0);
                let gy = ((py as f32 + 0.5) / d / cell - 0.5).max(0.0);
                let (c0, r0) = (gx.floor() as usize, gy.floor() as usize);
                let (fx, fy) = (gx.fract(), gy.fract());
                let top = at(r0, c0) * (1.0 - fx) + at(r0, c0 + 1) * fx;
                let bottom = at(r0 + 1, c0) * (1.0 - fx) + at(r0 + 1, c0 + 1) * fx;
                let v = top * (1.0 - fy) + bottom * fy;
                blend(&mut image, px as i32, py as i32, heat(v), ((v - 0.12) / 0.88).clamp(0.0, 1.0).powf(0.9) * 0.8);
            }
        }
        let image = Arc::new(image);
        *kept = Some((i, Arc::clone(&image)));
        image
    }

    fn draw(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        let Some(f) = self.replay.replay_frame(t)? else { return Ok(None) };
        let (Some(show), Some(i)) = (self.shown(f), self.capture.at(f)) else { return Ok(None) };
        // Only while Link plays in the room the decision was made in: from a scroll's first frame (when the game
        // leaves play mode at the screen's edge) nothing is drawn, so nothing of the room left is ringed in the next.
        let state = |f: u32| self.states.get(f as usize).copied().unwrap_or_default();
        let (now, then) = (state(f), state(self.capture.frames[i]));
        if now.mode != zelda::executor::MODE_GAMEPLAY || (now.level, now.room) != (then.level, then.room) {
            return Ok(None);
        }
        let Some((px, py, _, _)) = Live::place(&*self.replay, t)? else { return Ok(None) };
        let d = self.detail as f32;
        let image = match show {
            Show::Map => self.saliency(i),
            Show::Entities => {
                let mut image = Image::new(256 * self.detail, 176 * self.detail);
                let link = self.link(f);
                let at = |(x, y): (f32, f32)| (x * d, y * d);
                for (target, share) in self.targets(i, f) {
                    let alpha = 0.3 + 0.7 * share;
                    line(&mut image, at(link), at(target), (0.75 + 2.25 * share) * d, LINE, alpha);
                    ring(&mut image, at(target), 9.5 * d, (0.6 + 1.2 * share) * d, LINE, alpha);
                }
                ring(&mut image, at(link), 9.5 * d, 1.2 * d, [255, 255, 255], 0.8);
                Arc::new(image)
            }
        };
        Ok(Some(LiveFrame { image, x: px * self.detail as i32, y: py * self.detail as i32 }))
    }
}

impl Live for Attention {
    fn size(&self) -> (u32, u32) {
        Live::size(&*self.replay)
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        self.draw(t)
    }

    fn place(&self, t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
        Ok(self.draw(t)?.map(|f| (f.x, f.y, f.image.width, f.image.height)))
    }

    fn detail(&self) -> u32 {
        self.detail
    }
}

// --- The chart -------------------------------------------------------------------------------------------------------

/// The chart's design size: it is drawn at its own size, everything scaled from this.
const DESIGN: (f32, f32) = (1920.0, 1080.0);
/// Frames a new decision takes to sweep through the chart's boxes (a decision comes every 16 frames or so).
const FLOW: f32 = 18.0;
/// A box's sweep starts this much of FLOW after the box before it and takes this much of it.
const STAGGER: f32 = 0.1;
const SWEEP: f32 = 0.5;
const BOX_TOP: [f32; 3] = [24.0, 32.0, 54.0];
const BOX_BOTTOM: [f32; 3] = [11.0, 15.0, 28.0];
const BOX_EDGE: [u8; 4] = [52, 64, 104, 255];
const TITLE: [u8; 4] = [232, 196, 104, 255];
const MUTED: [u8; 4] = [138, 148, 176, 255];
const TEXT: [u8; 4] = [236, 238, 246, 255];
const CHOSEN: Rgb = [232, 196, 104];
/// A choice's bar or arrow when it is not the one taken.
const BAR: Rgb = [38, 140, 255];

/// A tile class's colour (`zelda::tiles::TileClass`): floor dark, walls grey, water blue, doors gold, the rest by kind.
fn tile_colour(class: u8) -> Rgb {
    match class {
        0 => [26, 30, 44],
        1 => [110, 114, 128],
        2 => [40, 90, 200],
        3..=6 => [200, 160, 70],
        7 | 8 => [150, 100, 60],
        9 => [150, 80, 170],
        10 | 13 => [180, 180, 190],
        11 => [240, 240, 240],
        12 => [0, 0, 0],
        _ => [130, 140, 170],
    }
}

/// The chart's columns (design x from, to) and their titles.
const COLUMNS: [(f32, f32, &str); 6] = [
    (20.0, 360.0, "SEES"),
    (370.0, 650.0, "TILE FILTERS"),
    (660.0, 940.0, "ATTENTION"),
    (950.0, 1030.0, "TRUNK"),
    (1040.0, 1580.0, "THINKS"),
    (1590.0, 1900.0, "DECIDES"),
];
const BOX_Y: (f32, f32) = (80.0, 1060.0);
/// The trunk's column: its numbers top to bottom.
const TRUNK: (f32, f32, f32, f32) = (968.0, 122.0, 44.0, 918.0);
/// The towers' rows (policy, value, hit: design y) and layers' columns (design x); a cell's size.
const TOWER_Y: [f32; 3] = [170.0, 470.0, 790.0];
const LAYER_X: [f32; 3] = [1080.0, 1250.0, 1420.0];
const CELL: f32 = 4.0;

/// The whole network deciding, a panel (`video/DESIGN.md` "The network"): what it sees (the tile grid with the
/// entities and Link on it, the entity tokens, its input numbers), the grid encoder's filters, Link's attention, the
/// trunk, the three towers (the strongest links between their layers drawn), and what it decides (the actions'
/// probabilities, the direction, the duration, the value, the danger of every action). Frame `t` shows the decision in
/// force at replay frame `frames[t]`; a new decision sweeps in left to right over [`FLOW`] frames.
pub struct Chart {
    capture: Arc<Capture>,
    states: Arc<Vec<HudState>>,
    frames: Arc<[u32]>,
    font: Arc<Font>,
    width: u32,
    height: u32,
    base: Image,
    drawn: Mutex<Vec<(usize, Arc<Image>)>>,
}

impl std::fmt::Debug for Chart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Chart({} x {}, {:?})", self.width, self.height, self.capture)
    }
}

impl Chart {
    pub fn new(
        capture: Arc<Capture>,
        states: Arc<Vec<HudState>>,
        frames: Arc<[u32]>,
        font: Arc<Font>,
        (width, height): (u32, u32),
    ) -> Chart {
        let mut chart = Chart {
            capture,
            states,
            frames,
            font,
            width: width.max(1),
            height: height.max(1),
            base: Image::new(1, 1),
            drawn: Mutex::new(Vec::new()),
        };
        chart.base = chart.draw_base();
        chart
    }

    fn k(&self) -> f32 {
        self.width as f32 / DESIGN.0
    }

    fn text(&self, image: &mut Image, s: &str, size: f32, x: f32, baseline: f32, colour: [u8; 4]) {
        let k = self.k();
        self.font.draw(image, s, (size * k).max(8.0), x * k, baseline * k, colour);
    }

    fn rect(&self, image: &mut Image, (x, y, w, h): (f32, f32, f32, f32), colour: Rgb, alpha: f32) {
        let k = self.k();
        rect(image, (x * k, y * k, w * k, h * k), colour, alpha);
    }

    fn line(&self, image: &mut Image, a: (f32, f32), b: (f32, f32), width: f32, colour: Rgb, alpha: f32) {
        let k = self.k();
        line(image, (a.0 * k, a.1 * k), (b.0 * k, b.1 * k), (width * k).max(0.6), colour, alpha);
    }

    /// The black, the columns' boxes and titles, the towers' labels: what every decision is drawn over.
    fn draw_base(&self) -> Image {
        let k = self.k();
        let mut image = Image::new(self.width, self.height);
        for p in image.rgba.as_chunks_mut::<4>().0 {
            *p = [0, 0, 0, 255];
        }
        for (x0, x1, title) in COLUMNS {
            let size = 16.0f32.min((x1 - x0 - 24.0) / title.len() as f32);
            let r = (x0 * k, BOX_Y.0 * k, x1 * k, BOX_Y.1 * k);
            let (top, h) = (r.1, r.3 - r.1);
            crate::splits::fill_rounded(&mut image, r, 10.0 * k, |y| {
                let s = ((y - top) / h).clamp(0.0, 1.0);
                let c = |i: usize| (BOX_TOP[i] + (BOX_BOTTOM[i] - BOX_TOP[i]) * s).round() as u8;
                [c(0), c(1), c(2), 255]
            });
            crate::splits::stroke_rounded(&mut image, r, 10.0 * k, (2.0 * k).max(1.0), BOX_EDGE);
            self.text(&mut image, title, size, x0 + 12.0, BOX_Y.0 + 28.0, TITLE);
        }
        self.text(&mut image, "THE NETWORK DECIDING", 28.0, 24.0, 56.0, TITLE);
        let parameters = self.capture.layout["parameters"].as_u64().unwrap_or(0);
        self.text(&mut image, &format!("{} PARAMETERS", grouped(parameters)), 16.0, 1500.0, 56.0, MUTED);
        for (n, x) in LAYER_X.iter().enumerate() {
            self.text(&mut image, &format!("LAYER {}", n + 1), 12.0, *x + 20.0, 140.0, MUTED);
        }
        for (name, y) in ["POLICY", "VALUE", "DANGER"].iter().zip(TOWER_Y) {
            self.text(&mut image, name, 12.0, 1052.0, y - 8.0, MUTED);
        }
        self.text(&mut image, "LAYER 1", 12.0, 382.0, 122.0, MUTED);
        self.text(&mut image, "LAYER 2", 12.0, 382.0, 328.0, MUTED);
        self.text(&mut image, "LAYER 3", 12.0, 382.0, 520.0, MUTED);
        self.text(&mut image, "ENTITIES", 12.0, 34.0, 372.0, MUTED);
        self.text(&mut image, "NUMBERS IN", 12.0, 34.0, 690.0, MUTED);
        self.text(&mut image, "TOKENS", 12.0, 672.0, 812.0, MUTED);
        for (title, y) in [("ACTION", 122.0), ("DIRECTION", 488.0), ("DURATION", 718.0), ("VALUE", 860.0),
                           ("DANGER", 936.0)] {
            self.text(&mut image, title, 12.0, 1604.0, y, MUTED);
        }
        image
    }

    /// Where a tower cell's centre is (design pixels): `tower` 0 policy, 1 value, 2 hit; its `layer` and index.
    fn cell(tower: usize, layer: usize, n: usize) -> (f32, f32) {
        let cols = if tower == 2 { 16 } else { 32 };
        let x0 = LAYER_X[layer] + if tower == 2 { 32.0 } else { 0.0 };
        (x0 + (n % cols) as f32 * CELL + CELL / 2.0, TOWER_Y[tower] + (n / cols) as f32 * CELL + CELL / 2.0)
    }

    /// Where trunk number `n` is (design pixels).
    fn trunk_at(&self, n: usize) -> (f32, f32) {
        let (x, y, w, h) = TRUNK;
        let count = self.capture.shape("trunk")[0].max(1);
        (x + w / 2.0, y + (n as f32 + 0.5) * h / count as f32)
    }

    /// Decision `i` drawn over the base.
    fn draw_decision(&self, i: usize) -> Image {
        let c = &self.capture;
        let mut image = self.base.clone();
        let n = c.len();
        let title = format!("DECISION {} OF {}  ·  FRAME {}", i + 1, n, c.frames[i]);
        self.text(&mut image, &title, 16.0, 520.0, 56.0, MUTED);
        let state = self.states.get(c.frames[i] as usize).copied().unwrap_or_default();
        let shares: Vec<f32> = {
            let a = c.levels("attention", i);
            let [layers, heads, tokens] = c.shape("attention") else { return image };
            let last = (layers - 1) * heads * tokens;
            (1..*tokens).map(|j| (0..*heads).map(|h| a[last + h * tokens + j]).sum::<f32>() / *heads as f32).collect()
        };
        let most = shares.iter().copied().fold(1e-6f32, f32::max);
        let present = c.u8s("entity_present", i);
        let xy = c.u8s("entity_xy", i);
        let types = c.u8s("entity_types", i);

        // SEES: the grid, the entities on it (as bright as their attention), Link.
        let grid = c.u8s("grid", i);
        let [rows, cols] = c.shape("grid") else { return image };
        let (gx, gy, cell) = (40.0, 125.0, 10.0);
        for r in 0..*rows {
            for q in 0..*cols {
                let cell_box = (gx + q as f32 * cell, gy + r as f32 * cell, cell, cell);
                self.rect(&mut image, cell_box, tile_colour(grid[r * cols + q]), 1.0);
            }
        }
        let on_grid = |x: f32, y: f32| (gx + (x + 8.0) * cell / 8.0, gy + (y + 8.0) * cell / 8.0);
        for j in 0..shares.len() {
            if present.get(j) == Some(&1) {
                let (x, y) = on_grid(f32::from(xy[2 * j]), f32::from(xy[2 * j + 1]));
                let s = shares[j] / most;
                let k = self.k();
                disc(&mut image, (x * k, y * k), 6.0 * k, LINE, 0.35 + 0.65 * s);
            }
        }
        let (lx, ly) = on_grid(f32::from(state.objects[0][1]), f32::from(state.objects[0][2]) - PLAY_TOP);
        let k = self.k();
        disc(&mut image, (lx * k, ly * k), 6.5 * k, [255, 255, 255], 1.0);
        // The entity tokens: their place in the list, their type, their share of Link's attention.
        for (j, share) in shares.iter().enumerate() {
            let y = 390.0 + j as f32 * 22.0;
            let on = present.get(j) == Some(&1);
            let colour = if on { TEXT } else { [70, 74, 90, 255] };
            let label = format!("{:>2} {:02X}", j + 1, types.get(j).copied().unwrap_or(0));
            self.text(&mut image, &label, 12.0, 34.0, y + 12.0, colour);
            if on {
                self.rect(&mut image, (120.0, y + 2.0, 220.0 * share / most, 12.0), LINE, 0.85);
            }
        }
        // The numbers in: each block of the trunk after the room, Link's token and the grid, a strip of cells.
        let trunk = c.levels("trunk", i);
        let parts: Vec<(String, usize)> = c.layout["trunk"]
            .as_array()
            .map(|a| a.iter().filter_map(|p| Some((p[0].as_str()?.to_owned(), p[1].as_u64()? as usize))).collect())
            .unwrap_or_default();
        let (mut at, mut y) = (0usize, 708.0);
        // The first three blocks (the room, Link's attention, the grid's filters) are drawn in their own columns.
        for (n, (name, width)) in parts.iter().enumerate() {
            if n >= 3 {
                self.text(&mut image, &name.replace('_', " ").to_uppercase(), 10.0, 34.0, y + 9.0, MUTED);
                let w = (300.0 / *width as f32).min(6.0);
                for q in 0..*width {
                    let v = trunk.get(at + q).copied().unwrap_or(0.0);
                    self.rect(&mut image, (40.0 + q as f32 * w, y + 13.0, w, 12.0), signed(v), 1.0);
                }
                y += 36.0;
            }
            at += width;
        }

        // TILE FILTERS: the first layer's map, then each channel of the second and the third.
        let conv0 = c.levels("conv0", i);
        for r in 0..*rows {
            for q in 0..*cols {
                let cell_box = (382.0 + q as f32 * 8.0, 130.0 + r as f32 * 8.0, 8.0, 8.0);
                self.rect(&mut image, cell_box, level(conv0[r * cols + q]), 1.0);
            }
        }
        for (name, top, px) in [("conv1", 336.0, 2.0), ("conv2", 528.0, 4.0)] {
            let v = c.levels(name, i);
            let [channels, h, w] = c.shape(name) else { continue };
            let (tw, th) = (*w as f32 * px, *h as f32 * px);
            for ch in 0..*channels {
                let (ox, oy) = (382.0 + (ch % 6) as f32 * (tw + 4.0), top + (ch / 6) as f32 * (th + 4.0));
                for r in 0..*h {
                    for q in 0..*w {
                        let cell_box = (ox + q as f32 * px, oy + r as f32 * px, px, px);
                        self.rect(&mut image, cell_box, level(v[(ch * h + r) * w + q]), 1.0);
                    }
                }
            }
        }

        // ATTENTION: Link and his tokens, the last layer's share as lines; the tokens' states below.
        let link_node = (700.0, 470.0);
        for (j, share) in shares.iter().enumerate() {
            let node = (900.0, 150.0 + j as f32 * 55.0);
            let on = present.get(j) == Some(&1);
            if on {
                let s = share / most;
                self.line(&mut image, link_node, node, 0.75 + 5.0 * s, LINE, 0.25 + 0.75 * s);
            }
            let k = self.k();
            ring(&mut image, (node.0 * k, node.1 * k), 10.0 * k, 2.0 * k, if on { LINE } else { [70, 74, 90] }, 1.0);
            let colour = if on { TEXT } else { MUTED };
            self.text(&mut image, &format!("{}", j + 1), 10.0, node.0 + 16.0, node.1 + 5.0, colour);
        }
        disc(&mut image, (link_node.0 * k, link_node.1 * k), 14.0 * k, [255, 255, 255], 1.0);
        self.text(&mut image, "LINK", 12.0, link_node.0 - 22.0, link_node.1 + 34.0, TEXT);
        let tokens = c.levels("tokens", i);
        if let [layers, count, width] = c.shape("tokens") {
            let last = (layers - 1) * count * width;
            for t in 0..*count {
                for q in 0..*width {
                    let cell_box = (672.0 + q as f32 * 2.0, 822.0 + t as f32 * 12.0, 2.0, 11.0);
                    self.rect(&mut image, cell_box, signed(tokens[last + t * width + q]), 1.0);
                }
            }
        }

        // TRUNK: its numbers top to bottom.
        let count = trunk.len().max(1);
        let (tx, ty, tw, th) = TRUNK;
        for (q, v) in trunk.iter().enumerate() {
            let band = th / count as f32;
            self.rect(&mut image, (tx, ty + q as f32 * band, tw, band + 0.5), signed(*v), 1.0);
        }

        // THINKS: each tower's layers as cells, the strongest links into each layer.
        let towers = ["policy_tower", "value_tower", "hit_tower"];
        let src = c.values("edge_src", i);
        let dst = c.values("edge_dst", i);
        let weight = c.levels("edge_w", i);
        let edges = c.shape("edge_src")[1];
        for (tower, name) in towers.iter().enumerate() {
            for layer in 0..3 {
                let pair = tower * 3 + layer;
                for e in 0..edges {
                    let k = pair * edges + e;
                    let (s, d, w) = (src[k] as usize, dst[k] as usize, weight[k]);
                    let from = if layer == 0 {
                        if s < count { self.trunk_at(s) } else { (1740.0, 960.0) }
                    } else {
                        Chart::cell(tower, layer - 1, s)
                    };
                    self.line(&mut image, from, Chart::cell(tower, layer, d), 0.8, signed(w), 0.12 + 0.45 * w.abs());
                }
            }
            let v = c.levels(name, i);
            let width = c.shape(name)[1];
            for layer in 0..3 {
                for q in 0..width {
                    let (x, y) = Chart::cell(tower, layer, q);
                    let colour = signed(v[layer * width + q]);
                    self.rect(&mut image, (x - CELL / 2.0, y - CELL / 2.0, CELL - 0.5, CELL - 0.5), colour, 1.0);
                }
            }
        }

        // DECIDES: the actions, the direction, the duration, the value, the danger.
        let action = c.u8s("action", i);
        let kinds: Vec<String> = c.layout["kinds"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect())
            .unwrap_or_default();
        let kind_p = c.levels("kind_p", i);
        for (q, p) in kind_p.iter().enumerate() {
            let y = 134.0 + q as f32 * 30.0;
            let chosen = q == usize::from(action[0]);
            let name = kinds.get(q).map_or("?", String::as_str);
            self.text(&mut image, name, 12.0, 1604.0, y + 14.0, if chosen { TITLE } else { TEXT });
            self.rect(&mut image, (1730.0, y + 2.0, 150.0, 14.0), [40, 46, 70], 1.0);
            self.rect(&mut image, (1730.0, y + 2.0, 150.0 * p, 14.0), if chosen { CHOSEN } else { BAR }, 1.0);
        }
        let direction_p = c.levels("direction_p", i);
        let centre = (1745.0, 610.0);
        let ways = [(0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)]
            .into_iter()
            .chain([(-0.7, -0.7), (0.7, -0.7), (-0.7, 0.7), (0.7, 0.7)]);
        for (q, (dx, dy)) in ways.enumerate() {
            let p = direction_p.get(q).copied().unwrap_or(0.0);
            let reach = 14.0 + 86.0 * p;
            let chosen = q == usize::from(action[1]);
            let tip = (centre.0 + dx * reach, centre.1 + dy * reach);
            self.line(&mut image, centre, tip, 3.0 + 7.0 * p, if chosen { CHOSEN } else { BAR }, 0.35 + 0.65 * p);
        }
        disc(&mut image, (centre.0 * k, centre.1 * k), 6.0 * k, [255, 255, 255], 1.0);
        let duration_p = c.levels("duration_p", i);
        for (q, (label, p)) in ["4F", "8F", "16F", "32F"].iter().zip(duration_p.iter()).enumerate() {
            let y = 730.0 + q as f32 * 28.0;
            let chosen = q == usize::from(action[2]);
            self.text(&mut image, label, 12.0, 1604.0, y + 14.0, if chosen { TITLE } else { TEXT });
            self.rect(&mut image, (1660.0, y + 2.0, 220.0, 14.0), [40, 46, 70], 1.0);
            self.rect(&mut image, (1660.0, y + 2.0, 220.0 * p, 14.0), if chosen { CHOSEN } else { BAR }, 1.0);
        }
        let value = c.values("value", i)[0];
        self.text(&mut image, &format!("{value:.1}"), 24.0, 1604.0, 900.0, TEXT);
        let hit = c.levels("hit_p", i);
        for (q, p) in hit.iter().enumerate() {
            let (kind, rest) = (q / 32, q % 32);
            let cell_box = (1604.0 + rest as f32 * 8.5, 946.0 + kind as f32 * 9.0, 8.0, 8.5);
            self.rect(&mut image, cell_box, heat(*p), 0.25 + 0.75 * p.sqrt());
        }
        image
    }

    fn decision(&self, i: usize) -> Arc<Image> {
        let kept = {
            let drawn = self.drawn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            drawn.iter().find(|(d, _)| *d == i).map(|(_, image)| Arc::clone(image))
        };
        if let Some(image) = kept {
            return image;
        }
        let image = Arc::new(self.draw_decision(i));
        let mut drawn = self.drawn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        drawn.push((i, Arc::clone(&image)));
        if drawn.len() > 4 {
            drawn.remove(0);
        }
        image
    }

    /// Frame `t`'s picture: the decision in force, swept into each box over the one before, box by box in the
    /// order the network computes (each box [`STAGGER`] of the sweep after the one before it, taking [`SWEEP`] of
    /// it); the title and the frame number change at once.
    pub fn picture(&self, t: u64) -> Arc<Image> {
        let shown = usize::try_from(t).ok().and_then(|t| self.frames.get(t)).or(self.frames.last()).copied();
        let Some(i) = shown.and_then(|f| self.capture.at(f)) else { return Arc::new(self.base.clone()) };
        let f = shown.unwrap_or(0);
        let now = self.decision(i);
        let s = (f - self.capture.frames[i]) as f32 / FLOW;
        if s >= 1.0 || i == 0 {
            return now;
        }
        let before = self.decision(i - 1);
        let mut out = (*now).clone();
        let k = self.k();
        let row = self.width as usize * 4;
        let (y0, y1) = ((BOX_Y.0 * k) as usize, ((BOX_Y.1 * k) as usize).min(self.height as usize));
        for (c, (x0, x1, _)) in COLUMNS.iter().enumerate() {
            let local = ((s - c as f32 * STAGGER) / SWEEP).clamp(0.0, 1.0);
            if local >= 1.0 {
                continue;
            }
            // Right of the box's sweep: still the decision before.
            let (left, right) = ((x0 * k) as usize, ((x1 * k) as usize).min(self.width as usize));
            let split = left + ((right - left) as f32 * local).round() as usize;
            for y in y0..y1 {
                let (a, b) = (y * row + split * 4, y * row + right * 4);
                out.rgba[a..b].copy_from_slice(&before.rgba[a..b]);
            }
            // The sweep's edge, a soft bright band inside the box.
            if local > 0.0 {
                let band = 24.0 * k;
                let inset = (4.0 * k) as i32;
                for y in (y0 as i32 + inset)..(y1 as i32 - inset) {
                    for dx in -(band as i32)..=0 {
                        let x = split as i32 + dx;
                        if x >= left as i32 + inset && x < right as i32 - inset {
                            blend(&mut out, x, y, [180, 220, 255], 0.35 * (1.0 + dx as f32 / band));
                        }
                    }
                }
            }
        }
        Arc::new(out)
    }
}

impl Live for Chart {
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        Ok(Some(LiveFrame { image: self.picture(t), x: 0, y: 0 }))
    }

    fn place(&self, _t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
        Ok(Some((0, 0, self.width, self.height)))
    }

    fn in_order(&self) -> bool {
        false
    }
}

/// `n` with its thousands apart: 4,960,772.
pub(crate) fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let parts: Vec<&str> = digits.as_bytes().rchunks(3).rev().map(|c| std::str::from_utf8(c).unwrap_or("")).collect();
    parts.join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A capture as `network_capture.py` writes one: the magic, the header's length, the header, the arrays.
    fn file(header: &Value, data: &[u8]) -> Vec<u8> {
        let text = header.to_string();
        let mut raw = MAGIC.to_vec();
        raw.extend((text.len() as u32).to_le_bytes());
        raw.extend(text.as_bytes());
        raw.extend(data);
        raw
    }

    #[test]
    fn a_capture_reads_back_scaled_and_finds_the_decision_in_force() {
        let header = serde_json::json!({"decisions": 2, "layout": {"parameters": 5}, "arrays": [
            {"name": "frame", "dtype": "<u4", "shape": [2], "offset": 0, "scale": null},
            {"name": "trunk", "dtype": "|i1", "shape": [2, 2], "offset": 8, "scale": 2.0},
            {"name": "kind_p", "dtype": "|u1", "shape": [2, 1], "offset": 12, "scale": 1.0}]});
        let mut data = [100u32.to_le_bytes(), 160u32.to_le_bytes()].concat();
        data.extend([127u8, (-127i8) as u8, 0, 64, 255, 51]);
        let capture = Capture::parse(file(&header, &data)).unwrap();
        assert_eq!(capture.frames, [100, 160]);
        assert_eq!(capture.values("trunk", 0), [2.0, -2.0]);
        assert_eq!(capture.levels("trunk", 0), [1.0, -1.0], "levels: the share of the scale");
        assert_eq!(capture.values("kind_p", 1), [0.2]);
        assert_eq!(capture.shape("trunk"), [2]);
        let decisions = [capture.at(99), capture.at(100), capture.at(159), capture.at(400)];
        assert_eq!(decisions, [None, Some(0), Some(0), Some(1)]);
        let short = file(&header, &data[..13]);
        assert!(Capture::parse(short).is_err(), "an array past the file's end is refused");
    }

    #[test]
    fn thousands_are_grouped() {
        assert_eq!([grouped(0), grouped(999), grouped(4_960_772)], ["0", "999", "4,960,772"]);
    }
}
