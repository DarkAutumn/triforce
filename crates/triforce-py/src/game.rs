//! `Game`: one game session for tools and tests (`GameSession` + the emulator surface `play` needs), and the
//! frozen `GameState` / `Change` / `Snapshot` copies it hands out.

use crate::context::{self, TfzStore};
use crate::convert::{action_indices, extract_action, room_of};
use crate::describe;
use crate::errors::{RenderDisabledError, StateFormatError};
use crate::signals::interruptible;
use numpy::{PyArray, PyArray1, PyArrayMethods};
use parking_lot::Mutex;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use zcore::{MachineState, ZCore, state_file};
use zelda::enums::Direction;
use zelda::executor::buttons;
use zelda::game::GameView;
use zelda::{
    ActionKind, ActionMask, Change, LoadOptions, MASK_SIZE, Session, SessionSnapshot, Var,
    ZeldaError,
};

pub const FRAME_SHAPE: [usize; 3] = [240, 256, 3];
pub const FRAME_BYTES: usize = 240 * 256 * 3;
/// `Game.press` emulates this many frames (about a minute of play) between Ctrl-C checks.
const PRESS_CHUNK: u32 = 3600;

pub fn zelda_err(e: ZeldaError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// RGB of `core`'s last rendered frame into `out` (`FRAME_BYTES`); false if it wasn't rendered.
pub fn rgb(core: &ZCore, out: &mut [u8]) -> bool {
    let out: &mut [u8; FRAME_BYTES] = out.try_into().expect("frame buffer size");
    core.rgb(out)
}

/// The last rendered frame as a (240, 256, 3) uint8 array.
pub fn screen<'py>(py: Python<'py>, core: &ZCore, render: bool) -> PyResult<Bound<'py, PyAny>> {
    screen_with(py, core, render, |_| {})
}

/// [`screen`], after `draw` has drawn over the frame's RGB bytes.
pub fn screen_with<'py>(
    py: Python<'py>,
    core: &ZCore,
    render: bool,
    draw: impl FnOnce(&mut [u8]),
) -> PyResult<Bound<'py, PyAny>> {
    if !render {
        return Err(RenderDisabledError::new_err(
            "rendering is off: set render = True and run a frame first",
        ));
    }
    let mut buf = vec![0u8; FRAME_BYTES];
    if !rgb(core, &mut buf) {
        return Err(RenderDisabledError::new_err(
            "no rendered frame yet: run a frame with rendering on",
        ));
    }
    draw(&mut buf);
    Ok(PyArray::from_vec(py, buf).reshape(FRAME_SHAPE)?.into_any())
}

pub fn mask_array<'py>(py: Python<'py>, mask: &ActionMask) -> Bound<'py, PyArray1<bool>> {
    PyArray::from_slice(py, &mask.to_flat())
}

/// A session snapshot (machine state, executor flags, total frames, steps, and the watch: what a player watching the
/// frames so far remembers, `zelda::watch`). Picklable; its bytes and its state file carry the watch
/// (`zelda::state_file`).
#[pyclass(module = "triforce._native", name = "Snapshot", frozen)]
pub struct PySnapshot {
    pub snap: SessionSnapshot<MachineState>,
}

impl PySnapshot {
    pub fn new(snap: SessionSnapshot<MachineState>) -> PySnapshot {
        PySnapshot { snap }
    }

    /// `u64 total_frames, u64 steps`, then the `TFZSTATE` file.
    fn encode(&self, py: Python<'_>) -> PyResult<Vec<u8>> {
        let rom = context::rom(py)?;
        let mut out = Vec::new();
        out.extend_from_slice(&self.snap.total_frames.to_le_bytes());
        out.extend_from_slice(&self.snap.steps.to_le_bytes());
        out.extend(zelda::state_file::encode(&rom, &self.snap));
        Ok(out)
    }
}

/// `TFZSTATE` bytes as a snapshot (`zelda::state_file::decode`: the file's watch with the machine).
fn decode_state(py: Python<'_>, data: &[u8]) -> PyResult<SessionSnapshot<MachineState>> {
    let rom = context::rom(py)?;
    zelda::state_file::decode(&rom, data).map_err(|e| StateFormatError::new_err(e.0))
}

#[pymethods]
impl PySnapshot {
    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: &[u8]) -> PyResult<PySnapshot> {
        if data.len() < 16 {
            return Err(StateFormatError::new_err("snapshot bytes are truncated"));
        }
        let mut snap = decode_state(py, &data[16..])?;
        snap.total_frames = u64::from_le_bytes(data[0..8].try_into().unwrap());
        snap.steps = u64::from_le_bytes(data[8..16].try_into().unwrap());
        Ok(PySnapshot { snap })
    }

    /// A snapshot of a `TFZSTATE` file as it is on disk (no frames or steps counted): `Game.restore` of it is the
    /// raw machine state with the watch the file carries (none for a version 6 file, or one the emulator alone
    /// wrote), without the load-time randomization or control gain of `Game.load`.
    #[staticmethod]
    fn from_state_file(py: Python<'_>, data: &[u8]) -> PyResult<PySnapshot> {
        Ok(PySnapshot { snap: decode_state(py, data)? })
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.encode(py)?))
    }

    /// The snapshot as a `TFZSTATE` file: the machine, the flags and the watch.
    fn state_file<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let rom = context::rom(py)?;
        Ok(PyBytes::new(py, &zelda::state_file::encode(&rom, &self.snap)))
    }

    /// The snapshot's machine and flags alone as a `TFZSTATE` file, the watch left out: what two files of the same
    /// machine share whatever each says of its watch (a door's arrival saved by a chain and cut from its replay).
    fn machine_file<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let rom = context::rom(py)?;
        Ok(PyBytes::new(py, &state_file::encode(&rom, &self.snap.machine, zelda::state_file::flags(&self.snap))))
    }

    /// Whether the snapshot's watch saw a frame (a snapshot of a file without a watch, or of a door a load has
    /// not played on from, never did).
    #[getter]
    fn watched(&self) -> bool {
        self.snap.watch != zelda::watch::Watch::default()
    }

    #[getter]
    fn total_frames(&self) -> u64 {
        self.snap.total_frames
    }

    #[getter]
    fn steps(&self) -> u64 {
        self.snap.steps
    }

    #[getter]
    fn was_in_cave(&self) -> bool {
        self.snap.was_in_cave
    }

    #[getter]
    fn just_exited_cave(&self) -> bool {
        self.snap.just_exited_cave
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let from_bytes = py.get_type::<PySnapshot>().getattr("from_bytes")?;
        (from_bytes, (PyBytes::new(py, &self.encode(py)?),)).into_pyobject(py)
    }
}

fn direction(name: &str) -> PyResult<Direction> {
    Direction::from_name(name)
        .ok_or_else(|| PyValueError::new_err(format!("unknown direction {name:?}")))
}

fn tile_of(t: zelda::Tile) -> (i32, i32) {
    t
}

/// A decoded game state (immutable).
#[pyclass(module = "triforce._native", name = "GameState", frozen)]
pub struct PyGameState {
    pub view: Arc<GameView>,
}

impl PyGameState {
    pub fn new(view: Arc<GameView>) -> PyGameState {
        PyGameState { view }
    }
}

#[pymethods]
impl PyGameState {
    #[getter]
    fn frame(&self) -> u64 {
        self.view.frame
    }
    #[getter]
    fn level(&self) -> u8 {
        self.view.level()
    }
    #[getter]
    fn location(&self) -> u8 {
        self.view.location()
    }
    #[getter]
    fn in_cave(&self) -> bool {
        self.view.in_cave()
    }
    /// (level, room, in_cave).
    #[getter]
    fn full_location(&self) -> (u8, u8, bool) {
        room_of(self.view.full_location())
    }
    #[getter]
    fn mode(&self) -> u8 {
        self.view.mode()
    }
    #[getter]
    fn game_over(&self) -> bool {
        self.view.game_over()
    }
    #[getter]
    fn just_exited_cave(&self) -> bool {
        self.view.just_exited_cave
    }
    #[getter]
    fn health(&self) -> f64 {
        self.view.health()
    }
    #[getter]
    fn max_health(&self) -> i32 {
        self.view.max_health()
    }
    #[getter]
    fn keys(&self) -> i32 {
        self.view.keys()
    }
    /// `InvRupees` ($66D): the count the game shows and checks (a shop's price, the arrow's refusal at 0).
    #[getter]
    fn rupees(&self) -> i32 {
        self.view.rupees()
    }
    /// Link's purse: `InvRupees` + `InvRupeesToAdd` - `InvRupeesToSubtract`, what he holds once the count settles.
    #[getter]
    fn purse(&self) -> i32 {
        self.view.purse()
    }
    #[getter]
    fn bombs(&self) -> i32 {
        self.view.bombs()
    }
    #[getter]
    fn sword(&self) -> i32 {
        self.view.sword() as i32
    }
    #[getter]
    fn arrows(&self) -> i32 {
        self.view.arrows() as i32
    }
    #[getter]
    fn boomerang(&self) -> i32 {
        self.view.boomerang() as i32
    }
    #[getter]
    fn bow(&self) -> bool {
        self.view.bow()
    }
    #[getter]
    fn magic_key(&self) -> bool {
        self.view.magic_key()
    }
    #[getter]
    fn magic_shield(&self) -> bool {
        self.view.magic_shield()
    }
    #[getter]
    fn has_beams(&self) -> bool {
        self.view.has_beams()
    }
    #[getter]
    fn triforce_pieces(&self) -> u32 {
        self.view.triforce_pieces()
    }
    #[getter]
    fn room_kills(&self) -> i32 {
        self.view.room_kills()
    }
    /// The room's facts a phase start reads (`scripts/phase_starts.py`; `zelda::room_state`): `all_dead` (no living
    /// monster left to kill or to spawn: the Bubbles and the guard fires never count; one dying counts as dead),
    /// `enemies_remaining`, `enemies_dying` (monsters in their death sparkle, ObjMetastate `$10-$13`),
    /// `has_push_block`, `push_block_done`, `has_item`, `item_taken`, `item_id` and `doors` (side -> `open`, `key`,
    /// `bomb`, `shutter` or `none`; empty outside a dungeon room).
    #[getter]
    fn room<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let rs = zelda::room_state::decode_room_state(self.view.ram());
        let d = PyDict::new(py);
        d.set_item("all_dead", rs.all_dead())?;
        d.set_item("enemies_remaining", rs.enemies_remaining)?;
        d.set_item("enemies_dying", rs.enemies_dying)?;
        d.set_item("has_push_block", rs.has_push_block)?;
        d.set_item(
            "push_block_done",
            rs.push_block_state == zelda::room_state::PushBlockState::Done,
        )?;
        d.set_item("has_item", rs.has_item)?;
        d.set_item("item_taken", rs.item_taken)?;
        d.set_item("item_id", rs.item_id)?;
        let doors = PyDict::new(py);
        for (side, door) in &rs.doors {
            doors.set_item(side.name(), door.kind())?;
        }
        d.set_item("doors", doors)?;
        Ok(d)
    }
    /// The B item slots Link holds (0 boomerang, 1 bombs, 2 arrow with the bow, 4 candle, 5 recorder, 6 food, 7
    /// potion, 8 wand), as the item screen counts them (`zelda::submenu::holds`); `SelectedItemSlot` ($656) takes
    /// one of these.
    #[getter]
    fn b_slots(&self) -> Vec<u16> {
        (0..=8u8).filter(|&s| zelda::submenu::holds(|a| self.view.peek(a), s)).map(u16::from).collect()
    }

    /// The slot the game's repair of an empty B selection moves `SelectedItemSlot` ($656) to on the next frame of
    /// play (asm:StatusBar_EnsureSelectedItem: `zelda::submenu::search` backward from the selected slot): the first
    /// held B item going down from it, 0 when Link holds none.
    #[getter]
    fn b_slot_repair(&self) -> u16 {
        let peek = |a| self.view.peek(a);
        let selected = peek(zelda::submenu::ADDR_SELECTED_ITEM as u16);
        u16::from(zelda::submenu::search(peek, selected, zelda::submenu::SEARCH_LEFT))
    }

    /// {x, y, tile, direction, status}.
    #[getter]
    fn link<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let l = &self.view.link;
        let d = PyDict::new(py);
        d.set_item("x", l.position.x)?;
        d.set_item("y", l.position.y)?;
        d.set_item("tile", tile_of(l.tile()))?;
        d.set_item("direction", l.direction.name())?;
        d.set_item("status", l.status)?;
        Ok(d)
    }

    /// Enemies by distance from Link.
    #[getter]
    fn enemies<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for e in &self.view.enemies {
            let d = PyDict::new(py);
            d.set_item("index", e.index)?;
            d.set_item("id", e.id)?;
            d.set_item("name", describe::enemy_name(e.id))?;
            d.set_item("x", e.position.x)?;
            d.set_item("y", e.position.y)?;
            d.set_item("tile", tile_of(e.tile()))?;
            d.set_item("direction", e.direction.name())?;
            d.set_item("health", e.health)?;
            d.set_item("stun_timer", e.stun_timer)?;
            d.set_item("spawn_state", e.spawn_state)?;
            d.set_item("status", e.status)?;
            d.set_item("distance", e.distance)?;
            d.set_item("active", e.is_active())?;
            d.set_item("dying", e.is_dying())?;
            list.append(d)?;
        }
        Ok(list)
    }

    #[getter]
    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for i in &self.view.items {
            list.append(item_dict(py, i)?)?;
        }
        Ok(list)
    }

    #[getter]
    fn treasure<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.view.treasure().map(|t| item_dict(py, &t)).transpose()
    }

    #[getter]
    fn projectiles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for p in &self.view.projectiles {
            let d = PyDict::new(py);
            d.set_item("index", p.index)?;
            d.set_item("id", p.id)?;
            d.set_item("x", p.position.x)?;
            d.set_item("y", p.position.y)?;
            d.set_item("tile", tile_of(p.tile()))?;
            d.set_item("direction", p.direction.name())?;
            d.set_item("distance", p.distance)?;
            d.set_item("blockable", p.blockable())?;
            list.append(d)?;
        }
        Ok(list)
    }

    /// RAM then PRG-RAM (10,240 bytes, the old `emu.ram` index layout).
    #[getter]
    fn ram<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.view.ram())
    }

    /// A byte by CPU address ($0000-$07FF, $6000-$7FFF).
    fn read(&self, addr: u16) -> PyResult<u8> {
        check_addr(addr)?;
        Ok(self.view.peek(addr))
    }

    /// A named RAM variable (`data.json` names), decoded (signed where declared).
    fn var(&self, name: &str) -> PyResult<i32> {
        Ok(self.view.var(var(name)?))
    }

    fn is_door_locked(&self, direction_name: &str) -> PyResult<bool> {
        Ok(self.view.is_door_locked(direction(direction_name)?))
    }

    fn is_door_barred(&self, direction_name: &str) -> PyResult<bool> {
        Ok(self.view.is_door_barred(direction(direction_name)?))
    }

    /// The door is locked and not being opened (`zelda::cheats::door_still_locked`): a frame where it holds followed
    /// by one where it doesn't, with a key fewer, spent that key on this door (the critic's `penalty-key-wasted`).
    fn door_still_locked(&self, direction_name: &str) -> PyResult<bool> {
        Ok(zelda::cheats::door_still_locked(&self.view, direction(direction_name)?))
    }

    /// Every dropped item with Link's walking distance to it: `[(slot, id, timer, steps)]`, `timer` its lifetime
    /// left in half-frames, `steps` the tiles (8 pixels each) from Link's tile to the tiles he takes it from on the
    /// room's wavefront (`zelda::linger::room_wavefront`: locked doors open while he holds a key in a dungeon, the
    /// room's grid-point skips with `clips`; monsters are no obstacle), None when no walk reaches it.
    #[pyo3(signature = (clips=false))]
    fn item_reach(&self, clips: bool) -> Vec<(i8, i16, u8, Option<i32>)> {
        let view = &self.view;
        let (link, bounds) = (view.link.tile(), view.link_bounds());
        view.items
            .iter()
            .map(|it| {
                let targets: Vec<zelda::room::Target> =
                    it.take_tiles(bounds).into_iter().map(zelda::room::Target::Tile).collect();
                (it.index, it.id, it.timer, zelda::linger::room_wavefront(view, &targets, clips).get(link))
            })
            .collect()
    }

    /// A Wallmaster is still to come out of the walls (`zelda::game::wallmaster_to_come`): a lying clock is fenced.
    #[getter]
    fn wallmaster_to_come(&self) -> bool {
        zelda::game::wallmaster_to_come(&self.view.ram()[..0x800])
    }

    /// Taking a clock now could strand the fight (`GameView::clock_would_strand`, 2.0.4.0's clock rule).
    #[getter]
    fn clock_would_strand(&self) -> bool {
        self.view.clock_would_strand()
    }

    fn describe(&self) -> String {
        describe::describe_state(&self.view, None)
    }

    fn render_grid(&self) -> String {
        describe::render_grid(&self.view)
    }

    fn __repr__(&self) -> String {
        format!("GameState({:?})", self.view)
    }
}

fn item_dict<'py>(py: Python<'py>, i: &zelda::game::Item) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("index", i.index)?;
    d.set_item("id", i.id)?;
    d.set_item("name", describe::item_name(i.id))?;
    d.set_item("x", i.position.x)?;
    d.set_item("y", i.position.y)?;
    d.set_item("tile", tile_of(i.tile()))?;
    d.set_item("timer", i.timer)?;
    d.set_item("distance", i.distance)?;
    Ok(d)
}

fn check_addr(addr: u16) -> PyResult<()> {
    if addr < 0x800 || (0x6000..0x8000).contains(&addr) {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "address ${addr:04X} is outside $0000-$07FF/$6000-$7FFF"
        )))
    }
}

fn var(name: &str) -> PyResult<Var> {
    Var::from_name(name)
        .ok_or_else(|| PyValueError::new_err(format!("unknown RAM variable {name:?}")))
}

/// What changed over one action (immutable).
#[pyclass(module = "triforce._native", name = "Change", frozen)]
pub struct PyChange {
    pub change: Change,
}

#[pymethods]
impl PyChange {
    #[getter]
    fn action(&self) -> String {
        self.change.action.to_string()
    }
    #[getter]
    fn action_indices(&self) -> (usize, usize, usize) {
        action_indices(&self.change.action)
    }
    /// The frames that count against the action (the item sub-screen's left out).
    #[getter]
    fn frames(&self) -> u32 {
        self.change.frames
    }
    /// Frames on the item sub-screen choosing the B item (the game paused; not in `frames`).
    #[getter]
    fn menu_frames(&self) -> u32 {
        self.change.menu_frames
    }
    #[getter]
    fn interrupt(&self) -> Option<&'static str> {
        self.change.interrupt.map(|i| i.name())
    }
    #[getter]
    fn control_frames(&self) -> u32 {
        self.change.control_frames
    }
    /// Confirmed shield blocks during the option.
    #[getter]
    fn blocks(&self) -> usize {
        self.change.blocks()
    }
    /// The grid-point skip the option performed (`zelda::clips`): `{'direction', 'kind' ('wrap'/'block'/'ladder',
    /// None when unavailable), 'completed', 'abort' (None, 'unavailable', 'interrupted', 'missed', 'stalled',
    /// 'frame-cap'), 'presses'}`, or None.
    #[getter]
    fn clip<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(clip) = self.change.clip else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("direction", clip.direction.name())?;
        d.set_item("kind", clip.kind.map(|k| k.name()))?;
        d.set_item("completed", clip.completed())?;
        d.set_item("abort", clip.abort.map(|a| a.name()))?;
        d.set_item("presses", clip.presses)?;
        Ok(Some(d))
    }
    /// This MOVE finished a skip an earlier CLIP of the room left cut short (round 22; `zelda::clips::OpenClip`).
    #[getter]
    fn clip_finished_by_move(&self) -> bool {
        self.change.clip_finished_by_move
    }
    #[getter]
    fn health_lost(&self) -> f64 {
        self.change.health_lost
    }
    /// A Bubble's touch landed in the step: the sword blocked, no health lost (round 38; `Change::bubble_touched`).
    #[getter]
    fn bubble_touched(&self) -> bool {
        self.change.bubble_touched()
    }
    #[getter]
    fn health_gained(&self) -> f64 {
        self.change.health_gained
    }
    /// (slot, damage) pairs, observed plus predicted.
    #[getter]
    fn enemies_hit(&self) -> Vec<(u8, i32)> {
        self.change.enemies_hit.clone()
    }
    #[getter]
    fn enemies_stunned(&self) -> Vec<u8> {
        self.change.enemies_stunned.clone()
    }
    #[getter]
    fn items_gained(&self) -> Vec<i16> {
        self.change.items_gained.clone()
    }
    #[getter]
    fn changed_location(&self) -> bool {
        self.change.changed_location()
    }
    #[getter]
    fn gained_triforce(&self) -> bool {
        self.change.gained_triforce()
    }
    #[getter]
    fn damage_dealt(&self) -> i32 {
        self.change.damage_dealt()
    }
    #[getter]
    fn hits(&self) -> usize {
        self.change.hits()
    }
    #[getter]
    fn previous(&self) -> PyGameState {
        PyGameState::new(self.change.previous.clone())
    }
    #[getter]
    fn state(&self) -> PyGameState {
        PyGameState::new(self.change.state.clone())
    }
    /// The new state's flat action mask.
    #[getter]
    fn action_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        mask_array(py, &self.change.action_mask)
    }

    fn describe(&self) -> String {
        describe::describe_change(&self.change)
    }

    fn __repr__(&self) -> String {
        format!("Change({})", describe::describe_change(&self.change))
    }
}

/// Controller byte from `'UP+A'`, `['UP', 'A']`, or an int.
fn extract_buttons(obj: &Bound<'_, PyAny>) -> PyResult<u8> {
    if let Ok(b) = obj.extract::<u8>() {
        return Ok(b);
    }
    let names: Vec<String> = if let Ok(s) = obj.cast::<PyString>() {
        s.to_str()?
            .split('+')
            .map(str::trim)
            .filter(|n| !n.is_empty() && *n != "NONE" && *n != "-")
            .map(str::to_owned)
            .collect()
    } else {
        obj.extract()?
    };
    names.iter().try_fold(0u8, |acc, name| {
        let bit = match name.to_ascii_uppercase().as_str() {
            "A" => buttons::A,
            "B" => buttons::B,
            "SELECT" => buttons::SELECT,
            "START" => buttons::START,
            "UP" => buttons::UP,
            "DOWN" => buttons::DOWN,
            "LEFT" => buttons::LEFT,
            "RIGHT" => buttons::RIGHT,
            other => return Err(PyValueError::new_err(format!("unknown button {other:?}"))),
        };
        Ok(acc | bit)
    })
}

/// `movie::Playback` over a session (its frames through the machine: the frame counter and the watch see them, the
/// render flag the session's); once `stop` is set (Ctrl-C) the remaining frames are skipped.
struct Player<'a>(&'a mut Session<ZCore>, &'a AtomicBool);

impl movie::Playback for Player<'_> {
    fn run_frame(&mut self, buttons: u8) {
        if !self.1.load(Ordering::Relaxed) {
            self.0.run_frame(buttons);
        }
    }

    fn poke(&mut self, addr: u16, value: u8) {
        zelda::Nes::poke(self.0.nes_mut(), addr, value);
    }
}

struct GameInner {
    session: Session<ZCore>,
    rng: ChaCha8Rng,
    store: TfzStore,
    render: bool,
    loaded: bool,
}

impl GameInner {
    fn state(&self) -> PyResult<Arc<GameView>> {
        if !self.loaded {
            return Err(PyRuntimeError::new_err(
                "call load(), press() or play_movie() first",
            ));
        }
        Ok(self.session.state().clone())
    }

    /// Rebuilds the state after direct emulator writes or frames.
    fn rebuild(&mut self) -> Arc<GameView> {
        self.loaded = true;
        self.session.apply_ram(&[]).clone()
    }
}

/// The machine state named by `state`: a state name or path, `TFZSTATE` bytes, or a `Snapshot`.
pub fn resolve_state(
    py: Python<'_>,
    store: &TfzStore,
    state: &Bound<'_, PyAny>,
) -> PyResult<SessionSnapshot<MachineState>> {
    if let Ok(s) = state.cast::<PySnapshot>() {
        return Ok(s.get().snap.clone());
    }
    if let Ok(b) = state.cast::<PyBytes>() {
        return decode_state(py, b.as_bytes());
    }
    let name: PathBuf = state.extract().map_err(|_| {
        PyTypeError::new_err("a state is a name, a path, TFZSTATE bytes or a Snapshot")
    })?;
    Ok(store.read(&store.path(&name.to_string_lossy()))?)
}

/// A RAM variable's value as its byte: 0..=255, or -128..=-1 as the two's-complement spelling of a signed one.
fn ram_byte(name: &str, value: i64) -> PyResult<u8> {
    u8::try_from(value)
        .or_else(|_| i8::try_from(value).map(|v| v as u8))
        .map_err(|_| PyValueError::new_err(format!("{name} = {value} does not fit a byte")))
}

pub(crate) fn overrides(values: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<(Var, u8)>> {
    let Some(values) = values else {
        return Ok(Vec::new());
    };
    values
        .iter()
        .map(|(k, v)| {
            let name = k.extract::<String>()?;
            Ok((var(&name)?, ram_byte(&name, v.extract::<i64>()?)?))
        })
        .collect()
}

/// What a `TFZSTATE` file says of itself, whatever ROM it was saved with (`zcore::state_file::inspect`): `version`
/// (6: the machine alone; 7: sections beside it), `flags`, `rom_sha1` (hex), `sections` (`{tag: bytes}`), `watch`
/// (the version of the watch it carries, `zelda::watch`; None: it carries none, so play from it starts unwatched)
/// and `watch_read` (this build reads that version, `WATCH_VERSION`: a file whose watch is of another version is
/// refused by every load, `zelda::state_file::snapshot`).
#[pyfunction]
pub fn state_info<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    let (rom, file) = state_file::inspect(data).map_err(|e| StateFormatError::new_err(e.0))?;
    let watch = zelda::state_file::watch_version(&file);
    let sections = PyDict::new(py);
    for section in &file.sections {
        sections.set_item(String::from_utf8_lossy(&section.tag), section.bytes.len())?;
    }
    let info = PyDict::new(py);
    info.set_item("version", file.version)?;
    info.set_item("flags", file.flags)?;
    info.set_item("rom_sha1", rom.iter().map(|b| format!("{b:02x}")).collect::<String>())?;
    info.set_item("sections", sections)?;
    info.set_item("watch", watch.map(|(version, _)| version))?;
    info.set_item("watch_read", watch.is_some_and(|(_, read)| read))?;
    Ok(info)
}

/// The saved idle states of a power-on start (`zelda::power_on`), made in one pass from power on: the machine
/// after every `POWER_ON_IDLE_STEP` idle frames on the file-select screen, as `(name, TFZSTATE bytes)` with
/// names `idle_02000` ... `idle_130000`.  `python -m triforce.entry_states idle` writes them under
/// `<states>/power_on_v2/` (`power_on/` in the console's first timing), where a power-on run finds the one nearest below its delay.
#[pyfunction]
pub fn power_on_idle_states(py: Python<'_>) -> PyResult<Vec<(String, Bound<'_, PyBytes>)>> {
    use zelda::power_on::{IDLE_STATES, IDLE_STEP, idle, to_file_select};
    let rom = context::rom(py)?;
    let mut nes = ZCore::power_on(rom.clone());
    to_file_select(&mut nes).map_err(zelda_err)?;
    let mut states = Vec::new();
    for index in 1..=IDLE_STATES {
        idle(&mut nes, IDLE_STEP);
        let bytes = state_file::encode(&rom, &nes.snapshot(), 0);
        states.push((format!("idle_{:05}", index * IDLE_STEP), PyBytes::new(py, &bytes)));
    }
    Ok(states)
}

/// One observation of `state` from a fresh `ObservationBuilder` (no objective, target, mask or previous action, so
/// the `*_usable` bits and velocities are 0; `rupee_reserve` the route's): what the observation's features read in a
/// state a probe built (`triforce.probe`, `scripts/experiments/r26_obs_probes.py`, tests).
#[pyfunction]
#[pyo3(signature = (state, rupee_reserve=0))]
pub fn observe<'py>(py: Python<'py>, state: &PyGameState, rupee_reserve: u8) -> PyResult<Bound<'py, PyDict>> {
    let mut builder = env::observation::ObservationBuilder::new(false, false);
    builder.rupee_reserve = rupee_reserve;
    let objective = zelda::objectives::Objective {
        kind: zelda::objectives::ObjectiveKind::None,
        targets: Default::default(),
        next_rooms: Default::default(),
        pbrs_targets: Default::default(),
        retreats: Default::default(),
        clips: false,
        wrap_ways: false,
        treasure_refused: false,
        drops_first: false,
        bag_drops: false,
        // No cheat ledger here: the bag is Link's own.
        own_bombs: state.view.bombs(),
        bombs_ahead: 0,
        route_exit: None,
        labels: Vec::new(),
    };
    let obs = builder.reset(&state.view, &objective, None, &zelda::actions::ActionMask::default());
    crate::convert::obs_to_dict(py, &obs)
}

/// Schema 7's `entity_rel` `[N, 12, 10]` and `entity_contact` `[N, 12, 23]` (`env::observation::danger_blocks`) of
/// `N` rows given as the 2 KB RAM `[N, 2048]`, the tile grid `[N, 22, 32]` and the entity features `[N, 12, 41]` the
/// observation holds: what the engine puts in those keys, for parity tests and datasets recorded with the RAM.
#[pyfunction]
pub fn danger_blocks<'py>(
    py: Python<'py>,
    ram: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
    entity_features: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    use env::observation::{
        ENTITY_CONTACT_SIZE, ENTITY_FEATURE_SIZE, ENTITY_REL_SIZE, GRID_COLS, GRID_ROWS, NUM_ENTITY_SLOTS,
    };
    use numpy::PyUntypedArrayMethods;
    const RAM: usize = 0x800; // the NES's 2 KB work RAM, as datasets keep it
    let ram = crate::policy::contiguous::<u8>(py, ram, "uint8", "ram")?;
    let grid = crate::policy::contiguous::<u8>(py, grid, "uint8", "grid")?;
    let feats = crate::policy::contiguous::<f32>(py, entity_features, "float32", "entity_features")?;
    let n = ram.shape().first().copied().unwrap_or(0);
    if ram.shape() != [n, RAM]
        || grid.shape() != [n, GRID_ROWS, GRID_COLS]
        || feats.shape() != [n, NUM_ENTITY_SLOTS, ENTITY_FEATURE_SIZE]
    {
        return Err(PyValueError::new_err(format!(
            "want ram [N, 2048], grid [N, 22, 32], entity_features [N, 12, {ENTITY_FEATURE_SIZE}]; got {:?}, {:?}, {:?}",
            ram.shape(),
            grid.shape(),
            feats.shape()
        )));
    }
    let (ram, grid, feats) = (ram.as_slice()?, grid.as_slice()?, feats.as_slice()?);
    let mut rel = Vec::with_capacity(n * NUM_ENTITY_SLOTS * ENTITY_REL_SIZE);
    let mut con = Vec::with_capacity(n * NUM_ENTITY_SLOTS * ENTITY_CONTACT_SIZE);
    let (ram_n, grid_n, feat_n) = (RAM, GRID_ROWS * GRID_COLS, NUM_ENTITY_SLOTS * ENTITY_FEATURE_SIZE);
    for i in 0..n {
        let mut g = [[0u8; GRID_COLS]; GRID_ROWS];
        g.as_flattened_mut().copy_from_slice(&grid[i * grid_n..(i + 1) * grid_n]);
        let mut f = [[0f32; ENTITY_FEATURE_SIZE]; NUM_ENTITY_SLOTS];
        f.as_flattened_mut().copy_from_slice(&feats[i * feat_n..(i + 1) * feat_n]);
        let (r, c) = env::observation::danger_blocks(&ram[i * ram_n..(i + 1) * ram_n], &g, &f, false);
        rel.extend_from_slice(r.as_flattened());
        con.extend_from_slice(c.as_flattened());
    }
    Ok((
        PyArray::from_vec(py, rel).reshape([n, NUM_ENTITY_SLOTS, ENTITY_REL_SIZE])?.into_any(),
        PyArray::from_vec(py, con).reshape([n, NUM_ENTITY_SLOTS, ENTITY_CONTACT_SIZE])?.into_any(),
    ))
}

/// Schema 8's `entity_threat` `[N, 12, 15]` (`env::observation::threat_block`) of `N` rows given as `danger_blocks`
/// takes them, with the block's choices: `horizon` frames, `lane_slack` frames, `invincibility` (no touch counts
/// before Link's invincibility timer ends), `watch` the frames watched (`Watch`; None: none, a Goriya's timer read as
/// just caught). The `bomb_carrier` column reads 0 (it needs the room's monsters and the route's rules, not the RAM
/// alone). For the hit bench (`scripts/experiments/r40_obs_bench.py`) and parity tests.
#[pyfunction]
#[pyo3(signature = (ram, grid, entity_features, horizon=zelda::threat::HORIZON, lane_slack=zelda::threat::LANE_SLACK,
                    invincibility=true, watch=None))]
#[allow(clippy::too_many_arguments)]
pub fn threat_blocks<'py>(
    py: Python<'py>,
    ram: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
    entity_features: &Bound<'py, PyAny>,
    horizon: usize,
    lane_slack: f32,
    invincibility: bool,
    watch: Option<PyRef<'py, PyWatch>>,
) -> PyResult<Bound<'py, PyAny>> {
    use env::observation::{
        ENTITY_FEATURE_SIZE, ENTITY_THREAT_SIZE, GRID_COLS, GRID_ROWS, NUM_ENTITY_SLOTS, ThreatParams,
    };
    use numpy::PyUntypedArrayMethods;
    const RAM: usize = 0x800;
    let ram = crate::policy::contiguous::<u8>(py, ram, "uint8", "ram")?;
    let grid = crate::policy::contiguous::<u8>(py, grid, "uint8", "grid")?;
    let feats = crate::policy::contiguous::<f32>(py, entity_features, "float32", "entity_features")?;
    let n = ram.shape().first().copied().unwrap_or(0);
    if ram.shape() != [n, RAM]
        || grid.shape() != [n, GRID_ROWS, GRID_COLS]
        || feats.shape() != [n, NUM_ENTITY_SLOTS, ENTITY_FEATURE_SIZE]
    {
        return Err(PyValueError::new_err(format!(
            "want ram [N, 2048], grid [N, 22, 32], entity_features [N, 12, {ENTITY_FEATURE_SIZE}]; got {:?}, {:?}, {:?}",
            ram.shape(),
            grid.shape(),
            feats.shape()
        )));
    }
    let params = ThreatParams { horizon, lane_slack, invincibility };
    let (ram, grid, feats) = (ram.as_slice()?, grid.as_slice()?, feats.as_slice()?);
    let mut out = Vec::with_capacity(n * NUM_ENTITY_SLOTS * ENTITY_THREAT_SIZE);
    let (grid_n, feat_n) = (GRID_ROWS * GRID_COLS, NUM_ENTITY_SLOTS * ENTITY_FEATURE_SIZE);
    let none = [false; NUM_ENTITY_SLOTS];
    let watch = watch.map(|w| w.inner.lock().clone()).unwrap_or_default();
    for i in 0..n {
        let mut g = [[0u8; GRID_COLS]; GRID_ROWS];
        g.as_flattened_mut().copy_from_slice(&grid[i * grid_n..(i + 1) * grid_n]);
        let mut f = [[0f32; ENTITY_FEATURE_SIZE]; NUM_ENTITY_SLOTS];
        f.as_flattened_mut().copy_from_slice(&feats[i * feat_n..(i + 1) * feat_n]);
        let t = env::observation::threat_block(&ram[i * RAM..(i + 1) * RAM], &g, &f, &none, &watch, params, false);
        out.extend_from_slice(t.as_flattened());
    }
    Ok(PyArray::from_vec(py, out).reshape([n, NUM_ENTITY_SLOTS, ENTITY_THREAT_SIZE])?.into_any())
}

/// `zelda::threat::lane` of every object slot 1-12 of `N` RAM images `[N, 10240]` (CPU RAM and PRG-RAM, as
/// `ReplayPlayer.ram` gives them), the tile grid decoded from the same image: `[N, 12, 5]` float32 per slot `ready`,
/// `wait` (frames), `inside`, `arrival` (frames, -1 outside the lane), `leave` (frames, inf where walls keep Link in
/// the lane); all 0 (arrival -1) for a slot that is neither a shooter nor (schema 13) a blue Wizzrobe, whose lane is
/// read with no watched beat (wait 0). For `scripts/experiments/r40_lane_check.py`.
#[pyfunction]
pub fn lane_probe<'py>(py: Python<'py>, ram: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    use numpy::PyUntypedArrayMethods;
    use std::sync::{Arc, LazyLock};
    use zelda::tables::RAM_SIZE;
    static MAP: LazyLock<Arc<zelda::GameMap>> = LazyLock::new(|| Arc::new(zelda::GameMap::builtin()));
    let ram = crate::policy::contiguous::<u8>(py, ram, "uint8", "ram")?;
    let n = ram.shape().first().copied().unwrap_or(0);
    if ram.shape() != [n, RAM_SIZE] {
        return Err(PyValueError::new_err(format!("want ram [N, {RAM_SIZE}]; got {:?}", ram.shape())));
    }
    let ram = ram.as_slice()?;
    let mut out = vec![0f32; n * 12 * 5];
    for i in 0..n {
        let image: &[u8; RAM_SIZE] = ram[i * RAM_SIZE..(i + 1) * RAM_SIZE].try_into().unwrap();
        let view = zelda::game::GameView::new(image, 0, false, MAP.clone());
        let grid = zelda::tiles::build_grid(&view, &zelda::room_state::decode_room_state(view.ram()));
        for slot in 1..=12usize {
            let o = &mut out[(i * 12 + slot - 1) * 5..(i * 12 + slot) * 5];
            o[3] = -1.0;
            if let Some(lane) = zelda::threat::lane(view.ram(), slot, &grid, &zelda::watch::Watch::default()) {
                o[0] = lane.ready as u8 as f32;
                o[1] = lane.wait;
                o[2] = lane.inside as u8 as f32;
                o[3] = lane.arrival.unwrap_or(-1.0);
                o[4] = lane.leave;
            }
        }
    }
    Ok(PyArray::from_vec(py, out).reshape([n, 12, 5])?.into_any())
}

/// One RAM image (`ReplayPlayer.ram()`: CPU RAM then PRG-RAM, 10,240 bytes) as a slice.
fn ram_image<'py>(py: Python<'py>, ram: &Bound<'py, PyAny>) -> PyResult<numpy::PyReadonlyArrayDyn<'py, u8>> {
    use numpy::PyUntypedArrayMethods;
    let ram = crate::policy::contiguous::<u8>(py, ram, "uint8", "ram")?;
    if ram.shape() != [zelda::tables::RAM_SIZE] {
        return Err(PyValueError::new_err(format!(
            "want ram [{}] (ReplayPlayer.ram()); got {:?}",
            zelda::tables::RAM_SIZE,
            ram.shape()
        )));
    }
    Ok(ram)
}

/// One RAM image (`ReplayPlayer.ram()`) decoded as a `GameState` with no watch (a player's first look): what a tool
/// walking a replay frame by frame reads of a frame (`triforce.visit_index`).
#[pyfunction]
pub fn decode_ram(py: Python<'_>, ram: &Bound<'_, PyAny>) -> PyResult<PyGameState> {
    use std::sync::LazyLock;
    static MAP: LazyLock<Arc<zelda::GameMap>> = LazyLock::new(|| Arc::new(zelda::GameMap::builtin()));
    let ram = ram_image(py, ram)?;
    let image: &[u8; zelda::tables::RAM_SIZE] = ram.as_slice()?.try_into().expect("checked size");
    Ok(PyGameState::new(Arc::new(GameView::new(image, 0, false, MAP.clone()))))
}

/// Whether the game has not yet made the next room's monsters at this RAM image (`zelda::room_entry::is_pre_entry`):
/// the last such frame before a room's entry is the arrival a harvest saves (`replay_arrivals`).
#[pyfunction]
pub fn pre_entry(py: Python<'_>, ram: &Bound<'_, PyAny>) -> PyResult<bool> {
    let ram = ram_image(py, ram)?;
    let ram = ram.as_slice()?;
    Ok(zelda::room_entry::is_pre_entry(|a| ram[usize::from(a)]))
}

/// A TFZSTATE file with RAM bytes written (`pokes`: `[(address, value)]`, $0000-$07FF or $6000-$7FFF), its flags
/// and sections kept: how `replay_arrivals` writes the bombs and keys a visit's record says Link came in with.
#[pyfunction]
pub fn state_poke<'py>(py: Python<'py>, state: &[u8], pokes: Vec<(u16, u8)>) -> PyResult<Bound<'py, PyBytes>> {
    let rom = context::rom(py)?;
    let mut file = state_file::decode(&rom, state).map_err(|e| StateFormatError::new_err(e.0))?;
    for (addr, value) in pokes {
        check_addr(addr)?;
        file.machine.poke(addr, value);
    }
    let sections: Vec<(state_file::Tag, &[u8])> = file.sections.iter().map(|s| (s.tag, s.bytes.as_slice())).collect();
    Ok(PyBytes::new(py, &state_file::encode_with(&rom, &file.machine, file.flags, &sections)))
}

/// The RAM rows `[N, W]` (W >= 2048: the 2 KB work RAM first, as datasets and `ReplayPlayer.ram` give them) as one
/// slice and `N`.
fn ram_rows<'py>(
    py: Python<'py>,
    ram: &Bound<'py, PyAny>,
) -> PyResult<(numpy::PyReadonlyArrayDyn<'py, u8>, usize, usize)> {
    use numpy::PyUntypedArrayMethods;
    let ram = crate::policy::contiguous::<u8>(py, ram, "uint8", "ram")?;
    let shape = ram.shape().to_vec();
    if shape.len() != 2 || shape[1] < 0x800 {
        return Err(PyValueError::new_err(format!("want ram [N, W >= 2048]; got {shape:?}")));
    }
    Ok((ram, shape[0], shape[1]))
}

/// Schema 9's `chase` `[N, 8]` and `entity_chase` `[N, 12, 12]` (`env::observation::chase_blocks`) of `N` RAM rows,
/// `watch` the frames watched (`Watch`; None: none, a player's first look): what the engine puts in those keys with
/// `obs.chase` on, for parity tests and the replay check.
#[pyfunction]
#[pyo3(signature = (ram, watch=None))]
pub fn chase_blocks<'py>(
    py: Python<'py>,
    ram: &Bound<'py, PyAny>,
    watch: Option<PyRef<'py, PyWatch>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    use env::observation::{CHASE_SIZE, ENTITY_CHASE_SIZE, NUM_ENTITY_SLOTS};
    let (ram, n, width) = ram_rows(py, ram)?;
    let ram = ram.as_slice()?;
    let watch = watch.map(|w| w.inner.lock().clone()).unwrap_or_default();
    let mut global = Vec::with_capacity(n * CHASE_SIZE);
    let mut per = Vec::with_capacity(n * NUM_ENTITY_SLOTS * ENTITY_CHASE_SIZE);
    for i in 0..n {
        let (g, p) = env::observation::chase_blocks(&ram[i * width..i * width + 0x800], &watch);
        global.extend_from_slice(&g);
        per.extend_from_slice(p.as_flattened());
    }
    Ok((
        PyArray::from_vec(py, global).reshape([n, CHASE_SIZE])?.into_any(),
        PyArray::from_vec(py, per).reshape([n, NUM_ENTITY_SLOTS, ENTITY_CHASE_SIZE])?.into_any(),
    ))
}

/// Columns of [`chase_probe`].
const PROBE: usize = 11;

/// `zelda::chase::turn_at` of every object slot 1-12 of `N` RAM rows, raw: `[N, 12, 11]` float32 per slot `rule` (0
/// none, 1 wanderer, 2 Goriya rule), `frames` to its decision, `x`, `y` there, `dir` it moves in, `lingers` (decisions
/// at the point if it keeps its direction), `toward` (direction bit of the turn toward the chase target, 0 none),
/// `chance`, `timer_turn` (direction bit of the timer turn when its timer is out by then, 0 none), `toward_link`
/// (0 none), `rate` (the turn rate, 256 for the Goriya rule). For `scripts/experiments/r40_chase_check.py`.
#[pyfunction]
pub fn chase_probe<'py>(py: Python<'py>, ram: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    use zelda::chase::{Rule, turn_at};
    let (ram, n, width) = ram_rows(py, ram)?;
    let ram = ram.as_slice()?;
    let mut out = vec![0f32; n * 12 * PROBE];
    for i in 0..n {
        let image = &ram[i * width..i * width + 0x800];
        for slot in 1..=12usize {
            let Some(t) = turn_at(image, slot) else {
                continue;
            };
            let (kind, rate) = match t.rule {
                Rule::Wanderer(r) => (1.0, r as f32),
                Rule::Goriya => (2.0, 256.0),
            };
            let p = t.point;
            out[(i * 12 + slot - 1) * PROBE..(i * 12 + slot) * PROBE].copy_from_slice(&[
                kind,
                p.frames as f32,
                p.x as f32,
                p.y as f32,
                p.dir as f32,
                p.lingers as f32,
                t.toward.unwrap_or(0) as f32,
                t.chance,
                t.timer_turn.unwrap_or(0) as f32,
                t.toward_link.unwrap_or(0) as f32,
                rate,
            ]);
        }
    }
    Ok(PyArray::from_vec(py, out).reshape([n, 12, PROBE])?.into_any())
}

/// What a player watching the room remembers (`zelda::watch::Watch`), fed one frame at a time: `frame(ram)` after each
/// real frame (RAM rows `[N, W >= 2048]`, fed in order), then the blocks the engine builds from it and a RAM row
/// (`shooter_block`, `shooter_probe`, `wizzrobe_block`). For parity tests and the replay checks
/// (`tests/test_obs_shooter.py`).
#[pyclass(module = "triforce._native", name = "Watch", frozen)]
pub struct PyWatch {
    inner: Mutex<zelda::watch::Watch>,
}

#[pymethods]
impl PyWatch {
    #[new]
    fn new() -> Self {
        PyWatch { inner: Mutex::new(zelda::watch::Watch::default()) }
    }

    /// Feeds each RAM row as one real frame, in order (a row of `RAM_SIZE` or more brings the room's tiles too, as
    /// `ReplayPlayer.ram` gives them: the watch then tells a blocked monster's turn from a decision's).
    fn frame<'py>(&self, py: Python<'py>, ram: &Bound<'py, PyAny>) -> PyResult<()> {
        let (ram, n, width) = ram_rows(py, ram)?;
        let ram = ram.as_slice()?;
        let mut watch = self.inner.lock();
        for i in 0..n {
            watch.frame(&ram[i * width..(i + 1) * width]);
        }
        Ok(())
    }

    /// Forgets every frame fed (a load).
    fn reset(&self) {
        self.inner.lock().reset();
    }

    /// Ganon as a player who watched his fight knows him (`zelda::watch::GanonMemory`), with the memory as it stands:
    /// `(x, y, dir, counter, since, corrections)`, None in a room without him. For
    /// `scripts/experiments/ganon_scout/predictor.py`.
    fn ganon(&self) -> Option<(u8, u8, u8, u8, u32, u32)> {
        self.inner.lock().ganon().map(|g| (g.x, g.y, g.dir, g.counter, g.since, g.corrections))
    }

    /// Schema 12, per RAM row of `N` (`zelda::watch::Watch::treasure_carrier_seen` with the memory as it stands): the
    /// room's treasure was seen on the Stalfos or Gibdo in object slot 1 in this visit, so that monster is known to
    /// drop nothing (the bomb carriers leave it out: `zelda::bomb_windows::is_bomb_carrier`). `[N]` bool.
    fn treasure_carrier_seen<'py>(&self, py: Python<'py>, ram: &Bound<'py, PyAny>) -> PyResult<Vec<bool>> {
        let (ram, n, width) = ram_rows(py, ram)?;
        let ram = ram.as_slice()?;
        let watch = self.inner.lock();
        Ok((0..n).map(|i| watch.treasure_carrier_seen(&ram[i * width..i * width + 0x800])).collect())
    }

    /// Schema 11's `entity_shooter` `[N, 12, 5]` (`env::observation::shooter_block`) of `N` RAM rows with the memory
    /// as it stands: what the engine puts in that key.
    fn shooter_block<'py>(&self, py: Python<'py>, ram: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        use env::observation::{ENTITY_SHOOTER_SIZE, NUM_ENTITY_SLOTS};
        let (ram, n, width) = ram_rows(py, ram)?;
        let ram = ram.as_slice()?;
        let watch = self.inner.lock();
        let mut out = Vec::with_capacity(n * NUM_ENTITY_SLOTS * ENTITY_SHOOTER_SIZE);
        for i in 0..n {
            out.extend_from_slice(
                env::observation::shooter_block(&ram[i * width..i * width + 0x800], &watch).as_flattened(),
            );
        }
        Ok(PyArray::from_vec(py, out).reshape([n, NUM_ENTITY_SLOTS, ENTITY_SHOOTER_SIZE])?.into_any())
    }

    /// `zelda::shooter::throw` of every object slot 1-12 of `N` RAM rows with the memory as it stands, raw:
    /// `[N, 12, 6]` float32 per slot `covered` (1 a shooter the rule covers, else the row is 0), `loaded`,
    /// `throw_time`, `will_throw`, `may_throw` (the chance every condition of the shot but a red Goriya's random byte
    /// holds on the next frame), `heat`.
    fn shooter_probe<'py>(&self, py: Python<'py>, ram: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        const PROBE: usize = 6;
        let (ram, n, width) = ram_rows(py, ram)?;
        let ram = ram.as_slice()?;
        let watch = self.inner.lock();
        let mut out = vec![0f32; n * 12 * PROBE];
        for i in 0..n {
            let image = &ram[i * width..i * width + 0x800];
            for slot in 1..=12usize {
                if let Some(t) = zelda::shooter::throw(image, slot, &watch) {
                    out[(i * 12 + slot - 1) * PROBE..(i * 12 + slot) * PROBE].copy_from_slice(&[
                        1.0,
                        t.loaded as u8 as f32,
                        t.throw_time,
                        t.will_throw,
                        t.may_throw,
                        t.heat,
                    ]);
                }
            }
        }
        Ok(PyArray::from_vec(py, out).reshape([n, 12, PROBE])?.into_any())
    }

    /// Schema 11's `entity_wizzrobe` `[N, 12, 16]` (`env::observation::wizzrobe_block`) of `N` RAM image rows
    /// (`[N, RAM_SIZE]`: CPU RAM and PRG-RAM, the room's tiles, as `ReplayPlayer.ram` gives them) with the memory as
    /// it stands.
    fn wizzrobe_block<'py>(&self, py: Python<'py>, ram: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        use env::observation::{ENTITY_WIZZROBE_SIZE, NUM_ENTITY_SLOTS};
        use zelda::tables::RAM_SIZE;
        let (ram, n, width) = ram_rows(py, ram)?;
        if width < RAM_SIZE {
            return Err(PyValueError::new_err(format!("want ram [N, >= {RAM_SIZE}]; got width {width}")));
        }
        let ram = ram.as_slice()?;
        let watch = self.inner.lock();
        let mut out = Vec::with_capacity(n * NUM_ENTITY_SLOTS * ENTITY_WIZZROBE_SIZE);
        for i in 0..n {
            out.extend_from_slice(
                env::observation::wizzrobe_block(&ram[i * width..i * width + RAM_SIZE], &watch).as_flattened(),
            );
        }
        Ok(PyArray::from_vec(py, out).reshape([n, NUM_ENTITY_SLOTS, ENTITY_WIZZROBE_SIZE])?.into_any())
    }

    /// The belief over the chase target (`zelda::belief`) with a RAM row's Link and LongTimerCycle, for each of `N`
    /// rows: `[N, 5]` float32 `other` (the chance of flag 1), `flip` (the expected frames to the next flip), `x`, `y`
    /// (the favoured target), `weight` (its weight). For the replay checks.
    fn belief_probe<'py>(&self, py: Python<'py>, ram: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let (ram, n, width) = ram_rows(py, ram)?;
        let ram = ram.as_slice()?;
        let watch = self.inner.lock();
        let mut out = Vec::with_capacity(n * 5);
        for i in 0..n {
            let row = &ram[i * width..i * width + 0x800];
            let belief = watch.belief(row);
            let ((x, y), weight) = belief.favoured(zelda::watch::Watch::link_target(row));
            let flip = belief.flip_expected(row[zelda::chase::LONG_TIMER_CYCLE]);
            out.extend_from_slice(&[belief.other(), flip, x as f32, y as f32, weight]);
        }
        Ok(PyArray::from_vec(py, out).reshape([n, 5])?.into_any())
    }

    /// Each slot 1-12's memory as it stands: `[12, 6]` float32 `kind`, `turn_since`, `quiet` (-1 none), `out` (the
    /// turn timer known 0), `wish`, `gohma_since` (-1 for any other memory). For the replay checks.
    fn slot_probe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let watch = self.inner.lock();
        let mut out = Vec::with_capacity(12 * 6);
        for slot in 1..=12usize {
            let s = watch.slot(slot);
            let gohma = match s.memory {
                zelda::watch::Memory::Gohma { since } => since as f32,
                _ => -1.0,
            };
            let quiet = s.turn.quiet.map_or(-1.0, |q| q as f32);
            out.extend_from_slice(&[s.kind as f32, s.turn.since as f32, quiet, s.turn.out as u8 as f32, s.wish, gohma]);
        }
        Ok(PyArray::from_vec(py, out).reshape([12, 6])?.into_any())
    }

    /// The Blue Wizzrobes' shot beat as watched (`zelda::watch::Watch::beat`, schema 12): the frames since a Blue
    /// Wizzrobe's shot was last seen leaving in this visit of the room, modulo 32; None until one is seen.
    fn beat(&self) -> Option<u8> {
        self.inner.lock().beat()
    }
}

/// `zelda::exposed` of `N` decisions: RAM rows `[N, RAM_SIZE]` (CPU RAM and PRG-RAM, as `ReplayPlayer.ram` gives
/// them) and each decision's action `kinds` (names, `SWORD`) and `directions` (names, `N`; `NONE` for none):
/// `[N, 4]` float32 `shot_near` (for the kind's lockout; 0 for a kind that is no attack), `monster_near`, `aimed`,
/// `exposed`. For `scripts/experiments/r48_exposed_attacks.py` (the measurement before the penalty is switched on).
#[pyfunction]
pub fn exposed_probe<'py>(
    py: Python<'py>,
    ram: &Bound<'py, PyAny>,
    kinds: Vec<String>,
    directions: Vec<String>,
) -> PyResult<Bound<'py, PyAny>> {
    use std::sync::{Arc, LazyLock};
    use zelda::tables::RAM_SIZE;
    use zelda::{ActionKind, Direction, exposed};
    static MAP: LazyLock<Arc<zelda::GameMap>> = LazyLock::new(|| Arc::new(zelda::GameMap::builtin()));
    let (ram, n, width) = ram_rows(py, ram)?;
    if width < RAM_SIZE || kinds.len() != n || directions.len() != n {
        return Err(PyValueError::new_err(format!(
            "want ram [N, >= {RAM_SIZE}] and N kinds and directions; got width {width}, N {n}, {} kinds, {} \
             directions",
            kinds.len(),
            directions.len()
        )));
    }
    let ram = ram.as_slice()?;
    let mut out = vec![0f32; n * 4];
    for i in 0..n {
        let kind = ActionKind::from_name(&kinds[i])
            .ok_or_else(|| PyValueError::new_err(format!("unknown action kind {:?}", kinds[i])))?;
        let direction = Direction::from_name(&directions[i])
            .ok_or_else(|| PyValueError::new_err(format!("unknown direction {:?}", directions[i])))?;
        let image: &[u8; RAM_SIZE] = ram[i * width..i * width + RAM_SIZE].try_into().unwrap();
        let view = zelda::game::GameView::new(image, 0, false, MAP.clone());
        let near = exposed::lockout(kind).is_some_and(|frames| exposed::shot_near(&view, frames));
        out[i * 4..(i + 1) * 4].copy_from_slice(&[
            near as u8 as f32,
            exposed::monster_near(&view) as u8 as f32,
            exposed::aimed(&view, kind, direction) as u8 as f32,
            exposed::exposed(&view, kind, direction) as u8 as f32,
        ]);
    }
    Ok(PyArray::from_vec(py, out).reshape([n, 4])?.into_any())
}

/// 2.0.4.0's game-side masks of `N` decisions of `route` (RAM rows as [`exposed_probe`]'s, each decision's `kinds`
/// and `directions` names), judged with the route's map (`GameMap::route_map`: its rooms' `requires_bombs`): `[N]`
/// bool, the action would still be offered by them: BOMB by the efficacy mask's `zelda::efficacy::bomb_offered` (no
/// bomb on demand), BOOMERANG by `zelda::efficacy::boomerang_useful` (a Wallmaster's fenced clocks left out; with no
/// objective here the clock rule's `walk_fence` is not judged, so its clocks still count), BEAMS where the game makes
/// the shot (`zelda::beams::shot_dropped`, W7); every other kind true. For `scripts/experiments/r44_efficacy.py`
/// (the measurement on 2.0.3.0's replays).
#[pyfunction]
#[pyo3(signature = (ram, kinds, directions, route="d3first"))]
pub fn efficacy_probe<'py>(
    py: Python<'py>,
    ram: &Bound<'py, PyAny>,
    kinds: Vec<String>,
    directions: Vec<String>,
    route: &str,
) -> PyResult<Bound<'py, PyAny>> {
    use std::sync::{Arc, LazyLock};
    use zelda::tables::RAM_SIZE;
    use zelda::{ActionKind, Direction, efficacy};
    static MAP: LazyLock<Arc<zelda::GameMap>> = LazyLock::new(|| Arc::new(zelda::GameMap::builtin()));
    let map = MAP.route_map(route);
    let (ram, n, width) = ram_rows(py, ram)?;
    if width < RAM_SIZE || kinds.len() != n || directions.len() != n {
        return Err(PyValueError::new_err(format!(
            "want ram [N, >= {RAM_SIZE}] and N kinds and directions; got width {width}, N {n}, {} kinds, {} \
             directions",
            kinds.len(),
            directions.len()
        )));
    }
    let ram = ram.as_slice()?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let kind = ActionKind::from_name(&kinds[i])
            .ok_or_else(|| PyValueError::new_err(format!("unknown action kind {:?}", kinds[i])))?;
        let direction = Direction::from_name(&directions[i])
            .ok_or_else(|| PyValueError::new_err(format!("unknown direction {:?}", directions[i])))?;
        let image: &[u8; RAM_SIZE] = ram[i * width..i * width + RAM_SIZE].try_into().unwrap();
        let view = zelda::game::GameView::new(image, 0, false, map.clone());
        out.push(match kind {
            ActionKind::Bomb => efficacy::bomb_offered(&map, &view, false),
            ActionKind::Boomerang => efficacy::boomerang_useful(&view, &view.fenced_clocks()),
            ActionKind::Beams => !zelda::beams::shot_dropped(&view, direction),
            _ => true,
        });
    }
    Ok(PyArray::from_vec(py, out).into_any())
}

/// The name a power-on start registers for `name`: upper-cased.  ValueError if it can't be registered (1 to 8
/// of A-Z, 0-9 and space, not all spaces) or starts the second quest (ZELDA).
#[pyfunction]
pub fn power_on_name(name: &str) -> PyResult<String> {
    zelda::power_on::name_cells(name).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(name.to_ascii_uppercase())
}

/// The file-select delay of power-on run `index` (its run seed) without a fixed delay: `index` frame rules
/// (`zelda::power_on::run_delay`: 0, 4, 8, ..., 131064; from index 32767 on the delays start again at 0).
#[pyfunction]
pub fn power_on_delay(index: u64) -> u32 {
    zelda::power_on::run_delay(index)
}

/// Link's hp as the game holds it (`env::start_states::hearts_encoding`, the training resets' own): `half_hearts`
/// (1 to 2 x `max_health`) as `{'hearts_and_containers': .., 'partial_hearts': ..}` (`Game.set_value` names).
#[pyfunction]
pub fn hearts_encoding<'py>(py: Python<'py>, half_hearts: i64, max_health: i64) -> PyResult<Bound<'py, PyDict>> {
    if !(1..=16).contains(&max_health) {
        return Err(PyValueError::new_err(format!("max_health {max_health}: 1 to 16 containers")));
    }
    let out = PyDict::new(py);
    for (var, value) in env::start_states::hearts_encoding(half_hearts, max_health) {
        out.set_item(var.name(), value)?;
    }
    Ok(out)
}

/// One game session: load states, act, poke, render, snapshot.
#[pyclass(module = "triforce._native", name = "Game", frozen)]
pub struct PyGame {
    inner: Mutex<GameInner>,
}

#[pymethods]
impl PyGame {
    /// A powered-on machine. `seed` seeds load randomization (a natural RNG state, spawn cycle, edge cell);
    /// `states_dir` overrides where bare state names resolve; `route` plays the rooms as that route does (its own
    /// game.yaml rooms over the others, phase X; None: the rooms every route plays alike).
    #[new]
    #[pyo3(signature = (seed=0, render=false, states_dir=None, look_ahead=true, route=None))]
    fn new(
        py: Python<'_>,
        seed: u64,
        render: bool,
        states_dir: Option<PathBuf>,
        look_ahead: bool,
        route: Option<&str>,
    ) -> PyResult<Self> {
        let rom = context::rom(py)?;
        let data = context::data(py, states_dir.as_deref())?;
        let map = match route {
            Some(route) if !data.map.routes.contains_key(route) => {
                let known: Vec<&String> = data.map.routes.keys().collect();
                return Err(crate::errors::ConfigError::new_err(format!(
                    "Unknown route '{route}' (routes.yaml has {known:?})"
                )));
            }
            Some(route) => data.map.route_map(route),
            None => data.map.clone(),
        };
        let mut session = Session::new(ZCore::power_on(rom.clone()), map);
        session.set_render(render);
        session.look_ahead = if look_ahead { zelda::LookAhead::All } else { zelda::LookAhead::Off };
        Ok(PyGame {
            inner: Mutex::new(GameInner {
                session,
                rng: ChaCha8Rng::seed_from_u64(seed),
                store: TfzStore::new(&data, rom),
                render,
                loaded: false,
            }),
        })
    }

    /// Loads a state (name, path, TFZSTATE bytes or Snapshot), applies randomization and overrides, and gains
    /// control of Link (unless `controllable`: the state already is an action boundary).  A state saved inside a
    /// room with its watch keeps it; a pre-entry state starts unwatched (`zelda::Session::load_watched`).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (state, randomize_rng=true, fresh_room=false, controllable=false, ram_overrides=None, seed=None))]
    fn load(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyAny>,
        randomize_rng: bool,
        fresh_room: bool,
        controllable: bool,
        ram_overrides: Option<&Bound<'_, PyDict>>,
        seed: Option<u64>,
    ) -> PyResult<PyGameState> {
        let mut g = self.inner.lock();
        let snap = resolve_state(py, &g.store, state)?;
        let opts = LoadOptions {
            randomize_rng,
            fresh_room,
            controllable,
            overrides: overrides(ram_overrides)?,
            banked_kills: Vec::new(),
            entry: None,
        };
        if let Some(seed) = seed {
            g.rng = ChaCha8Rng::seed_from_u64(seed);
        }
        let GameInner { session, rng, .. } = &mut *g;
        let view = session
            .load_watched(&snap.machine, &snap.watch, &opts, rng)
            .map_err(zelda_err)?
            .clone();
        g.loaded = true;
        Ok(PyGameState::new(view))
    }

    /// Boots the game from console power on by controller inputs alone (`zelda::power_on`): the file-select
    /// screen, `delay` idle frames there (any frame count: the game RNG's phase at the start), `name` registered in
    /// slot 1 (1 to 8 of A-Z, 0-9 and space; not ZELDA), the game started, and control of Link gained.  No
    /// memory is written.  The machine must be at power on (a fresh `Game`).
    #[pyo3(signature = (name="LINK", delay=0))]
    fn boot(&self, name: &str, delay: u32) -> PyResult<PyGameState> {
        let mut g = self.inner.lock();
        if g.loaded || g.session.nes().frame() != 0 {
            return Err(PyValueError::new_err(
                "boot() needs a machine at power on: this one has run frames or loaded a state",
            ));
        }
        let GameInner { session, rng, .. } = &mut *g;
        zelda::power_on::boot(session.nes_mut(), name, delay).map_err(|e| match e {
            ZeldaError::Boot(_) => PyValueError::new_err(e.to_string()),
            e => zelda_err(e),
        })?;
        let live = session.nes().snapshot();
        let view = session
            .load(&live, &LoadOptions::default(), rng)
            .map_err(zelda_err)?
            .clone();
        g.loaded = true;
        Ok(PyGameState::new(view))
    }

    /// Executes one option (`'MOVE N 16'`, head indices or an `Action`) and returns what changed.
    fn act(&self, action: &Bound<'_, PyAny>) -> PyResult<PyChange> {
        let action = extract_action(action)?;
        let mut g = self.inner.lock();
        g.state()?;
        let change = g.session.act(action).map_err(zelda_err)?;
        Ok(PyChange { change })
    }

    /// Writes named RAM variables at the current frame (no emulation) and rebuilds the state and mask.
    fn apply_ram(&self, values: &Bound<'_, PyDict>) -> PyResult<PyGameState> {
        let values = overrides(Some(values))?;
        let mut g = self.inner.lock();
        g.loaded = true;
        Ok(PyGameState::new(g.session.apply_ram(&values).clone()))
    }

    fn set_value(&self, name: &str, value: i64) -> PyResult<PyGameState> {
        let values = [(var(name)?, ram_byte(name, value)?)];
        let mut g = self.inner.lock();
        g.loaded = true;
        Ok(PyGameState::new(g.session.apply_ram(&values).clone()))
    }

    /// A byte by CPU address ($0000-$07FF, $6000-$7FFF).
    fn read(&self, addr: u16) -> PyResult<u8> {
        check_addr(addr)?;
        Ok(zelda::Nes::peek(self.inner.lock().session.nes(), addr))
    }

    /// Writes a byte ($0000-$07FF, $6000-$7FFF) and rebuilds the state.
    fn write(&self, addr: u16, value: u8) -> PyResult<()> {
        check_addr(addr)?;
        let mut g = self.inner.lock();
        zelda::Nes::poke(g.session.nes_mut(), addr, value);
        g.rebuild();
        Ok(())
    }

    /// A copy of RAM then PRG-RAM (10,240 bytes, the old `emu.ram` layout).
    fn ram<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        let g = self.inner.lock();
        let nes = g.session.nes();
        let mut out = Vec::with_capacity(0x2800);
        out.extend_from_slice(zelda::Nes::ram(nes));
        out.extend_from_slice(zelda::Nes::prg_ram(nes));
        PyArray::from_vec(py, out)
    }

    /// Holds raw buttons (`'UP+A'`, `['UP', 'A']` or a controller byte) for `frames` frames, bypassing the
    /// option executor (GIL released; Ctrl-C stops it between chunks of `PRESS_CHUNK` frames).
    #[pyo3(signature = (buttons, frames=1))]
    fn press(&self, py: Python<'_>, buttons: &Bound<'_, PyAny>, frames: u32) -> PyResult<PyGameState> {
        let b = extract_buttons(buttons)?;
        let mut remaining = frames;
        loop {
            let n = remaining.min(PRESS_CHUNK);
            let state = py.detach(|| {
                let mut g = self.inner.lock();
                g.loaded = true;
                g.session.press(b, n).clone()
            });
            remaining -= n;
            if remaining == 0 {
                return Ok(PyGameState::new(state));
            }
            py.check_signals()?;
        }
    }

    /// Plays a `TFMOVIE` (its `base` movies first, from the same directory) on the current machine: from
    /// power-on for corpus movies. Returns the state at the end.
    fn play_movie(&self, py: Python<'_>, path: PathBuf) -> PyResult<PyGameState> {
        let m = movie::Movie::load(&path).map_err(|e| PyValueError::new_err(format!("{e:#}")))?;
        let rom = context::rom(py)?;
        if m.rom_sha1 != rom.payload_sha1() {
            return Err(PyValueError::new_err(format!(
                "{} was recorded with another ROM",
                path.display()
            )));
        }
        let dir = path.parent().map(PathBuf::from).unwrap_or_default();
        let stop = AtomicBool::new(false);
        let played = interruptible(
            py,
            || {
                let mut g = self.inner.lock();
                movie::play(&mut Player(&mut g.session, &stop), &m, &dir)
                    .map_err(|e| format!("{e:#}"))?;
                Ok::<_, String>(g.rebuild())
            },
            || stop.store(true, Ordering::Relaxed),
        )?;
        Ok(PyGameState::new(played.map_err(PyValueError::new_err)?))
    }

    fn snapshot(&self) -> PySnapshot {
        PySnapshot::new(self.inner.lock().session.snapshot())
    }

    /// Resumes a snapshot without stepping.
    fn restore(&self, snapshot: &Bound<'_, PySnapshot>) -> PyGameState {
        let mut g = self.inner.lock();
        g.loaded = true;
        PyGameState::new(g.session.restore(&snapshot.get().snap).clone())
    }

    /// The current machine as a `TFZSTATE` file, with the session's watch beside it.
    fn save_state<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let g = self.inner.lock();
        PyBytes::new(py, &g.store.encode(&g.session.snapshot()))
    }

    /// Writes the current machine as a `TFZSTATE` file with the session's watch beside it (atomically).
    fn save_state_file(&self, path: PathBuf) -> PyResult<()> {
        let g = self.inner.lock();
        let bytes = g.store.encode(&g.session.snapshot());
        g.store
            .write(&path, &bytes)
            .map_err(|e| pyo3::exceptions::PyOSError::new_err(format!("{}: {e}", path.display())))
    }

    #[getter]
    fn state(&self) -> PyResult<PyGameState> {
        Ok(PyGameState::new(self.inner.lock().state()?))
    }

    /// The flat action mask of the current state.
    #[getter]
    fn mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        mask_array(py, self.inner.lock().session.mask())
    }

    /// The legal actions as text (`MOVE[N,S] WAIT ...`).
    #[getter]
    fn legal(&self) -> String {
        self.inner.lock().session.mask().to_string()
    }

    fn is_allowed(&self, action: &Bound<'_, PyAny>) -> PyResult<bool> {
        let action = extract_action(action)?;
        Ok(self.inner.lock().session.mask().is_allowed(&action))
    }

    /// Action kinds removed from every mask (names, e.g. `['BOMB']`).
    fn set_disabled_kinds(&self, kinds: Vec<String>) -> PyResult<()> {
        let kinds = kinds
            .iter()
            .map(|k| {
                ActionKind::from_name(k)
                    .ok_or_else(|| PyValueError::new_err(format!("unknown action kind {k:?}")))
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.inner.lock().session.set_disabled_kinds(&kinds);
        Ok(())
    }

    /// Offer the CLIP kind where a grid-point skip is available (`zelda::clips`; a specialist's `clips: true`) and the
    /// run-time switch allows it ([`set_clips_allowed`], default on). A `CLIP <dir>` action runs the skip whatever
    /// this says (the mask only offers it when on).
    fn set_clips(&self, enabled: bool) {
        self.inner.lock().session.set_clips(enabled);
    }

    /// Offer SWORD's and BEAMS' split swing where it works (`zelda::split`; a specialist's `items: {split_swing}`,
    /// off by default). A `SWORD <dir> SPLIT` action plays the split whatever this says (the mask only offers it when
    /// on).
    fn set_split_swings(&self, on: bool) {
        self.inner.lock().session.set_split_swings(on);
    }

    /// The run-time clips switch (round 22; default on): off masks CLIP whatever `set_clips` says, on the mask this
    /// call recomputes.
    fn set_clips_allowed(&self, allowed: bool) {
        self.inner.lock().session.set_clips_allowed(allowed);
    }

    #[getter]
    fn clips_allowed(&self) -> bool {
        self.inner.lock().session.clips_allowed()
    }

    /// Whether the grid-point skip is available in `direction` now (`zelda::clips::skip_available`).
    fn skip_available(&self, direction: &str) -> PyResult<bool> {
        let direction = Direction::from_name(direction)
            .ok_or_else(|| PyValueError::new_err(format!("unknown direction {direction:?}")))?;
        let state = self.inner.lock().state()?;
        Ok(zelda::clips::skip_available(&state, direction))
    }

    /// Render emulated frames (from the next one on).
    #[getter]
    fn get_render(&self) -> bool {
        self.inner.lock().render
    }

    #[setter]
    fn set_render(&self, on: bool) {
        let mut g = self.inner.lock();
        g.render = on;
        g.session.set_render(on);
    }

    /// The last rendered frame as (240, 256, 3) uint8 RGB; `RenderDisabledError` when rendering is off.
    fn screen<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let g = self.inner.lock();
        screen(py, g.session.nes(), g.render)
    }

    #[getter]
    fn get_capture_pre_entry(&self) -> bool {
        self.inner.lock().session.capture_pre_entry()
    }

    #[setter]
    fn set_capture_pre_entry(&self, on: bool) {
        self.inner.lock().session.set_capture_pre_entry(on);
    }

    /// The snapshot of the last frame before the most recent room entry (with `capture_pre_entry`).
    #[getter]
    fn last_pre_entry(&self) -> Option<PySnapshot> {
        self.inner
            .lock()
            .session
            .last_pre_entry()
            .cloned()
            .map(PySnapshot::new)
    }

    /// Real frames emulated by this game (look-ahead excluded).
    #[getter]
    fn frame(&self) -> u64 {
        self.inner.lock().session.frame()
    }

    /// Frames since the last load.
    #[getter]
    fn total_frames(&self) -> u64 {
        self.inner.lock().session.total_frames
    }

    /// Actions since the last load.
    #[getter]
    fn steps(&self) -> u64 {
        self.inner.lock().session.steps
    }

    /// Every fired weapon is simulated forward (`zelda::LookAhead::All`); False: none.
    #[getter]
    fn get_look_ahead(&self) -> bool {
        self.inner.lock().session.look_ahead == zelda::LookAhead::All
    }

    #[setter]
    fn set_look_ahead(&self, on: bool) {
        self.inner.lock().session.look_ahead = if on { zelda::LookAhead::All } else { zelda::LookAhead::Off };
    }

    /// Location, Link, inventory, room, entities and legal actions as text.
    fn describe_state(&self) -> PyResult<String> {
        let g = self.inner.lock();
        let state = g.state()?;
        Ok(describe::describe_state(&state, Some(g.session.mask())))
    }

    #[staticmethod]
    fn describe_change(change: &Bound<'_, PyChange>) -> String {
        describe::describe_change(&change.get().change)
    }

    /// ASCII map of the room's tile grid.
    fn render_grid(&self) -> PyResult<String> {
        let state = self.inner.lock().state()?;
        Ok(describe::render_grid(&state))
    }

    /// The masked-out width of the flat mask (`MASK_SIZE`).
    #[classattr]
    const MASK_SIZE: usize = MASK_SIZE;
}
