//! Shared test helpers: zcore over the ROM (and a frame-counting wrapper) and the named states (`TFZSTATE` files in
//! `triforce/states`): listed, loaded, run into play.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use zcore::{MachineState, Rom, ZCore};
use zelda::Nes;
use zelda::game_map::{GAME_YAML, GameMap, ROUTES_YAML};

/// The 100% route's name.
pub const HUNDRED: &str = "hundred";

/// The map the 100% route plays (its own game.yaml rooms) with `steps` (routes.yaml step lines) for its steps: a part
/// of it, played from its first step by a Link who holds nothing. Its tables that name rooms of the whole route, and
/// `items:`, are left out.
pub fn hundred_part(steps: &str) -> Arc<GameMap> {
    use serde_yaml_ng::Value;
    let mut routes: Value = serde_yaml_ng::from_str(ROUTES_YAML).unwrap();
    for table in ["bomb_rules", "macros", "cheats"] {
        routes[table].as_mapping_mut().unwrap().remove(HUNDRED);
    }
    routes[HUNDRED] = serde_yaml_ng::from_str(&format!("states: hundred\nsteps:\n{steps}")).unwrap();
    let map = GameMap::from_yaml(GAME_YAML, &serde_yaml_ng::to_string(&routes).unwrap()).expect("the test route");
    Arc::new(map).route_map(HUNDRED)
}

/// zcore with `.1` counting every frame run (look-ahead frames included; restores don't rewind it).
pub struct Counted(pub ZCore, pub u64);

impl Nes for Counted {
    type State = MachineState;

    fn run_frame(&mut self, buttons: u8, render: bool) {
        self.0.run_frame(buttons, render);
        self.1 += 1;
    }

    fn ram(&self) -> &[u8; 0x800] {
        self.0.ram()
    }

    fn prg_ram(&self) -> &[u8; 0x2000] {
        self.0.prg_ram()
    }

    fn poke(&mut self, addr: u16, value: u8) {
        self.0.poke(addr, value);
    }

    fn snapshot(&self) -> MachineState {
        self.0.snapshot()
    }

    fn restore(&mut self, state: &MachineState) {
        self.0.restore(state);
    }

    fn poke_state(state: &mut MachineState, addr: u16, value: u8) {
        state.poke(addr, value);
    }
}

pub fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The ROM (`$TRIFORCE_ROM`, else `roms/zelda.nes`). Missing: panics (`test_rom`), or None with
/// `TRIFORCE_ALLOW_NO_ROM=1`.
pub fn rom() -> Option<Arc<Rom>> {
    test_rom::path()?; // before the LazyLock, so every test fails with the ROM message, not a poisoned lock
    static ROM: LazyLock<Option<Arc<Rom>>> =
        LazyLock::new(|| test_rom::bytes().map(|bytes| Rom::from_ines(&bytes).expect("valid Zelda ROM")));
    ROM.clone()
}

/// A powered-on zcore, or None when the ROM is missing.
pub fn open_core() -> Option<ZCore> {
    rom().map(ZCore::power_on)
}

/// THE state loader of the zelda tests: every test that starts from a named state decodes
/// `triforce/states/<name>.state` here.
pub fn load_named_state(name: &str) -> MachineState {
    let path = repo().join(format!("triforce/states/{name}.state"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    zcore::state_file::decode(&rom().expect("ROM"), &bytes)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .machine
}

/// Every named state's name (`triforce/states/<name>.state`), sorted.
pub fn named_states() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(repo().join("triforce/states"))
        .expect("states dir")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "state"))
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// zcore loaded with the named state and run (frames drawn when `render`) to its first frame of play (game mode 5);
/// None if it is not there within 600 frames (a cave or a cellar runs other modes).
pub fn to_play(name: &str, render: bool) -> Option<ZCore> {
    let mut core = open_core().expect("ROM");
    core.restore(&load_named_state(name));
    for _ in 0..600 {
        if core.ram()[0x12] == 5 {
            return Some(core);
        }
        core.run_frame(0, render);
    }
    (core.ram()[0x12] == 5).then_some(core)
}

/// Whether a dungeon room is a cellar (`d & $3F` is $3E or $3F); the overworld has none.
pub fn is_cellar(prg: &[u8], level: u8, room: u8) -> bool {
    level > 0 && zelda::graphics::level_block(prg, zelda::graphics::grid_of(level)).d[usize::from(room)] & 0x3F >= 0x3E
}
