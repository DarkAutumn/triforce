//! The v2 action schema and masking (`triforce/actions.py`): kind x direction x third head (a timed kind's duration,
//! a swing's [`Form`]).

use crate::enums::{ActionKind, Direction};
use crate::game::GameView;
use std::fmt;

/// 2: the CLIP kind (round 21, the grid-point skip macro). 3: RECORDER, FOOD and CANDLE (round 24; kinds 8-10, the
/// existing indices kept, so a schema 2 checkpoint is widened by `triforce convert-model`, not retrained). 4: WAIT
/// takes a direction (pressed one frame: Link turns to face it) and its lengths are 0, 4, 8 and 16 (2.0.2.0; a
/// schema 3 network's WAIT heads mean something else, so it is refused, not converted). 5: SWORD and BEAMS take a
/// [`Form`] on the third head, `SPLIT` the split swing (docs/split-swing-design.md; no shape changes, and with the
/// split masked, as it is unless a family's `items: {split_swing}` is on, a schema 4 network acts as before).
pub const ACTION_SCHEMA_VERSION: u32 = 5;
/// 6: a swing's forms with the wand in it ([`Form::Wand`], [`Form::WandSplit`]), on third-head slots schema 5 left
/// unused. No shape changes. Only a task with `items: {wand: true}` offers them and writes this number; every other task
/// writes [`ACTION_SCHEMA_VERSION`], and any%'s files say nothing of it (the owner, Dec 22: 100%'s items, code and
/// network shape stay out of any%).
pub const WAND_ACTION_SCHEMA: u32 = 6;
/// The oldest action schema a network may have and still act under this one, unconverted: schema 4's heads mean what
/// they did, and its SWORD and BEAMS third-head rows (`SPLIT`) are masked while the split is off.
pub const OLDEST_ACTION_SCHEMA: u32 = 4;

pub const DIRECTIONS: [Direction; 8] = [
    Direction::N,
    Direction::S,
    Direction::W,
    Direction::E,
    Direction::NW,
    Direction::NE,
    Direction::SW,
    Direction::SE,
];
pub const CARDINALS: [Direction; 4] = [Direction::N, Direction::S, Direction::W, Direction::E];
/// MOVE's lengths (frames walked).
pub const DURATIONS: [u8; 4] = [4, 8, 16, 32];
/// WAIT's lengths (frames of no buttons after its turning frame; 0: the turn alone, "look this way").
pub const WAIT_DURATIONS: [u8; 4] = [0, 4, 8, 16];

pub const NUM_KINDS: usize = 11;
pub const NUM_DIRECTIONS: usize = 8;
pub const NUM_DURATIONS: usize = 4;
/// Flat mask layout: `[kind (K) | direction (K x D) | duration (K x U)]`.
pub const MASK_SIZE: usize = NUM_KINDS + NUM_KINDS * NUM_DIRECTIONS + NUM_KINDS * NUM_DURATIONS;

pub fn direction_index(d: Direction) -> Option<usize> {
    DIRECTIONS.iter().position(|&x| x == d)
}

/// The lengths a timed kind's duration head indexes: WAIT's ([`WAIT_DURATIONS`]) or MOVE's ([`DURATIONS`]).
pub const fn durations(kind: ActionKind) -> [u8; NUM_DURATIONS] {
    if matches!(kind, ActionKind::Wait) { WAIT_DURATIONS } else { DURATIONS }
}

pub fn duration_index(kind: ActionKind, d: u8) -> Option<usize> {
    durations(kind).iter().position(|&x| x == d)
}

/// MOVE and WAIT have durations.
pub const fn is_timed(kind: ActionKind) -> bool {
    matches!(kind, ActionKind::Move | ActionKind::Wait)
}

/// Every kind except RECORDER has a direction (WAIT's since schema 4: the way Link turns to face).
pub const fn is_directional(kind: ActionKind) -> bool {
    !matches!(kind, ActionKind::Recorder)
}

/// Only the boomerang flies diagonally.
pub const fn is_diagonal(kind: ActionKind) -> bool {
    matches!(kind, ActionKind::Boomerang)
}

/// A swing's form (action schema 5): the third head's choice for the kinds that have forms ([`has_forms`]). `Split`
/// is the split swing: pressed facing the opposite of the action's direction, turned to it mid-swing, so the blade
/// sweeps both sides and the beam leaves the action's way (`crate::split`). `Wand` and `WandSplit` (schema 6, 100%'s
/// alone: `crate::wand::allow_forms`) are the same two with B pressed on A's frame; while a Bubble's touch blocks the
/// sword the game reads B alone, and the wand swings by itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Form {
    #[default]
    Plain,
    Split,
    Wand,
    WandSplit,
}

/// The forms' third-head order and names ("" for the plain swing).
pub const FORMS: [Form; 4] = [Form::Plain, Form::Split, Form::Wand, Form::WandSplit];
pub const FORM_NAMES: [&str; 4] = ["", "SPLIT", "WAND", "WAND-SPLIT"];
/// The forms a task without `items: {wand}` knows: what any%'s files name (schema 5).
pub const SWORD_FORMS: usize = 2;

impl Form {
    pub const fn index(self) -> usize {
        self as usize
    }

    pub fn from_index(index: usize) -> Option<Form> {
        FORMS.get(index).copied()
    }

    pub const fn name(self) -> &'static str {
        FORM_NAMES[self as usize]
    }

    /// The swing turns to its direction mid-swing (`crate::split`).
    pub const fn is_split(self) -> bool {
        matches!(self, Form::Split | Form::WandSplit)
    }

    /// B is pressed with A (`crate::wand`).
    pub const fn has_wand(self) -> bool {
        matches!(self, Form::Wand | Form::WandSplit)
    }
}

/// The forms a mask offers of one swing ([`ActionMask::forms`]), as a slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Forms {
    held: [Form; 4],
    len: usize,
}

impl std::ops::Deref for Forms {
    type Target = [Form];

    fn deref(&self) -> &[Form] {
        &self.held[..self.len]
    }
}

impl IntoIterator for Forms {
    type Item = Form;
    type IntoIter = std::iter::Take<std::array::IntoIter<Form, 4>>;

    fn into_iter(self) -> Self::IntoIter {
        self.held.into_iter().take(self.len)
    }
}

/// SWORD and BEAMS take a [`Form`] on the third head (schema 5; the wand's two, schema 6).
pub const fn has_forms(kind: ActionKind) -> bool {
    matches!(kind, ActionKind::Sword | ActionKind::Beams)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionError(pub String);

impl fmt::Display for ActionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ActionError {}

/// A timed option.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Action {
    pub kind: ActionKind,
    pub direction: Direction,
    pub duration: u8,
    /// The swing's form ([`has_forms`] kinds; `Plain` for every other).
    pub form: Form,
}

impl Action {
    /// Validated constructor (directional kinds need a direction, cardinal unless diagonal-capable, WAIT's may be
    /// none: a plain WAIT, the way Link faces, [`Action::resolved`]; timed kinds a duration of their kind's
    /// [`durations`]).
    pub fn new(
        kind: ActionKind,
        direction: Direction,
        duration: u8,
    ) -> Result<Action, ActionError> {
        if is_directional(kind) && !(kind == ActionKind::Wait && direction == Direction::None) {
            if direction_index(direction).is_none() {
                return Err(ActionError(format!("{} requires a direction", kind.name())));
            }
            if !is_diagonal(kind) && !direction.is_cardinal() {
                return Err(ActionError(format!(
                    "{} does not support diagonal {}",
                    kind.name(),
                    direction.name()
                )));
            }
        }
        if is_timed(kind) && duration_index(kind, duration).is_none() {
            return Err(ActionError(format!(
                "{} requires a duration in {:?}",
                kind.name(),
                durations(kind)
            )));
        }
        Ok(Action {
            kind,
            direction,
            duration,
            form: Form::Plain,
        })
    }

    /// This action in `form`: an error for a form other than `Plain` on a kind without forms.
    pub fn with_form(self, form: Form) -> Result<Action, ActionError> {
        if form != Form::Plain && !has_forms(self.kind) {
            return Err(ActionError(format!("{} has no form {}", self.kind.name(), form.name())));
        }
        Ok(Action { form, ..self })
    }

    /// The split swing of `kind` (SWORD or BEAMS) ending facing `direction`.
    pub fn split(kind: ActionKind, direction: Direction) -> Result<Action, ActionError> {
        Action::new(kind, direction, 0)?.with_form(Form::Split)
    }

    /// A plain WAIT (no direction) as the WAIT toward Link's facing in `state` (what it plays); any other action as
    /// it is. The session plays and reports the resolved action, so a recorded WAIT always carries its direction.
    pub fn resolved(self, state: &GameView) -> Action {
        if self.kind == ActionKind::Wait && self.direction == Direction::None {
            Action { direction: facing(state), ..self }
        } else {
            self
        }
    }

    /// From head outputs, ignoring heads that don't apply (the third for a kind neither timed nor with forms; for
    /// SWORD and BEAMS it is the [`Form`]). Errors for out-of-range indices and for
    /// diagonal directions on kinds that can't use them.
    pub fn from_indices(
        kind: usize,
        direction: usize,
        duration: usize,
    ) -> Result<Action, ActionError> {
        let kind = ActionKind::from_index(kind)
            .ok_or_else(|| ActionError(format!("no action kind {kind}")))?;
        let d = if is_directional(kind) {
            *DIRECTIONS
                .get(direction)
                .ok_or_else(|| ActionError(format!("no direction {direction}")))?
        } else {
            Direction::None
        };
        let u = if is_timed(kind) {
            *durations(kind)
                .get(duration)
                .ok_or_else(|| ActionError(format!("no duration {duration}")))?
        } else {
            0
        };
        let action = Action::new(kind, d, u)?;
        if has_forms(kind) {
            let form = Form::from_index(duration).ok_or_else(|| ActionError(format!("no form {duration}")))?;
            return action.with_form(form);
        }
        Ok(action)
    }

    /// (kind, direction, duration) head indices; non-applicable heads are 0. A plain WAIT has no direction index (it is
    /// Link's facing): resolve it first ([`Action::resolved`]); given one, this panics.
    pub fn to_indices(&self) -> [usize; 3] {
        assert!(
            !(self.kind == ActionKind::Wait && self.direction == Direction::None),
            "{self}: a plain WAIT has no direction index; resolve it (Action::resolved) first"
        );
        [
            self.kind.index(),
            if is_directional(self.kind) {
                direction_index(self.direction).unwrap_or(0)
            } else {
                0
            },
            if is_timed(self.kind) {
                duration_index(self.kind, self.duration).unwrap_or(0)
            } else if has_forms(self.kind) {
                self.form.index()
            } else {
                0
            },
        ]
    }

    /// Parses 'MOVE N 16', 'sword e', 'sword e split', 'beams n wand-split', 'wait 8', 'wait w 0', 'boomerang nw' (timed
    /// kinds default to 16; a WAIT without a direction is a plain WAIT, Link's facing).
    pub fn parse(text: &str) -> Result<Action, ActionError> {
        let upper = text.to_uppercase();
        let mut parts = upper.split_whitespace().peekable();
        let kind_name = parts
            .next()
            .ok_or_else(|| ActionError("empty action".into()))?;
        let kind = ActionKind::from_name(kind_name)
            .ok_or_else(|| ActionError(format!("unknown kind {kind_name}")))?;
        let mut direction = Direction::None;
        let mut duration = 0;
        let plain_wait = kind == ActionKind::Wait && parts.peek().is_none_or(|p| Direction::from_name(p).is_none());
        if is_directional(kind) && !plain_wait {
            let d = parts
                .next()
                .ok_or_else(|| ActionError(format!("{} requires a direction", kind.name())))?;
            direction = Direction::from_name(d)
                .ok_or_else(|| ActionError(format!("unknown direction {d}")))?;
        }
        if is_timed(kind) {
            duration = match parts.next() {
                Some(d) => d
                    .parse()
                    .map_err(|_| ActionError(format!("bad duration {d}")))?,
                None => 16,
            };
        }
        let mut form = Form::Plain;
        if has_forms(kind)
            && let Some(named) = FORMS.into_iter().skip(1).find(|f| parts.peek() == Some(&f.name()))
        {
            parts.next();
            form = named;
        }
        let rest: Vec<&str> = parts.collect();
        if !rest.is_empty() {
            return Err(ActionError(format!(
                "Unexpected tokens in action '{text}': {rest:?}"
            )));
        }
        Action::new(kind, direction, duration)?.with_form(form)
    }
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.kind.name())?;
        if is_directional(self.kind) && self.direction != Direction::None {
            write!(f, " {}", self.direction.name())?;
        }
        if is_timed(self.kind) {
            write!(f, " {}", self.duration)?;
        }
        if self.form != Form::Plain {
            write!(f, " {}", self.form.name())?;
        }
        Ok(())
    }
}

/// Legal actions: kind[K], direction[K][D], third head[K][U] (a timed kind's durations; a swing's forms, the row all
/// false where its split isn't offered: the head doesn't apply, the plain swing).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActionMask {
    pub kind: [bool; NUM_KINDS],
    pub direction: [[bool; NUM_DIRECTIONS]; NUM_KINDS],
    pub duration: [[bool; NUM_DURATIONS]; NUM_KINDS],
}

impl ActionMask {
    /// Allows `kind` (with `direction`); timed kinds get every duration.
    pub fn allow(&mut self, kind: ActionKind, direction: Option<Direction>) {
        let k = kind.index();
        self.kind[k] = true;
        if let Some(d) = direction {
            self.direction[k][direction_index(d).expect("mask direction")] = true;
        }
        if is_timed(kind) {
            self.duration[k] = [true; NUM_DURATIONS];
        }
    }

    /// Allows timed `kind` in `direction` with the one `duration` (beside any other direction it has).
    pub fn allow_duration(&mut self, kind: ActionKind, direction: Direction, duration: u8) {
        let k = kind.index();
        self.kind[k] = true;
        self.direction[k][direction_index(direction).expect("mask direction")] = true;
        self.duration[k][duration_index(kind, duration).expect("mask duration")] = true;
    }

    pub fn disallow_kind(&mut self, kind: ActionKind) {
        let k = kind.index();
        self.kind[k] = false;
        self.direction[k] = [false; NUM_DIRECTIONS];
        self.duration[k] = [false; NUM_DURATIONS];
    }

    /// Removes `kind` in `direction`; the kind goes when no direction is left.
    pub fn disallow(&mut self, kind: ActionKind, direction: Direction) {
        let k = kind.index();
        if let Some(i) = direction_index(direction) {
            self.direction[k][i] = false;
        }
        if !self.direction[k].iter().any(|&b| b) {
            self.disallow_kind(kind);
        }
    }

    /// Offers `kind`'s split swing ([`has_forms`]) beside its plain swing, in every direction the kind has.
    pub fn allow_split(&mut self, kind: ActionKind) {
        debug_assert!(has_forms(kind) && self.kind[kind.index()], "{} is offered and has forms", kind.name());
        let k = kind.index();
        self.duration[k][Form::Plain.index()] = true;
        self.duration[k][Form::Split.index()] = true;
    }

    /// Whether `kind`'s split swing is offered ([`ActionMask::allow_split`]).
    pub fn allows_split(&self, kind: ActionKind) -> bool {
        has_forms(kind) && self.duration[kind.index()][Form::Split.index()]
    }

    /// Offers `kind`'s swing with the wand in it (`crate::wand::allow_forms`): beside the plain swing, or alone where the
    /// sword is blocked (`alone`). The split's own rules add its split ([`ActionMask::allow_form`]).
    pub fn allow_wand(&mut self, kind: ActionKind, alone: bool) {
        self.duration[kind.index()][Form::Plain.index()] = !alone;
        self.allow_form(kind, Form::Wand);
    }

    /// Offers `form` of `kind`'s swing, whatever else its row holds.
    pub fn allow_form(&mut self, kind: ActionKind, form: Form) {
        debug_assert!(has_forms(kind) && self.kind[kind.index()], "{} is offered and has forms", kind.name());
        self.duration[kind.index()][form.index()] = true;
    }

    /// The forms of `kind`'s swing the mask offers, in the head's order: the plain swing alone where its row is all
    /// false.
    pub fn forms(&self, kind: ActionKind) -> Forms {
        let row = &self.duration[kind.index()];
        let offered = has_forms(kind) && self.kind[kind.index()];
        let alone = !row.contains(&true);
        let mut forms = Forms { held: [Form::Plain; 4], len: 0 };
        for form in FORMS.into_iter().filter(|f| offered && if alone { *f == Form::Plain } else { row[f.index()] }) {
            forms.held[forms.len] = form;
            forms.len += 1;
        }
        forms
    }

    /// Whether the mask allows `action`; a plain WAIT (no direction, Link's facing) wherever WAIT is.
    pub fn is_allowed(&self, action: &Action) -> bool {
        let k = action.kind.index();
        if !self.kind[k] {
            return false;
        }
        let plain_wait = action.kind == ActionKind::Wait && action.direction == Direction::None;
        if is_directional(action.kind)
            && !plain_wait
            && !direction_index(action.direction).is_some_and(|i| self.direction[k][i])
        {
            return false;
        }
        if is_timed(action.kind)
            && !duration_index(action.kind, action.duration).is_some_and(|i| self.duration[k][i])
        {
            return false;
        }
        // A swing's row all false is the plain swing alone; with a form on it, what it says (while the sword is blocked
        // the wand's forms are on and the plain swing is not).
        let forms = &self.duration[k];
        if has_forms(action.kind) && !forms[action.form.index()] && (action.form != Form::Plain || forms.contains(&true)) {
            return false;
        }
        true
    }

    pub fn directions(&self, kind: ActionKind) -> Vec<Direction> {
        DIRECTIONS
            .iter()
            .enumerate()
            .filter(|(i, _)| self.direction[kind.index()][*i])
            .map(|(_, d)| *d)
            .collect()
    }

    pub fn to_flat(&self) -> [bool; MASK_SIZE] {
        let mut out = [false; MASK_SIZE];
        out[..NUM_KINDS].copy_from_slice(&self.kind);
        for k in 0..NUM_KINDS {
            out[NUM_KINDS + k * NUM_DIRECTIONS..NUM_KINDS + (k + 1) * NUM_DIRECTIONS]
                .copy_from_slice(&self.direction[k]);
            let base = NUM_KINDS + NUM_KINDS * NUM_DIRECTIONS + k * NUM_DURATIONS;
            out[base..base + NUM_DURATIONS].copy_from_slice(&self.duration[k]);
        }
        out
    }

    pub fn from_flat(flat: &[bool; MASK_SIZE]) -> ActionMask {
        let mut m = ActionMask::default();
        m.kind.copy_from_slice(&flat[..NUM_KINDS]);
        for k in 0..NUM_KINDS {
            m.direction[k].copy_from_slice(
                &flat[NUM_KINDS + k * NUM_DIRECTIONS..NUM_KINDS + (k + 1) * NUM_DIRECTIONS],
            );
            let base = NUM_KINDS + NUM_KINDS * NUM_DIRECTIONS + k * NUM_DURATIONS;
            m.duration[k].copy_from_slice(&flat[base..base + NUM_DURATIONS]);
        }
        m
    }
}

impl fmt::Display for ActionMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut parts = Vec::new();
        for kind in ActionKind::ALL {
            if !self.kind[kind.index()] {
                continue;
            }
            let mut text = kind.name().to_owned();
            if is_directional(kind) {
                let dirs: Vec<&str> = self.directions(kind).iter().map(|d| d.name()).collect();
                text += &format!("[{}]", dirs.join(","));
            }
            parts.push(text);
        }
        f.write_str(&parts.join(" "))
    }
}

/// Legal actions of a state (`compute_action_mask`). An attack is legal only where the game would start its weapon
/// ([`GameView::weapon_ready`]) and the buttons can make that strike from here ([`crate::attack::plan`]: the press
/// or a turn first, inside asm:Link_FilterInput's border bands, no sideways turn the game refuses); a B item that
/// is not the selected one also needs the item sub-screen to open ([`crate::submenu::can_open`]). RECORDER, FOOD and
/// CANDLE follow the same rules (the item held, the game would use it, the buttons can); RECORDER only where
/// [`recorder_wanted`] (a route narrows it per step: `crate::Session::set_recorder_facings`), FOOD only where a
/// Grumble waits for it ([`food_wanted`]), and no BOOMERANG while placed food lies (round 26: the boomerang shares its
/// slot and would take it away, asm:Boomerang_Wield) or in a `no_boomerang` room (2.0.3.0: 7:0x0d,
/// `crate::GameMap::no_boomerang`). MOVE also presses into a secret Armos from its side
/// ([`GameView::is_secret_armos_direction`]) and into the secret gravestone from below (round 27,
/// [`GameView::is_secret_push_direction`]); no MOVE at all while a Like-Like holds Link ([`GameView::link_held`]).
/// While Link's shove (knockback) runs, one MOVE alone besides the attacks: the shove's way, ended by the shove
/// ([`shove_duration`], `Executor::run_shove`), and no WAIT. Otherwise WAIT toward Link's facing always, and toward
/// another direction where [`wait_turns`]. While a Wallmaster is still to come, the clock fence ([`fence_clocks`]).
/// BEAMS facing W or E where the game would delete the shot at once is SWORD that way (2.0.4.0, W7:
/// [`crate::beams::shot_dropped`]). A family's `items:` switches mask them further (`env::config::ItemsConfig`, with
/// the efficacy mask, `crate::efficacy`), and a route narrows ARROW and MOVE
/// (`crate::Session::set_arrow_facings`, `crate::Session::set_vetoed_doorways`).
pub fn compute_action_mask(state: &GameView) -> ActionMask {
    compute_action_mask_on_demand(state, crate::cheats::OnDemand::NONE)
}

/// [`compute_action_mask`] with the game's refusal for lack of the item lifted for what `on_demand` offers (2.0.2.0:
/// BOMB with an empty bag, ARROW with no rupee; the cheated blue candle: CANDLE with this room's one flame used;
/// `crate::cheats`): the unit is written in when it is chosen (`crate::Session::act`). Every other rule of the kind
/// stands.
pub fn compute_action_mask_on_demand(state: &GameView, on_demand: crate::cheats::OnDemand) -> ActionMask {
    let mut mask = ActionMask::default();

    // Held by a Like-Like (asm:IsLinkParalyzed) the game discards every direction (asm:Link_Update): no MOVE moves
    // him, so none is offered, not even the all-four fallback below; WAIT and the strikes in his facing are left
    // (Wizz50, Nov 27: gen1-others/s1r4 pressed a no-op MOVE inside the hold, where no shot or touch reaches him,
    // for the chain's 2000 steps in 39 of 100 Dungeon 6 runs).
    let held = state.link_held();
    // Shoved, Link goes where the shove takes him and the game reads no direction until it ends
    // (asm:Link_HandleInput); A and B still work. The one non-attack action is a MOVE the shove's way, of the
    // duration whose walk covers about the shove's distance, played until the shove ends (the owner, Nov 27: its
    // outcome is what a MOVE's is; a WAIT that carried Link 32 pixels would teach that a WAIT moves him).
    let shove = shove_move(state);
    for d in CARDINALS {
        if !held
            && shove.is_none()
            && (state.can_link_move(d)
                || state.is_push_block_direction(d)
                || state.is_secret_armos_direction(d)
                || state.is_secret_push_direction(d))
        {
            mask.allow(ActionKind::Move, Some(d));
        }
    }
    if let Some(m) = shove {
        mask.allow_duration(ActionKind::Move, m.direction, m.duration);
    } else {
        for d in CARDINALS {
            if wait_turns(state, d, held) {
                mask.allow(ActionKind::Wait, Some(d));
            }
        }
    }

    let has_enemies = state.has_active_enemies();
    let has_items = !state.items.is_empty();
    let has_bomb_walls = !state.bomb_walls().is_empty() || state.ow_bomb_secret_closed();
    let menu_opens = crate::submenu::can_open(state);
    let mut available = state.available_actions();
    for kind in [ActionKind::Bomb, ActionKind::Arrow] {
        available[kind.index()] |= on_demand.offers(kind);
    }
    let fresh_flame = |kind: ActionKind| kind == ActionKind::Candle && on_demand.candle;
    let ready = |kind: ActionKind| usable(state, &available, kind, menu_opens, fresh_flame(kind));

    for kind in [
        ActionKind::Sword,
        ActionKind::Beams,
        ActionKind::Boomerang,
        ActionKind::Arrow,
        ActionKind::Bomb,
    ] {
        let barred = kind == ActionKind::Boomerang
            && (food_lies(state) || state.game_map().no_boomerang(state.full_location()));
        if !ready(kind) || barred {
            continue;
        }
        let pickup = matches!(
            kind,
            ActionKind::Sword | ActionKind::Beams | ActionKind::Boomerang | ActionKind::Arrow
        );
        if kind == ActionKind::Bomb {
            // The big Digdogger takes a bomb from Link's entry, spawning too (2.0.4.0, `crate::efficacy`).
            let digdogger = state.enemies.iter().any(|e| e.is_big_digdogger() && !e.is_dying());
            if !(has_enemies || has_bomb_walls || digdogger) {
                continue;
            }
        } else if !has_enemies && !(has_items && pickup) {
            continue;
        }
        for d in state.attack_directions(kind) {
            mask.allow(kind, Some(d));
        }
    }
    // W7 (2.0.4.0): facing W or E where the game deletes the shot at once (`crate::beams::shot_dropped`: a dungeon's W
    // column facing W), the swing is a plain stab with the beam's sound: SWORD that way, not BEAMS.
    for d in [Direction::W, Direction::E] {
        if mask.directions(ActionKind::Beams).contains(&d) && crate::beams::shot_dropped(state, d) {
            mask.disallow(ActionKind::Beams, d);
            mask.allow(ActionKind::Sword, Some(d));
        }
    }
    for kind in [ActionKind::Food, ActionKind::Candle] {
        if ready(kind) && (kind != ActionKind::Food || food_wanted(state)) {
            for d in state.attack_directions(kind) {
                mask.allow(kind, Some(d));
            }
        }
    }
    if recorder_wanted(state)
        && ready(ActionKind::Recorder)
        && crate::attack::plan(state, ActionKind::Recorder, Direction::None).is_some()
    {
        mask.allow(ActionKind::Recorder, None);
    }

    if !held && !mask.direction[ActionKind::Move.index()].iter().any(|&b| b) {
        for d in CARDINALS {
            mask.allow(ActionKind::Move, Some(d));
        }
    }
    fence_clocks(&mut mask, state, &state.fenced_clocks());
    mask
}

/// 2.0.3.0's clock fence (the owner, Dec 4, on 7:0x0d: "Fence it"; [`crate::game::CLOCK_FENCE`]): while a Wallmaster
/// is still to come (`clocks`: [`GameView::fenced_clocks`]; 2.0.4.0, also every lying clock while taking one could
/// strand the fight, `crate::Session::set_walk_fence`), no MOVE whose walk takes Link into the fence of a
/// lying clock (or deeper into one he stands in: [`crate::game::fence_blocks`], the way [`crate::game::walk_way`]
/// says his next frame goes), no SWORD or BEAMS whose swing would take it ([`crate::game::swing_takes`], from where
/// he stands or, when the strike turns him first, from a step or two that way: a turn's press can move him) and no
/// BOOMERANG or ARROW whose flight line crosses it ([`crate::game::flight_takes`]: either takes a lying clock it flies
/// over) are offered; the executor ends a MOVE at the fence (`crate::executor`). A shove's MOVE stays: the shove
/// carries him whatever is pressed. The boomerang is judged at the throw only: its return flies to wherever Link has
/// walked meanwhile and may cross a clock the line out missed, rare enough to let be (as the shove).
pub fn fence_clocks(mask: &mut ActionMask, state: &GameView, clocks: &[(i32, i32)]) {
    if clocks.is_empty() {
        return;
    }
    let ram = &state.ram()[..0x800];
    let link = (state.link.position.x, state.link.position.y);
    if shove_move(state).is_none() {
        for d in CARDINALS {
            if crate::game::fence_blocks(clocks, link, crate::game::walk_way(ram, d)) {
                mask.disallow(ActionKind::Move, d);
            }
        }
    }
    // A press across Link's line off a grid point first walks him along it to the grid point (asm:Link_ModifyDirOnGridLine)
    // and strikes from there (FableRules82 P2: 0-2 pixels along the strike was a guess): the input model's position at
    // the press ([`crate::attack::press_link`]). No attack whose turn walks Link onto a clock (his own take box on any
    // pixel of that walk), nor a swing that takes one from where it starts.
    let kinds = [
        ActionKind::Sword,
        ActionKind::Beams,
        ActionKind::Bomb,
        ActionKind::Boomerang,
        ActionKind::Arrow,
        ActionKind::Food,
        ActionKind::Candle,
    ];
    for kind in kinds {
        for d in mask.directions(kind) {
            let Some(at) = crate::attack::press_link(state, kind, d) else {
                continue;
            };
            let at = (i32::from(at.x), i32::from(at.y));
            let (sx, sy) = ((at.0 - link.0).signum(), (at.1 - link.1).signum());
            let walk = (link.0 - at.0).abs().max((link.1 - at.1).abs());
            let walked_onto = (0..=walk).any(|k| {
                let p = (link.0 + k * sx, link.1 + k * sy);
                clocks.iter().any(|&c| crate::game::link_takes(p, c))
            });
            let swings = matches!(kind, ActionKind::Sword | ActionKind::Beams);
            let flies = matches!(kind, ActionKind::Boomerang | ActionKind::Arrow);
            if walked_onto
                || (swings && clocks.iter().any(|&c| crate::game::swing_takes(at, c, d)))
                || (flies && clocks.iter().any(|&c| crate::game::flight_takes(at, d, c)))
            {
                mask.disallow(kind, d);
            }
        }
    }
}

/// The inventory holds `kind` (`available`, [`GameView::available_actions`]), the game would start it now
/// ([`GameView::weapon_ready_with`]; `fresh_flame`: the blue candle's used flame given back on demand) and, for a B
/// item not selected, the sub-screen opens (`menu_opens`, [`crate::submenu::can_open`]). An on-demand BOMB is held to
/// that too, deliberately conservative: `Session::act` writes bombs onto B with the bomb, so it never opens the
/// sub-screen, but where the sub-screen can't open (a flute tune, a brightening room, the pause) it isn't offered.
fn usable(
    state: &GameView,
    available: &[bool; NUM_KINDS],
    kind: ActionKind,
    menu_opens: bool,
    fresh_flame: bool,
) -> bool {
    available[kind.index()]
        && state.weapon_ready_with(kind, fresh_flame)
        && !(crate::submenu::needs_selection(state, kind) && !menu_opens)
}

/// The MOVE duration whose ordinary walk (1.5 pixels a frame, asm:Link_InitSpeed) is closest to a shove of `pixels`
/// (the shorter on a tie): Link's full shove of `$20` pixels is a MOVE 16 (24 pixels walked).
pub fn shove_duration(pixels: i32) -> u8 {
    DURATIONS.into_iter().min_by_key(|&d| (i32::from(d) * 3 - pixels * 2).abs()).expect("durations")
}

/// The one MOVE the mask offers while Link's shove runs (none while a Like-Like holds him): the shove's direction,
/// with the duration [`shove_duration`] gives the pixels it will still carry him ([`GameView::link_shove`]).
pub fn shove_move(state: &GameView) -> Option<Action> {
    if state.link_held() {
        return None;
    }
    let (direction, pixels) = state.link_shove()?;
    Some(Action { kind: ActionKind::Move, direction, duration: shove_duration(pixels), form: Form::Plain })
}

/// WAIT `d` is offered (schema 4): toward Link's facing always (a plain WAIT: nothing pressed); toward another way
/// where its one frame of `d` is a turn the game takes and nothing more ([`crate::attack::step`]):
/// - the frame turns him to face `d` (on a grid point, or a turn back off it, asm:Link_ModifyDirOnGridLine case 3):
///   off the grid a press across his line never turns him but walks him on or back, and that one frame is the
///   grid-point skip's priming press (mechanics.md "Grid-point skip", `crate::clips`);
/// - not in a doorway (`DoorwayDir` set): a press across it walks him along it (asm:Link_ModifyDirInDoorway), a turn
///   back can take him out of it (asm:Doorway_CheckLink) and, on the screen edge, out of the room
///   (asm:Link_CheckScreenEdge, which runs there without the tile test);
/// - not dropped by asm:Link_FilterInput, not while a Like-Like holds him (`held`);
/// - no doorway entered, no door opened, the room not left;
/// - no ladder laid ([`GameView::lays_ladder`]: the frame takes an object slot), no Armos woken and no Ghini released
///   ([`GameView::presses_statue`]).
///
/// A WAIT that moved Link on would teach that a WAIT moves him.
pub fn wait_turns(state: &GameView, d: Direction, held: bool) -> bool {
    if d == facing(state) {
        return true;
    }
    let s = crate::attack::Link::read(&state.ram()[..0x800]);
    if held || s.doorway != 0 {
        return false;
    }
    // The ladder is laid on a frame that ends on a grid point facing water with the press held: where Link stands
    // after the turning frame (a turn back off the grid can reach the grid point in it).
    let Ok(n) = crate::attack::step(state, &s, d) else { return false };
    let lays = n.offset == 0 && state.lays_ladder(i32::from(n.x), i32::from(n.y), d);
    n.dir == d.value() && n.doorway == 0 && !lays && !state.presses_statue(d)
}

/// The way Link faces, as the WAIT that turns him nowhere (a plain WAIT); N where `ObjDir` holds no one direction.
pub fn facing(state: &GameView) -> Direction {
    if state.link.direction.is_cardinal() { state.link.direction } else { Direction::N }
}

/// The game would play the recorder now, and the buttons can from here (the game's rules only: where the route wants
/// it is [`recorder_wanted`]'s, or the route's).
pub fn recorder_playable(state: &GameView) -> bool {
    usable(state, &state.available_actions(), ActionKind::Recorder, crate::submenu::can_open(state), false)
        && crate::attack::plan(state, ActionKind::Recorder, Direction::None).is_some()
}

/// Where playing the recorder does something a dungeon route wants (round 24): a dungeon room in play (mode 5) that
/// holds a big Digdogger ($38, $39) and has not heard the recorder since Link came in (`FluteUsedState` $51B = 0; the
/// game zeroes it on room entry). There the tune starts the Digdogger's shrink and split (asm:Digdogger_HandleFlute,
/// zelda-asm/docs/enemies.md "Digdogger"); a second play changes nothing. Without a route nowhere else: on the overworld
/// it summons the whirlwind (asm:Whirlwind_Summon) or drains the pond of Q1 room 0x42 (asm:Flute_SecretRoomIdsOW),
/// which only a route step wants (round 26: `crate::objectives::GameCompletion::recorder_facings`, which also keeps it
/// from a big Digdogger Link only crosses, 7:0x39, and, 2.0.3.0, holds it on a `recorder: near` step, 7:0x1c, until
/// Link is within a bomb's reach of the big one: [`near_big_digdogger`]).
pub fn recorder_wanted(state: &GameView) -> bool {
    use crate::enums::enemy::{DIGDOGGER2, DIGDOGGER3};
    state.level() != 0
        && state.peek(ADDR_MODE) == MODE_PLAY
        && state.peek(ADDR_FLUTE_USED_STATE) == 0
        && state.enemies.iter().any(|e| matches!(e.id, DIGDOGGER2 | DIGDOGGER3))
}

/// How far Link's middle may be from the small Digdoggers' middle (pixels, on each axis) for a bomb laid toward them to
/// catch the three the big one splits into (2.0.3.0, [`near_big_digdogger`]): a bomb lies 16 px ahead of Link's middle
/// and its blast reaches a monster whose middle is under 24 px (`$18`) off on both axes
/// (asm:Bomb_CheckBombOrFireVsMonster): 16 + 24 = 40. The small ones are made at the big one's own position
/// (asm:Digdogger_HandleFlute@LoopMakeChild), 16 x 16, so their middle is the big one's position + 8, not its middle
/// (+ 16): FableRules82 P3, until then RECORDER was offered up to 8 px too far on the W and N sides. The lab's line
/// (Deaths67: Link 24 px west of the big one; all three dead in 34 of 40 runs) is inside; the big one's touch (32 x 32
/// against Link's 16 x 16: middles under 24 apart) is closer still, so the ring out to 40 is "close enough to drop a
/// bomb but not close enough to hit" (the owner).
pub const DIGDOGGER_BOMB_REACH: i32 = 40;

/// The middle of the small Digdoggers a big one (`e`) would split into: its position + 8 ([`DIGDOGGER_BOMB_REACH`]).
fn children_middle(e: &crate::game::Enemy) -> (i32, i32) {
    (e.position.x + 8, e.position.y + 8)
}

/// Link is within a bomb's reach of a big Digdogger (`$38`, `$39`) in `state`'s room: his middle (position + 8) within
/// [`DIGDOGGER_BOMB_REACH`] of the middle of the small ones it would split into on both axes. The route's
/// `recorder: near` (7:0x1c, the owner, Dec 4: "don't whistle until link is near the boss") offers RECORDER only then
/// (`crate::objectives::GameCompletion::recorder_facings`).
pub fn near_big_digdogger(state: &GameView) -> bool {
    let (lx, ly) = (state.link.position.x + 8, state.link.position.y + 8);
    state.enemies.iter().filter(|e| e.is_big_digdogger()).any(|e| {
        let (mx, my) = children_middle(e);
        (mx - lx).abs() <= DIGDOGGER_BOMB_REACH && (my - ly).abs() <= DIGDOGGER_BOMB_REACH
    })
}

/// A bomb of Link's is still on its fuse (object slots `$10`/`$11`, `ObjState` `$11`-`$12`, before the blast's `$13`:
/// asm:Bomb_StateTimes) with its middle under 24 px (`$18`, the blast's reach) of the middle of the small ones a big
/// Digdogger would split into on both axes (its position + 8: asm:Digdogger_HandleFlute@MakeChildren; FableData82 P3,
/// until then 32 px from the big one's middle, which let a bomb 40 px from the small ones count). The fuse runs through
/// the recorder's freeze and the blast waits for its end (Deaths67's lab), so a recorder played now splits the big one
/// onto this bomb: the owner's "Bomb -> flute whistle -> bomb", judged by the explorer's line
/// (`env::explore::LineSpec`).
pub fn bomb_waits_by_big_digdogger(state: &GameView) -> bool {
    const BLAST: i32 = 0x18;
    let bomb = |slot: u16| {
        (0x11..=0x12).contains(&state.peek(ADDR_OBJ_STATE + slot)).then(|| {
            (i32::from(state.peek(ADDR_OBJ_X + slot)) + 8, i32::from(state.peek(ADDR_OBJ_Y + slot)) + 8)
        })
    };
    let bombs = [bomb(0x10), bomb(0x11)];
    state.enemies.iter().filter(|e| e.is_big_digdogger()).any(|e| {
        let (mx, my) = children_middle(e);
        bombs.iter().flatten().any(|&(bx, by)| (bx - mx).abs() < BLAST && (by - my).abs() < BLAST)
    })
}

/// A Grumble Goriya waits for food (round 26, 7:0x28): slot 1 holds it (type `$36`) in its state 1, its text typed
/// (asm:Grumble_State1WaitForFood takes food lying anywhere in the room). Nowhere else is food wanted: placed, it
/// only lies there (asm:Food_Wield doesn't consume it) and keeps the boomerang's slot.
pub fn food_wanted(state: &GameView) -> bool {
    state.peek(ADDR_OBJ_TYPE + 1) == OBJ_GRUMBLE && state.peek(ADDR_OBJ_STATE + 1) == 1
}

/// Placed food lies in slot `$0F` (its state's bit 7, asm:Food_Wield).
pub fn food_lies(state: &GameView) -> bool {
    state.peek(ADDR_OBJ_STATE + 0x0F) & 0x80 != 0
}

const ADDR_MODE: u16 = 0x12;
const MODE_PLAY: u8 = 5;
/// asm:FluteUsedState: 0, 1 once the recorder was played in this room, 2 while a Digdogger shrinks.
const ADDR_FLUTE_USED_STATE: u16 = 0x51B;
/// `ObjType` and `ObjState` tables; the Grumble Goriya's type.
const ADDR_OBJ_TYPE: u16 = 0x34F;
const ADDR_OBJ_STATE: u16 = 0xAC;
const OBJ_GRUMBLE: u8 = 0x36;
/// `ObjX` and `ObjY` tables (0: Link; `$10`/`$11`: his bombs).
const ADDR_OBJ_X: u16 = 0x70;
const ADDR_OBJ_Y: u16 = 0x84;

#[cfg(test)]
mod tests {
    //! Port of the pure action tests in tests/test_core.py.
    use super::*;

    #[test]
    fn action_indices_round_trip() {
        for text in [
            "MOVE N 16",
            "WAIT W 8",
            "WAIT S 0",
            "SWORD E",
            "BOOMERANG NW",
            "ARROW S",
            "BOMB W",
            "CLIP W",
            "CLIP N",
            "BEAMS N",
            "RECORDER",
            "FOOD W",
            "CANDLE N",
        ] {
            let a = Action::parse(text).unwrap();
            let [k, d, u] = a.to_indices();
            assert_eq!(Action::from_indices(k, d, u).unwrap(), a, "{text}");
            assert_eq!(a.to_string(), text);
        }
    }

    #[test]
    fn from_indices_ignores_heads_that_do_not_apply() {
        assert_eq!(
            Action::from_indices(1, 2, 2).unwrap(),
            Action::parse("WAIT W 8").unwrap()
        );
        // SWORD's third head is its form (schema 5; the wand's, schema 6): 0 plain, 1 split, 2 wand, 3 wand-split.
        assert_eq!(Action::from_indices(2, 3, 0).unwrap(), Action::parse("SWORD E").unwrap());
        assert_eq!(Action::from_indices(2, 3, 1).unwrap(), Action::parse("SWORD E SPLIT").unwrap());
        assert_eq!(Action::from_indices(2, 3, 3).unwrap(), Action::parse("SWORD E WAND-SPLIT").unwrap());
        assert!(Action::from_indices(2, 3, 4).is_err());
        assert_eq!(Action::from_indices(4, 3, 3).unwrap(), Action::parse("BOMB E").unwrap());
        assert_eq!(Action::from_indices(8, 3, 2).unwrap(), Action::parse("RECORDER").unwrap());
    }

    #[test]
    fn invalid_actions_are_rejected() {
        for text in [
            "SWORD NW", "MOVE NE 8", "MOVE N 5", "MOVE N 0", "WAIT 3", "WAIT 32", "WAIT NE 4", "BOMB", "CLIP",
            "CLIP SE", "CLIP W 8", "RECORDER N", "FOOD", "FOOD NE", "CANDLE", "CANDLE SW", "CANDLE E 8",
        ] {
            assert!(Action::parse(text).is_err(), "{text}");
        }
    }

    #[test]
    fn mask_flat_round_trip() {
        let mut mask = ActionMask::default();
        mask.allow(ActionKind::Move, Some(Direction::N));
        mask.allow(ActionKind::Wait, Some(Direction::E));
        mask.allow(ActionKind::Boomerang, Some(Direction::SE));
        mask.allow(ActionKind::Recorder, None);
        let flat = mask.to_flat();
        assert_eq!(flat.len(), 11 + 11 * 8 + 11 * 4);
        assert_eq!(ActionMask::from_flat(&flat), mask);
        assert!(mask.is_allowed(&Action::parse("MOVE N 32").unwrap()));
        assert!(!mask.is_allowed(&Action::parse("MOVE S 32").unwrap()));
        assert!(mask.is_allowed(&Action::parse("BOOMERANG SE").unwrap()));
        assert!(mask.is_allowed(&Action::parse("RECORDER").unwrap()));
        assert!(!mask.is_allowed(&Action::parse("CANDLE N").unwrap()));
        mask.disallow_kind(ActionKind::Boomerang);
        assert!(!mask.is_allowed(&Action::parse("BOOMERANG SE").unwrap()));
        assert!(mask.is_allowed(&Action::parse("WAIT E 0").unwrap()));
        assert!(mask.is_allowed(&Action::parse("WAIT 16").unwrap()), "a plain WAIT wherever WAIT is");
        assert!(!mask.is_allowed(&Action::parse("WAIT N 0").unwrap()));
        assert_eq!(mask.to_string(), "MOVE[N] WAIT[E] RECORDER");
    }

    /// A swing's row says which forms are offered: all false is the plain swing alone, the wand's beside it or, the
    /// sword blocked, without it.
    #[test]
    fn a_swings_row_holds_its_forms() {
        let forms = |set: &dyn Fn(&mut ActionMask)| {
            let mut mask = ActionMask::default();
            mask.allow(ActionKind::Sword, Some(Direction::E));
            set(&mut mask);
            assert_eq!(ActionMask::from_flat(&mask.to_flat()), mask);
            let named = mask.forms(ActionKind::Sword);
            for form in FORMS {
                let action = Action::new(ActionKind::Sword, Direction::E, 0).unwrap().with_form(form).unwrap();
                assert_eq!(mask.is_allowed(&action), named.contains(&form), "{action} in {named:?}");
            }
            named
        };
        assert_eq!(*forms(&|_| ()), [Form::Plain]);
        assert_eq!(*forms(&|m| m.allow_split(ActionKind::Sword)), [Form::Plain, Form::Split]);
        assert_eq!(*forms(&|m| m.allow_wand(ActionKind::Sword, false)), [Form::Plain, Form::Wand]);
        assert_eq!(*forms(&|m| m.allow_wand(ActionKind::Sword, true)), [Form::Wand]);
        assert!(ActionMask::default().forms(ActionKind::Sword).is_empty());
    }
}
