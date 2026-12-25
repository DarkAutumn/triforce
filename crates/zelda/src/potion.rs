//! The potion and the letter, for a 100% run (zelda-asm `docs/items.md` "Potion (blue, red) and Letter"). No route
//! takes a potion today (the owner, Nov 19: "We aren't doing potions or continues"); this is the game's rule as
//! functions and a controller-only driver the emulator tests prove, for the run that will.
//!
//! **Doses** (`InvPotion` $65E, 0-2): a blue potion adds one, a red one sets two (asm:Item_Take_CheckClass1,
//! asm:Item_TakeClass2Grade; [`crate::shops::Inventory::take`]).
//!
//! **Drinking** (asm:Potion_Wield): B newly pressed with the potion (slot 7) on B, Link in state 0 and B not dropped
//! by the border bands (asm:Link_FilterInput): one dose is spent, `World_IsFillingHearts` = 1 and `PauseState` = 2.
//! Health is not tested: at full health the dose is spent all the same. While `PauseState` is 2 the play update runs
//! only the heart refill and the rupee count ([`Refill`], asm:World_FillHearts: +6 to the partial heart a frame, 43
//! frames an empty heart), which clears `PauseState` and `IsSwordBlocked` when the hearts are full.
//!
//! **The letter** (`InvLetter` $666: 0 none, 1 held, 2 shown): the free ware of cave `$18`. A medicine shop (person
//! `$74`) does nothing until B is pressed there with the letter on B (`SelectedItemSlot` `$0F`;
//! asm:Cave_UpdatePerson): then `InvLetter` = 2, the selection is written to slot 7 and the shop opens in the same
//! frame. The letter sits in the potion's place on the item screen and is skipped while a potion is held
//! (asm:Inv_FindAndSelectOccupiedSlot), so a Link holding a potion (the take-any cave's red one) cannot show it.

use crate::nes::Nes;

pub mod ram {
    pub const GAME_MODE: u16 = 0x12;
    pub const FLUTE_TIMER: u16 = 0x3C;
    pub const ROOM_BRIGHTENING: u16 = 0x51E;
    pub const IS_FILLING_HEARTS: u16 = 0x63;
    pub const PAUSE_STATE: u16 = 0xE0;
    pub const SUBMENU_STATE: u16 = 0xE1;
    pub const OBJ_STATE: u16 = 0xAC;
    pub const IS_SWORD_BLOCKED: u16 = 0x52E;
    pub const SELECTED_ITEM: u16 = 0x656;
    pub const INV_POTION: u16 = 0x65E;
    pub const INV_LETTER: u16 = 0x666;
    pub const HEART_VALUES: u16 = 0x66F;
    pub const HEART_PARTIAL: u16 = 0x670;
}

/// `SelectedItemSlot` of the potion and of the letter.
pub const POTION_SLOT: u8 = 7;
pub const LETTER_SLOT: u8 = 0x0F;
/// `PauseState` while a potion's refill runs.
pub const PAUSED_BY_REFILL: u8 = 2;
/// `InvLetter` once shown to the old woman.
pub const LETTER_SHOWN: u8 = 2;
/// asm:World_FillHearts: the partial heart's gain a frame, and the fill at which the next frame completes a heart.
pub const FILL_STEP: u8 = 6;
pub const FILL_COMPLETE: u8 = 0xF8;

/// The hearts as asm:World_FillHearts fills them: `HeartValues` (high nibble containers - 1, low nibble full hearts)
/// and `HeartPartial`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refill {
    pub heart_values: u8,
    pub partial: u8,
    /// `World_IsFillingHearts`.
    pub filling: bool,
}

impl Refill {
    /// A potion just drunk with these hearts.
    pub fn drunk(heart_values: u8, partial: u8) -> Refill {
        Refill { heart_values, partial, filling: true }
    }

    /// One frame (asm:World_FillHearts): below `$F8` the partial heart gains 6; else it empties and a full heart is
    /// added, or, at containers - 1 full hearts, it becomes `$FF` and the refill ends (which also ends the potion's
    /// pause and clears `IsSwordBlocked`).
    pub fn step(&mut self) {
        if !self.filling {
            return;
        }
        if self.partial < FILL_COMPLETE {
            self.partial += FILL_STEP;
            return;
        }
        self.partial = 0;
        if self.heart_values >> 4 != self.heart_values & 0x0F {
            self.heart_values += 1;
            return;
        }
        self.partial = 0xFF;
        self.filling = false;
    }

    /// Frames until the refill ends (counting the frame that ends it).
    pub fn frames(mut self) -> u32 {
        let mut n = 0;
        while self.filling {
            self.step();
            n += 1;
        }
        n
    }
}

/// Whether a B pressed now drinks a dose: a dose held, the potion on B, a play mode with the play update running (no
/// pause, the sub-screen closed, no flute tune, no candle brightening the room: asm:Mode5Play_Update), Link in
/// state 0, and B not dropped by the border band he faces (asm:Link_HandleInput, asm:Link_FilterInput,
/// asm:Potion_Wield). `ram`: CPU RAM.
pub fn can_drink(ram: &[u8]) -> bool {
    let peek = |a: u16| ram[usize::from(a)];
    let link = crate::attack::Link::read(ram);
    peek(ram::INV_POTION) != 0
        && peek(ram::SELECTED_ITEM) == POTION_SLOT
        && matches!(link.mode, 0x05 | 0x09 | 0x0B | 0x0C)
        && peek(ram::PAUSE_STATE) == 0
        && peek(ram::SUBMENU_STATE) == 0
        && peek(ram::FLUTE_TIMER) == 0
        && peek(ram::ROOM_BRIGHTENING) == 0
        && link.state == 0
        && crate::attack::button_survives(link.level, link.dir, link.x, link.y, true)
}

/// The selection once the potion slot empties (asm:StatusBar_CheckMissingItem): the letter's slot if Link holds the
/// letter, else None (the status bar's backward search picks another item).
pub fn selection_after_last_dose(letter: u8) -> Option<u8> {
    (letter != 0).then_some(LETTER_SLOT)
}

/// Whether the letter can be put on B on the item screen: held, and no potion (the potion takes its place).
pub fn letter_selectable(ram: &[u8]) -> bool {
    ram[usize::from(ram::INV_LETTER)] != 0 && ram[usize::from(ram::INV_POTION)] == 0
}

/// The controller-only driver.
pub mod drive {
    use super::*;
    use crate::executor::buttons;

    /// Presses B for two frames (a lag frame can lose a one-frame press; the second frame is no new press when the
    /// first was read), then releases it for a frame.
    fn press_b<N: Nes>(nes: &mut N) -> u32 {
        nes.run_frame(buttons::B, false);
        nes.run_frame(buttons::B, false);
        nes.run_frame(0, false);
        3
    }

    /// Drinks a dose through the item screen: selects the potion if it isn't on B ([`crate::submenu::select`]), then
    /// B. Returns the frames played to the press (the refill has started), or None if no dose was drunk.
    pub fn drink<N: Nes>(nes: &mut N) -> Option<u32> {
        let doses = nes.peek(ram::INV_POTION);
        if doses == 0 {
            return None;
        }
        let mut frames = 0;
        if nes.peek(ram::SELECTED_ITEM) != POTION_SLOT {
            frames += crate::submenu::select(nes, POTION_SLOT);
        }
        if !can_drink(nes.ram()) {
            return None;
        }
        frames += press_b(nes);
        (nes.peek(ram::INV_POTION) + 1 == doses).then_some(frames)
    }

    /// Shows the letter in a medicine shop: puts it on B on the item screen, then B. Returns the frames played, or
    /// None if the letter was not shown now (not held, already shown, or hidden under a potion).
    pub fn show_letter<N: Nes>(nes: &mut N) -> Option<u32> {
        if nes.peek(ram::INV_LETTER) != 1 || !letter_selectable(nes.ram()) {
            return None;
        }
        let mut frames = 0;
        if nes.peek(ram::SELECTED_ITEM) != LETTER_SLOT {
            frames += crate::submenu::select(nes, LETTER_SLOT);
        }
        if nes.peek(ram::SELECTED_ITEM) != LETTER_SLOT {
            return None;
        }
        frames += press_b(nes);
        (nes.peek(ram::INV_LETTER) == LETTER_SHOWN).then_some(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_heart_takes_43_frames() {
        // 3 containers, 1 full heart, the partial empty: two hearts to fill.
        let r = Refill::drunk(0x21, 0x00);
        // 0 -> $F6 in 41 frames, $FC on the 42nd, the heart completes on the 43rd; the last heart ends on the 86th.
        assert_eq!(r.frames(), 86);
        let mut one = Refill::drunk(0x22, 0x00);
        assert_eq!(one.frames(), 43);
        for _ in 0..43 {
            one.step();
        }
        assert_eq!(one, Refill { heart_values: 0x22, partial: 0xFF, filling: false });
    }

    #[test]
    fn a_full_health_drink_ends_after_one_frame() {
        let mut r = Refill::drunk(0x22, 0xFF);
        r.step();
        assert_eq!(r, Refill { heart_values: 0x22, partial: 0xFF, filling: false });
    }

    #[test]
    fn the_partial_heart_keeps_its_fill() {
        // Partial $80: (248 - 128) / 6 = 20 steps to $F8, then the completion.
        let mut r = Refill::drunk(0x20, 0x80);
        let n = Refill::drunk(0x20, 0x80).frames();
        assert_eq!(n, 21 + 43 + 43);
        for _ in 0..21 {
            r.step();
        }
        assert_eq!((r.heart_values, r.partial), (0x21, 0));
    }

    #[test]
    fn the_letter_hides_under_a_potion() {
        let inv = |potion: u8, letter: u8| {
            let mut r = [0u8; 0x800];
            r[usize::from(ram::INV_POTION)] = potion;
            r[usize::from(ram::INV_LETTER)] = letter;
            r
        };
        assert!(letter_selectable(&inv(0, 1)));
        assert!(!letter_selectable(&inv(1, 1)));
        assert!(!letter_selectable(&inv(0, 0)));
        assert_eq!(selection_after_last_dose(2), Some(LETTER_SLOT));
        assert_eq!(selection_after_last_dose(0), None);
    }
}
