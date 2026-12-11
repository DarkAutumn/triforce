//! The economy, for a 100% run: every overworld cave's wares and prices, how a purchase works, the bomb capacity
//! offer, the money-making game, the rupee count with its cap and floor, and the kill counter's fairy (zelda-asm
//! `docs/items.md` "Rupees", "Potion (blue, red) and Letter", "Bombs"; `docs/levelblock-ow.md` "Caves").
//!
//! Nothing here is on today's route: the route's two purchases (0x44's arrows, 0x34's food) are a movement onto
//! the ware with the rupees topped up by [`crate::cheats::shop_need`], and nothing here changes that. These are the
//! rules as functions and a controller-only driver ([`walk_to`], [`buy`]) that the emulator tests prove; wiring
//! them into the action space is a later step.
//!
//! **A cave** (asm:Cave_Init, asm:Cave_Init_SetUpTextAndWares): the overworld room's cave index (attribute B bits
//! 7-2, `$10`-`$23`) makes person type `$6A` + index - `$10` in object slot 1. Its three ware bytes are
//! `LevelBlockAttrsE[3 * (index - $10)]`, their prices 60 bytes on; the top two bits of the person's text selector
//! and of each ware byte gather into `CaveFlags` ([`cave_flags`]). Link is halted while the text is typed.
//!
//! **A purchase** (asm:Cave_State2TalkOrShopOrDoorCharge): in person state 2, every frame, the wares are tried right
//! to left; Link takes the first whose X equals his exactly with his Y less than 6 pixels from `$98`. Nothing is
//! taken while a debit is still counting off (`InvRupeesToSubtract` nonzero); a paid ware needs `InvRupees` at least
//! its price, which is posted as a debit (never taken at once, [`RupeeCount`]); a sword ware needs 5 or 12 heart
//! containers. The ware goes through asm:Item_Take ([`Inventory::take`]), Link holds it up for `$7F` frames, and the
//! person and the other wares vanish `$40` frames later: one ware per visit. A shop sells again on the next visit
//! (only the once-only persons check the room's item-taken flag, which any purchase sets).

use crate::nes::Nes;

/// RAM addresses (asm `Variables.inc`, `CaveVars.inc`).
pub mod ram {
    pub const CUR_LEVEL: u16 = 0x10;
    pub const GAME_MODE: u16 = 0x12;
    pub const FRAME_COUNTER: u16 = 0x15;
    pub const RANDOM: u16 = 0x18;
    pub const OBJ_TIMER: u16 = 0x28;
    pub const OBJ_X: u16 = 0x70;
    pub const OBJ_Y: u16 = 0x84;
    pub const OBJ_STATE: u16 = 0xAC;
    pub const ROOM_ID: u16 = 0xEB;
    pub const OBJ_TYPE: u16 = 0x34F;
    pub const OBJ_GRID_OFFSET: u16 = 0x394;
    /// asm:ObjUninitialized: nonzero until the object's init has run.
    pub const OBJ_UNINITIALIZED: u16 = 0x492;
    pub const IS_UPDATING_MODE: u16 = 0x11;
    pub const CAVE_FLAGS: u16 = 0x413;
    pub const PERSON_TEXT_SELECTOR: u16 = 0x415;
    pub const CAVE_ITEM_IDS: u16 = 0x422;
    pub const CAVE_PRICES: u16 = 0x430;
    pub const CAVE_CHOSEN_INDEX: u16 = 0x438;
    pub const MONEY_GAME_AMOUNTS: u16 = 0x448;
    pub const ITEM_TYPE_TO_LIFT: u16 = 0x505;
    pub const ITEM_LIFT_TIMER: u16 = 0x506;
    pub const WORLD_KILL_COUNT: u16 = 0x627;
    /// asm:InvItems: item slot n is `INV_ITEMS + n`, 40 slots ($657-$67E).
    pub const INV_ITEMS: u16 = 0x657;
    pub const INV_RUPEES: u16 = 0x66D;
    pub const INV_MAX_BOMBS: u16 = 0x67C;
    pub const INV_RUPEES_TO_ADD: u16 = 0x67D;
    pub const INV_RUPEES_TO_SUBTRACT: u16 = 0x67E;
    /// The overworld level block's attribute E, in PRG-RAM while the overworld's block is loaded (caves included).
    pub const LEVEL_BLOCK_ATTRS_E: u16 = 0x6A7E;
    /// asm:WorldFlags: one byte per room, bit `$10` item taken: the overworld's 128, levels 1-6's, levels 7-9's.
    pub const WORLD_FLAGS_OW: u16 = 0x67F;
    pub const WORLD_FLAGS_1_6: u16 = 0x6FF;
    pub const WORLD_FLAGS_7_9: u16 = 0x77F;
    pub const ITEM_TAKEN: u8 = 0x10;
}

/// Game modes.
pub mod mode {
    pub const PLAY: u8 = 0x05;
    pub const CELLAR: u8 = 0x09;
    pub const CAVE: u8 = 0x0B;
    /// The "take any road" cave (index `$14`): a cave with three stairs.
    pub const SHORTCUT: u8 = 0x0C;
}

/// Item ids (asm:Item_IdToSlot's index).
pub mod item {
    pub const BOMB: u8 = 0x00;
    pub const WOOD_SWORD: u8 = 0x01;
    pub const WHITE_SWORD: u8 = 0x02;
    pub const MAGIC_SWORD: u8 = 0x03;
    pub const FOOD: u8 = 0x04;
    pub const RECORDER: u8 = 0x05;
    pub const BLUE_CANDLE: u8 = 0x06;
    pub const RED_CANDLE: u8 = 0x07;
    pub const WOOD_ARROW: u8 = 0x08;
    pub const SILVER_ARROW: u8 = 0x09;
    pub const BOW: u8 = 0x0A;
    pub const MAGIC_KEY: u8 = 0x0B;
    pub const RAFT: u8 = 0x0C;
    pub const LADDER: u8 = 0x0D;
    pub const TRIFORCE_OF_POWER: u8 = 0x0E;
    pub const FIVE_RUPEES: u8 = 0x0F;
    pub const ROD: u8 = 0x10;
    pub const BOOK: u8 = 0x11;
    pub const BLUE_RING: u8 = 0x12;
    pub const RED_RING: u8 = 0x13;
    pub const BRACELET: u8 = 0x14;
    pub const LETTER: u8 = 0x15;
    pub const COMPASS: u8 = 0x16;
    pub const MAP: u8 = 0x17;
    pub const RUPEE: u8 = 0x18;
    pub const KEY: u8 = 0x19;
    pub const HEART_CONTAINER: u8 = 0x1A;
    pub const TRIFORCE: u8 = 0x1B;
    pub const MAGIC_SHIELD: u8 = 0x1C;
    pub const BOOMERANG: u8 = 0x1D;
    pub const MAGIC_BOOMERANG: u8 = 0x1E;
    pub const BLUE_POTION: u8 = 0x1F;
    pub const RED_POTION: u8 = 0x20;
    pub const CLOCK: u8 = 0x21;
    pub const HEART: u8 = 0x22;
    pub const FAIRY: u8 = 0x23;
    /// A cave ware byte's id for "no ware" (asm:Cave_DrawWares); a taken ware's byte is `$FF`.
    pub const NONE: u8 = 0x3F;
}

/// Item slots (asm:Item_IdToSlot's values; `InvItems + slot`).
pub mod slot {
    pub const BOMBS: u8 = 0x01;
    pub const POTION: u8 = 0x07;
    pub const COMPASS: u8 = 0x10;
    pub const MAP: u8 = 0x11;
    pub const FAIRY: u8 = 0x14;
    pub const RUPEES: u8 = 0x16;
    pub const KEYS: u8 = 0x17;
    pub const HEART_VALUES: u8 = 0x18;
    pub const HEART_PARTIAL: u8 = 0x19;
    pub const TRIFORCE: u8 = 0x1A;
    pub const TRIFORCE_OF_POWER: u8 = 0x1B;
    pub const FIVE_RUPEES: u8 = 0x1C;
    pub const MAX_BOMBS: u8 = 0x25;
    pub const RUPEES_TO_ADD: u8 = 0x26;
    pub const RUPEES_TO_SUBTRACT: u8 = 0x27;
}

/// asm:Item_IdToSlot.
const ITEM_TO_SLOT: [u8; 0x24] = [
    0x01, 0x00, 0x00, 0x00, 0x06, 0x05, 0x04, 0x04, 0x02, 0x02, 0x03, 0x0D, 0x09, 0x0C, 0x1B, 0x1C, 0x08, 0x0A, 0x0B,
    0x0B, 0x0E, 0x0F, 0x10, 0x11, 0x16, 0x17, 0x18, 0x1A, 0x1F, 0x1D, 0x1E, 0x07, 0x07, 0x15, 0x19, 0x14,
];

/// asm:Item_IdToDescriptor: class (high nibble: 0 set, 1 amount, 2 grade) and value (low nibble).
const ITEM_DESCRIPTOR: [u8; 0x24] = [
    0x14, 0x21, 0x22, 0x23, 0x01, 0x01, 0x21, 0x22, 0x21, 0x22, 0x01, 0x01, 0x01, 0x01, 0x01, 0x15, 0x01, 0x01, 0x21,
    0x22, 0x01, 0x01, 0x01, 0x01, 0x11, 0x11, 0x10, 0x01, 0x01, 0x01, 0x01, 0x11, 0x22, 0x01, 0x10, 0x12,
];

/// The item slot of item `id` (asm:Item_IdToSlot).
pub fn item_slot(id: u8) -> u8 {
    ITEM_TO_SLOT[usize::from(id)]
}

/// `CaveFlags` bits (asm:Cave_Init_SetUpTextAndWares).
pub mod flag {
    /// Link may take a ware (from the selector's bit 6).
    pub const PICK_UP: u8 = 0x01;
    /// A ware is paid (selector bit 7).
    pub const PAY: u8 = 0x02;
    /// The wares are drawn (ware 2's bit 6).
    pub const SHOW_WARES: u8 = 0x04;
    /// The rupee icon beside the price row (ware 2's bit 7).
    pub const SHOW_PRICES: u8 = 0x08;
    /// A paid hint (ware 1's bit 6).
    pub const HINT: u8 = 0x10;
    /// The money-making game (ware 1's bit 7).
    pub const MONEY_GAME: u8 = 0x20;
    /// The sword caves' heart container test (ware 0's bit 6).
    pub const NEEDS_HEARTS: u8 = 0x40;
    /// A minus sign before the prices (ware 0's bit 7).
    pub const MINUS_SIGN: u8 = 0x80;
}

/// `CaveFlags` from the person's text selector byte and its three ware bytes (asm:Cave_Init_SetUpTextAndWares):
/// ware 0's top bits stay 7-6, ware 1's go to 5-4, ware 2's to 3-2, the selector's to 1-0.
pub const fn cave_flags(selector: u8, wares: [u8; 3]) -> u8 {
    (wares[0] & 0xC0) | (wares[1] & 0xC0) >> 2 | (wares[2] & 0xC0) >> 4 | (selector & 0xC0) >> 6
}

/// One overworld cave as the ROM has it (`docs/levelblock-ow.md` "Caves"; asm:Cave_PersonTextSelectors and the
/// overworld block's attribute E).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cave {
    /// The cave index of the room's attribute B (`$10`-`$23`).
    pub index: u8,
    /// asm:Cave_PersonTextSelectors: bits 5-0 the text, bit 7 pay, bit 6 pick up.
    pub selector: u8,
    /// The three ware bytes, left to right: bits 5-0 the item id (`$3F` none), bits 7-6 cave flags.
    pub ware_bytes: [u8; 3],
    /// The three prices (or the gift's and the money game's base amounts).
    pub prices: [u8; 3],
    /// A first-quest overworld room that leads to it (the tests enter the cave through it).
    pub room: u8,
}

impl Cave {
    /// The person's object type (`$6A` + index - `$10`).
    pub const fn person(&self) -> u8 {
        self.index - CAVE_INDEX_FIRST + PERSON_FIRST
    }

    pub const fn flags(&self) -> u8 {
        cave_flags(self.selector, self.ware_bytes)
    }

    /// Ware `i`'s item id, or None.
    pub const fn ware(&self, i: usize) -> Option<u8> {
        match self.ware_bytes[i] & 0x3F {
            item::NONE => None,
            id => Some(id),
        }
    }
}

pub const CAVE_INDEX_FIRST: u8 = 0x10;
pub const PERSON_FIRST: u8 = 0x6A;

/// Person types.
pub mod person {
    pub const WOOD_SWORD: u8 = 0x6A;
    pub const TAKE_ANY: u8 = 0x6B;
    pub const WHITE_SWORD: u8 = 0x6C;
    pub const MAGIC_SWORD: u8 = 0x6D;
    pub const MONEY_GAME: u8 = 0x70;
    pub const DOOR_REPAIR: u8 = 0x71;
    pub const LETTER: u8 = 0x72;
    pub const MEDICINE: u8 = 0x74;
    pub const FIRST_GIFT: u8 = 0x7B;
    /// The dungeon person who sells bomb capacity (levels 1, 2, 5 and 7: asm:Person_InitUnderworldLevels1257).
    pub const BOMB_SELLER: u8 = 0x4F;
}

const fn cave(index: u8, selector: u8, ware_bytes: [u8; 3], prices: [u8; 3], room: u8) -> Cave {
    Cave { index, selector, ware_bytes, prices, room }
}

/// Every overworld cave, by index `$10`-`$23`.
pub const CAVES: [Cave; 20] = [
    cave(0x10, 0x40, [0x3F, 0x01, 0x7F], [0, 0, 0], 0x77),            // wooden sword
    cave(0x11, 0x60, [0x20, 0x3F, 0x5A], [0, 0, 0], 0x06),            // take any one: red potion, heart container
    cave(0x12, 0x42, [0x7F, 0x02, 0x7F], [0, 0, 0], 0x0A),            // white sword
    cave(0x13, 0x42, [0x7F, 0x03, 0x7F], [0, 0, 0], 0x09),            // magic sword
    cave(0x14, 0x04, [0x3F, 0x3F, 0x3F], [0, 0, 0], 0x1D),            // take any road
    cave(0x15, 0x06, [0x3F, 0x3F, 0x3F], [0, 0, 0], 0x1C),            // hint
    cave(0x16, 0x48, [0x98, 0x98, 0xD8], [10, 10, 10], 0x10),         // money-making game
    cave(0x17, 0x0A, [0x3F, 0x3F, 0x3F], [0, 0, 0], 0x01),            // door repair
    cave(0x18, 0x4C, [0x3F, 0x15, 0x7F], [0, 0, 0], 0x0E),            // the letter
    cave(0x19, 0x0E, [0x3F, 0x3F, 0x3F], [0, 0, 0], 0x75),            // hint
    cave(0x1A, 0xD0, [0x1F, 0x3F, 0xE0], [40, 0, 68], 0x02),          // medicine: blue potion, red potion
    cave(0x1B, 0xD2, [0x98, 0x58, 0xD8], [5, 10, 20], 0x1A),          // paid hints
    cave(0x1C, 0xD2, [0x98, 0x58, 0xD8], [10, 30, 50], 0x70),         // paid hints
    cave(0x1D, 0xDC, [0x1C, 0x00, 0xC8], [130, 20, 80], 0x25),        // magic shield, bombs, wooden arrow
    cave(0x1E, 0xDC, [0x1C, 0x19, 0xC6], [160, 100, 60], 0x0C),       // magic shield, key, blue candle
    cave(0x1F, 0xDE, [0x1C, 0x04, 0xE2], [90, 100, 10], 0x12),        // magic shield, food, heart
    cave(0x20, 0xDE, [0x19, 0x12, 0xC4], [80, 250, 60], 0x34),        // key, blue ring, food
    cave(0x21, 0x62, [0x3F, 0x98, 0x7F], [0, 30, 0], 0x13),           // secret: 30 rupees
    cave(0x22, 0x62, [0x3F, 0x98, 0x7F], [0, 100, 0], 0x0F),          // secret: 100 rupees
    cave(0x23, 0x62, [0x3F, 0x98, 0x7F], [0, 10, 0], 0x2B),           // secret: 10 rupees
];

/// The cave of index `$10`-`$23`.
pub fn cave_by_index(index: u8) -> Option<&'static Cave> {
    CAVES.get(usize::from(index.checked_sub(CAVE_INDEX_FIRST)?))
}

/// The cave a person type stands in.
pub fn cave_of_person(person: u8) -> Option<&'static Cave> {
    cave_by_index(person.checked_sub(PERSON_FIRST)? + CAVE_INDEX_FIRST)
}

/// asm:Cave_WareXs: each ware's X; Link must stand at exactly this X.
pub const WARE_XS: [u8; 3] = [0x58, 0x78, 0x98];
/// The wares' Y; Link's Y must be less than [`WARE_REACH_Y`] from it.
pub const WARE_Y: u8 = 0x98;
pub const WARE_REACH_Y: u8 = 6;
/// asm:Cave_State2TalkOrShopOrDoorCharge's heart tests, on the whole `HeartValues` byte.
pub const WHITE_SWORD_HEARTS: u8 = 0x40;
pub const MAGIC_SWORD_HEARTS: u8 = 0xB0;
/// The door repair man's charge, posted when his text ends whatever Link holds.
pub const DOOR_REPAIR_CHARGE: u8 = 20;
/// asm:Item_Take: an item taken outside mode 5 is held up with `ItemLiftTimer` = `$80` (Link halted `$7F` frames).
pub const LIFT_TIME: u8 = 0x80;
/// asm:Cave_State2TalkOrShopOrDoorCharge: the person's timer after a ware is taken; at 0 it vanishes.
pub const TAKEN_TIME: u8 = 0x40;

/// Cave person states (`ObjState` of slot 1; asm:Cave_UpdatePerson).
pub mod state {
    pub const WRITE_PRICES: u8 = 0;
    pub const TEXT: u8 = 1;
    pub const SHOP: u8 = 2;
    pub const VANISH: u8 = 4;
    pub const CHOICE: u8 = 5;
    pub const STAY: u8 = 8;
}

/// Link's state "halted" (asm:Person_SetUpWithFires; `ObjState & $C0`).
pub const LINK_HALTED: u8 = 0x40;

/// Whether Link at (`x`, `y`) stands on ware `ware` (asm:Cave_State2TalkOrShopOrDoorCharge).
pub fn on_ware(x: u8, y: u8, ware: usize) -> bool {
    x == WARE_XS[ware] && y.abs_diff(WARE_Y) < WARE_REACH_Y
}

/// The ware Link stands on, tried right to left as the game does, among those the cave still has.
pub fn ware_under(x: u8, y: u8, item_ids: [u8; 3]) -> Option<usize> {
    (0..3).rev().find(|&w| item_ids[w] & 0x3F != item::NONE && on_ware(x, y, w))
}

/// The cave as it stands in RAM: the person and its state, the flags, the wares and prices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaveState {
    pub person: u8,
    pub person_state: u8,
    pub flags: u8,
    /// `CaveItemIds`: a ware's byte, `$FF` once taken.
    pub item_ids: [u8; 3],
    pub prices: [u8; 3],
}

impl CaveState {
    pub fn read(peek: impl Fn(u16) -> u8) -> CaveState {
        let three = |base: u16| [peek(base), peek(base + 1), peek(base + 2)];
        CaveState {
            person: peek(ram::OBJ_TYPE + 1),
            person_state: peek(ram::OBJ_STATE + 1),
            flags: peek(ram::CAVE_FLAGS),
            item_ids: three(ram::CAVE_ITEM_IDS),
            prices: three(ram::CAVE_PRICES),
        }
    }

    /// Ware `i`'s item id while it is on offer.
    pub fn ware(&self, i: usize) -> Option<u8> {
        match self.item_ids[i] {
            0xFF => None,
            b if b & 0x3F == item::NONE => None,
            b => Some(b & 0x3F),
        }
    }
}

/// What standing on a ware does (asm:Cave_State2TalkOrShopOrDoorCharge, asm:Cave_State5HintOrMoneyGame).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Deal {
    /// The ware is taken: `price` posted as a debit (0 for a free one), the item given (asm:Item_Take).
    Take { item: u8, price: u8 },
    /// A paid hint: the price is posted, the person tells the hint of that ware.
    Hint { price: u8 },
    /// The money-making game: the amounts are revealed and the chosen one posted ([`money_game::settle`]); the
    /// person waits in state 5 while `InvRupees` is below [`money_game::MIN_RUPEES`].
    MoneyGame,
    /// A secret rupee giver: the middle price is credited once.
    Gift { amount: u8 },
}

/// Why standing on a ware does nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The person is not selling now (its text is still typed, a ware was taken, a talk-only person, the medicine
    /// shop before the letter is shown: its state stays 0).
    NotSelling,
    /// No ware there.
    NoWare,
    /// A debit is still counting off.
    Pending,
    /// `InvRupees` is below the price.
    Poor { price: u8, rupees: u8 },
    /// A sword cave: too few heart containers.
    Hearts { needed: u8 },
}

/// What standing on ware `ware` of `cave` does with the inventory `inv` (asm:Cave_State2TalkOrShopOrDoorCharge).
/// Quirk kept by order: the price is posted before the heart test, so a ware with both flags would charge Link
/// without being taken; no cave has both ([`CAVES`]).
pub fn deal(cave: &CaveState, ware: usize, inv: &Inventory) -> Result<Deal, Refusal> {
    if cave.person_state != state::SHOP || cave.flags & flag::PICK_UP == 0 {
        return Err(Refusal::NotSelling);
    }
    if inv.rupees_to_subtract() != 0 {
        return Err(Refusal::Pending);
    }
    let Some(id) = cave.ware(ware) else { return Err(Refusal::NoWare) };
    let price = cave.prices[ware];
    let poor = |price: u8| Err(Refusal::Poor { price, rupees: inv.rupees() });
    if cave.flags & flag::HINT != 0 {
        return if inv.rupees() < price { poor(price) } else { Ok(Deal::Hint { price }) };
    }
    if cave.flags & flag::MONEY_GAME != 0 {
        // The secret rupee givers carry the money game's flag too; state 5 credits their middle price once
        // (asm:Cave_State5HintOrMoneyGame).
        if cave.person >= person::FIRST_GIFT {
            return Ok(Deal::Gift { amount: cave.prices[1] });
        }
        return Ok(Deal::MoneyGame);
    }
    let paid = cave.flags & flag::PAY != 0;
    if paid && inv.rupees() < price {
        return poor(price);
    }
    if cave.flags & flag::NEEDS_HEARTS != 0 {
        let needed = if cave.person == person::WHITE_SWORD { WHITE_SWORD_HEARTS } else { MAGIC_SWORD_HEARTS };
        if needed > inv.heart_values() {
            return Err(Refusal::Hearts { needed });
        }
    }
    Ok(Deal::Take { item: id, price: if paid { price } else { 0 } })
}

/// Link's inventory block, `InvItems` `$657`-`$67E` by item slot (the rupees, keys, hearts, bomb capacity and the
/// pending rupee counts are slots too).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inventory(pub [u8; 0x28]);

impl Inventory {
    pub fn read(peek: impl Fn(u16) -> u8) -> Inventory {
        Inventory(std::array::from_fn(|i| peek(ram::INV_ITEMS + i as u16)))
    }

    pub fn get(&self, slot: u8) -> u8 {
        self.0[usize::from(slot)]
    }

    pub fn set(&mut self, slot: u8, value: u8) {
        self.0[usize::from(slot)] = value;
    }

    pub fn rupees(&self) -> u8 {
        self.get(slot::RUPEES)
    }

    pub fn rupees_to_add(&self) -> u8 {
        self.get(slot::RUPEES_TO_ADD)
    }

    pub fn rupees_to_subtract(&self) -> u8 {
        self.get(slot::RUPEES_TO_SUBTRACT)
    }

    pub fn heart_values(&self) -> u8 {
        self.get(slot::HEART_VALUES)
    }

    pub fn bombs(&self) -> u8 {
        self.get(slot::BOMBS)
    }

    pub fn max_bombs(&self) -> u8 {
        self.get(slot::MAX_BOMBS)
    }

    /// The rupee counts as asm:Inv_ChangeRupees moves them.
    pub fn rupee_count(&self) -> RupeeCount {
        RupeeCount { rupees: self.rupees(), to_add: self.rupees_to_add(), to_subtract: self.rupees_to_subtract() }
    }

    pub fn set_rupee_count(&mut self, count: RupeeCount) {
        self.set(slot::RUPEES, count.rupees);
        self.set(slot::RUPEES_TO_ADD, count.to_add);
        self.set(slot::RUPEES_TO_SUBTRACT, count.to_subtract);
    }

    /// The rupee counts settled ([`RupeeCount::settle`]).
    pub fn settled(mut self) -> Inventory {
        self.set_rupee_count(self.rupee_count().settle());
        self
    }

    /// Posts a debit (asm:Inv_PostRupeeDebit: 8-bit, wraps).
    pub fn post_debit(&mut self, amount: u8) {
        self.set(slot::RUPEES_TO_SUBTRACT, self.rupees_to_subtract().wrapping_add(amount));
    }

    /// Posts a credit (asm:Inv_PostRupeeCredit: 8-bit, wraps).
    pub fn post_credit(&mut self, amount: u8) {
        self.set(slot::RUPEES_TO_ADD, self.rupees_to_add().wrapping_add(amount));
    }

    /// asm:Item_Take's effect on the inventory (no sound, no lift) in level `level` (0 the overworld): class 0 sets
    /// the slot to 1 (the map, the compass and the Triforce piece a bit per level, nothing in the overworld), class
    /// 1 adds (rupees to `InvRupeesToAdd`; hearts and the fairy fill whole hearts up to the containers; a heart
    /// container adds one container and one full heart, none past 16; bombs capped at `InvMaxBombs`, the potion
    /// at 2, others at `$FF`), class 2 keeps the higher grade. The Triforce of Power in a level (a fanfare and a
    /// mode change, asm:Item_Take_GoPowerTriforce) is not modelled: it panics.
    pub fn take(&mut self, id: u8, level: u8) {
        let slot = item_slot(id);
        let descriptor = ITEM_DESCRIPTOR[usize::from(id)];
        let value = descriptor & 0x0F;
        match descriptor & 0xF0 {
            0x00 => match slot {
                slot::MAP | slot::COMPASS | slot::TRIFORCE | slot::TRIFORCE_OF_POWER => {
                    // asm:Item_TakeClass0PerLevel: nothing in the overworld.
                    if level == 0 {
                        return;
                    }
                    assert!(slot != slot::TRIFORCE_OF_POWER, "the Triforce of Power's fanfare is not modelled");
                    let index = level - 1;
                    let slot = if index >= 8 { slot + 2 } else { slot };
                    self.set(slot, self.get(slot) | 1 << (index & 7));
                }
                _ => self.set(slot, value),
            },
            0x10 => match slot {
                slot::HEART_VALUES => {
                    if self.heart_values() < 0xF0 {
                        self.set(slot, self.heart_values() + 0x11);
                    }
                }
                slot::FIVE_RUPEES => self.post_credit(5),
                slot::RUPEES => self.post_credit(1),
                slot::HEART_PARTIAL | slot::FAIRY => self.take_hearts(value),
                _ => {
                    let mut sum = (u16::from(value) + u16::from(self.get(slot))).min(0xFF) as u8;
                    if slot == slot::POTION {
                        sum = sum.min(2);
                    }
                    if slot == slot::BOMBS && sum >= self.max_bombs() {
                        sum = self.max_bombs();
                    }
                    self.set(slot, sum);
                }
            },
            _ => {
                if value >= self.get(slot) {
                    self.set(slot, value);
                }
            }
        }
    }

    /// asm:Item_TakeHeartsNoSound: `value` + 1 full hearts, one at a time while full hearts are fewer than containers
    /// - 1; then the partial heart is filled and the rest dropped.
    fn take_hearts(&mut self, value: u8) {
        let mut left = value as i8;
        loop {
            let hv = self.heart_values();
            if hv >> 4 == hv & 0x0F {
                self.set(slot::HEART_PARTIAL, 0xFF);
                return;
            }
            self.set(slot::HEART_VALUES, hv + 1);
            left -= 1;
            if left < 0 {
                return;
            }
        }
    }

    /// The inventory once `deal` is done and the rupees have settled (the hint's text and the money game's draw
    /// aside: a hint only costs its price; the money game is [`money_game::settle`]).
    pub fn after(mut self, deal: Deal, level: u8) -> Inventory {
        match deal {
            Deal::Take { item, price } => {
                self.post_debit(price);
                self.take(item, level);
            }
            Deal::Hint { price } => self.post_debit(price),
            Deal::Gift { amount } => self.post_credit(amount),
            Deal::MoneyGame => panic!("the money game's result is money_game::settle's"),
        }
        self.settled()
    }
}

/// The rupee counts (asm:Inv_ChangeRupees): `InvRupees` never jumps; pending credits and debits move it one rupee on
/// each even frame, both in the same frame when both are pending.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RupeeCount {
    pub rupees: u8,
    pub to_add: u8,
    pub to_subtract: u8,
}

/// The purse's cap: at 255 the pending credit is dropped.
pub const RUPEE_CAP: u8 = 0xFF;

impl RupeeCount {
    /// One frame of asm:Inv_ChangeRupees with that frame's `FrameCounter`, when the count runs (`blocked`: a PPU
    /// transfer is queued, so it skips the frame). Every frame first: at 0 rupees the pending debit is dropped
    /// (a debt is never carried), else at 255 the pending credit is (the cap); then on even frames one of each.
    pub fn step(&mut self, frame_counter: u8, blocked: bool) {
        if blocked {
            return;
        }
        if self.rupees == 0 {
            self.to_subtract = 0;
        } else if self.rupees == RUPEE_CAP {
            self.to_add = 0;
        }
        if frame_counter & 1 != 0 {
            return;
        }
        if self.to_add != 0 {
            self.to_add -= 1;
            self.rupees += 1;
        }
        if self.to_subtract != 0 {
            self.to_subtract -= 1;
            self.rupees -= 1;
        }
    }

    /// Whether nothing is pending.
    pub fn is_settled(&self) -> bool {
        self.to_add == 0 && self.to_subtract == 0
    }

    /// The counts once nothing is pending; frame parity and skipped frames only delay it.
    pub fn settle(mut self) -> RupeeCount {
        while !self.is_settled() {
            self.step(0, false);
        }
        self
    }

    /// Counting frames (even ones, none blocked) until settled.
    pub fn steps_to_settle(mut self) -> u32 {
        let mut n = 0;
        loop {
            self.step(1, false); // the checks alone
            if self.is_settled() {
                return n;
            }
            self.step(0, false);
            n += 1;
        }
    }
}

/// The purse once a credit of `amount` settles from `rupees`, nothing else pending: capped at 255, the rest lost.
pub fn credit(rupees: u8, amount: u8) -> u8 {
    RupeeCount { rupees, to_add: amount, to_subtract: 0 }.settle().rupees
}

/// The purse once a debit of `amount` settles from `rupees`: floored at 0, no debt carried.
pub fn debit(rupees: u8, amount: u8) -> u8 {
    RupeeCount { rupees, to_add: 0, to_subtract: amount }.settle().rupees
}

/// The bomb capacity offer (asm:Person_ComplexState2SellBombCapacity): the dungeon person `$4F` of levels 1, 2, 5
/// and 7, where it stands in the level data: first quest level 5 room `$17` and level 7 room `$48` (capacity 8 ->
/// 12 -> 16).
pub mod bomb_offer {
    use super::Inventory;

    pub const ROOMS_Q1: [(u8, u8); 2] = [(5, 0x17), (7, 0x48)];
    pub const PRICE: u8 = 100;
    pub const BOMBS: u8 = 4;
    /// Link must stand at exactly this X with his Y less than [`REACH_Y`] from [`Y`] (|dy| <= 5, as the wares).
    pub const X: u8 = 0x78;
    pub const Y: u8 = 0x98;
    pub const REACH_Y: u8 = 6;
    /// The person's state that sells (asm:Person_UpdateUnderworldComplex: 2).
    pub const SELLING: u8 = 2;

    pub fn on_spot(x: u8, y: u8) -> bool {
        x == X && y.abs_diff(Y) < REACH_Y
    }

    /// Whether the offer sells now: only `InvRupees` is tested, not a pending debit (which then costs at most what
    /// Link has, asm:Inv_ChangeRupees).
    pub fn sells(inv: &Inventory) -> bool {
        inv.rupees() >= PRICE
    }

    /// The inventory after the purchase, rupees settled: capacity + 4 (no cap in the code: the room's item-taken
    /// flag allows one purchase per room), the bombs refilled to it, 100 debited.
    pub fn after(mut inv: Inventory) -> Inventory {
        inv.post_debit(PRICE);
        let max = inv.max_bombs().wrapping_add(BOMBS);
        inv.set(super::slot::MAX_BOMBS, max);
        inv.set(super::slot::BOMBS, max);
        inv.settled()
    }
}

/// The money-making game (person `$70`, cave `$16`): three rupees hide a win of 20 or 50, a loss of 10, and a loss of
/// 10 or 40, placed by one of six orders drawn when the person is set up (asm:Cave_Init_SetUpTextAndWares,
/// asm:Cave_State5HintOrMoneyGame).
pub mod money_game {
    /// asm:Cave_MoneyGamePermutations: per order, the base amount index at the left, middle and right.
    pub const ORDERS: [[u8; 3]; 6] = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]];
    /// The game waits while `InvRupees` is below this.
    pub const MIN_RUPEES: u8 = 10;

    /// The order `Random+1` picks: bands of `$2B` going down from `$FF` (order 0 for `$00`-`$28`).
    pub fn order(random1: u8) -> usize {
        let mut band: u8 = 0xFF;
        let mut order = 6;
        while band >= random1 {
            band = band.wrapping_sub(0x2B);
            order -= 1;
            if order == 0 {
                break;
            }
        }
        order
    }

    /// The amounts behind the left, middle and right rupee from `Random+1` and `Random+2` on the set-up frame.
    pub fn amounts(random1: u8, random2: u8) -> [u8; 3] {
        let base = [if random2 & 1 != 0 { 40 } else { 10 }, 10, if random2 & 2 != 0 { 50 } else { 20 }];
        ORDERS[order(random1)].map(|i| base[usize::from(i)])
    }

    /// Whether an amount is won (20 or 50) or lost.
    pub fn won(amount: u8) -> bool {
        amount == 20 || amount == 50
    }

    /// The purse once the pick settles from `rupees` (at least [`MIN_RUPEES`]): the win credited (capped at 255),
    /// the loss debited (floored at 0).
    pub fn settle(rupees: u8, amount: u8) -> u8 {
        if won(amount) { super::credit(rupees, amount) } else { super::debit(rupees, amount) }
    }
}

/// The kill counter's fairy, the economy's free refill (asm:Damage_KillMonster, asm:Drop_SetUpItem,
/// asm:Link_BeHarmed): `WorldKillCount` ($627) counts kills since Link was last harmed (a Bubble's or the whirlwind's
/// touch resets it too), with no cap; a drop-capable death whose sparkle ends while it reads exactly 16 drops a fairy
/// (3 hearts, [`Inventory::take`] of [`item::FAIRY`]). The kills still to make from a count of `kills`: 1 at 15, 0 at
/// 16 (the 16th was made: its death drops the fairy unless another kill lands before it ends), None past 16 (two
/// kills counted together can skip 16; the byte reads 16 again only 256 kills later, or after Link is hurt).
pub fn kills_to_fairy(kills: u8) -> Option<u8> {
    16u8.checked_sub(kills)
}

/// The controller-only driver: buttons, no RAM writes.
pub mod drive {
    use super::*;
    use crate::executor::buttons;

    /// Steps `frames` frames with nothing held.
    pub fn idle<N: Nes>(nes: &mut N, frames: u32) {
        for _ in 0..frames {
            nes.run_frame(0, false);
        }
    }

    /// Waits until Link may move: a play mode past its init (`IsUpdatingMode`), the person in slot 1 set up
    /// (`ObjUninitialized`), Link not halted (the person's text typed) and holding nothing up; at most `limit`
    /// frames. Returns the frames waited, or None.
    pub fn until_free<N: Nes>(nes: &mut N, limit: u32) -> Option<u32> {
        for n in 0..=limit {
            let m = nes.peek(ram::GAME_MODE);
            let free = matches!(m, mode::PLAY | mode::CELLAR | mode::CAVE | mode::SHORTCUT)
                && nes.peek(ram::IS_UPDATING_MODE) != 0
                && (nes.peek(ram::OBJ_TYPE + 1) == 0 || nes.peek(ram::OBJ_UNINITIALIZED + 1) == 0)
                && nes.peek(ram::OBJ_STATE) & 0xC0 != LINK_HALTED
                && nes.peek(ram::ITEM_TYPE_TO_LIFT) == 0;
            if free {
                return Some(n);
            }
            nes.run_frame(0, false);
        }
        None
    }

    /// Walks Link to stand at X `x` with his Y less than `reach` from `y`: up or down his column first, then along
    /// the row (holding the axis button: the game itself defers a turn to the next grid point). Stops (nothing held)
    /// on the first frame he stands there, or after `limit` frames. Returns the frames walked, or None if he didn't
    /// get there: `x` must be on Link's 8-pixel grid, and with `reach` 1, `y` on a grid row (8k + 5).
    pub fn walk_to<N: Nes>(nes: &mut N, x: u8, y: u8, reach: u8, limit: u32) -> Option<u32> {
        let there = |nes: &N| nes.peek(ram::OBJ_X) == x && nes.peek(ram::OBJ_Y).abs_diff(y) < reach;
        for n in 0..limit {
            if there(nes) {
                return Some(n);
            }
            let (lx, ly) = (nes.peek(ram::OBJ_X), nes.peek(ram::OBJ_Y));
            let pad = if ly.abs_diff(y) >= reach {
                if ly < y { buttons::DOWN } else { buttons::UP }
            } else if lx < x {
                buttons::RIGHT
            } else {
                buttons::LEFT
            };
            nes.run_frame(pad, false);
        }
        there(nes).then_some(limit)
    }

    /// The row Link walks along between the wares: below their reach (the cave's bottom row, where he comes in,
    /// is walled at the sides).
    pub const WARE_APPROACH_Y: u8 = 0xA5;

    /// Walks onto cave ware `ware`: up or down to [`WARE_APPROACH_Y`], along it to the ware's X, then up onto it
    /// (crossing no other ware's spot). The game sells on the frame he gets there when it sells at all ([`deal`]).
    pub fn walk_onto_ware<N: Nes>(nes: &mut N, ware: usize, limit: u32) -> Option<u32> {
        let x = WARE_XS[ware];
        let approach = if nes.peek(ram::OBJ_X) == x { 0 } else { walk_to(nes, x, WARE_APPROACH_Y, 1, limit)? };
        let up = walk_to(nes, x, WARE_Y, WARE_REACH_Y, limit - approach)?;
        Some(approach + up)
    }

    /// Buys cave ware `ware`: waits for Link to be free, walks onto it, and steps until the item is taken (`$FF` in
    /// `CaveItemIds`), at most `limit` frames in all. Returns the frames played, or None if nothing was taken.
    pub fn buy<N: Nes>(nes: &mut N, ware: usize, limit: u32) -> Option<u32> {
        let waited = until_free(nes, limit)?;
        let walked = walk_onto_ware(nes, ware, limit - waited)?;
        let taken = |nes: &N| nes.peek(ram::CAVE_ITEM_IDS + ware as u16) == 0xFF;
        let mut n = waited + walked;
        while !taken(nes) {
            if n >= limit {
                return None;
            }
            nes.run_frame(0, false);
            n += 1;
        }
        Some(n)
    }

    /// Steps with nothing held until the rupee counts settle, at most `limit` frames. Returns the frames.
    pub fn until_settled<N: Nes>(nes: &mut N, limit: u32) -> Option<u32> {
        for n in 0..=limit {
            if nes.peek(ram::INV_RUPEES_TO_ADD) == 0 && nes.peek(ram::INV_RUPEES_TO_SUBTRACT) == 0 {
                return Some(n);
            }
            nes.run_frame(0, false);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inventory(set: &[(u8, u8)]) -> Inventory {
        let mut inv = Inventory([0; 0x28]);
        inv.set(slot::MAX_BOMBS, 8);
        inv.set(slot::HEART_VALUES, 0x22);
        inv.set(slot::HEART_PARTIAL, 0xFF);
        for &(s, v) in set {
            inv.set(s, v);
        }
        inv
    }

    #[test]
    fn the_catalog_matches_the_documented_flags() {
        let names = |c: &Cave| {
            let f = c.flags();
            [
                (flag::PICK_UP, "pick-up"),
                (flag::PAY, "pay"),
                (flag::SHOW_WARES, "show-items"),
                (flag::SHOW_PRICES, "show-prices"),
                (flag::HINT, "hint"),
                (flag::MONEY_GAME, "money"),
                (flag::NEEDS_HEARTS, "heart-requirement"),
                (flag::MINUS_SIGN, "minus-sign"),
            ]
            .into_iter()
            .filter(|(b, _)| f & b != 0)
            .map(|(_, n)| n)
            .collect::<Vec<_>>()
        };
        let shop = vec!["pick-up", "pay", "show-items", "show-prices"];
        assert_eq!(names(cave_by_index(0x1D).unwrap()), shop);
        assert_eq!(names(cave_by_index(0x1A).unwrap()), shop);
        assert_eq!(
            names(cave_by_index(0x16).unwrap()),
            ["pick-up", "show-items", "show-prices", "money", "minus-sign"]
        );
        assert_eq!(names(cave_by_index(0x12).unwrap()), ["pick-up", "show-items", "heart-requirement"]);
        assert!(names(cave_by_index(0x17).unwrap()).is_empty(), "door repair: talk only");
        // The order quirk of `deal` never shows: no cave both charges and tests hearts.
        assert!(CAVES.iter().all(|c| c.flags() & (flag::PAY | flag::NEEDS_HEARTS) != (flag::PAY | flag::NEEDS_HEARTS)));
        for (i, c) in CAVES.iter().enumerate() {
            assert_eq!(c.index, 0x10 + i as u8);
            assert_eq!(cave_of_person(c.person()), Some(c));
        }
    }

    #[test]
    fn a_ware_is_found_right_to_left_at_its_exact_x() {
        let ids = [0x1C, 0x00, 0xC8];
        assert_eq!(ware_under(0x58, 0x9D, ids), Some(0));
        assert_eq!(ware_under(0x98, 0x93, ids), Some(2));
        assert_eq!(ware_under(0x98, 0x92, ids), None, "6 px above");
        assert_eq!(ware_under(0x98, 0x9E, ids), None, "6 px below");
        assert_eq!(ware_under(0x97, 0x98, ids), None, "X must be exact");
        assert_eq!(ware_under(0x78, 0x98, [0x1F, 0x3F, 0xE0]), None, "no middle ware");
        assert_eq!(ware_under(0x78, 0x98, [0x1F, 0xFF, 0xE0]), None, "taken");
    }

    fn shop(index: u8) -> CaveState {
        let c = cave_by_index(index).unwrap();
        CaveState {
            person: c.person(),
            person_state: state::SHOP,
            flags: c.flags(),
            item_ids: c.ware_bytes,
            prices: c.prices,
        }
    }

    #[test]
    fn a_purchase_needs_the_price_and_no_pending_debit() {
        let s = shop(0x1D);
        let rich = inventory(&[(slot::RUPEES, 80)]);
        assert_eq!(deal(&s, 2, &rich), Ok(Deal::Take { item: item::WOOD_ARROW, price: 80 }));
        assert_eq!(deal(&s, 0, &rich), Err(Refusal::Poor { price: 130, rupees: 80 }));
        let pending = inventory(&[(slot::RUPEES, 200), (slot::RUPEES_TO_SUBTRACT, 1)]);
        assert_eq!(deal(&s, 1, &pending), Err(Refusal::Pending));
        let talking = CaveState { person_state: state::TEXT, ..s };
        assert_eq!(deal(&talking, 1, &rich), Err(Refusal::NotSelling));
        let after = rich.after(deal(&s, 2, &rich).unwrap(), 0);
        assert_eq!((after.rupees(), after.get(2)), (0, 1), "the arrows bought with all 80 rupees");
    }

    #[test]
    fn the_sword_caves_count_containers_not_health() {
        let s = shop(0x12);
        let four = inventory(&[(slot::HEART_VALUES, 0x33)]);
        assert_eq!(deal(&s, 1, &four), Err(Refusal::Hearts { needed: 0x40 }));
        let five_hurt = inventory(&[(slot::HEART_VALUES, 0x40), (slot::HEART_PARTIAL, 0x10)]);
        assert_eq!(deal(&s, 1, &five_hurt), Ok(Deal::Take { item: item::WHITE_SWORD, price: 0 }));
        let m = shop(0x13);
        assert_eq!(deal(&m, 1, &inventory(&[(slot::HEART_VALUES, 0xAA)])), Err(Refusal::Hearts { needed: 0xB0 }));
    }

    #[test]
    fn take_follows_the_item_classes() {
        let mut inv = inventory(&[(slot::BOMBS, 6)]);
        inv.take(item::BOMB, 0);
        assert_eq!(inv.bombs(), 8, "bombs capped at the capacity");
        inv.take(item::BLUE_POTION, 0);
        inv.take(item::BLUE_POTION, 0);
        inv.take(item::BLUE_POTION, 0);
        assert_eq!(inv.get(slot::POTION), 2, "doses capped at 2");
        let mut red = inventory(&[(slot::POTION, 1)]);
        red.take(item::RED_POTION, 0);
        assert_eq!(red.get(slot::POTION), 2);
        let mut silver = inventory(&[(2, 2)]);
        silver.take(item::WOOD_ARROW, 0);
        assert_eq!(silver.get(2), 2, "a lower grade is not stored");
        let mut keys = inventory(&[(slot::KEYS, 0xFF)]);
        keys.take(item::KEY, 0);
        assert_eq!(keys.get(slot::KEYS), 0xFF, "keys capped at 255");
        let mut ring = inventory(&[]);
        ring.take(item::BLUE_RING, 0);
        assert_eq!(ring.get(0x0B), 1);
        let mut shield = inventory(&[]);
        shield.take(item::MAGIC_SHIELD, 0);
        assert_eq!(shield.get(0x1F), 1);
        let mut letter = inventory(&[]);
        letter.take(item::LETTER, 0);
        assert_eq!(letter.get(0x0F), 1);
        let mut rupee = inventory(&[(slot::RUPEES_TO_ADD, 0xFE)]);
        rupee.take(item::FIVE_RUPEES, 0);
        assert_eq!(rupee.rupees_to_add(), 3, "the pending credit wraps");
        let mut map = inventory(&[]);
        map.take(item::MAP, 0);
        assert_eq!(map, inventory(&[]), "no map in the overworld");
        map.take(item::MAP, 9);
        assert_eq!(map.get(0x13), 1, "level 9's map two slots on");
    }

    #[test]
    fn hearts_and_containers_fill_whole_hearts_to_the_partial() {
        // 3 containers, 1 full heart and a partial: a heart adds one full heart, the partial kept.
        let mut inv = inventory(&[(slot::HEART_VALUES, 0x21), (slot::HEART_PARTIAL, 0x40)]);
        inv.take(item::HEART, 0);
        assert_eq!((inv.heart_values(), inv.get(slot::HEART_PARTIAL)), (0x22, 0x40));
        // Full hearts = containers - 1: the partial is filled.
        inv.take(item::HEART, 0);
        assert_eq!((inv.heart_values(), inv.get(slot::HEART_PARTIAL)), (0x22, 0xFF));
        // The fairy: three hearts at most.
        let mut f = inventory(&[(slot::HEART_VALUES, 0x70), (slot::HEART_PARTIAL, 0x80)]);
        f.take(item::FAIRY, 0);
        assert_eq!((f.heart_values(), f.get(slot::HEART_PARTIAL)), (0x73, 0x80));
        let mut c = inventory(&[(slot::HEART_VALUES, 0x21)]);
        c.take(item::HEART_CONTAINER, 0);
        assert_eq!(c.heart_values(), 0x32, "one container and one full heart, the others not refilled");
        let mut sixteen = inventory(&[(slot::HEART_VALUES, 0xF5)]);
        sixteen.take(item::HEART_CONTAINER, 0);
        assert_eq!(sixteen.heart_values(), 0xF5, "16 containers is the cap");
    }

    #[test]
    fn rupees_count_one_per_even_frame_capped_and_floored() {
        assert_eq!(credit(250, 20), 255, "the cap drops the rest");
        assert_eq!(debit(30, 40), 0, "the floor: no debt");
        assert_eq!(credit(0, 255), 255);
        assert_eq!(RupeeCount { rupees: 100, to_add: 0, to_subtract: 80 }.steps_to_settle(), 80);
        assert_eq!(RupeeCount { rupees: 10, to_add: 0, to_subtract: 40 }.steps_to_settle(), 10);
        // Both pending: they step together, the cap only once the debit is done.
        let both = RupeeCount { rupees: 254, to_add: 5, to_subtract: 3 }.settle();
        assert_eq!(both, RupeeCount { rupees: 255, to_add: 0, to_subtract: 0 });
        let mut c = RupeeCount { rupees: 5, to_add: 0, to_subtract: 2 };
        c.step(1, false);
        assert_eq!(c.rupees, 5, "odd frame");
        c.step(2, true);
        assert_eq!(c.rupees, 5, "a queued transfer skips the frame");
        c.step(2, false);
        assert_eq!((c.rupees, c.to_subtract), (4, 1));
    }

    #[test]
    fn the_bomb_offer_adds_four_and_refills() {
        let inv = inventory(&[(slot::RUPEES, 120), (slot::BOMBS, 3)]);
        assert!(bomb_offer::sells(&inv));
        let after = bomb_offer::after(inv);
        assert_eq!((after.max_bombs(), after.bombs(), after.rupees()), (12, 12, 20));
        assert!(!bomb_offer::sells(&inventory(&[(slot::RUPEES, 99)])));
        assert!(bomb_offer::on_spot(0x78, 0x9D) && bomb_offer::on_spot(0x78, 0x93));
        assert!(!bomb_offer::on_spot(0x78, 0x9E) && !bomb_offer::on_spot(0x78, 0x92) && !bomb_offer::on_spot(0x70, 0x98));
    }

    #[test]
    fn the_money_game_orders_and_amounts() {
        // Order bands: 0 for $00-$28, then $2B wide.
        assert_eq!(money_game::order(0x00), 0);
        assert_eq!(money_game::order(0x28), 0);
        assert_eq!(money_game::order(0x29), 1);
        assert_eq!(money_game::order(0xD4), 4);
        assert_eq!(money_game::order(0xD5), 5);
        assert_eq!(money_game::order(0xFF), 5);
        let counts = (0..=255u8).fold([0; 6], |mut c, r| {
            c[money_game::order(r)] += 1;
            c
        });
        assert_eq!(counts, [41, 43, 43, 43, 43, 43]);
        assert_eq!(money_game::amounts(0x00, 0), [10, 10, 20]);
        assert_eq!(money_game::amounts(0x00, 3), [40, 10, 50]);
        assert_eq!(money_game::amounts(0xFF, 1), [10, 40, 20]);
        assert_eq!(money_game::amounts(0xFF, 2), [10, 10, 50]);
        assert_eq!(money_game::settle(10, 40), 0, "a loss stops at 0");
        assert_eq!(money_game::settle(240, 50), 255, "a win stops at the cap");
    }

    #[test]
    fn the_fairy_comes_on_the_sixteenth_kill_only() {
        assert_eq!(kills_to_fairy(0), Some(16));
        assert_eq!(kills_to_fairy(15), Some(1));
        assert_eq!(kills_to_fairy(16), Some(0));
        assert_eq!(kills_to_fairy(17), None);
    }
}
