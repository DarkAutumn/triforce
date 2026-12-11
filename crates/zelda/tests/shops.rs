//! The economy in the game (`zelda::shops`, `zelda::potion`): every cave entered from the start state through 0x77's
//! cave mouth with the room id set to a room of that cave (the game takes the cave from the room id's attributes,
//! asm:Warp_HandleOW; `triforce/probe.py`'s method), its wares and prices read back against the catalog, and every
//! purchase, refusal, the bomb capacity offer, the letter, the potion and the money game played with the controller
//! alone against what the functions predict. RAM is written only to set up a test (the room id, the purse, the
//! inventory, a door type), never during the play it checks.
mod common;

use common::{load_named_state, open_core};
use zcore::ZCore;
use zelda::Nes;
use zelda::potion::ram::{HEART_PARTIAL, HEART_VALUES, INV_LETTER, INV_POTION, IS_SWORD_BLOCKED, PAUSE_STATE, SELECTED_ITEM};
use zelda::potion::{self, Refill};
use zelda::shops::{self, Cave, CaveState, Deal, Inventory, Refusal, bomb_offer, drive, item, mode, money_game, ram, slot, state};

const UP: u8 = 0x10;
/// Under 0x77's cave mouth in the start state: Up from here goes in (`triforce/probe.py` CAVE_MOUTH).
const MOUTH: (u8, u8) = (0x40, 0x5D);
/// `InvItems + 0`: the sword.
const INV_SWORD: u16 = 0x657;
/// `LevelBlockAttrsA`: a dungeon room's N door type in bits 7-5.
const ATTRS_A: u16 = 0x687E;
const OBJ_HP: u16 = 0x485;
const HELP_DROP_COUNT: u16 = 0x50;

fn peek(nes: &ZCore, addr: u16) -> u8 {
    Nes::peek(nes, addr)
}

fn inventory(nes: &ZCore) -> Inventory {
    Inventory::read(|a| peek(nes, a))
}

fn cave_state(nes: &ZCore) -> CaveState {
    CaveState::read(|a| peek(nes, a))
}

fn cave(index: u8) -> &'static Cave {
    shops::cave_by_index(index).unwrap()
}

/// The start state run into play with the RAM writes of `setup` made.
fn start(setup: &[(u16, u8)]) -> Option<ZCore> {
    let mut nes = open_core()?;
    nes.restore(&load_named_state("start"));
    drive::until_free(&mut nes, 600).expect("start.state reaches play");
    assert_eq!(peek(&nes, ram::GAME_MODE), mode::PLAY);
    for &(addr, value) in setup {
        nes.poke(addr, value);
    }
    Some(nes)
}

/// [`start`], `delay` frames waited, then Link walked up 0x77's cave mouth with the room id set to `room`: the core
/// on the first frame of the cave (mode `$B`), or None without the ROM.
fn enter_cave_after(room: u8, setup: &[(u16, u8)], delay: u32) -> Option<ZCore> {
    let mut nes = start(setup)?;
    nes.poke(ram::ROOM_ID, room);
    nes.poke(ram::OBJ_X, MOUTH.0);
    nes.poke(ram::OBJ_Y, MOUTH.1);
    drive::idle(&mut nes, delay);
    for _ in 0..600 {
        if matches!(peek(&nes, ram::GAME_MODE), mode::CAVE | mode::SHORTCUT) {
            return Some(nes);
        }
        nes.run_frame(UP, false);
    }
    panic!("room ${room:02X}: Link never entered the cave");
}

/// The cave entered and run until its person is set up and Link is free (its text typed).
fn in_cave(cave: &Cave, setup: &[(u16, u8)]) -> Option<ZCore> {
    let mut nes = enter_cave_after(cave.room, setup, 0)?;
    drive::until_free(&mut nes, 900).unwrap_or_else(|| panic!("cave ${:02X}: Link never free", cave.index));
    assert_eq!(peek(&nes, ram::OBJ_TYPE + 1), cave.person(), "cave ${:02X}'s person", cave.index);
    Some(nes)
}

fn purse(rupees: u8) -> Vec<(u16, u8)> {
    vec![(ram::INV_RUPEES, rupees), (ram::INV_RUPEES_TO_ADD, 0), (ram::INV_RUPEES_TO_SUBTRACT, 0)]
}

fn with(mut setup: Vec<(u16, u8)>, more: &[(u16, u8)]) -> Vec<(u16, u8)> {
    setup.extend_from_slice(more);
    setup
}

/// Steps `frames` frames with nothing held, checking the rupee count against `RupeeCount::step` on every frame: the
/// game's counts must be the model's step, or unchanged on a frame the game skips the count (a PPU transfer queued
/// when asm:Inv_ChangeRupees runs, which is not readable before the frame). Returns the frames skipped so.
fn step_counting(nes: &mut ZCore, frames: u32) -> u32 {
    let mut count = inventory(nes).rupee_count();
    let mut skipped = 0;
    for frame in 0..frames {
        nes.run_frame(0, false);
        let was = count;
        count.step(peek(nes, ram::FRAME_COUNTER), false);
        let now = inventory(nes).rupee_count();
        if now != count {
            assert_eq!(now, was, "frame {frame}: rupees {now:?}, predicted {count:?} or a skipped frame's {was:?}");
            count = was;
            skipped += 1;
        }
    }
    skipped
}

/// Every cave's person, flags, wares and prices in the game are the catalog's, and the catalog's ware and price
/// bytes are the overworld block's attribute E (`$6A7E` + 3 * (index - `$10`), prices 60 bytes on).
#[test]
fn every_cave_is_the_catalogs() {
    for cave in &shops::CAVES {
        let Some(nes) = in_cave(cave, &[]) else { return };
        let offset = 3 * u16::from(cave.index - shops::CAVE_INDEX_FIRST);
        let block = |i: u16| peek(&nes, ram::LEVEL_BLOCK_ATTRS_E + offset + i);
        assert_eq!([block(0), block(1), block(2)], cave.ware_bytes, "cave ${:02X} ware bytes", cave.index);
        assert_eq!([block(60), block(61), block(62)], cave.prices, "cave ${:02X} prices", cave.index);
        assert_eq!(peek(&nes, ram::CAVE_FLAGS), cave.flags(), "cave ${:02X} flags", cave.index);
        assert_eq!(peek(&nes, ram::PERSON_TEXT_SELECTOR) & 0x3F, cave.selector & 0x3F, "cave ${:02X} text", cave.index);
        let s = cave_state(&nes);
        assert_eq!(s.item_ids, cave.ware_bytes, "cave ${:02X} wares in play", cave.index);
        if cave.flags() & shops::flag::MONEY_GAME == 0 {
            assert_eq!(s.prices, cave.prices, "cave ${:02X} prices in play", cave.index);
        }
    }
}

/// Takes `ware` of `cave` (a purchase, a free ware), frame by frame: taken on the frame Link steps onto it, the price
/// posted and counted off one rupee an even frame, Link holding the item up `$7F` frames, the person gone `$40` frames
/// on; the settled inventory is `Inventory::after`'s. Returns the core after it all.
fn take_and_check(cave: &Cave, ware: usize, setup: &[(u16, u8)]) -> Option<ZCore> {
    let mut nes = in_cave(cave, setup)?;
    let before = inventory(&nes);
    let s = cave_state(&nes);
    assert_eq!(s.person_state, state::SHOP, "cave ${:02X} sells", cave.index);
    let deal = shops::deal(&s, ware, &before).unwrap_or_else(|r| panic!("cave ${:02X} ware {ware}: {r:?}", cave.index));
    let Deal::Take { item: id, price } = deal else { panic!("cave ${:02X} ware {ware}: {deal:?} is no ware", cave.index) };
    assert_eq!(Some(id), cave.ware(ware));
    let predicted = before.after(deal, 0);

    drive::walk_onto_ware(&mut nes, ware, 300).expect("walks onto the ware");
    let (x, y) = (peek(&nes, ram::OBJ_X), peek(&nes, ram::OBJ_Y));
    assert!(shops::on_ware(x, y, ware), "on the ware at (${x:02X}, ${y:02X})");
    // The frame he stands there is the frame of the purchase (Link's update runs before the person's).
    assert_eq!(peek(&nes, ram::CAVE_ITEM_IDS + ware as u16), 0xFF, "taken on the frame he got there");
    assert_eq!(peek(&nes, ram::CAVE_CHOSEN_INDEX), ware as u8);
    assert_eq!(peek(&nes, ram::ITEM_TYPE_TO_LIFT), id);
    // asm:Link_CheckLiftItem counts the lift down later in the same frame; a bomb (id 0) is lifted by nobody, its
    // timer left alone and Link never halted for it.
    let lifted = id != item::BOMB;
    assert_eq!(peek(&nes, ram::ITEM_LIFT_TIMER), shops::LIFT_TIME - u8::from(lifted), "held up from this frame");
    assert_eq!(peek(&nes, ram::OBJ_TIMER + 1), shops::TAKEN_TIME);
    assert_eq!(peek(&nes, ram::INV_RUPEES_TO_SUBTRACT), price, "the price posted, not taken");
    assert_eq!(peek(&nes, ram::INV_RUPEES), before.rupees());
    assert_ne!(peek(&nes, ram::WORLD_FLAGS_OW + u16::from(cave.room)) & ram::ITEM_TAKEN, 0, "the room's flag");

    let halted = |nes: &ZCore| peek(nes, ram::OBJ_STATE) & 0xC0 == shops::LINK_HALTED;
    let (mut held, mut vanished) = (u32::from(halted(&nes)), None);
    for frame in 1..=200u32 {
        step_counting(&mut nes, 1);
        if halted(&nes) {
            held += 1;
        }
        if vanished.is_none() && peek(&nes, ram::OBJ_TYPE + 1) == 0 {
            vanished = Some(frame);
        }
    }
    let expected = if lifted { u32::from(shops::LIFT_TIME) - 1 } else { 0 };
    assert_eq!(held, expected, "Link halted while the item is held up, the purchase frame included");
    assert_eq!(vanished, Some(u32::from(shops::TAKEN_TIME)), "the person vanishes $40 frames on");
    drive::until_settled(&mut nes, 600).expect("the rupees settle");
    assert_eq!(inventory(&nes), predicted, "cave ${:02X} ware {ware}: the settled inventory", cave.index);
    Some(nes)
}

/// Every ware of the four shops, bought with 255 rupees and with exactly its price.
#[test]
fn every_shop_ware_is_bought_as_predicted() {
    for index in [0x1D, 0x1E, 0x1F, 0x20] {
        let c = cave(index);
        for ware in 0..3 {
            if c.ware(ware).is_some() {
                take_and_check(c, ware, &purse(255));
                take_and_check(c, ware, &purse(c.prices[ware]));
            }
        }
    }
}

/// A ware already held: bombs to a full bag (none added, the price paid), a lower-grade candle over the red one.
#[test]
fn a_shop_sells_what_link_already_holds() {
    let bombs = with(purse(30), &[(ram::INV_ITEMS + u16::from(slot::BOMBS), 7)]);
    let Some(nes) = take_and_check(cave(0x1D), 1, &bombs) else { return };
    assert_eq!((inventory(&nes).bombs(), inventory(&nes).rupees()), (8, 10), "4 bombs into a bag of 8 holding 7");
    let red = with(purse(60), &[(ram::INV_ITEMS + 4, 2)]);
    let Some(nes) = take_and_check(cave(0x1E), 2, &red) else { return };
    assert_eq!((peek(&nes, ram::INV_ITEMS + 4), inventory(&nes).rupees()), (2, 0), "the red candle kept, 60 paid");
}

/// Stands on `ware` for `frames` frames and checks nothing is taken, posted or changed.
fn stand_refused(nes: &mut ZCore, ware: usize, frames: u32) {
    let before = inventory(nes);
    let ids = cave_state(nes).item_ids;
    drive::walk_onto_ware(nes, ware, 300).expect("walks onto the ware");
    for _ in 0..frames {
        nes.run_frame(0, false);
        assert!(shops::on_ware(peek(nes, ram::OBJ_X), peek(nes, ram::OBJ_Y), ware));
    }
    assert_eq!(cave_state(nes).item_ids, ids, "nothing taken");
    assert_eq!(inventory(nes), before, "nothing paid or given");
}

/// A revisit: every purchase sets the overworld room's item-taken flag (`take_and_check` asserts it), and the next
/// visit reads only that flag. With it set a shop sells again, and a once-only person (the swords, take-any, the
/// door repair, the letter, the secret rupees: asm:Cave_Init) is gone with Link released on the frame it is set up.
#[test]
fn a_revisit_reads_the_rooms_flag() {
    let taken = |c: &Cave| (ram::WORLD_FLAGS_OW + u16::from(c.room), ram::ITEM_TAKEN);
    let shop = cave(0x1D);
    if take_and_check(shop, 2, &with(purse(80), &[taken(shop)])).is_none() {
        return;
    }
    let medicine = cave(0x1A);
    take_and_check(medicine, 0, &with(purse(40), &[taken(medicine), (INV_LETTER, 2)])).unwrap();
    for index in [0x10, 0x11, 0x12, 0x13, 0x17, 0x18, 0x21, 0x22, 0x23] {
        let c = cave(index);
        let mut nes = enter_cave_after(c.room, &with(purse(50), &[taken(c), (HEART_VALUES, 0xF0)]), 0).unwrap();
        drive::until_free(&mut nes, 900).unwrap_or_else(|| panic!("cave ${index:02X}: Link released"));
        assert_eq!(peek(&nes, ram::OBJ_TYPE + 1), 0, "cave ${index:02X}: the person is gone");
        drive::idle(&mut nes, 60);
        assert_eq!(inventory(&nes).rupees(), 50, "cave ${index:02X}: nothing charged or given");
    }
}

/// One rupee short, or a debit still counting off: standing on the ware does nothing.
#[test]
fn a_purchase_is_refused_short_or_while_a_debit_counts() {
    let shop = cave(0x1D);
    let Some(mut nes) = in_cave(shop, &purse(79)) else { return };
    assert_eq!(
        shops::deal(&cave_state(&nes), 2, &inventory(&nes)),
        Err(Refusal::Poor { price: 80, rupees: 79 })
    );
    stand_refused(&mut nes, 2, 60);

    let pending = [(ram::INV_RUPEES, 200), (ram::INV_RUPEES_TO_ADD, 0), (ram::INV_RUPEES_TO_SUBTRACT, 100)];
    let Some(mut nes) = in_cave(shop, &pending) else { return };
    assert_eq!(shops::deal(&cave_state(&nes), 1, &inventory(&nes)), Err(Refusal::Pending));
    let ids = cave_state(&nes).item_ids;
    drive::walk_onto_ware(&mut nes, 1, 300).unwrap();
    assert_eq!(cave_state(&nes).item_ids, ids, "not while the debit counts");
    // Standing on, the purchase comes the frame the debit has counted off.
    let mut n = 0;
    while peek(&nes, ram::CAVE_ITEM_IDS + 1) != 0xFF {
        assert!(n < 400, "bought once settled");
        if peek(&nes, ram::INV_RUPEES_TO_SUBTRACT) != 0 {
            assert_eq!(shops::deal(&cave_state(&nes), 1, &inventory(&nes)), Err(Refusal::Pending));
        }
        nes.run_frame(0, false);
        n += 1;
    }
    assert_eq!(peek(&nes, ram::INV_RUPEES_TO_SUBTRACT), 20, "the bombs' price posted after the 100");
    drive::until_settled(&mut nes, 200).unwrap();
    assert_eq!(inventory(&nes).rupees(), 80);
}

/// The free wares: the wooden sword, the take-any cave's red potion or heart container, the letter, the swords at
/// exactly 5 and 12 containers whatever the health; and the swords refused at 4 and 11.
#[test]
fn the_free_wares_and_the_sword_tests() {
    let Some(nes) = take_and_check(cave(0x10), 1, &purse(0)) else { return };
    assert_eq!(peek(&nes, INV_SWORD), 1);
    let nes = take_and_check(cave(0x11), 0, &purse(0)).unwrap();
    assert_eq!(peek(&nes, INV_POTION), 2, "the take-any red potion: two doses");
    let nes = take_and_check(cave(0x11), 2, &with(purse(0), &[(HEART_VALUES, 0x22)])).unwrap();
    assert_eq!(peek(&nes, HEART_VALUES), 0x33);
    let nes = take_and_check(cave(0x18), 1, &purse(0)).unwrap();
    assert_eq!(peek(&nes, INV_LETTER), 1, "the letter");
    let hurt5 = with(purse(0), &[(HEART_VALUES, 0x40), (HEART_PARTIAL, 0x20)]);
    let nes = take_and_check(cave(0x12), 1, &hurt5).unwrap();
    assert_eq!(peek(&nes, INV_SWORD), 2, "the white sword at 5 containers, half a heart of health");
    let nes = take_and_check(cave(0x13), 1, &with(purse(0), &[(HEART_VALUES, 0xB0)])).unwrap();
    assert_eq!(peek(&nes, INV_SWORD), 3, "the magic sword at 12");
    for (index, hearts) in [(0x12, 0x33), (0x13, 0xAA)] {
        let mut nes = in_cave(cave(index), &with(purse(0), &[(HEART_VALUES, hearts)])).unwrap();
        assert!(matches!(shops::deal(&cave_state(&nes), 1, &inventory(&nes)), Err(Refusal::Hearts { .. })));
        stand_refused(&mut nes, 1, 60);
    }
}

/// Paid hints take the price and answer; the secret rupee givers credit once, capped at 255; the door repair man
/// takes 20 when his text ends, floored at what Link has.
#[test]
fn hints_gifts_and_the_door_repair() {
    let hint = cave(0x1B);
    let Some(mut nes) = in_cave(hint, &purse(50)) else { return };
    let before = inventory(&nes);
    let deal = shops::deal(&cave_state(&nes), 2, &before).unwrap();
    assert_eq!(deal, Deal::Hint { price: 20 });
    drive::walk_onto_ware(&mut nes, 2, 300).unwrap();
    assert_eq!(peek(&nes, ram::OBJ_STATE + 1), state::CHOICE);
    step_counting(&mut nes, 80);
    drive::until_settled(&mut nes, 200).unwrap();
    assert_eq!(inventory(&nes), before.after(deal, 0));

    for (index, rupees) in [(0x21, 0), (0x22, 200), (0x23, 250)] {
        let gift = cave(index);
        let mut nes = in_cave(gift, &purse(rupees)).unwrap();
        let before = inventory(&nes);
        let deal = shops::deal(&cave_state(&nes), 1, &before).unwrap();
        assert_eq!(deal, Deal::Gift { amount: gift.prices[1] });
        drive::walk_onto_ware(&mut nes, 1, 300).unwrap();
        // State 5 credits on the frame after Link steps on; then the count, frame by frame.
        drive::idle(&mut nes, 1);
        assert_eq!(peek(&nes, ram::OBJ_STATE + 1), state::STAY);
        let total = u16::from(peek(&nes, ram::INV_RUPEES)) + u16::from(peek(&nes, ram::INV_RUPEES_TO_ADD));
        assert_eq!(total, u16::from(rupees) + u16::from(gift.prices[1]), "the gift posted");
        step_counting(&mut nes, 40);
        drive::until_settled(&mut nes, 300).unwrap();
        let after = before.after(deal, 0);
        assert_eq!(inventory(&nes), after, "cave ${index:02X}");
        assert_eq!(after.rupees(), shops::credit(rupees, gift.prices[1]));
    }

    // The second hint cave: one rupee short refused; then paid once, Link left standing on the ware through the
    // answer.
    let other = cave(0x1C);
    let Some(mut nes) = in_cave(other, &purse(29)) else { return };
    assert_eq!(shops::deal(&cave_state(&nes), 1, &inventory(&nes)), Err(Refusal::Poor { price: 30, rupees: 29 }));
    stand_refused(&mut nes, 1, 60);
    let mut nes = in_cave(other, &purse(100)).unwrap();
    let before = inventory(&nes);
    let deal = shops::deal(&cave_state(&nes), 1, &before).unwrap();
    assert_eq!(deal, Deal::Hint { price: 30 });
    drive::walk_onto_ware(&mut nes, 1, 300).unwrap();
    step_counting(&mut nes, 200);
    assert!(shops::on_ware(peek(&nes, ram::OBJ_X), peek(&nes, ram::OBJ_Y), 1), "still on the ware");
    drive::until_settled(&mut nes, 200).unwrap();
    assert_eq!(inventory(&nes), before.after(deal, 0), "charged once");

    // The door repair: 20 posted on the frame his text ends (state 8), the room's flag set; floored at 0 with 10.
    let door = cave(0x17);
    for rupees in [50, 10] {
        let Some(mut nes) = enter_cave_after(door.room, &purse(rupees), 0) else { return };
        for _ in 0..900 {
            if peek(&nes, ram::OBJ_TYPE + 1) == door.person() && peek(&nes, ram::OBJ_STATE + 1) == state::STAY {
                break;
            }
            nes.run_frame(0, false);
        }
        assert_eq!(peek(&nes, ram::OBJ_STATE + 1), state::STAY, "the text ended");
        let held = i16::from(peek(&nes, ram::INV_RUPEES)) - i16::from(peek(&nes, ram::INV_RUPEES_TO_SUBTRACT));
        assert_eq!(held, i16::from(rupees) - i16::from(shops::DOOR_REPAIR_CHARGE), "20 posted on that frame");
        assert_ne!(peek(&nes, ram::WORLD_FLAGS_OW + u16::from(door.room)) & ram::ITEM_TAKEN, 0, "gone next visit");
        drive::until_settled(&mut nes, 200).unwrap();
        assert_eq!(inventory(&nes).rupees(), shops::debit(rupees, shops::DOOR_REPAIR_CHARGE));
    }
}

/// The money game: the amounts drawn on the person's set-up frame are `money_game::amounts` of that frame's
/// `Random+1` and `Random+2`, over entry delays until all six orders and both of each `Random+2` bit were drawn
/// (each delay a different register); a pick reveals them and settles as `money_game::settle` (the loss floored at 0
/// at 10 rupees); below 10 rupees a pick waits and posts nothing.
#[test]
fn the_money_game_draws_and_pays_as_predicted() {
    use std::collections::BTreeSet;
    let game = cave(0x16);
    let (mut orders, mut bits) = (BTreeSet::new(), BTreeSet::new());
    let mut delay = 0u32;
    while orders.len() < 6 || bits.len() < 4 || delay < 24 {
        assert!(delay < 400, "all orders drawn within 400 delays: {orders:?}, bits {bits:?}");
        let rupees = if delay % 4 == 3 { 10 } else { 100 };
        let Some(mut nes) = enter_cave_after(game.room, &purse(rupees), delay) else { return };
        let mut drawn = None;
        for _ in 0..300 {
            nes.run_frame(0, false);
            if peek(&nes, ram::CAVE_FLAGS) & shops::flag::MONEY_GAME != 0 {
                drawn = Some((peek(&nes, ram::RANDOM + 1), peek(&nes, ram::RANDOM + 2)));
                break;
            }
        }
        let (r1, r2) = drawn.expect("the person is set up");
        let amounts = money_game::amounts(r1, r2);
        let ram_amounts = [0, 1, 2].map(|i| peek(&nes, ram::MONEY_GAME_AMOUNTS + i));
        assert_eq!(ram_amounts, amounts, "delay {delay}: Random+1 ${r1:02X}, Random+2 ${r2:02X}");
        orders.insert(money_game::order(r1));
        bits.insert((0, r2 & 1));
        bits.insert((1, r2 & 2));
        drive::until_free(&mut nes, 900).unwrap();
        let pick = (delay % 3) as usize;
        assert_eq!(shops::deal(&cave_state(&nes), pick, &inventory(&nes)), Ok(Deal::MoneyGame));
        drive::walk_onto_ware(&mut nes, pick, 300).unwrap();
        // State 5 reveals and posts on the frame after Link steps on; then the count, frame by frame.
        drive::idle(&mut nes, 1);
        assert_eq!(cave_state(&nes).prices, amounts, "revealed");
        assert_eq!(peek(&nes, ram::OBJ_STATE + 1), state::STAY);
        step_counting(&mut nes, 40);
        drive::until_settled(&mut nes, 300).unwrap();
        assert_eq!(inventory(&nes).rupees(), money_game::settle(rupees, amounts[pick]), "delay {delay}, pick {pick}");
        delay += 1;
    }

    let Some(mut nes) = enter_cave_after(game.room, &purse(9), 0) else { return };
    drive::until_free(&mut nes, 900).unwrap();
    let prices = cave_state(&nes).prices;
    drive::walk_onto_ware(&mut nes, 0, 300).unwrap();
    drive::idle(&mut nes, 60);
    assert_eq!(peek(&nes, ram::OBJ_STATE + 1), state::CHOICE, "waits for 10 rupees");
    assert_eq!(cave_state(&nes).prices, prices, "nothing revealed");
    assert_eq!(inventory(&nes).rupee_count(), shops::RupeeCount { rupees: 9, to_add: 0, to_subtract: 0 });
}

/// The rupee count in play, frame by frame against `RupeeCount::step`: a credit stops at the cap of 255 and the rest
/// is lost; a debit stops at 0.
#[test]
fn the_purse_is_capped_at_255_and_floored_at_0() {
    for (rupees, to_add, to_subtract) in [(250, 20, 0), (5, 0, 40), (254, 5, 3), (0, 255, 0)] {
        let setup = [(ram::INV_RUPEES, rupees), (ram::INV_RUPEES_TO_ADD, to_add), (ram::INV_RUPEES_TO_SUBTRACT, to_subtract)];
        let Some(mut nes) = start(&setup) else { return };
        let predicted = inventory(&nes).rupee_count().settle();
        assert_eq!(step_counting(&mut nes, 600), 0, "in play the count runs every frame");
        assert_eq!(inventory(&nes).rupee_count(), predicted, "{rupees} +{to_add} -{to_subtract}");
    }
}

/// The medicine shop: without the letter shown it stands idle (state 0, Link free, a ware does nothing); B with the
/// letter on B (put there on the item screen) shows it (`InvLetter` 2) and opens the shop, which then sells; the
/// letter can't go on B while a potion is held.
#[test]
fn the_letter_opens_the_medicine_shop() {
    let medicine = cave(0x1A);
    let Some(mut nes) = in_cave(medicine, &with(purse(100), &[(INV_LETTER, 1), (INV_POTION, 0)])) else { return };
    assert_eq!(peek(&nes, ram::OBJ_STATE + 1), state::WRITE_PRICES);
    assert_eq!(shops::deal(&cave_state(&nes), 0, &inventory(&nes)), Err(Refusal::NotSelling));
    stand_refused(&mut nes, 0, 30);
    assert_eq!(peek(&nes, ram::OBJ_STATE + 1), state::WRITE_PRICES, "still idle");
    // Back off the ware, then show the letter.
    drive::walk_to(&mut nes, 0x58, 0xAD, 1, 200).unwrap();
    assert!(potion::letter_selectable(nes.ram()));
    potion::drive::show_letter(&mut nes).expect("the letter shown");
    assert_eq!(peek(&nes, INV_LETTER), potion::LETTER_SHOWN);
    assert_eq!(peek(&nes, SELECTED_ITEM), potion::LETTER_SLOT, "no potion yet: the letter stays on B");
    drive::until_free(&mut nes, 900).unwrap();
    for _ in 0..600 {
        if peek(&nes, ram::OBJ_STATE + 1) == state::SHOP {
            break;
        }
        nes.run_frame(0, false);
    }
    assert_eq!(peek(&nes, ram::OBJ_STATE + 1), state::SHOP, "the shop opens");
    let before = inventory(&nes);
    let deal = shops::deal(&cave_state(&nes), 0, &before).unwrap();
    assert_eq!(deal, Deal::Take { item: item::BLUE_POTION, price: 40 });
    drive::buy(&mut nes, 0, 600).expect("the blue potion bought");
    drive::until_free(&mut nes, 300).unwrap();
    drive::until_settled(&mut nes, 300).unwrap();
    assert_eq!(inventory(&nes), before.after(deal, 0));
    drive::idle(&mut nes, 2);
    assert_eq!(peek(&nes, SELECTED_ITEM), potion::POTION_SLOT, "the potion takes the letter's place on B");

    // Shown before: the shop sells at once; the red potion over one dose.
    let shown = with(purse(68), &[(INV_LETTER, 2), (INV_POTION, 1)]);
    let nes = take_and_check(medicine, 2, &shown).unwrap();
    assert_eq!(peek(&nes, INV_POTION), 2);

    // A potion held: the letter can't be put on B, and the shop stays shut.
    let mut nes = in_cave(medicine, &with(purse(100), &[(INV_LETTER, 1), (INV_POTION, 1)])).unwrap();
    assert!(!potion::letter_selectable(nes.ram()));
    assert_eq!(potion::drive::show_letter(&mut nes), None);
    zelda::submenu::select(&mut nes, potion::LETTER_SLOT);
    assert_ne!(peek(&nes, SELECTED_ITEM), potion::LETTER_SLOT, "the item screen skips the letter");
    assert_eq!(peek(&nes, INV_LETTER), 1);
    assert_eq!(peek(&nes, ram::OBJ_STATE + 1), state::WRITE_PRICES);
}

/// Drinking through the item screen: a dose spent, the game paused (`PauseState` 2) and the hearts filled frame by
/// frame as `Refill` steps them, the pause and `IsSwordBlocked` cleared at the end; at full health a dose is spent
/// and the refill ends in one frame; the last dose puts the letter back on B.
#[test]
fn a_potion_refills_the_hearts_frame_by_frame() {
    for (hearts, partial, doses, letter) in [(0x40, 0x00, 2, 0), (0x52, 0x80, 1, 1), (0x22, 0xFF, 1, 0)] {
        let setup = [
            (INV_POTION, doses),
            (INV_LETTER, letter),
            (HEART_VALUES, hearts),
            (HEART_PARTIAL, partial),
            (IS_SWORD_BLOCKED, 1),
        ];
        let Some(mut nes) = start(&setup) else { return };
        zelda::submenu::select(&mut nes, potion::POTION_SLOT);
        assert_eq!(peek(&nes, SELECTED_ITEM), potion::POTION_SLOT);
        drive::idle(&mut nes, 1);
        assert!(potion::can_drink(nes.ram()));
        let (hv, hp) = (peek(&nes, HEART_VALUES), peek(&nes, HEART_PARTIAL));
        // B on one frame: the dose spent on it. Then the game's hearts, frame by frame from the press frame on,
        // until the refill flag drops, against the model's ticks.
        nes.run_frame(0x02, false);
        assert_eq!(peek(&nes, INV_POTION), doses - 1);
        let read = |nes: &ZCore| (peek(nes, HEART_VALUES), peek(nes, HEART_PARTIAL), peek(nes, potion::ram::IS_FILLING_HEARTS) != 0);
        let mut seen = vec![read(&nes)];
        while seen.last().unwrap().2 {
            assert_eq!(peek(&nes, PAUSE_STATE), potion::PAUSED_BY_REFILL, "paused while filling");
            assert!(seen.len() < 400, "the refill ends");
            nes.run_frame(0, false);
            seen.push(read(&nes));
        }
        let mut model = Refill::drunk(hv, hp);
        let mut ticks = vec![];
        while model.filling {
            model.step();
            ticks.push((model.heart_values, model.partial, model.filling));
        }
        // The press frame ticks too, or the ticks start on the next frame.
        let skipped = seen.len() - ticks.len();
        assert!(skipped <= 1, "{} frames seen for {} ticks", seen.len(), ticks.len());
        assert!(seen[..skipped].iter().all(|&s| s == (hv, hp, true)));
        assert_eq!(seen[skipped..], ticks[..], "hearts ${hv:02X}/${hp:02X}: the refill frame by frame");
        assert_eq!(peek(&nes, PAUSE_STATE), 0, "the pause ends with the refill");
        assert_eq!(peek(&nes, IS_SWORD_BLOCKED), 0);
        drive::idle(&mut nes, 2);
        let selected = peek(&nes, SELECTED_ITEM);
        match (doses, potion::selection_after_last_dose(letter)) {
            (1, Some(s)) => assert_eq!(selected, s, "the letter back on B"),
            (1, None) => assert_ne!(selected, potion::POTION_SLOT, "another item on B"),
            _ => assert_eq!(selected, potion::POTION_SLOT),
        }
    }
}

/// `potion::drive::drink` selects the potion on the item screen and drinks.
#[test]
fn drinking_through_the_item_screen() {
    let setup = [(INV_POTION, 2), (HEART_VALUES, 0x21), (HEART_PARTIAL, 0x00), (0x65B, 1)];
    let Some(mut nes) = start(&setup) else { return };
    nes.poke(SELECTED_ITEM, 4); // the candle on B
    drive::idle(&mut nes, 2);
    potion::drive::drink(&mut nes).expect("drunk");
    assert_eq!(peek(&nes, INV_POTION), 1);
    for _ in 0..200 {
        if peek(&nes, PAUSE_STATE) == 0 {
            break;
        }
        nes.run_frame(0, false);
    }
    assert_eq!((peek(&nes, HEART_VALUES), peek(&nes, HEART_PARTIAL)), (0x22, 0xFF));
}

/// Into a dungeon room by its S side (`triforce/probe.py`'s method): from the level's start room (N doorway open, no
/// monsters) Link walks out N with the room id set to the target's S neighbour, whose N door type is opened in the
/// level block's RAM copy; the game scrolls into the target and draws it from its own data.
fn enter_room_from_south(level_state: &str, target: u8, setup: &[(u16, u8)]) -> Option<ZCore> {
    let mut nes = open_core()?;
    nes.restore(&load_named_state(level_state));
    drive::until_free(&mut nes, 900).expect("the level's start room in play");
    for &(addr, value) in setup {
        nes.poke(addr, value);
    }
    let below = target + 0x10;
    nes.poke(ram::ROOM_ID, below);
    nes.poke(ATTRS_A + u16::from(below), peek(&nes, ATTRS_A + u16::from(below)) & 0x1F);
    let y = peek(&nes, ram::OBJ_Y);
    drive::walk_to(&mut nes, 0x78, y, 1, 200).expect("to the middle column");
    for _ in 0..600 {
        if peek(&nes, ram::ROOM_ID) == target && peek(&nes, ram::GAME_MODE) == mode::PLAY {
            break;
        }
        nes.run_frame(UP, false);
    }
    assert_eq!(peek(&nes, ram::ROOM_ID), target, "{level_state}: into ${target:02X}");
    for _ in 0..120 {
        if peek(&nes, ram::OBJ_TYPE + 1) != 0 {
            break;
        }
        nes.run_frame(0, false);
    }
    drive::until_free(&mut nes, 900).expect("the person's text typed");
    Some(nes)
}

/// The bomb capacity offer in both first-quest rooms: walked up `X = $78`, Link reaches Y `$9D` (5 from `$98`) and on
/// that frame, with 100 rupees or more, the capacity grows by 4, the bombs refill to it and the room's flag is set,
/// 100 debited; with 99 nothing happens; a pending debit is not tested (200 held, 150 still pending: sold, the purse
/// floored at 0, so the capacity cost 50). The purse is written one row below the offer's reach.
#[test]
fn the_bomb_capacity_offer() {
    for (state_name, level, room, flags) in [
        ("d3first_5_76s_0", 5, 0x17, ram::WORLD_FLAGS_1_6),
        ("d3first_7_79s_0", 7, 0x48, ram::WORLD_FLAGS_7_9),
    ] {
        assert!(bomb_offer::ROOMS_Q1.contains(&(level, room)));
        for (rupees, pending, max) in [(150, 0, 8), (200, 150, 12), (99, 0, 8)] {
            let setup = [(ram::INV_MAX_BOMBS, max), (ram::INV_ITEMS + u16::from(slot::BOMBS), 3)];
            let Some(mut nes) = enter_room_from_south(state_name, room, &setup) else { return };
            assert_eq!(peek(&nes, ram::OBJ_TYPE + 1), shops::person::BOMB_SELLER, "{state_name}: the seller");
            assert_eq!(peek(&nes, ram::OBJ_STATE + 1), bomb_offer::SELLING);
            drive::walk_to(&mut nes, bomb_offer::X, 0xA5, 1, 300).expect("below the offer");
            for (addr, value) in [(ram::INV_RUPEES, rupees), (ram::INV_RUPEES_TO_ADD, 0), (ram::INV_RUPEES_TO_SUBTRACT, pending)] {
                nes.poke(addr, value);
            }
            let taken = |nes: &ZCore| peek(nes, flags + u16::from(room)) & ram::ITEM_TAKEN != 0;
            let mut before = inventory(&nes);
            for _ in 0..40 {
                if bomb_offer::on_spot(peek(&nes, ram::OBJ_X), peek(&nes, ram::OBJ_Y)) {
                    break;
                }
                assert!(!taken(&nes), "nothing sold out of reach");
                before = inventory(&nes);
                nes.run_frame(UP, false);
            }
            assert_eq!(peek(&nes, ram::OBJ_Y), 0x9D, "the first frame in reach: 5 pixels from $98");
            let sells = bomb_offer::sells(&before);
            assert_eq!(sells, rupees >= bomb_offer::PRICE);
            if pending != 0 {
                assert_ne!(before.rupees_to_subtract(), 0, "a debit still counting at the offer");
            }
            assert_eq!(taken(&nes), sells, "{state_name} with {rupees}: sold on the frame he got there");
            drive::idle(&mut nes, 30);
            assert_eq!(taken(&nes), sells);
            drive::until_settled(&mut nes, 600).unwrap();
            let expected = if sells { bomb_offer::after(before) } else { before.settled() };
            assert_eq!(inventory(&nes), expected, "{state_name} with {rupees} (-{pending}), capacity {max}");
        }
    }
}

/// The kill counter's fairy: the 16th kill since Link was last harmed drops a fairy whatever the drop table says;
/// the 15th and the 17th don't force one. Link swings at a Stalfos written in front of him with one hit's HP.
#[test]
fn the_sixteenth_kill_drops_a_fairy() {
    for (streak, fairy) in [(15u8, true), (14, false), (16, false)] {
        let Some(mut nes) = open_core() else { return };
        nes.restore(&load_named_state("d3first_5_76s_0"));
        drive::until_free(&mut nes, 900).unwrap();
        // Off the doorway's border band, where A is dropped (asm:Link_FilterInput).
        drive::walk_to(&mut nes, 0x78, 0x8D, 1, 200).expect("into the room");
        let (x, y) = (peek(&nes, ram::OBJ_X), peek(&nes, ram::OBJ_Y));
        // A Stalfos in slot 2 just above Link (who faces up) with one sword hit's HP, its init skipped.
        let monster = 2u16;
        nes.poke(ram::OBJ_TYPE + monster, 0x2A);
        nes.poke(ram::OBJ_X + monster, x);
        nes.poke(ram::OBJ_Y + monster, y - 0x10);
        nes.poke(ram::OBJ_UNINITIALIZED + monster, 0);
        nes.poke(OBJ_HP + monster, 0x10);
        nes.poke(ram::WORLD_KILL_COUNT, streak);
        nes.poke(HELP_DROP_COUNT, 0);
        assert_eq!(shops::kills_to_fairy(streak) == Some(1), fairy);
        // A on two frames (a lag frame can lose one; the second is no new press when the first was read).
        nes.run_frame(0x01, false);
        nes.run_frame(0x01, false);
        let mut dropped = None;
        for _ in 0..120 {
            nes.run_frame(0, false);
            if peek(&nes, ram::OBJ_TYPE + monster) == 0x60 {
                dropped = Some(peek(&nes, ram::OBJ_STATE + monster));
                break;
            }
        }
        assert_eq!(
            peek(&nes, ram::WORLD_KILL_COUNT),
            streak + 1,
            "the kill counted (slot 2: type ${:02X}, HP ${:02X}, metastate ${:02X}; Link at (${x:02X}, ${y:02X}))",
            peek(&nes, ram::OBJ_TYPE + monster),
            peek(&nes, OBJ_HP + monster),
            peek(&nes, 0x405 + monster),
        );
        if fairy {
            assert_eq!(dropped, Some(item::FAIRY), "the 16th kill: a fairy");
        } else {
            assert_ne!(dropped, Some(item::FAIRY), "kill {}: no forced fairy", streak + 1);
        }
    }
}
