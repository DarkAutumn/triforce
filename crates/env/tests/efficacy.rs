//! The efficacy mask (2.0.4.0, O4; `zelda::efficacy`, `env::config::ItemsConfig::efficacy_rules`) and W7's BEAMS
//! where no shot is made (`zelda::beams::shot_dropped`), on real arrivals of `d3first`. Skipped without the ROM.
//!
//! - Digdogger (5:0x24, 7:0x1c) counts as hurtable by the bomb from the moment Link enters (the owner, Dec 8): the
//!   bomb is laid before the recorder, so BOMB is offered while only the big one lives, and after the split.
//! - Ganon (9:0x42): neither BOMB nor BOOMERANG hurts him (asm:Ganon_CheckCollisions), on a kill streak of 9 too.
//! - 8:0x4c's Pols Voices take nothing from a bomb (`SwordOnlyMask` every frame): BOMB stays offered for the
//!   route's shut wall, BOOMERANG is masked.
//! - 1:0x73 (`C05-1x73-beam-sound-no-beam`): at the W column facing W the game makes no shot; there the mask offers
//!   SWORD W, not BEAMS W, and both agree with the emulator frame by frame.

mod common;

use common::{TfzStore, ZCore, open_core};
use env::chain::{ChainEnv, ChainStatus, Route};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use zelda::enums::enemy;
use zelda::executor::buttons;
use zelda::{Action, ActionKind, Direction, GameView, Var};

type Chain = ChainEnv<ZCore, TfzStore>;

/// A `d3first` chain started at `state` (its own bombs, hearts and items), at its first decision.
fn chain(nes: ZCore, state: &str) -> Chain {
    let data = common::game_data();
    let path = common::state_path(state);
    let route = Route::load(&data.map, &data.states_dir, "d3first", None, Some(path.to_str().unwrap())).unwrap();
    let mut c = ChainEnv::new(data.clone(), nes, TfzStore::new(), route);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let ChainStatus::Act { .. } = c.reset(Some(0), &mut rng).unwrap() else { panic!("{state}: ended at reset") };
    c
}

fn release(c: Chain) -> ZCore {
    c.into_parts().0.into_nes()
}

fn act(c: &mut Chain, what: &str, action: Action) {
    let action = common::or_shove(c.session().state(), action);
    if let ChainStatus::Done(result) = c.step(action).unwrap() {
        panic!("{what}: the run ended on {action:?}: {result:?}");
    }
}

fn offered(c: &Chain, text: &str) -> Option<Action> {
    let action = Action::parse(text).unwrap();
    c.session().mask().is_allowed(&action).then_some(action)
}

fn efficacy(c: &Chain, kind: ActionKind) -> bool {
    c.mask_rules().contains(&(kind, "efficacy"))
}

/// The cardinal way from Link toward `(x, y)`, the longer axis first, then the other.
fn toward(s: &GameView, (x, y): (i32, i32)) -> [Direction; 2] {
    let (dx, dy) = (x - s.link.position.x, y - s.link.position.y);
    let h = if dx < 0 { Direction::W } else { Direction::E };
    let v = if dy < 0 { Direction::N } else { Direction::S };
    if dx.abs() >= dy.abs() { [h, v] } else { [v, h] }
}

/// From the arrival: BOMB is never masked by `efficacy` while the big Digdogger lives, spawning too, and is offered at
/// the first decision the game would lay one (the bag, a free bomb slot, the buttons, the item screen); a bomb is
/// laid toward him, then the recorder played; after the split the small ones keep BOMB (and BOOMERANG) offered.
fn bomb_then_recorder(nes: ZCore, state: &str) -> ZCore {
    let mut c = chain(nes, state);
    let (mut bombed, mut played) = (false, false);
    for i in 0..120 {
        let s = c.session().state().clone();
        let big = s.enemies.iter().find(|e| e.is_big_digdogger()).map(|e| (e.position.x + 8, e.position.y + 8));
        let what = format!("{state} step {i}: {} rules {:?}", c.session().mask(), c.mask_rules());
        if big.is_some() {
            assert!(!efficacy(&c, ActionKind::Bomb), "{what}: BOMB masked by efficacy with the big Digdogger in the room");
            assert!(offered(&c, "BOOMERANG N").is_none() || !s.items.is_empty(), "{what}: the boomerang does nothing to him");
        }
        if played {
            break;
        }
        let Some(at) = big else { panic!("{what}: no big Digdogger before the recorder") };
        let ways = toward(&s, at);
        let action = if !bombed {
            let bomb = ways.iter().chain(&Direction::CARDINALS).find_map(|d| offered(&c, &format!("BOMB {}", d.name())));
            let layable = s.bombs() > 0
                && s.weapon_ready(ActionKind::Bomb)
                && !s.attack_directions(ActionKind::Bomb).is_empty()
                && zelda::submenu::can_open(&s);
            assert!(bomb.is_some() || !layable, "{what}: the game would lay a bomb here");
            bombed = bomb.is_some();
            bomb.or_else(|| ways.iter().find_map(|d| offered(&c, &format!("MOVE {} 8", d.name()))))
        } else {
            let recorder = offered(&c, "RECORDER");
            played = recorder.is_some();
            recorder.or_else(|| ways.iter().find_map(|d| offered(&c, &format!("MOVE {} 8", d.name()))))
        };
        act(&mut c, &what, action.unwrap_or_else(|| Action::parse("WAIT 4").unwrap()));
    }
    assert!(bombed && played, "{state}: bombed {bombed}, recorder played {played}");
    // After the split: BOMB offered against the small ones once the first bomb is gone.
    let mut again = false;
    for i in 0..60 {
        let s = c.session().state().clone();
        let small = s.enemies.iter().any(|e| e.id == enemy::DIGDOGGER_CHILD && e.is_active() && !e.is_dying());
        let what = format!("{state} after the recorder {i}: {} rules {:?}", c.session().mask(), c.mask_rules());
        if small {
            assert!(!efficacy(&c, ActionKind::Bomb), "{what}");
            if s.boomerang() != zelda::enums::BoomerangKind::None {
                assert!(!efficacy(&c, ActionKind::Boomerang), "{what}: the boomerang stuns a small Digdogger");
            }
            if Direction::CARDINALS.iter().any(|d| offered(&c, &format!("BOMB {}", d.name())).is_some()) {
                again = true;
                break;
            }
        }
        act(&mut c, &what, Action::parse("WAIT 4").unwrap());
    }
    assert!(again, "{state}: BOMB offered against the small Digdoggers");
    release(c)
}

#[test]
fn digdogger_takes_a_bomb_from_the_arrival() {
    let Some(mut nes) = open_core() else { return };
    for state in ["d3first_5_24e_0", "d3first_7_1cw_0"] {
        nes = bomb_then_recorder(nes, state);
    }
}

/// Ganon's room offers neither BOMB nor BOOMERANG, Link holding both: the table masks both (`efficacy`), the one rule
/// that keeps the boomerang out of 9x42 (the owner, Dec 8: "The only things link should use in that room is the sword
/// and the silver arrow"; GanonScout's own `no_boomerang` tag went for it, Dec 9). No route takes the regular
/// boomerang (decisions 2026-12-13), so the test gives it, as it gives the bombs: the table's rule is for any holder.
#[test]
fn ganon_takes_neither_bomb_nor_boomerang() {
    let Some(nes) = open_core() else { return };
    let state = "d3first_9_42s_0";
    let mut c = chain(nes, state);
    let what = |c: &Chain| format!("{state}: {} rules {:?}", c.session().mask(), c.mask_rules());
    c.session_mut().apply_ram(&[(Var::Bombs, 4), (Var::RegularBoomerang, 1)]);
    // The mask's rules are made at each step: one step so they see what was given.
    let action = offered(&c, "WAIT 4").or_else(|| offered(&c, "SWORD W")).expect("WAIT or the opening's stab");
    act(&mut c, state, action);
    let mut seen = false;
    for _ in 0..40 {
        let s = c.session().state().clone();
        assert!(s.bombs() > 0 && s.boomerang() != zelda::enums::BoomerangKind::None, "{}", what(&c));
        let mask = c.session().mask();
        assert!(!mask.kind[ActionKind::Bomb.index()] && !mask.kind[ActionKind::Boomerang.index()], "{}", what(&c));
        if s.enemies.iter().any(|e| e.id == enemy::GANON) {
            seen = true;
            // boss-ganon's bombs are `never` (the mode masks BOMB first); the table says the same on its own.
            assert!(efficacy(&c, ActionKind::Boomerang), "{}", what(&c));
            assert!(!zelda::efficacy::bomb_offered(c.session().game_map(), &s, false), "{}", what(&c));
        }
        // At control the route's opening macro offers SWORD W alone (GanonScout, `zelda::objectives::ganon_opening`).
        let action = offered(&c, "WAIT 4").or_else(|| offered(&c, "SWORD W")).expect("WAIT or the opening's stab");
        act(&mut c, state, action);
    }
    assert!(seen, "Ganon in the room");
    release(c);
}

/// 8:0x4c: the Pols Voices take nothing from a bomb or the boomerang; BOMB stays offered for the route's shut wall.
#[test]
fn the_pols_voice_wall_keeps_its_bomb() {
    let Some(nes) = open_core() else { return };
    let state = "d3first_8_4cc_0";
    let mut c = chain(nes, state);
    let mut checked = 0;
    for _ in 0..30 {
        let s = c.session().state().clone();
        let what = format!("{state}: {} rules {:?}", c.session().mask(), c.mask_rules());
        let pols = s.active_enemies().count() > 0 && s.active_enemies().all(|e| e.id == enemy::POLS_VOICE);
        if pols && s.items.iter().all(|i| i.index < 0) {
            assert!(zelda::efficacy::wall_shut(c.session().game_map(), &s), "{what}");
            assert!(!efficacy(&c, ActionKind::Bomb), "{what}: the wall needs it");
            if s.boomerang() != zelda::enums::BoomerangKind::None {
                assert!(efficacy(&c, ActionKind::Boomerang), "{what}");
            }
            checked += 1;
        }
        act(&mut c, state, Action::parse("WAIT 4").unwrap());
    }
    assert!(checked > 0, "{state}: the Pols Voices seen with the wall shut");
    release(c);
}

/// C5 (`C05-1x73-beam-sound-no-beam`; here in 1:0x53, whose Stalfos give BEAMS something to hit, held by the clock):
/// with full hearts a swing facing W from the W column (X `$20`) makes no shot, from X `$28` it does, and facing E from
/// the E column (X `$D0`) it does (bursting on the wall); the mask offers BEAMS exactly where the emulator makes the
/// shot, and SWORD the other way.
#[test]
fn no_beams_where_the_game_makes_no_shot() {
    let Some(nes) = open_core() else { return };
    let state = "d3first_1_53s_0";
    let mut c = chain(nes, state);
    // The room's monsters spawned (BEAMS is offered only with a monster in the room).
    for _ in 0..12 {
        if c.session().state().has_active_enemies() {
            break;
        }
        act(&mut c, state, Action::parse("WAIT 4").unwrap());
    }
    assert!(c.session().state().has_active_enemies(), "{state}: the room's monsters");
    let snapshot = c.session().snapshot();
    // Link at (x, $8D) facing `facing` with full hearts, the clock out (the Stalfos hold still and can't touch him).
    let place = |c: &mut Chain, x: u8, facing: Direction| {
        let s = c.session_mut();
        s.restore(&snapshot);
        s.nes_mut().poke(0x66C, 1);
        let full = s.state().var(Var::HeartsAndContainers) as u8 >> 4;
        s.apply_ram(&[
            (Var::LinkX, x),
            (Var::LinkY, 0x8D),
            (Var::LinkDirection, facing.value()),
            (Var::LinkGridOffset, 0),
            (Var::HeartsAndContainers, full << 4 | full),
            (Var::PartialHearts, 0xFF),
        ]);
    };
    for (x, facing, made) in [(0x20u8, Direction::W, false), (0x28, Direction::W, true), (0xD0, Direction::E, true)] {
        place(&mut c, x, facing);
        let s = c.session_mut();
        let what = format!("{state} X {x:#04x} facing {}: {}", facing.name(), s.mask());
        assert!(s.state().has_beams(), "{what}");
        let beams = s.mask().is_allowed(&Action::parse(&format!("BEAMS {}", facing.name())).unwrap());
        let sword = s.mask().is_allowed(&Action::parse(&format!("SWORD {}", facing.name())).unwrap());
        assert_eq!((beams, sword), (made, !made), "{what}");
        assert_eq!(zelda::beams::shot_dropped(s.state(), facing), !made, "{what}");
        // The emulator: A held one frame, then 24 frames; the shot's slot ($0E: ObjState $BA) is ever taken or not.
        let dpad = if facing == Direction::W { buttons::LEFT } else { buttons::RIGHT };
        let mut shot = false;
        s.press(buttons::A | dpad, 1);
        for _ in 0..24 {
            shot |= s.press(0, 1).ram()[0xBA] != 0;
        }
        assert_eq!(shot, made, "{what}: the shot made in the emulator");
    }
    // SWORD W played through the env from the W column with the beams held: a swing, no shot, the hearts kept.
    place(&mut c, 0x20, Direction::W);
    act(&mut c, state, Action::parse("SWORD W").unwrap());
    let s = c.session().state();
    assert!(s.ram()[0xBA] == 0 && s.holds_beams(), "{state}: SWORD W from X $20");
    release(c);
}
