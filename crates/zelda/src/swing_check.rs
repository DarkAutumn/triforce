//! Whether a swing was the right one (2.0.5.1's demonstration rewrite, `docs/demo-rewrite.md`; the owner, Dec 15): a
//! split where a split of the same kind would hit two monsters, a plain swing where a split would hit only one.
//! Decided by playing the swings from the decision's state ([`crate::Session::try_swing`]) and counting what each
//! hits, never by positions.
//!
//! **What a swing hits** ([`SwingTry::of`]): the counted monsters ([`counts`]: no boss, no split child) its blade
//! hurt, killed or split in its step, and its own shot's (the beam made on frame 12): seen in the step's frames and
//! predicted by the look-ahead after it, as the critic credits them (`env::critic`). A shot already in flight when the
//! swing was pressed is an earlier swing's: its hits are not this one's. A split's sides are the critic's
//! ([`crate::change::SplitSides`]): a blade hit before the turn for the side it started on, on or after it for the side
//! it ended on, the shot's for the side it left toward. A split is **two-sided** when both sides have a counted hit on
//! two different monsters.
//!
//! **The rule** ([`judge`]), at a decision whose taken action is a swing (SWORD or BEAMS, either form):
//! - a two-sided split is right;
//! - a plain swing is wrong when a split of its kind (and, beside a SWORD, a BEAMS split: the beam ready) is two-sided
//!   and hits more monsters than it did; that split is the right one;
//! - a split that is not two-sided is wrong: the right one is the best two-sided split if there is one, else the plain
//!   swing of its kind that hits the most; unless no plain swing hits as many as the split did (it stays right).
//!
//! A swing that costs Link health is never right in place of a taken one that cost none (the split's own risk,
//! docs/split-swing-design.md 5.4). Ties go to the taken kind, then the taken direction (the beam's way), then its
//! opposite, then N, S, W, E. With fewer than two counted monsters in the room ([`countable`]) no split can be
//! two-sided, so a plain swing there is right without a try.

use crate::actions::{Action, ActionMask};
use crate::change::Change;
use crate::enums::{ActionKind, AnimationKind, AnimationState, Direction, enemy};
use crate::game::GameView;

/// A monster type whose hit a split's sides count: no boss (a boss is no split's target, its hits pay the boss price
/// whatever the swing: docs/split-swing-design.md 2.5) and no split child (a Vire's Red Keese, a Zol's Gel: it keeps
/// its own share whatever swing hit it).
pub fn counts(id: u8) -> bool {
    !enemy::is_boss(id) && !enemy::is_split_child(id)
}

/// The monsters in `state` a swing could count: present, not dying, [`counts`].
pub fn countable(state: &GameView) -> usize {
    state.enemies.iter().filter(|e| !e.is_dying() && counts(e.id)).count()
}

/// One swing played from a decision's state, and what it hit.
#[derive(Clone, Debug, PartialEq)]
pub struct SwingTry {
    pub action: Action,
    /// The counted monsters it hit (object slots, first hit first), its shot's predicted hits included.
    pub hit: Vec<u8>,
    /// A split's sides with a counted hit: [the side it started on, the side it ended on]; None for a plain swing.
    pub sides: Option<[bool; 2]>,
    /// Hearts it lost (`Change::health_lost`).
    pub health_lost: f64,
    /// Frames it played.
    pub frames: u32,
}

impl SwingTry {
    /// What the swing whose step is `change` hit (the module doc).
    pub fn of(change: &Change) -> SwingTry {
        let (prev, curr) = (&change.previous, &change.state);
        let id = |slot: u8| prev.enemy_by_index(slot).or_else(|| curr.enemy_by_index(slot)).map(|e| e.id);
        let counted = |slot: u8| id(slot).is_some_and(counts);
        let play = change.split.as_ref().map(|s| s.play);
        let shot_second = play.is_some_and(|p| p.shot_second());
        let mut sides: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
        let mut add = |slot: u8, second: bool| {
            let side = &mut sides[usize::from(second)];
            if counted(slot) && !side.contains(&slot) {
                side.push(slot);
            }
        };
        if let Some(swing) = &change.swing {
            for &(slot, frame) in &swing.blade {
                add(slot, play.is_some_and(|p| p.second_side(frame)));
            }
            // An earlier swing's shot still in flight at the press: its hits are its own.
            if prev.animation_state(AnimationKind::Beams) == AnimationState::Inactive {
                for &(slot, _) in &swing.shot {
                    add(slot, shot_second);
                }
            }
        }
        let shot = |w: Option<AnimationKind>| matches!(w, Some(AnimationKind::Beams | AnimationKind::Magic));
        for p in change.credit.predictions.iter().filter(|p| shot(p.weapon)) {
            for &(slot, damage) in &p.credited {
                if damage > 0 {
                    add(slot, shot_second);
                }
            }
        }
        let mut hit = sides[0].clone();
        hit.extend(sides[1].iter().filter(|s| !sides[0].contains(s)));
        SwingTry {
            action: change.action,
            hit,
            sides: play.map(|_| [!sides[0].is_empty(), !sides[1].is_empty()]),
            health_lost: change.health_lost,
            frames: change.frames + change.menu_frames,
        }
    }

    pub fn hits(&self) -> usize {
        self.hit.len()
    }

    /// A split with a counted hit on each side, on two monsters.
    pub fn two_sided(&self) -> bool {
        self.sides == Some([true, true]) && self.hit.len() >= 2
    }
}

/// The rule's version: a scan's verdicts are another version's after any change to what is counted or chosen
/// (`triforce.demo_rewrite` records it and refuses to resume or finish across versions). 3: the candidates less the
/// decision's excluded swings (2.0.5.1: those that would spoil a live bomb, `docs/demo-rewrite.md` §1.1).
pub const VERSION: u32 = 3;

/// Why a swing was judged as it was ([`Judgement::why`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// A split that hit both sides.
    SplitTwoSided,
    /// A plain swing with fewer than two counted monsters in the room: no split can be two-sided.
    FewerThanTwo,
    /// A plain swing no two-sided split of its kinds beats.
    PlainBest,
    /// A plain swing where a two-sided split hitting more would have cost Link health and it cost none.
    SplitWouldBeHit,
    /// A split that isn't two-sided where no clean plain swing of its kind (none costing health, when it cost none)
    /// hits as many.
    SplitBest,
    /// A plain swing where a split is two-sided and hits more.
    PlainWhereSplitHitsTwo,
    /// A split that isn't two-sided where another split is.
    SplitWhereAnotherHitsTwo,
    /// A split that hit one side only (or nothing) where no split is two-sided.
    SplitOneSided,
}

impl Why {
    pub const fn name(self) -> &'static str {
        match self {
            Why::SplitTwoSided => "split-two-sided",
            Why::FewerThanTwo => "fewer-than-two",
            Why::PlainBest => "plain-best",
            Why::SplitWouldBeHit => "split-would-be-hit",
            Why::SplitBest => "split-best",
            Why::PlainWhereSplitHitsTwo => "plain-where-split-hits-two",
            Why::SplitWhereAnotherHitsTwo => "split-where-another-hits-two",
            Why::SplitOneSided => "split-one-sided",
        }
    }

    /// The taken swing was wrong.
    pub const fn wrong(self) -> bool {
        matches!(self, Why::PlainWhereSplitHitsTwo | Why::SplitWhereAnotherHitsTwo | Why::SplitOneSided)
    }
}

/// A swing judged at its decision ([`judge`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Judgement {
    /// The taken swing as played.
    pub taken: SwingTry,
    /// Every other swing played to judge it, in play order.
    pub tries: Vec<SwingTry>,
    pub why: Why,
    /// The right swing where the taken one was wrong ([`Why::wrong`]), else None.
    pub right: Option<Action>,
    /// Swings the mask offered that the executor refused to play (left out of the judgement).
    pub refused: usize,
}

/// The kinds whose splits a taken swing of `kind` is held against: its own, and BEAMS beside a SWORD (where the mask
/// offers BEAMS the beam is ready: the owner's "with beams ready, a beams split").
fn split_kinds(kind: ActionKind) -> &'static [ActionKind] {
    match kind {
        ActionKind::Sword => &[ActionKind::Sword, ActionKind::Beams],
        _ => &[ActionKind::Beams],
    }
}

/// The tie order (lower first): the taken kind, the taken direction, its opposite, then N, S, W, E.
fn tie(taken: &Action, a: &Action) -> (bool, u8) {
    let d = if a.direction == taken.direction {
        0
    } else if a.direction == taken.direction.opposite() {
        1
    } else {
        2 + Direction::CARDINALS.iter().position(|&c| c == a.direction).unwrap_or(4) as u8
    };
    (a.kind != taken.kind, d)
}

/// The best of `tries` (most hits, then [`tie`]).
fn best<'a>(taken: &Action, tries: impl Iterator<Item = &'a SwingTry>) -> Option<&'a SwingTry> {
    tries.min_by_key(|t| (std::cmp::Reverse(t.hits()), tie(taken, &t.action)))
}

/// Judges the swing `taken` at a decision whose mask is `mask` and whose state holds `countable` counted monsters
/// ([`countable`]); `play` plays a swing from the decision's state and undoes it (None: the executor refused it, and
/// it is left out). None when `taken` is no sword swing or can't be played. The swings are played as the rule needs them:
/// the taken one, then the splits, then (for a split that isn't two-sided, no split being) the plain swings.
///
/// A swing that costs Link health is never the right one in place of a taken swing that cost none: a plain swing is
/// right where the only two-sided splits that beat it are hit ([`Why::SplitWouldBeHit`]).
///
/// `exclude`: swings never the right one (2.0.5.1: those that would spoil a live bomb, `docs/demo-rewrite.md` §2.1),
/// left out of the candidates without a play.
pub fn judge(
    taken: Action,
    mask: &ActionMask,
    exclude: &[Action],
    countable: usize,
    mut play: impl FnMut(Action) -> Option<SwingTry>,
) -> Option<Judgement> {
    // The wand's forms (100%'s) are judged by nobody: the rule is any%'s, sword swings against sword swings.
    if !matches!(taken.kind, ActionKind::Sword | ActionKind::Beams) || taken.form.has_wand() {
        return None;
    }
    let t = play(taken)?;
    let split = taken.form == crate::actions::Form::Split;
    let mut refused = 0;
    let done = |taken: SwingTry, tries: Vec<SwingTry>, why: Why, right: Option<Action>, refused: usize| {
        Some(Judgement { taken, tries, why, right, refused })
    };
    if split && t.two_sided() {
        return done(t, Vec::new(), Why::SplitTwoSided, None, 0);
    }
    if !split && countable < 2 {
        return done(t, Vec::new(), Why::FewerThanTwo, None, 0);
    }
    let safe = |x: &SwingTry| x.health_lost <= 0.0 || t.health_lost > 0.0;
    let mut tries = Vec::new();
    for &kind in split_kinds(taken.kind) {
        if !mask.allows_split(kind) {
            continue;
        }
        for d in mask.directions(kind).into_iter().filter(|d| d.is_cardinal()) {
            let a = Action::split(kind, d).expect("a cardinal split");
            if a == taken || !mask.is_allowed(&a) || exclude.contains(&a) {
                continue;
            }
            match play(a) {
                Some(x) => tries.push(x),
                None => refused += 1,
            }
        }
    }
    let two = best(&taken, tries.iter().filter(|x| x.two_sided() && safe(x))).map(|x| (x.action, x.hits()));
    if !split {
        let hurt = tries.iter().any(|x| x.two_sided() && !safe(x) && x.hits() > t.hits());
        return match two {
            Some((a, n)) if n > t.hits() => done(t, tries, Why::PlainWhereSplitHitsTwo, Some(a), refused),
            _ if hurt => done(t, tries, Why::SplitWouldBeHit, None, refused),
            _ => done(t, tries, Why::PlainBest, None, refused),
        };
    }
    if let Some((a, _)) = two {
        return done(t, tries, Why::SplitWhereAnotherHitsTwo, Some(a), refused);
    }
    let first = tries.len();
    for d in mask.directions(taken.kind).into_iter().filter(|d| d.is_cardinal()) {
        let a = Action::new(taken.kind, d, 0).expect("a cardinal swing");
        if !mask.is_allowed(&a) || exclude.contains(&a) {
            continue;
        }
        match play(a) {
            Some(x) => tries.push(x),
            None => refused += 1,
        }
    }
    // Never a swing that costs health for one that didn't: with no clean plain swing the split stays.
    let plain = best(&taken, tries[first..].iter().filter(|x| safe(x))).map(|p| (p.action, p.hits()));
    match plain {
        Some((a, n)) if n >= t.hits() => done(t, tries, Why::SplitOneSided, Some(a), refused),
        _ => done(t, tries, Why::SplitBest, None, refused),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tried(text: &str, hit: &[u8], sides: Option<[bool; 2]>) -> SwingTry {
        SwingTry { action: Action::parse(text).unwrap(), hit: hit.to_vec(), sides, health_lost: 0.0, frames: 13 }
    }

    /// A mask offering `kinds` in every cardinal direction, plain and split.
    fn mask(kinds: &[ActionKind]) -> ActionMask {
        let mut m = ActionMask::default();
        for &k in kinds {
            m.kind[k.index()] = true;
            for d in Direction::CARDINALS {
                m.direction[k.index()][crate::actions::direction_index(d).unwrap()] = true;
            }
            m.allow_split(k);
        }
        m
    }

    /// Plays from a table of what each swing hits; a swing not in it hits nothing.
    fn table(rows: Vec<SwingTry>) -> impl FnMut(Action) -> Option<SwingTry> {
        move |a: Action| {
            Some(rows.iter().find(|r| r.action == a).cloned().unwrap_or_else(|| SwingTry {
                action: a,
                hit: Vec::new(),
                sides: (a.form == crate::actions::Form::Split).then_some([false, false]),
                health_lost: 0.0,
                frames: 13,
            }))
        }
    }

    #[test]
    fn a_plain_swing_where_a_split_hits_two_is_wrong() {
        let rows = vec![tried("SWORD E", &[3], None), tried("SWORD E SPLIT", &[4, 3], Some([true, true]))];
        let j = judge(Action::parse("SWORD E").unwrap(), &mask(&[ActionKind::Sword]), &[], 2, table(rows)).unwrap();
        assert_eq!(j.why, Why::PlainWhereSplitHitsTwo);
        assert_eq!(j.right, Some(Action::parse("SWORD E SPLIT").unwrap()));
    }

    #[test]
    fn a_plain_swing_no_split_beats_is_right() {
        let rows = vec![tried("SWORD E", &[3], None), tried("SWORD W SPLIT", &[3], Some([true, false]))];
        let j = judge(Action::parse("SWORD E").unwrap(), &mask(&[ActionKind::Sword]), &[], 2, table(rows)).unwrap();
        assert_eq!((j.why, j.right), (Why::PlainBest, None));
        // Two monsters on one side, hit by the plain swing: a split hitting the same two is no better.
        let rows = vec![tried("SWORD E", &[3, 4], None), tried("SWORD E SPLIT", &[3, 4], Some([true, true]))];
        let j = judge(Action::parse("SWORD E").unwrap(), &mask(&[ActionKind::Sword]), &[], 2, table(rows)).unwrap();
        assert_eq!((j.why, j.right), (Why::PlainBest, None));
    }

    /// Version 3: an excluded swing (it would spoil a live bomb) is never the right one, and is not played: the plain
    /// swing whose only better split is excluded is right.
    #[test]
    fn an_excluded_split_is_never_the_right_swing() {
        let rows = vec![tried("SWORD E", &[3], None), tried("SWORD E SPLIT", &[4, 3], Some([true, true]))];
        let split = Action::parse("SWORD E SPLIT").unwrap();
        let mut played = Vec::new();
        let mut play = table(rows);
        let j = judge(Action::parse("SWORD E").unwrap(), &mask(&[ActionKind::Sword]), &[split], 2, |a| {
            played.push(a);
            play(a)
        })
        .unwrap();
        assert_eq!((j.why, j.right), (Why::PlainBest, None));
        assert!(!played.contains(&split), "an excluded swing is not played: {played:?}");
    }

    #[test]
    fn a_split_that_would_be_hit_is_not_right_in_place_of_a_clean_swing() {
        let mut hurt = tried("SWORD E SPLIT", &[4, 3], Some([true, true]));
        hurt.health_lost = 0.5;
        let rows = vec![tried("SWORD E", &[3], None), hurt.clone()];
        let j = judge(Action::parse("SWORD E").unwrap(), &mask(&[ActionKind::Sword]), &[], 2, table(rows)).unwrap();
        assert_eq!((j.why, j.right), (Why::SplitWouldBeHit, None));
        assert!(!j.why.wrong());
        // The taken swing hit too: the split's damage no longer tells them apart.
        let mut taken = tried("SWORD E", &[3], None);
        taken.health_lost = 0.5;
        let j = judge(Action::parse("SWORD E").unwrap(), &mask(&[ActionKind::Sword]), &[], 2, table(vec![taken, hurt]))
            .unwrap();
        assert_eq!(j.why, Why::PlainWhereSplitHitsTwo);
    }

    #[test]
    fn a_one_sided_split_no_plain_swing_matches_stays_right() {
        // Two monsters on its first side, the plain swing that way reaches one (Link turns, the blade's frames
        // differ): the split hit more than any plain swing.
        let rows = vec![tried("SWORD N SPLIT", &[2, 5], Some([true, false])), tried("SWORD S", &[2], None)];
        let j = judge(Action::parse("SWORD N SPLIT").unwrap(), &mask(&[ActionKind::Sword]), &[], 3, table(rows)).unwrap();
        assert_eq!((j.why, j.right), (Why::SplitBest, None));
    }

    #[test]
    fn a_clean_one_sided_split_is_not_traded_for_a_plain_swing_that_is_hit() {
        let hit = |text: &str, slots: &[u8]| {
            let mut t = tried(text, slots, None);
            t.health_lost = 0.5;
            t
        };
        let rows = vec![
            tried("SWORD N SPLIT", &[2], Some([false, true])),
            hit("SWORD N", &[2]),
            hit("SWORD S", &[]),
            hit("SWORD W", &[]),
            hit("SWORD E", &[]),
        ];
        let j = judge(Action::parse("SWORD N SPLIT").unwrap(), &mask(&[ActionKind::Sword]), &[], 3, table(rows)).unwrap();
        assert_eq!((j.why, j.right), (Why::SplitBest, None));
    }

    #[test]
    fn one_monster_in_the_room_needs_no_try() {
        let mut played = 0;
        let j = judge(Action::parse("SWORD E").unwrap(), &mask(&[ActionKind::Sword]), &[], 1, |a| {
            played += 1;
            table(vec![])(a)
        })
        .unwrap();
        assert_eq!((j.why, played), (Why::FewerThanTwo, 1));
    }

    #[test]
    fn a_split_hitting_one_side_goes_to_the_best_plain_swing() {
        let rows = vec![tried("SWORD N SPLIT", &[2], Some([true, false])), tried("SWORD S", &[2], None)];
        let j = judge(Action::parse("SWORD N SPLIT").unwrap(), &mask(&[ActionKind::Sword]), &[], 3, table(rows)).unwrap();
        assert_eq!(j.why, Why::SplitOneSided);
        assert_eq!(j.right, Some(Action::parse("SWORD S").unwrap()));
        // Nothing hit anywhere: the plain swing the split ended toward (its beam's way).
        let j = judge(Action::parse("SWORD N SPLIT").unwrap(), &mask(&[ActionKind::Sword]), &[], 3, table(vec![])).unwrap();
        assert_eq!(j.right, Some(Action::parse("SWORD N").unwrap()));
    }

    #[test]
    fn a_two_sided_split_is_right_and_another_two_sided_split_replaces_a_one_sided_one() {
        let rows = vec![tried("SWORD N SPLIT", &[2, 5], Some([true, true]))];
        let j = judge(Action::parse("SWORD N SPLIT").unwrap(), &mask(&[ActionKind::Sword]), &[], 2, table(rows)).unwrap();
        assert_eq!((j.why, j.right, j.tries.len()), (Why::SplitTwoSided, None, 0));
        let rows = vec![
            tried("SWORD N SPLIT", &[2], Some([false, true])),
            tried("SWORD W SPLIT", &[2, 5], Some([true, true])),
        ];
        let j = judge(Action::parse("SWORD N SPLIT").unwrap(), &mask(&[ActionKind::Sword]), &[], 2, table(rows)).unwrap();
        assert_eq!((j.why, j.right), (Why::SplitWhereAnotherHitsTwo, Some(Action::parse("SWORD W SPLIT").unwrap())));
    }

    #[test]
    fn a_sword_swing_is_held_against_the_beams_split_with_the_beam_ready() {
        let rows = vec![tried("SWORD W", &[1], None), tried("BEAMS E SPLIT", &[1, 6], Some([true, true]))];
        let m = mask(&[ActionKind::Sword, ActionKind::Beams]);
        let j = judge(Action::parse("SWORD W").unwrap(), &m, &[], 2, table(rows)).unwrap();
        assert_eq!(j.right, Some(Action::parse("BEAMS E SPLIT").unwrap()));
        // A BEAMS swing is held against BEAMS splits only.
        let rows = vec![tried("BEAMS W", &[1], None), tried("SWORD E SPLIT", &[1, 6], Some([true, true]))];
        let j = judge(Action::parse("BEAMS W").unwrap(), &m, &[], 2, table(rows)).unwrap();
        assert_eq!((j.why, j.right), (Why::PlainBest, None));
    }

    #[test]
    fn ties_go_to_the_taken_kind_then_its_direction() {
        let rows = vec![
            tried("SWORD E", &[], None),
            tried("SWORD W SPLIT", &[1, 2], Some([true, true])),
            tried("SWORD E SPLIT", &[1, 2], Some([true, true])),
            tried("BEAMS E SPLIT", &[1, 2], Some([true, true])),
        ];
        let m = mask(&[ActionKind::Sword, ActionKind::Beams]);
        let j = judge(Action::parse("SWORD E").unwrap(), &m, &[], 2, table(rows)).unwrap();
        assert_eq!(j.right, Some(Action::parse("SWORD E SPLIT").unwrap()));
    }

    #[test]
    fn only_swings_are_judged() {
        assert!(judge(Action::parse("MOVE N 16").unwrap(), &mask(&[ActionKind::Sword]), &[], 2, table(vec![])).is_none());
    }
}
