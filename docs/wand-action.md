# The magic wand in the swing (the 100% network)

A 100% network can swing with the wand on B's button: A and B pressed on one frame. Any% knows nothing of it. What such a
swing does, and what it is paid, is [wand-swing-study.md](wand-swing-study.md); this page is the action, what the network
sees of it, and how a network that never had it gets it. The owner's order is in [decisions.md](decisions.md) (Dec 22-25).

## 1. The forms

`items: {wand: true}` in a task turns it on. SWORD's and BEAMS' third head then has four forms (`zelda::actions::FORMS`):

| Slot | Form | Buttons |
|---|---|---|
| 0, 1 | plain, SPLIT | the sword's own, unchanged |
| 2, 3 | WAND, WAND-SPLIT | A and B on one frame; the split then turns by the blade's hit, never the wind-up's |

- They sit on both kinds, because the mask offers one of the two a direction (BEAMS where the beam would fly).
- **While a Bubble's touch blocks the sword the game ignores A,** so the same press swings the wand alone, and the split
  turns by the rod's hit. The swing's row then offers the wand's forms without the plain ones.
- With another item on B the executor opens the item screen first, as for every B item.

What is offered in every state (`zelda::wand::refusal`; each refusal has a name):

| State | WAND | Plain swing |
|---|---|---|
| Rod not held | off, `no-rod` | on |
| Rod held, not on B | on, the item screen first; off if it can't open, `menu` | on |
| An arrow in the rod's slot | off, `slot` | on |
| B dropped at a wall or doorway where A is not | off for the kind if any of its directions fails, `press` | on |
| Sword blocked | **on, and alone** | off |
| Nothing in the room the rod, the shot or the fire can hurt | off, `useless` | on |
| A beam or shot out, a fire in a slot, a live bomb | on | on |

WAND-SPLIT is on wherever WAND and the split's own rules (`zelda::split::refusal`) both allow it.

`crates/zelda/tests/wand_action.rs` plays every form offered, and every one left out, from states in every room the repo
has one of: each offered form makes its swing, each refusal is borne out by the game, and the mask without the wand's forms
is the one any% has. With the sword blocked, A and B play what B alone plays, every byte of memory on every frame.

## 2. Any% carries none of it

| What | Any% | 100% |
|---|---|---|
| Switch | absent | `items: {wand: true}`, which needs `reward.swing_damage` (the 100% tasks: from the rod on, `swing_damage_with_rod`) |
| Network | 11 kinds, 4 slots, 17 keys | the same, two more keys, one small head |
| Schemas written | action 5, observation 14 | action 6, observation 15 |
| Replays, checkpoints, demonstrations | as before | name the four forms |

A network of one kind is refused in the other's tasks, both ways: by the pool itself, slot by slot (`EnvPool.rollout`, `play`),
and before a job starts by `registry.wand_problem`. Demonstrations and rehearsal caches of the 100% route are refused to an
any% network. A teacher shared by the two routes may label the doors before the rod; a row with the rod in hand is refused
(`lab.collect.Teachers.label`), since the teacher's odds would teach the student never to use the wand.

## 3. What the network sees

`link` has always held `rod` and `book` (and `sword_blocked`), and each monster's row its health, flash and what it is
immune to. A 100% task's observation has two more keys (`env::wand_obs`):

| Key | Columns |
|---|---|
| `wand` (35) | `wand_usable`, `wand_on_b`, `fire_ready` (the book held and a fire slot free: a shot that ends now lights one) |
| | the shot in flight: `live`, `magic` (else a beam), `dx`, `dy`, `N S W E` |
| | two fires: `live`, `dx`, `dy`, `frames` left |
| | the shot a swing each way would send: `meets`, `hurts`, `frames`, `reach` (where it ends, so where its fire would stand) |
| `entity_wand` (9 a monster) | `windup_N S W E`, `blade_N S W E` (a swing that way touches it so), `in_fire` |

`wand_usable` says the buttons make a swing with the wand now (held, on B or a trip away, its slot free), not whether the mask
offers one. `history` shows a swing with the wand as the sword's own, plain or split: its columns 2 and 3 have only ever meant
a length.

It is arithmetic on what is on the screen: nothing is played ahead, no random byte is read, a monster that isn't drawn has
no columns. The forecasts carry each monster straight on; one that turns makes them wrong, as it does the beam's. A monster
the swing itself hits is carried to where the blow pushes it (64 pixels or the next wall): it flashes for 32 frames, and the
shot, following the same way, often catches it as the flash ends.
`crates/env/tests/wand_obs.rs` holds each column against what the game then does, and `crates/zelda/tests/wand_damage.rs` how far
a blow pushes each type of monster, on the overworld and in a cellar too, and where the shot then ends.

## 4. How a network gets it

**The wand's head** (`nets.hitnet`, the token group `wand`). Slots 2 and 3 of the third head were never trained in any
network: offered as they are, four of any%'s gave them anywhere from 0.1% to 88% of the odds. So a network with the group has
one more small layer: slot 2 is slot 0 plus a learned number, slot 3 is slot 1 plus the same. With the wand's forms masked the
network computes exactly what its parent does.

It starts so that the wand is `wand_share` of the swings the network **plays**, a setting (`--arch-config`, default 0.1; the
repair's `--wand`). The act rule squares the odds, so that is 25% of the swings **sampled** in training; started at 10%
sampled, the wand would be 1.2% of the swings played (docs/rust-actor.md "A new form under the act rule"). It has a cost: with
the rod in hand and nothing trained yet, a swing weighs 0.625 of what it did against a walk or a wait, played by the rule.

**What its parent never saw.** A 100% network starts from an any% one, which never held the rod. The weights behind such an
input are still their random draw, and lighting it pushes the network at random. `triforce.repair` finds them, and every 100%
training starts with them neutralised (docs/lab.md "What the parent never saw"). On 2.0.6.0's network and the 100% route's
tasks it finds eight items (blue candle, rod, book, red ring, magic key, bracelet, letter, magic boomerang), the codes of 74
rooms and of 13 monsters and items. They changed its best action at 15% of the 354 doors. At 268 of any%'s 269 doors it plays the same
to the bit; the other is 4:0x20, on any%'s own route, which no row 2.0.6.0's network learned from ever showed.

**The first games of the route** are played before anything trained for it, by an any% network made into a 100% one:

    python -m triforce.repair ANY_PERCENT_RUN --plays hundred --wand 0.1 --out FILE

## 5. Open: how the network learns what the item screen costs

A swing with another item on B opens the item screen and puts the wand there: 124-129 frames. No reward term prices them, and
menu frames are not discounted, so nothing tells a 100% teacher that fetching the wand takes two seconds of the run. Three
ways, none built:

| Way | What it does | Against it |
|---|---|---|
| **Discount the item screen's frames like any others** | every later reward shrinks by the time spent; no new number | it changes what every B item is worth, so it is for 100% alone, and from a teacher's first update |
| A price per trip, in the reward | direct, and easy to read in a log | a number to choose, and a large one turns down damage the owner wants dealt |
| Nothing | what is decided today | the network fetches the wand for one unit more |

**Proposed: the first, behind a setting of the 100% tasks.** Time is what the route is scored on, and the discount is where
every other frame already counts. The swing's pay itself stays as it is: more damage always pays more because nothing but
damage is in it. **Its size:** at 0.99 every 8 frames a trip takes 15% off everything still to come in the room. With a reward
of 1.0 still to come that is 0.15, about 2.4 units of the swing's pay, so the wand is fetched for three units more, not for
one. The env's walking potential counts frames by the same rule (`env::critic`, `PBRS_FRAMES_PER_DISCOUNT`), so both change
together. **To settle it:** the same teacher trained both ways, compared on frames a room and item screens opened. The owner
decides.
