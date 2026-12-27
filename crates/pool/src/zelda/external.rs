//! Acting with networks that run outside the pool (docs/lab.md): an experimental torch module served from Python
//! acts in the same evaluations, chains and training rollouts as the Rust networks, without a Rust port.
//!
//! A worker that decides for an external network packs its env's observation into its own [`Seat`], joins the
//! [`ExternalQueue`]'s line and waits at the seat; a server (Python's `triforce.nets.serve`) takes the rows waiting for
//! one network as one block of bytes ([`ObsLayout::packed_len`] a row), runs the network on them and answers with each
//! row's head logits ([`policy::logits::Heads`]' layout), value and hit logits. The worker then picks the action itself
//! with [`policy::logits::Heads::act`]: the act modes, the keyed noise and the reported log-probs and entropies are the
//! Rust actor's, given the logits. [`HybridActor`] mixes the two kinds of networks by policy index (a chain may play an
//! experimental network for some families and today's for the rest).
//!
//! The server is one thread that every env waits for, so whatever can be done for one row alone is done by that row's
//! worker, at its seat and outside the line's lock: packing the observation, the hit head's probabilities, the action.
//!
//! Each actor scratch (one per env in plays and rollouts) has a seat of its own number, its slot: the server sees it
//! with every request, so a recurrent network keeps its state per slot (and starts it over at a job's step 0).

use super::ZeldaAction;
use super::actor::{ActorScratch, PolicyActor};
use crate::layout::{ObsData, ObsLayout};
use crate::rollout::{Actor, Decision, Refused, Situation};
use policy::act::Foresight;
use policy::logits::{Heads, LogitScratch};
use policy::{ActMode, Choose};
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

/// What the server learns about a pending row besides its observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    /// The asking scratch's slot (one per env).
    pub slot: usize,
    /// Which of the server's networks.
    pub model: usize,
    /// The episode's job key and the decision step (keyed randomness; a recurrent state starts over at step 0).
    pub job: i64,
    pub step: i64,
    /// A bootstrap value only (a truncated episode's last observation): no decision, a recurrent state must not
    /// advance.
    pub bootstrap: bool,
}

/// One env's place at the server: its packed observation on the way there, the answer on the way back.
struct Seat {
    slot: usize,
    state: Mutex<SeatState>,
    answered: Condvar,
}

struct SeatState {
    obs: Vec<u8>,
    /// The logits, the value and, when the network has a hit head (`hit`), its logits per joint action.
    answer: Vec<f32>,
    hit: bool,
    ready: bool,
    closed: bool,
}

/// The rows waiting for the server, in the order they came.
struct Line {
    pending: Vec<(Request, Arc<Seat>)>,
    /// The server waits for the first of them.
    waiting: bool,
    closed: Option<String>,
}

/// The rows of one [`ExternalQueue::take`]: whose they are, and where their answers go ([`ExternalQueue::answer`]).
pub struct Taken(Vec<(Request, Arc<Seat>)>);

impl Taken {
    pub fn requests(&self) -> impl ExactSizeIterator<Item = &Request> {
        self.0.iter().map(|(request, _)| request)
    }
}

/// The rendezvous between the pool's workers and the server of the external networks.
pub struct ExternalQueue {
    heads: Heads,
    layout: ObsLayout,
    line: Mutex<Line>,
    arrived: Condvar,
    /// Every slot's seat, gone when its scratch is (a rollout makes new scratches).
    seats: Mutex<Vec<Weak<Seat>>>,
    /// Live leases per served network ([`ModelLease`]): the server frees a network none holds.
    leases: Mutex<HashMap<usize, usize>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// A hold on the server's network `model`: each `ExternalPolicy` takes one and every actor built from it shares
/// it, so the network stays served while anything can still ask for it. The last one dropped forgets the model
/// ([`ExternalQueue::leases`] 0), and the server may free its network and reuse the index.
pub struct ModelLease {
    queue: Arc<ExternalQueue>,
    model: usize,
}

impl ModelLease {
    pub fn model(&self) -> usize {
        self.model
    }
}

impl Drop for ModelLease {
    fn drop(&mut self) {
        let mut leases = lock(&self.queue.leases);
        if let Some(count) = leases.get_mut(&self.model) {
            *count -= 1;
            if *count == 0 {
                leases.remove(&self.model);
            }
        }
    }
}

impl ExternalQueue {
    pub fn new(layout: &ObsLayout, heads: Heads) -> ExternalQueue {
        ExternalQueue {
            heads,
            layout: layout.clone(),
            line: Mutex::new(Line {
                pending: Vec::new(),
                waiting: false,
                closed: None,
            }),
            arrived: Condvar::new(),
            seats: Mutex::new(Vec::new()),
            leases: Mutex::new(HashMap::new()),
        }
    }

    /// A new hold on network `model` (the queue counts it until it drops).
    pub fn lease(self: &Arc<Self>, model: usize) -> Arc<ModelLease> {
        *lock(&self.leases).entry(model).or_insert(0) += 1;
        Arc::new(ModelLease {
            queue: self.clone(),
            model,
        })
    }

    /// How many leases on network `model` are alive (0: no policy or actor can ask for it any more).
    pub fn leases(&self, model: usize) -> usize {
        lock(&self.leases).get(&model).copied().unwrap_or(0)
    }

    pub fn heads(&self) -> Heads {
        self.heads
    }

    pub fn layout(&self) -> &ObsLayout {
        &self.layout
    }

    /// Values an answered row has: the logits, the value and, `hits`, the hit head's logits per joint action.
    pub fn answer_len(&self, hits: bool) -> usize {
        self.heads.size() + 1 + if hits { self.heads.joint_size() } else { 0 }
    }

    /// A new slot's seat (each actor scratch takes one).
    fn seat(&self) -> Arc<Seat> {
        let mut seats = lock(&self.seats);
        let seat = Arc::new(Seat {
            slot: seats.len(),
            state: Mutex::new(SeatState {
                obs: vec![0; self.layout.packed_len()],
                answer: vec![0.0; self.answer_len(true)],
                hit: false,
                ready: false,
                closed: false,
            }),
            answered: Condvar::new(),
        });
        seats.push(Arc::downgrade(&seat));
        seat
    }

    /// Worker side: posts `obs` for `request` (of `seat`'s slot) and waits for the answer: the logits into `logits`,
    /// the hit head's P(Link is hit) per joint action into `danger` (left as it is without one); returned: the value
    /// and whether the network has a hit head. An error once the queue is closed.
    fn ask(
        &self,
        seat: &Arc<Seat>,
        request: Request,
        obs: &ObsData,
        logits: &mut [f32],
        danger: &mut [f32],
    ) -> Result<(f32, bool), String> {
        {
            let mut at = lock(&seat.state);
            obs.pack(&mut at.obs);
            at.ready = false;
        }
        let mut line = lock(&self.line);
        if let Some(why) = &line.closed {
            return Err(why.clone());
        }
        line.pending.push((request, seat.clone()));
        let wake = line.waiting;
        drop(line);
        if wake {
            self.arrived.notify_one();
        }
        let mut at = lock(&seat.state);
        while !at.ready {
            if at.closed {
                drop(at);
                return Err(lock(&self.line).closed.clone().unwrap_or_default());
            }
            at = seat.answered.wait(at).unwrap_or_else(|e| e.into_inner());
        }
        let (head, rest) = at.answer.split_at(logits.len());
        logits.copy_from_slice(head);
        if at.hit {
            for (p, x) in danger.iter_mut().zip(&rest[1..]) {
                *p = 1.0 / (1.0 + (-*x).exp());
            }
        }
        Ok((rest[0], at.hit))
    }

    /// Server side: waits up to `timeout` for a request and takes those pending for the network the first in line asked
    /// for, in their order and as many as fit: row `i`'s packed observation at `rows[i * packed_len..]`. None when none
    /// came (or the queue is closed).
    pub fn take(&self, timeout: Duration, rows: &mut [u8]) -> Option<Taken> {
        let (size, deadline) = (self.layout.packed_len(), Instant::now() + timeout);
        let mut line = lock(&self.line);
        while line.pending.is_empty() && line.closed.is_none() {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            line.waiting = true;
            line = self.arrived.wait_timeout(line, left).unwrap_or_else(|e| e.into_inner()).0;
            line.waiting = false;
        }
        if line.closed.is_some() {
            return None;
        }
        let (model, room) = (line.pending.first()?.0.model, rows.len() / size);
        let taken: Vec<_> = if line.pending.len() <= room && line.pending.iter().all(|(r, _)| r.model == model) {
            std::mem::take(&mut line.pending)
        } else {
            let mut left = room;
            line.pending
                .extract_if(.., |(r, _)| {
                    let ours = r.model == model && left > 0;
                    left -= usize::from(ours);
                    ours
                })
                .collect()
        };
        drop(line);
        for ((_, seat), row) in taken.iter().zip(rows.chunks_exact_mut(size)) {
            row.copy_from_slice(&lock(&seat.state).obs);
        }
        Some(Taken(taken))
    }

    /// Server side: the answers to `taken`, row by row in its order, `width` ([`ExternalQueue::answer_len`]) values
    /// each: the logits, the value and, for the wider rows, the hit head's logits (the first NaN: that network has
    /// none).
    pub fn answer(&self, taken: Taken, answers: &[f32], width: usize) -> Result<(), String> {
        let short = self.answer_len(false);
        if (width != short && width != self.answer_len(true)) || answers.len() < taken.0.len() * width {
            return Err(format!(
                "{} rows need answers of {short} or {} values each, got {} values in rows of {width}",
                taken.0.len(),
                self.answer_len(true),
                answers.len()
            ));
        }
        for ((_, seat), row) in taken.0.into_iter().zip(answers.chunks_exact(width)) {
            let mut at = lock(&seat.state);
            at.answer[..width].copy_from_slice(row);
            at.hit = width > short && !row[short].is_nan();
            at.ready = true;
            drop(at);
            seat.answered.notify_one();
        }
        Ok(())
    }

    /// Fails every waiting and later request with `why` (the server stopped or failed).
    pub fn close(&self, why: String) {
        // The line first: whoever joins it after this is refused there, whoever joined before has a seat found below.
        lock(&self.line).closed.get_or_insert(why);
        self.arrived.notify_all();
        for seat in lock(&self.seats).iter().filter_map(Weak::upgrade) {
            lock(&seat.state).closed = true;
            seat.answered.notify_one();
        }
    }

    pub fn is_closed(&self) -> bool {
        lock(&self.line).closed.is_some()
    }
}

/// Which network acts for a policy index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Net {
    /// The Rust network at this index of the actor's [`PolicyActor`].
    Native(usize),
    /// The server's network `model`.
    External(usize),
}

/// The pool's actor when some policy is external: native policies act as [`PolicyActor`] does, external ones
/// through the [`ExternalQueue`], with every foresight (the planner's and the teachers' aids). Recorded plays are scored
/// by the native networks only (`EnvPool.replay` refuses external ones).
pub struct HybridActor {
    native: PolicyActor,
    queue: Arc<ExternalQueue>,
    nets: Vec<Net>,
    modes: Vec<ActMode>,
    mask: usize,
    /// The served networks' leases, held while the actor lives (its pool can ask for them till then).
    _leases: Vec<Arc<ModelLease>>,
}

pub struct HybridScratch {
    native: ActorScratch,
    seat: Arc<Seat>,
    logits: Vec<f32>,
    acting: LogitScratch,
    /// A served decision's ranked alternatives ([`Heads::ranked`]).
    ranked: Vec<([usize; 3], f32, f32)>,
    /// The last decision was a served network's: what it reported, its distribution (when kept) and its hit head's
    /// danger.
    external: bool,
    decision: Decision,
    dist: Vec<f32>,
    danger: Vec<f32>,
    hit: bool,
}

impl HybridActor {
    /// `nets[p]` acts for policy `p` by `modes[p]`; `native` holds the Rust networks the `Net::Native` entries
    /// index (built with their modes); `leases` hold the external ones served while the actor lives.
    pub fn new(
        native: PolicyActor,
        queue: Arc<ExternalQueue>,
        nets: Vec<Net>,
        modes: Vec<ActMode>,
        leases: Vec<Arc<ModelLease>>,
    ) -> Result<HybridActor, String> {
        if modes.len() != nets.len() {
            return Err(format!("{} act modes for {} policies", modes.len(), nets.len()));
        }
        let mask = queue
            .layout()
            .key("action_mask")
            .ok_or_else(|| "the pool's observations have no 'action_mask'".to_owned())?;
        Ok(HybridActor {
            native,
            queue,
            nets,
            modes,
            mask,
            _leases: leases,
        })
    }

    fn net(&self, policy: i64) -> Result<(usize, Net), String> {
        usize::try_from(policy)
            .ok()
            .and_then(|p| self.nets.get(p).map(|&n| (p, n)))
            .ok_or_else(|| format!("no policy {policy} (the actor has {})", self.nets.len()))
    }
}

impl Actor<ZeldaAction> for HybridActor {
    type Scratch = HybridScratch;

    fn scratch(&self) -> HybridScratch {
        HybridScratch {
            native: self.native.scratch(),
            seat: self.queue.seat(),
            logits: vec![0.0; self.queue.heads().size()],
            acting: self.queue.heads().scratch(),
            ranked: Vec::new(),
            external: false,
            decision: Decision::default(),
            dist: vec![0.0; if self.native.keeps_distributions() { self.queue.heads().size() } else { 0 }],
            danger: vec![0.0; self.queue.heads().joint_size()],
            hit: false,
        }
    }

    fn act(
        &self,
        obs: &ObsData,
        policy: i64,
        job: i64,
        step: i64,
        situation: Situation,
        s: &mut HybridScratch,
    ) -> Result<(ZeldaAction, Decision), String> {
        match self.net(policy)? {
            (_, Net::Native(i)) => {
                s.external = false;
                self.native.act(obs, i as i64, job, step, situation, &mut s.native)
            }
            (p, Net::External(model)) => {
                let request = Request {
                    slot: s.seat.slot,
                    model,
                    job,
                    step,
                    bootstrap: false,
                };
                let (value, hit) = self.queue.ask(&s.seat, request, obs, &mut s.logits, &mut s.danger)?;
                (s.external, s.hit) = (true, hit);
                let choose: Choose = self.modes[p].choose(situation.stall, situation.health);
                let heads = self.queue.heads();
                let mask = obs.bool(self.mask);
                let (out, acting) = heads
                    .act(&s.logits, value, mask, choose, job, step, None, &mut s.acting)
                    .map_err(|e| e.0)?;
                if !s.dist.is_empty() {
                    heads.distribution(&s.logits, mask, &mut s.dist);
                }
                let [k, d, u] = out.action;
                let (draw, low) = self.modes[p].draw(situation.stall, situation.health);
                s.decision = Decision {
                    log_prob: out.log_prob,
                    entropy: out.entropy,
                    value: out.value,
                    act_log_prob: acting.log_prob,
                    act_entropy: acting.entropy,
                    foresee: None,
                    draw,
                    low,
                };
                Ok(([k as i64, d as i64, u as i64], s.decision))
            }
        }
    }

    fn value(&self, obs: &ObsData, policy: i64, s: &mut HybridScratch) -> Result<f32, String> {
        match self.net(policy)? {
            (_, Net::Native(i)) => self.native.value(obs, i as i64, &mut s.native),
            (_, Net::External(model)) => {
                let request = Request {
                    slot: s.seat.slot,
                    model,
                    job: -1,
                    step: -1,
                    bootstrap: true,
                };
                self.queue.ask(&s.seat, request, obs, &mut s.logits, &mut s.danger).map(|(value, _)| value)
            }
        }
    }

    fn distribution<'a>(&self, s: &'a HybridScratch) -> Option<&'a [f32]> {
        match s.external {
            true => (!s.dist.is_empty()).then_some(&s.dist[..]),
            false => self.native.distribution(&s.native),
        }
    }

    fn danger<'a>(&self, s: &'a HybridScratch) -> Option<&'a [f32]> {
        (s.external && s.hit).then_some(&s.danger[..])
    }

    fn foresight(&self, policy: i64, situation: Situation) -> Option<Foresight> {
        match self.net(policy) {
            Ok((_, Net::Native(i))) => self.native.foresight(i as i64, situation),
            Ok((p, Net::External(_))) => self.modes[p].foresight(situation.health),
            Err(_) => None,
        }
    }

    /// The act mode's `+spoil` (a teacher aid and a test tool, never the full model's: `docs/spoil-aid.md`), for a
    /// served network as for a Rust one.
    fn spoil_aid(&self, policy: i64) -> bool {
        self.net(policy).is_ok_and(|(p, _)| self.modes[p].spoil)
    }

    /// The policy's probabilities of `actions` (the spoil aid's order of its candidates): a served network's from the
    /// joint log-probs its decision left in the scratch.
    fn probabilities(
        &self,
        obs: &ObsData,
        policy: i64,
        s: &mut HybridScratch,
        actions: &[ZeldaAction],
        out: &mut Vec<f32>,
    ) -> Result<bool, String> {
        match self.net(policy)? {
            (_, Net::Native(i)) => self.native.probabilities(obs, i as i64, &mut s.native, actions, out),
            (_, Net::External(_)) => {
                let heads = self.queue.heads();
                for action in actions {
                    let head = match action.map(usize::try_from) {
                        [Ok(k), Ok(d), Ok(u)] => [k, d, u],
                        _ => return Err(format!("bad action {action:?}")),
                    };
                    out.push(heads.last_log_prob(&s.acting, head).exp());
                }
                Ok(true)
            }
        }
    }

    fn legal(
        &self,
        obs: &ObsData,
        policy: i64,
        s: &mut HybridScratch,
        out: &mut Vec<(ZeldaAction, f32)>,
    ) -> Result<bool, String> {
        match self.net(policy)? {
            (_, Net::Native(i)) => self.native.legal(obs, i as i64, &mut s.native, out),
            (_, Net::External(_)) => {
                let legal = self.queue.heads().last_legal(&s.acting);
                out.extend(legal.map(|(action, lp)| (action.map(|v| v as i64), lp.exp())));
                Ok(true)
            }
        }
    }

    fn alternatives(
        &self,
        obs: &ObsData,
        policy: i64,
        job: i64,
        step: i64,
        situation: Situation,
        first: &ZeldaAction,
        k: usize,
        s: &mut HybridScratch,
        out: &mut Vec<(ZeldaAction, Decision)>,
    ) -> Result<Option<Refused>, String> {
        match self.net(policy)? {
            (_, Net::Native(i)) => {
                self.native
                    .alternatives(obs, i as i64, job, step, situation, first, k, &mut s.native, out)
            }
            (p, Net::External(_)) => {
                // The logits of this decision are still in the scratch (`act` just ran on them).
                let choose = self.modes[p].choose(situation.stall, situation.health);
                let bad = || format!("bad first action {first:?}");
                let head = |i: i64| usize::try_from(i).map_err(|_| bad());
                let first = [head(first[0])?, head(first[1])?, head(first[2])?];
                s.ranked.clear();
                self.queue.heads().ranked(choose, job, step, first, k.saturating_sub(1), &mut s.acting, &mut s.ranked);
                // The state's part of the decision (value, entropies) is every alternative's.
                out.extend(s.ranked.drain(..).map(|([a, b, c], log_prob, act_log_prob)| {
                    ([a as i64, b as i64, c as i64], Decision { log_prob, act_log_prob, ..s.decision })
                }));
                let (index, log_prob, rank) = self.queue.heads().last_rank(&s.acting, first);
                Ok(Some(Refused { index: index as u16, log_prob, rank: rank as u16 }))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{Dtype, KeySpec};

    /// What asker `slot` posts in its `round`, and what the test's server makes of it: every number of the answer
    /// names the row it was made from.
    fn token(slot: usize, round: usize) -> f32 {
        (slot * 100 + round) as f32
    }

    fn logit(token: f32, i: usize) -> f32 {
        token * 1000.0 + i as f32
    }

    fn hit_logit(token: f32, j: usize) -> f32 {
        ((token as usize * 31 + j * 7) % 1000) as f32 / 50.0 - 10.0
    }

    /// Twelve envs ask at once, each by turns a network with a hit head and one without, every third time for a value
    /// alone; the server takes one network's rows at a time, five at most. Each env gets its own row back: the
    /// logits, the value and, only from a network with a head, the head's probabilities, the sigmoid of its own row's
    /// logits bit for bit (without one `danger` stays what the last answer with one made it).
    #[test]
    fn every_asker_gets_its_own_rows_answer() {
        const ASKERS: usize = 12;
        const ROUNDS: usize = 40;
        let heads = Heads { kinds: 3, directions: 2, durations: 4 };
        let (size, joint) = (heads.size(), heads.joint_size());
        let layout = Arc::new(ObsLayout::new(vec![KeySpec::new("token", &[1], Dtype::F32)]));
        let queue = ExternalQueue::new(&layout, heads);
        let seats: Vec<_> = (0..ASKERS).map(|_| queue.seat()).collect();
        assert!(seats.iter().enumerate().all(|(i, seat)| seat.slot == i));
        std::thread::scope(|scope| {
            let askers: Vec<_> = seats
                .iter()
                .map(|seat| {
                    let (queue, layout) = (&queue, layout.clone());
                    scope.spawn(move || {
                        let slot = seat.slot;
                        let mut obs = ObsData::new(layout);
                        let (mut logits, mut danger) = (vec![0.0; size], vec![-1.0f32; joint]);
                        let mut want = danger.clone();
                        for round in 0..ROUNDS {
                            let own = token(slot, round);
                            obs.row().f32(0)[0] = own;
                            let (model, bootstrap) = ((slot + round) % 2, round % 3 == 2);
                            let request = Request { slot, model, job: 0, step: round as i64, bootstrap };
                            let (value, hit) = queue.ask(seat, request, &obs, &mut logits, &mut danger).unwrap();
                            assert_eq!((value, hit), (-own, model == 1), "slot {slot} round {round}");
                            if hit {
                                want = (0..joint).map(|j| 1.0 / (1.0 + (-hit_logit(own, j)).exp())).collect();
                            }
                            for (i, &l) in logits.iter().enumerate() {
                                assert_eq!(l, logit(own, i), "slot {slot} round {round} logit {i}");
                            }
                            for (j, (p, want)) in danger.iter().zip(&want).enumerate() {
                                assert_eq!(p.to_bits(), want.to_bits(), "slot {slot} round {round} action {j}");
                            }
                        }
                    })
                })
                .collect();
            let (row, mut answered) = (layout.packed_len(), 0);
            let mut rows = vec![0; 5 * row];
            while answered < ASKERS * ROUNDS {
                let taken = queue.take(Duration::from_secs(5), &mut rows);
                let Some(taken) = taken else { break };
                let model = taken.requests().next().unwrap().model;
                assert!(taken.requests().len() <= 5 && taken.requests().all(|r| r.model == model));
                let mut answers = Vec::new();
                for row in rows.chunks_exact(row).take(taken.requests().len()) {
                    let t = f32::from_ne_bytes(row[..4].try_into().unwrap());
                    answers.extend((0..size).map(|i| logit(t, i)));
                    answers.push(-t);
                    answers.extend((0..joint).map(|j| if model == 1 { hit_logit(t, j) } else { f32::NAN }));
                }
                answered += taken.requests().len();
                queue.answer(taken, &answers, queue.answer_len(true)).unwrap();
            }
            if answered < ASKERS * ROUNDS {
                // An asker failed and asks no more: the others end too, and its panic is the test's. (Only then: a
                // closed queue answers an env that has not picked up its reply yet with the reason instead.)
                queue.close("an asker failed".to_owned());
            }
            for asker in askers {
                asker.join().unwrap();
            }
        });
    }
}
