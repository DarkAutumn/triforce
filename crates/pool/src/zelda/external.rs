//! Acting with networks that run outside the pool (docs/lab.md): an experimental torch module served from Python
//! acts in the same evaluations, chains and training rollouts as the Rust networks, without a Rust port.
//!
//! A worker that decides for an external network posts its env's observation to an [`ExternalQueue`] and waits; a
//! server (Python's `triforce.nets.serve`) takes every pending observation at once, runs the network on the batch
//! and answers with each row's head logits ([`policy::logits::Heads`]' layout) and value. The worker then picks the
//! action itself with [`policy::logits::Heads::act`]: the act modes, the keyed noise and the reported log-probs and
//! entropies are the Rust actor's, given the logits. [`HybridActor`] mixes the two kinds of networks by policy
//! index (a chain may play an experimental network for some families and today's for the rest).
//!
//! Each actor scratch (one per env in plays and rollouts) gets a slot: the server sees it with every request, so a
//! recurrent network keeps its state per slot (and starts it over at a job's step 0).

use super::ZeldaAction;
use super::actor::{ActorScratch, PolicyActor};
use crate::layout::{ObsColumns, ObsData, ObsLayout};
use crate::rollout::{Actor, Decision, Refused, Situation};
use policy::act::Foresight;
use policy::logits::{Heads, LogitScratch};
use policy::{ActMode, Choose};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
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

#[derive(Default)]
struct Reply {
    ready: bool,
    logits: Vec<f32>,
    value: f32,
    /// The hit head's logits per joint action, when the network has one (`hit` false: none, and these are stale).
    hits: Vec<f32>,
    hit: bool,
}

struct QueueState {
    obs: ObsColumns,
    requests: Vec<Request>,
    replies: Vec<Reply>,
    closed: Option<String>,
}

/// The rendezvous between the pool's workers and the server of the external networks.
pub struct ExternalQueue {
    heads: Heads,
    layout: ObsLayout,
    state: Mutex<QueueState>,
    arrived: Condvar,
    answered: Condvar,
    slots: AtomicUsize,
    /// Live leases per served network ([`ModelLease`]): the server frees a network none holds.
    leases: Mutex<HashMap<usize, usize>>,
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
        let mut leases = self.queue.leases.lock().unwrap_or_else(|e| e.into_inner());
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
            state: Mutex::new(QueueState {
                obs: ObsColumns::new(layout, 0),
                requests: Vec::new(),
                replies: Vec::new(),
                closed: None,
            }),
            arrived: Condvar::new(),
            answered: Condvar::new(),
            slots: AtomicUsize::new(0),
            leases: Mutex::new(HashMap::new()),
        }
    }

    /// A new hold on network `model` (the queue counts it until it drops).
    pub fn lease(self: &Arc<Self>, model: usize) -> Arc<ModelLease> {
        *self.leases.lock().unwrap_or_else(|e| e.into_inner()).entry(model).or_insert(0) += 1;
        Arc::new(ModelLease {
            queue: self.clone(),
            model,
        })
    }

    /// How many leases on network `model` are alive (0: no policy or actor can ask for it any more).
    pub fn leases(&self, model: usize) -> usize {
        self.leases.lock().unwrap_or_else(|e| e.into_inner()).get(&model).copied().unwrap_or(0)
    }

    pub fn heads(&self) -> Heads {
        self.heads
    }

    pub fn layout(&self) -> &ObsLayout {
        &self.layout
    }

    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A new slot (each actor scratch takes one).
    fn slot(&self) -> usize {
        let slot = self.slots.fetch_add(1, Ordering::SeqCst);
        let mut st = self.lock();
        if st.replies.len() <= slot {
            st.replies.resize_with(slot + 1, Reply::default);
        }
        st.replies[slot].logits = vec![0.0; self.heads.size()];
        st.replies[slot].hits = vec![0.0; self.heads.joint_size()];
        slot
    }

    /// Worker side: posts `obs` for `request` and waits for the answer: the logits into `logits`, the hit head's
    /// P(Link is hit) per joint action into `danger` (left as it is without one); returned: the value and whether
    /// the network has a hit head. The probabilities are worked out here, after the lock is given back: the server
    /// is one thread that every env waits for. An error once the queue is closed.
    fn ask(&self, request: Request, obs: &ObsData, logits: &mut [f32], danger: &mut [f32]) -> Result<(f32, bool), String> {
        let mut st = self.lock();
        if let Some(why) = &st.closed {
            return Err(why.clone());
        }
        st.obs.push(obs);
        st.requests.push(request);
        st.replies[request.slot].ready = false;
        self.arrived.notify_all();
        loop {
            if let Some(why) = &st.closed {
                return Err(why.clone());
            }
            let reply = &mut st.replies[request.slot];
            if reply.ready {
                reply.ready = false;
                logits.copy_from_slice(&reply.logits);
                let (value, hit) = (reply.value, reply.hit);
                if hit {
                    danger.copy_from_slice(&reply.hits);
                }
                drop(st);
                if hit {
                    danger.iter_mut().for_each(|p| *p = 1.0 / (1.0 + (-*p).exp()));
                }
                return Ok((value, hit));
            }
            st = self.answered.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Server side: waits up to `timeout` for a request, then up to `gather` more while fewer than `target` are
    /// pending, and takes every pending one: their observations into `obs` and descriptions into `requests` (both
    /// replaced). False when none came (or the queue is closed).
    pub fn take(
        &self,
        timeout: Duration,
        gather: Duration,
        target: usize,
        obs: &mut ObsColumns,
        requests: &mut Vec<Request>,
    ) -> bool {
        let deadline = Instant::now() + timeout;
        let mut st = self.lock();
        while st.requests.is_empty() && st.closed.is_none() {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            st = self.arrived.wait_timeout(st, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
        }
        if st.closed.is_some() {
            return false;
        }
        let until = Instant::now() + gather;
        while st.requests.len() < target && st.closed.is_none() {
            let now = Instant::now();
            if now >= until {
                break;
            }
            st = self.arrived.wait_timeout(st, until - now).unwrap_or_else(|e| e.into_inner()).0;
        }
        obs.clear();
        requests.clear();
        std::mem::swap(&mut st.obs, obs);
        std::mem::swap(&mut st.requests, requests);
        true
    }

    /// Server side: the answers of the rows taken for `slots` (row `i`: `logits[i * size..]`, `values[i]`) and, for
    /// networks with a hit head, its logits per joint action (`hit[i * joint..]`, a row whose first value is NaN:
    /// that network has none).
    pub fn answer(&self, slots: &[usize], logits: &[f32], values: &[f32], hit: Option<&[f32]>) -> Result<(), String> {
        let (size, joint) = (self.heads.size(), self.heads.joint_size());
        if logits.len() != slots.len() * size
            || values.len() != slots.len()
            || hit.is_some_and(|h| h.len() != slots.len() * joint)
        {
            return Err(format!(
                "{} slots need {} logits, {} values and {} hit logits, got {}, {} and {:?}",
                slots.len(),
                slots.len() * size,
                slots.len(),
                slots.len() * joint,
                logits.len(),
                values.len(),
                hit.map(<[f32]>::len)
            ));
        }
        let mut st = self.lock();
        for (i, &slot) in slots.iter().enumerate() {
            let reply = st.replies.get_mut(slot).ok_or_else(|| format!("no slot {slot}"))?;
            reply.logits.copy_from_slice(&logits[i * size..(i + 1) * size]);
            reply.value = values[i];
            let row = hit.map(|h| &h[i * joint..(i + 1) * joint]).filter(|row| !row[0].is_nan());
            reply.hit = row.is_some();
            if let Some(row) = row {
                reply.hits.copy_from_slice(row);
            }
            reply.ready = true;
        }
        drop(st);
        self.answered.notify_all();
        Ok(())
    }

    /// Fails every waiting and later request with `why` (the server stopped or failed).
    pub fn close(&self, why: String) {
        let mut st = self.lock();
        st.closed.get_or_insert(why);
        drop(st);
        self.arrived.notify_all();
        self.answered.notify_all();
    }

    pub fn is_closed(&self) -> bool {
        self.lock().closed.is_some()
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
    slot: usize,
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
            slot: self.queue.slot(),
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
                    slot: s.slot,
                    model,
                    job,
                    step,
                    bootstrap: false,
                };
                let (value, hit) = self.queue.ask(request, obs, &mut s.logits, &mut s.danger)?;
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
                    slot: s.slot,
                    model,
                    job: -1,
                    step: -1,
                    bootstrap: true,
                };
                self.queue.ask(request, obs, &mut s.logits, &mut s.danger).map(|(value, _)| value)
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
    /// alone; the server answers whatever it finds pending, last row first. Each env gets its own row back: the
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
        let slots: Vec<usize> = (0..ASKERS).map(|_| queue.slot()).collect();
        assert_eq!(slots, (0..ASKERS).collect::<Vec<_>>());
        std::thread::scope(|scope| {
            let askers: Vec<_> = slots
                .iter()
                .map(|&slot| {
                    let (queue, layout) = (&queue, layout.clone());
                    scope.spawn(move || {
                        let mut obs = ObsData::new(layout);
                        let (mut logits, mut danger) = (vec![0.0; size], vec![-1.0f32; joint]);
                        let mut want = danger.clone();
                        for round in 0..ROUNDS {
                            let own = token(slot, round);
                            obs.row().f32(0)[0] = own;
                            let (model, bootstrap) = ((slot + round) % 2, round % 3 == 2);
                            let request = Request { slot, model, job: 0, step: round as i64, bootstrap };
                            let (value, hit) = queue.ask(request, &obs, &mut logits, &mut danger).unwrap();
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
            let (mut obs, mut requests) = (ObsColumns::new(&layout, 0), Vec::new());
            let mut answered = 0;
            while answered < ASKERS * ROUNDS {
                if !queue.take(Duration::from_secs(5), Duration::from_micros(200), ASKERS, &mut obs, &mut requests) {
                    break;
                }
                let rows: Vec<usize> = (0..requests.len()).rev().collect();
                let tokens: Vec<f32> = rows.iter().map(|&r| obs.columns[0].f32()[r]).collect();
                let slots: Vec<usize> = rows.iter().map(|&r| requests[r].slot).collect();
                let logits: Vec<f32> = tokens.iter().flat_map(|&t| (0..size).map(move |i| logit(t, i))).collect();
                let values: Vec<f32> = tokens.iter().map(|&t| -t).collect();
                let hits: Vec<f32> = rows
                    .iter()
                    .zip(&tokens)
                    .flat_map(|(&r, &t)| {
                        let head = requests[r].model == 1;
                        (0..joint).map(move |j| if head { hit_logit(t, j) } else { f32::NAN })
                    })
                    .collect();
                queue.answer(&slots, &logits, &values, Some(&hits)).unwrap();
                answered += rows.len();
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
