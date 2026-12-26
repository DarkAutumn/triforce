//! `_native.ExternalQueue` / `_native.ExternalPolicy`: networks served from Python act inside the pool
//! (`pool::zelda::external`, docs/lab.md). `EnvPool.play` and `EnvPool.rollout` take an `ExternalPolicy` wherever
//! they take a `Policy`; a server thread (`triforce.nets.serve`) loops `take` → its network → `answer`.

use crate::convert::layout;
use numpy::{PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use policy::logits::Heads;
use pool::zelda::{ExternalQueue, ModelLease, Request, Taken};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[pyclass(name = "ExternalQueue", module = "triforce._native", frozen)]
pub struct PyExternalQueue {
    pub(crate) inner: Arc<ExternalQueue>,
}

/// The rows of one `ExternalQueue.take`, all for the network `model`: who asked, row by row, for a recurrent network's
/// states. `ExternalQueue.answer` takes the rows back with their answers, once: the batch is empty then.
#[pyclass(name = "ExternalBatch", module = "triforce._native", frozen)]
pub struct PyExternalBatch {
    taken: Mutex<Option<Taken>>,
}

impl PyExternalBatch {
    /// `field` of every row.
    fn rows<T>(&self, field: impl Fn(&Request) -> T) -> Vec<T> {
        let taken = self.taken.lock().unwrap_or_else(|e| e.into_inner());
        taken.iter().flat_map(Taken::requests).map(field).collect()
    }
}

#[pymethods]
impl PyExternalBatch {
    fn __len__(&self) -> usize {
        self.rows(|_| ()).len()
    }

    #[getter]
    fn model(&self) -> Option<usize> {
        self.rows(|r| r.model).first().copied()
    }

    #[getter]
    fn slot(&self) -> Vec<usize> {
        self.rows(|r| r.slot)
    }

    #[getter]
    fn job(&self) -> Vec<i64> {
        self.rows(|r| r.job)
    }

    #[getter]
    fn step(&self) -> Vec<i64> {
        self.rows(|r| r.step)
    }

    /// A value only, no decision: the recurrent state is read, not advanced.
    #[getter]
    fn bootstrap(&self) -> Vec<bool> {
        self.rows(|r| r.bootstrap)
    }
}

/// One network of an `ExternalQueue`'s server, as a policy of `EnvPool.play` / `EnvPool.rollout`; `hash` identifies
/// its weights in records (the server's choice: `serve.weights_hash`).
#[pyclass(name = "ExternalPolicy", module = "triforce._native", frozen)]
pub struct PyExternalPolicy {
    pub(crate) queue: Arc<ExternalQueue>,
    /// Its hold on the network: pools acting with it share it (`ExternalQueue.leases`).
    pub(crate) lease: Arc<ModelLease>,
    #[pyo3(get)]
    hash: u64,
    /// Whether it reads the wand's keys, where it says (`ExternalQueue.policy`).
    pub(crate) wand: Option<bool>,
}

fn duration(seconds: f64) -> Duration {
    Duration::try_from_secs_f64(seconds.max(0.0)).unwrap_or(Duration::MAX)
}

#[pymethods]
impl PyExternalQueue {
    /// A queue for networks with the Zelda heads (kinds, directions, durations) on the observation layout of the pools
    /// it serves: `wand`, the one with the wand's two keys (`EnvPool.wand`).
    #[new]
    #[pyo3(signature = (wand=false))]
    fn new(wand: bool) -> PyExternalQueue {
        let heads = Heads {
            kinds: zelda::actions::NUM_KINDS,
            directions: zelda::actions::NUM_DIRECTIONS,
            durations: zelda::actions::NUM_DURATIONS,
        };
        PyExternalQueue {
            inner: Arc::new(ExternalQueue::new(layout(wand), heads)),
        }
    }

    /// The policy that acts with the server's network `model` (`hash`: its weights' identity). `wand`: the network reads
    /// the wand's keys, so it plays the tasks with `items: {wand}` and no other (the pool refuses the rest); None: it
    /// says nothing of its inputs (a script).
    #[pyo3(signature = (model, hash=0, wand=None))]
    fn policy(&self, model: usize, hash: u64, wand: Option<bool>) -> PyExternalPolicy {
        PyExternalPolicy {
            queue: self.inner.clone(),
            lease: self.inner.lease(model),
            hash,
            wand,
        }
    }

    /// Values per row of the logits `answer` takes (kind, every kind's directions, every kind's durations).
    #[getter]
    fn logits_size(&self) -> usize {
        self.inner.heads().size()
    }

    /// Bytes of a packed row (`take`).
    #[getter]
    fn row_bytes(&self) -> usize {
        self.inner.layout().packed_len()
    }

    /// Where a packed row holds each observation key: (name, shape, dtype, byte offset).
    #[getter]
    fn packed(&self) -> Vec<(String, Vec<usize>, &'static str, usize)> {
        let layout = self.inner.layout();
        let keys = layout.keys().iter().enumerate();
        keys.map(|(i, k)| (k.name.clone(), k.shape.clone(), k.dtype.numpy(), layout.packed_offset(i))).collect()
    }

    /// Waits (GIL released) up to `timeout` seconds for a request and takes those pending for one network, the longest
    /// waiting first, as many as `rows` (uint8 `[most, row_bytes]`) has room for: their packed observations into its
    /// first rows. None when nothing came or the queue is closed.
    fn take(
        &self,
        py: Python<'_>,
        mut rows: PyReadwriteArray2<'_, u8>,
        timeout: f64,
    ) -> PyResult<Option<PyExternalBatch>> {
        if rows.shape()[1] != self.row_bytes() || rows.shape()[0] == 0 {
            return Err(PyValueError::new_err(format!(
                "rows of shape {:?}, expected [1 or more, {}]",
                rows.shape(),
                self.row_bytes()
            )));
        }
        let rows = rows.as_slice_mut()?;
        let taken = py.detach(|| self.inner.take(duration(timeout), rows));
        Ok(taken.map(|taken| PyExternalBatch {
            taken: Mutex::new(Some(taken)),
        }))
    }

    /// Answers `batch`: row `i` of `answers` (float32 `[n or more, logits_size + 1]`, or `+ joint` more with hit
    /// logits) is its row `i`'s logits, value and hit head's logits per joint action (NaN: that network has none).
    fn answer(&self, py: Python<'_>, batch: &PyExternalBatch, answers: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
        let width = answers.shape()[1];
        let answers = answers.as_slice()?;
        let taken = batch.taken.lock().unwrap_or_else(|e| e.into_inner()).take();
        let taken = taken.ok_or_else(|| PyValueError::new_err("the batch was answered before"))?;
        py.detach(|| self.inner.answer(taken, answers, width)).map_err(PyValueError::new_err)
    }

    /// Fails every waiting and later request (the server stopped): their envs fail with `reason`.
    fn close(&self, reason: String) {
        self.inner.close(reason);
    }

    #[getter]
    fn closed(&self) -> bool {
        self.inner.is_closed()
    }

    /// How many holds on network `model` are alive: its `ExternalPolicy` objects and the pool actors built from
    /// them (0: nothing can ask for it any more; the server may free it).
    fn leases(&self, model: usize) -> usize {
        self.inner.leases(model)
    }
}

#[pymethods]
impl PyExternalPolicy {
    #[getter]
    fn model(&self) -> usize {
        self.lease.model()
    }
}
