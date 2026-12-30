//! The opened device, its batched copies, and where it opens.

use super::Tensor;
use super::host::{HostAllocation, HostView, Submitted};
use crate::Error;
use crate::models::decoder::cache::Pages;
use furiosa_opt_models::{self as models, decoder::cache};
use furiosa_opt_std::prelude;
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::HashSet;
use std::ops::{Deref, DerefMut, Range};
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, TryLockError};
use std::task::{self, Poll, Waker};
use std::thread::{self, ThreadId};
use tokio::runtime::Runtime;

/// The copies a bulk batch submits before it lets foreground work on the device go ahead.
const BULK_PAIRS: usize = 4096;

/// A submitted transfer until it ends.
type Running = Pin<Box<dyn Future<Output = Result<(), prelude::Error>> + Send>>;

/// An opened device, which every transfer and call on it takes; its memory sizes are bytes per
/// chip. No tensor or model keeps it, so its chips close once nothing refers to it.
///
/// Its transfers and calls run one at a time. Another thread's wait their turn, while one that this
/// thread starts within another, as a logging handler may, is refused with `RuntimeError`.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models")]
pub(crate) struct Device {
    /// Lock order: this, then a model or metadata, then the GIL, so no thread waits for this or
    /// them while it holds the GIL.
    device: PriorityLock<prelude::Device>,
    /// The thread that holds `device`.
    holder: Mutex<Option<ThreadId>>,
    /// Drives the transfers and calls of the thread that holds `device`.
    runtime: Runtime,
    /// Drives waits for submitted work, which do not take `device`.
    waiter: Runtime,
    placement: Placement,
}

#[gen_stub_pymethods]
#[pymethods]
impl Device {
    /// Open the chips and PEs of `placement`.
    ///
    /// Raises:
    ///     RuntimeError: The chips are taken or fail to open.
    #[new]
    fn new(py: Python<'_>, placement: &Placement) -> Result<Self, Error> {
        let placement = placement.clone();
        let device = py.detach(|| prelude::Device::new(placement.0.clone()))?;
        Self::with_opened(device, placement)
    }

    /// Copy each `(host, target)` pair on this device in one batch; return once submitted. A target
    /// is a tensor, of which `host` holds the bytes on every chip in turn, so `target.nbytes` times
    /// the chip count, or `(pages, block)`, of which `host` holds `len(pages)` bytes; the copy
    /// writes no other byte, and a block of one chip on that chip alone.
    ///
    /// Args:
    ///     pairs: Host tensors with the device tensors, or the blocks of `Pages`, each fills.
    ///     bulk: Submit the batch in parts, each once no other call or copy waits for the device; a
    ///         batch that raises may have copied some of them. Each part runs after the calls
    ///         submitted before that part, also those other threads submit meanwhile, and checks for
    ///         exports again, so one that begins between parts raises `BufferError`.
    ///
    /// Raises:
    ///     TypeError: A `host` is not in `host.Dram`, or a `target` not in `device.Dram`.
    ///     BufferError: A `memoryview` or another export of a host tensor's memory is held.
    ///     ValueError: A tensor lies on another device, a pair has unequal host and chip lengths,
    ///         or the pages hold no such block.
    ///     RuntimeError: A transfer failed before this returns; the `Submitted` handle raises a
    ///         later failure.
    #[pyo3(signature = (pairs, *, bulk=false))]
    fn to_device(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[tuple[Tensor[host.Dram], Tensor[device.Dram] | tuple[decoder.cache.Pages, int]]]",
            imports = ("collections.abc",)
        ))]
        pairs: Vec<(PyRef<'_, Tensor>, Operand<'_>)>,
        bulk: bool,
    ) -> PyResult<Submitted> {
        let items = (pairs.iter())
            .map(|(host, target)| Ok((target.to_owned()?, host.as_host()?.0.clone())))
            .collect::<PyResult<Vec<_>>>()?;
        drop(pairs);
        let batch = py.detach(|| Batch::from_owned(items))?;
        self.transfer_batch(py, batch, bulk, |device, hosts, pieces| {
            let copies = (pieces.iter_mut())
                .map(|piece| {
                    let bytes = hosts[piece.owner].slice(piece.bytes.clone())?;
                    Ok((bytes, &mut piece.placed))
                })
                .collect::<Result<Vec<_>, prelude::Error>>()?;
            Ok(Box::pin(cache::fill(device, copies)?))
        })
    }

    /// Copy each `(source, host)` pair on this device in one batch; return once submitted. A source
    /// is a tensor, of which `host` holds the bytes on every chip in turn, so `source.nbytes` times
    /// the chip count, or `(pages, block)`, of which `host` holds `len(pages)` bytes.
    ///
    /// Args:
    ///     pairs: Device tensors, or blocks of `Pages`, with the host tensors each fills.
    ///     bulk: Submit the batch in parts, each once no other call or copy waits for the device; a
    ///         batch that raises may have copied some of them. Each part runs after the calls
    ///         submitted before that part, also those other threads submit meanwhile, and checks for
    ///         exports again, so one that begins between parts raises `BufferError`.
    ///
    /// Raises:
    ///     TypeError: A `source` is not in `device.Dram`, or a `host` not in `host.Dram`.
    ///     BufferError: A `memoryview` or another export of a host tensor's memory is held.
    ///     ValueError: A tensor lies on another device, a pair has unequal chip and host lengths,
    ///         the pages hold no such block, or two host tensors overlap.
    ///     RuntimeError: A transfer, or a call that writes the bytes, failed before this returns;
    ///         the `Submitted` handle raises a later failure.
    #[pyo3(signature = (pairs, *, bulk=false))]
    fn to_host(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[tuple[Tensor[device.Dram] | tuple[decoder.cache.Pages, int], Tensor[host.Dram]]]",
            imports = ("collections.abc",)
        ))]
        pairs: Vec<(Operand<'_>, PyRef<'_, Tensor>)>,
        bulk: bool,
    ) -> PyResult<Submitted> {
        let items = (pairs.iter())
            .map(|(source, host)| Ok((source.to_owned()?, host.as_host()?.0.clone())))
            .collect::<PyResult<Vec<_>>>()?;
        drop(pairs);
        let batch = py.detach(|| {
            let mut batch = Batch::from_owned(items)?;
            (batch.pieces).sort_by_key(|piece| (piece.owner, piece.bytes.start, piece.bytes.end));
            let overlap = |pair: &[Piece]| {
                pair[0].owner == pair[1].owner && pair[1].bytes.start < pair[0].bytes.end
            };
            if batch.pieces.windows(2).any(overlap) {
                return Err(prelude::Error::Invalid("batched host destinations overlap").into());
            }
            Ok::<_, Error>(batch)
        })?;
        self.transfer_batch(py, batch, bulk, |device, hosts, pieces| {
            let mut copies = Vec::with_capacity(pieces.len());
            // The pieces lie in the order of their owners, each of which holds one of them.
            let runs = pieces.chunk_by(|one, next| one.owner == next.owner);
            for (host, run) in hosts.iter_mut().zip(runs) {
                let (mut cursor, end) = (run[0].bytes.start, run[run.len() - 1].bytes.end);
                let mut rest = host.slice_mut(cursor..end)?;
                for piece in run {
                    let (_, tail) = rest.split_at(piece.bytes.start - cursor)?;
                    let (bytes, tail) = tail.split_at(piece.bytes.len())?;
                    copies.push((piece.placed.slice()?, bytes));
                    (rest, cursor) = (tail, piece.bytes.end);
                }
            }
            Ok(Box::pin(device.pdma.to_host(copies).submit()))
        })
    }

    /// Copy each `(source, target)` pair on this device as if in turn, without the host; return
    /// once submitted.
    ///
    /// Raises:
    ///     TypeError: A tensor is not in `device.Dram`.
    ///     ValueError: A tensor lies on another device, a pair has unequal lengths, or a target
    ///         overlaps its own source.
    ///     RuntimeError: A copy failed before this returns; the `Submitted` handle raises a later
    ///         failure.
    fn copy(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[tuple[Tensor[device.Dram], Tensor[device.Dram]]]",
            imports = ("collections.abc",)
        ))]
        pairs: Vec<(PyRef<'_, Tensor>, PyRef<'_, Tensor>)>,
    ) -> PyResult<Submitted> {
        let mut items = pairs
            .iter()
            .map(|(source, target)| Ok((source.as_device()?.clone(), target.as_device()?.clone())))
            .collect::<PyResult<Vec<_>>>()?;
        drop(pairs);
        if items.is_empty() {
            return Ok(Submitted::ended());
        }
        let copy = self.with(py, |device| {
            let pairs = items.iter_mut().map(|(source, target)| (&*source, target));
            models::copy(device, pairs)
        })?;
        Submitted::new(py, copy)
    }

    /// Wait until every call submitted on the device before this one has ended.
    ///
    /// Raises:
    ///     RuntimeError: The device failed.
    fn synchronize(&self, py: Python<'_>) -> Result<(), Error> {
        self.block_on(py, async |device| device.synchronize().await)
    }

    /// The placement used to open this device.
    #[getter]
    fn placement(&self) -> Placement {
        self.placement.clone()
    }

    /// Total device memory in bytes per chip.
    #[getter]
    fn capacity(&self, py: Python<'_>) -> Result<usize, Error> {
        self.with(py, |device| Ok::<_, Error>(device.memory().capacity()))
    }

    /// Unallocated device memory in bytes per chip.
    #[getter]
    fn available(&self, py: Python<'_>) -> Result<usize, Error> {
        self.with(py, |device| {
            Ok::<_, Error>(device.memory().usage().available)
        })
    }
}

impl Device {
    fn with_opened(device: prelude::Device, placement: Placement) -> Result<Self, Error> {
        let executor = || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
        };
        Ok(Self {
            device: PriorityLock::new(device),
            holder: Mutex::default(),
            runtime: executor()?,
            waiter: executor()?,
            placement,
        })
    }

    /// Runs `task` on the device in its turn, ahead of bulk copies, without the GIL.
    pub(crate) fn with<T: Send, E: Into<Error> + Send>(
        &self,
        py: Python<'_>,
        task: impl FnOnce(&mut prelude::Device) -> Result<T, E> + Send,
    ) -> Result<T, Error> {
        self.detach(py, || self.hold(task))?.map_err(Into::into)
    }

    /// Runs `task`, which may `hold` the device, without the GIL; refuses a thread that already holds
    /// it, which would wait for itself.
    pub(crate) fn detach<T: Send>(
        &self,
        py: Python<'_>,
        task: impl FnOnce() -> T + Send,
    ) -> PyResult<T> {
        let holder = *self.holder.lock().unwrap_or_else(PoisonError::into_inner);
        if holder == Some(thread::current().id()) {
            return Err(PyRuntimeError::new_err(
                "cannot reenter a device while this thread runs a call on it",
            ));
        }
        Ok(py.detach(task))
    }

    /// Runs `task` on the device in its turn, ahead of bulk copies, for a thread without the GIL.
    pub(crate) fn hold<T>(&self, task: impl FnOnce(&mut prelude::Device) -> T) -> T {
        let _entered = self.runtime.enter();
        task(&mut Guard::new(self.device.lock(), &self.holder).device)
    }

    /// Waits for `work` submitted before, for a thread without the GIL, and leaves the device to
    /// other threads meanwhile.
    pub(crate) fn settle<T>(&self, work: impl Future<Output = T>) -> T {
        self.waiter.block_on(work)
    }

    /// Runs `task` on the device as `with` does, to the end of what it awaits.
    pub(crate) fn block_on<T: Send, E: Into<Error> + Send>(
        &self,
        py: Python<'_>,
        task: impl AsyncFnOnce(&mut prelude::Device) -> Result<T, E> + Send,
    ) -> Result<T, Error> {
        self.with(py, |device| self.runtime.block_on(task(device)))
    }

    /// Why a call on a `kind` refuses `device`: one in host memory reads none, and one in
    /// `device.Dram` needs its own.
    pub(crate) fn refusal(device: Option<&Self>, kind: &str) -> PyErr {
        PyTypeError::new_err(match device {
            Some(_) => format!("{kind} is in host memory; pass no device"),
            None => format!("{kind} is in device.Dram; pass its device"),
        })
    }

    /// Runs `task`, which submits copies, on the device and the memory of `owners`, each once and in
    /// address order, without the GIL; behind foreground work when `bulk`.
    pub(super) fn transfer<T: Send>(
        &self,
        py: Python<'_>,
        owners: &[Arc<HostAllocation>],
        bulk: bool,
        task: impl FnOnce(
            &mut prelude::Device,
            &mut [MutexGuard<'_, prelude::HostBuffer>],
        ) -> Result<T, Error>
        + Send,
    ) -> Result<T, Error> {
        let lend = || {
            let hosts = owners.iter().map(|owner| owner.lend());
            hosts.collect::<PyResult<Vec<_>>>()
        };
        let submit = |device: Lease<'_, prelude::Device>, mut hosts: Vec<MutexGuard<'_, _>>| {
            let _entered = self.runtime.enter();
            task(&mut Guard::new(device, &self.holder).device, &mut hosts)
        };
        // A reader may hold host memory until a copy ends, so this waits for the memory without the
        // device, and for the device without the memory, which its holder may wait for.
        self.detach(py, || {
            if bulk {
                loop {
                    let hosts = lend()?;
                    if let Some(device) = self.device.try_background() {
                        return submit(device, hosts);
                    }
                    drop(hosts);
                    self.device.wait_idle();
                }
            }
            let mut reservation = self.device.reserve();
            loop {
                let hosts = lend()?;
                match reservation.try_lock() {
                    Ok(device) => return submit(device, hosts),
                    Err(waiting) => reservation = waiting,
                }
                drop(hosts);
                self.device.wait_free();
            }
        })?
    }

    /// Submits `batch` by `submit`: at once, or `BULK_PAIRS` copies at a time behind foreground work
    /// when `bulk`. Once it refuses, no copy it submitted still runs.
    fn transfer_batch(
        &self,
        py: Python<'_>,
        mut batch: Batch,
        bulk: bool,
        submit: Submit,
    ) -> PyResult<Submitted> {
        if batch.hosts.is_empty() {
            return Ok(Submitted::ended());
        }
        let size = match bulk {
            true => BULK_PAIRS,
            false => batch.pieces.len(),
        };
        let mut copies: Vec<Running> = Vec::new();
        let submitted = batch.pieces.chunks_mut(size).try_for_each(|pieces| {
            // A part takes only its own host memory, so it waits for no other part's.
            let mut used: Vec<usize> = pieces.iter().map(|piece| piece.owner).collect();
            used.sort_unstable();
            used.dedup();
            let owners: Vec<_> = (used.iter())
                .map(|&owner| Arc::clone(&batch.owners[owner]))
                .collect();
            for piece in pieces.iter_mut() {
                piece.owner = used.partition_point(|&owner| owner < piece.owner);
            }
            let mut copy = self.transfer(py, &owners, bulk, |device, hosts| {
                submit(device, hosts, pieces)
            })?;
            // A copy that already failed raises before the next one is submitted.
            match (copy.as_mut()).poll(&mut task::Context::from_waker(Waker::noop())) {
                Poll::Ready(ended) => ended?,
                Poll::Pending => copies.push(copy),
            }
            Ok::<_, Error>(())
        });
        let copies = async move {
            let mut ended = Ok(());
            for copy in copies {
                ended = ended.and(copy.await);
            }
            ended
        };
        if let Err(error) = submitted {
            let _ = Submitted::new(py, copies).and_then(|copies| copies.wait(py));
            return Err(error.into());
        }
        Submitted::on(py, copies, &batch.hosts)
    }
}

/// The device while one thread holds it, whose ID `holder` names for as long.
struct Guard<'a> {
    device: Lease<'a, prelude::Device>,
    holder: &'a Mutex<Option<ThreadId>>,
}

impl<'a> Guard<'a> {
    fn new(device: Lease<'a, prelude::Device>, holder: &'a Mutex<Option<ThreadId>>) -> Self {
        *holder.lock().unwrap_or_else(PoisonError::into_inner) = Some(thread::current().id());
        Self { device, holder }
    }
}

/// Clears the holder while the device is still locked, so no later holder's ID is lost.
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        *self.holder.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

/// Physical chips, in rank order, and the PEs used on each: where a `Device` opens.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "furiosa_opt_models")]
#[derive(Clone, PartialEq)]
pub(crate) struct Placement(furiosa_opt_std::Placement);

#[gen_stub_pymethods]
#[pymethods]
impl Placement {
    /// The PEs of a chip.
    #[classattr]
    const PE_COUNT: u8 = 8;

    /// The distinct chips `chips`, in rank order, with the PEs `pes` on each.
    ///
    /// Raises:
    ///     ValueError: `chips` is empty or names a chip twice, or `pes` is no nonempty range of
    ///         consecutive PEs within a chip's 8.
    ///     OverflowError: A chip or PE index is past 255.
    #[new]
    fn new(
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        chips: Vec<usize>,
        #[gen_stub(override_type(type_repr = "range"))] pes: &Bound<'_, PyRange>,
    ) -> PyResult<Self> {
        let distinct = chips.iter().collect::<HashSet<_>>().len() == chips.len();
        if chips.is_empty() || !distinct {
            return Err(PyValueError::new_err(
                "chips must name one or more distinct chips",
            ));
        }
        let chips = (chips.into_iter())
            .map(|chip| {
                u8::try_from(chip).map_err(|_| {
                    PyOverflowError::new_err(format!("chip {chip} is past 255, the last index"))
                })
            })
            .collect::<PyResult<_>>()?;
        let bound = |name: &str| pes.getattr(name)?.extract::<u8>();
        let step = pes.step()?;
        let pes = bound("start")?..bound("stop")?;
        if step != 1 || pes.is_empty() || pes.end > Self::PE_COUNT {
            return Err(PyValueError::new_err(format!(
                "pes must be a nonempty range of consecutive PEs within a chip's {}",
                Self::PE_COUNT
            )));
        }
        Ok(Self(furiosa_opt_std::Placement { chips, pes }))
    }

    /// The chips at `positions` of `FURIOSA_VISIBLE_CHIPS`, with `pes` on each: position `i` is
    /// the `i`-th chip the variable lists, or the `i`-th installed chip while it lists none, as a
    /// framework numbers the devices a process sees.
    ///
    /// Raises:
    ///     ValueError: An entry of the variable is no chip index, or the chips and `pes` are no
    ///         placement, as `Placement` refuses them.
    ///     IndexError: A position lies past the chips the variable lists, or past the installed
    ///         chips while it lists none.
    ///     OSError: No chip is listed and the installed chips cannot be read.
    #[staticmethod]
    fn visible(
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        positions: Vec<usize>,
        #[gen_stub(override_type(type_repr = "range"))] pes: &Bound<'_, PyRange>,
    ) -> PyResult<Self> {
        let visible = models::VisibleChips::read().map_err(Error::from)?;
        let chips = (positions.into_iter())
            .map(|position| {
                visible.get(position).ok_or_else(|| {
                    PyIndexError::new_err(format!("{visible}, none at position {position}"))
                })
            })
            .collect::<PyResult<_>>()?;
        Self::new(chips, pes)
    }

    #[getter]
    fn chips(&self) -> Vec<usize> {
        self.0.chips.iter().map(|&chip| chip.into()).collect()
    }

    #[getter]
    #[gen_stub(override_return_type(type_repr = "range"))]
    fn pes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyRange>> {
        PyRange::new(py, self.0.pes.start.into(), self.0.pes.end.into())
    }

    fn __repr__(&self) -> String {
        let furiosa_opt_std::Placement { chips, pes } = &self.0;
        format!(
            "Placement(chips={chips:?}, pes=range({}, {}))",
            pes.start, pes.end
        )
    }
}

/// The device side of a batched copy: a whole tensor, or a block of `Pages`.
#[derive(FromPyObject)]
enum Operand<'py> {
    Tensor(PyRef<'py, Tensor>),
    Block(PyRef<'py, Pages>, usize),
}

impl Operand<'_> {
    /// The operand apart from its Python objects, for a thread without the GIL.
    fn to_owned(&self) -> PyResult<OwnedOperand> {
        match self {
            Self::Tensor(tensor) => Ok(OwnedOperand::Tensor(tensor.as_device()?.clone())),
            Self::Block(pages, block) => Ok(OwnedOperand::Block(Arc::clone(&pages.0), *block)),
        }
    }
}

enum OwnedOperand {
    Tensor(models::Tensor),
    Block(Arc<cache::Pages>, usize),
}

impl OwnedOperand {
    fn pieces(&self) -> Result<Vec<cache::Piece>, models::Error> {
        match self {
            Self::Tensor(tensor) => Ok(vec![cache::Piece::whole(tensor)]),
            Self::Block(pages, block) => pages.pieces(*block),
        }
    }
}

/// The copies of one batched transfer.
struct Batch {
    hosts: Vec<HostView>,
    /// Each allocation `hosts` lie in, once, by address: the order every batch locks them in.
    owners: Vec<Arc<HostAllocation>>,
    pieces: Vec<Piece>,
}

/// The copy between `placed` and `bytes` of the batch's allocation at index `owner`.
struct Piece {
    owner: usize,
    bytes: Range<usize>,
    placed: cache::Piece,
}

/// Submits the copies of `pieces` on a device, given the memory of each owner they name.
type Submit = fn(
    &mut prelude::Device,
    &mut [MutexGuard<'_, prelude::HostBuffer>],
    &mut [Piece],
) -> Result<Running, Error>;

impl Batch {
    /// The copies of `pairs`, without those that move no bytes; refuses a pair of unequal lengths.
    fn from_owned(pairs: Vec<(OwnedOperand, HostView)>) -> Result<Self, Error> {
        let mut moved = Vec::with_capacity(pairs.len());
        for (placed, host) in pairs {
            let pieces = placed.pieces()?;
            if pieces.iter().map(|piece| piece.row().len()).sum::<usize>() != host.len() {
                return Err(prelude::Error::Invalid(
                    "the host bytes do not match the memory on its chips",
                )
                .into());
            }
            if host.len() != 0 {
                moved.push((pieces, host));
            }
        }
        let hosts: Vec<_> = moved.iter().map(|(_, host)| host.clone()).collect();
        let mut owners: Vec<_> = hosts.iter().map(|host| Arc::clone(&host.memory)).collect();
        owners.sort_by_key(|owner| Arc::as_ptr(owner).addr());
        owners.dedup_by(|a, b| Arc::ptr_eq(a, b));
        let pieces = (moved.into_iter())
            .flat_map(|(pieces, host)| {
                let addr = Arc::as_ptr(&host.memory).addr();
                let owner = owners.partition_point(|owner| Arc::as_ptr(owner).addr() < addr);
                let start = host.bytes.start;
                pieces.into_iter().map(move |piece| Piece {
                    owner,
                    bytes: start + piece.row().start..start + piece.row().end,
                    placed: piece,
                })
            })
            .collect();
        Ok(Self {
            hosts,
            owners,
            pieces,
        })
    }
}

/// A lock that background callers take only while no foreground caller holds it or waits for it.
struct PriorityLock<T> {
    value: Mutex<T>,
    /// The foreground callers that hold the value or wait for it.
    foreground: Mutex<usize>,
    idle: Condvar,
}

impl<T> PriorityLock<T> {
    fn new(value: T) -> Self {
        Self {
            value: Mutex::new(value),
            foreground: Mutex::default(),
            idle: Condvar::new(),
        }
    }

    /// The value for a foreground caller, once whoever holds it is done.
    fn lock(&self) -> Lease<'_, T> {
        let reservation = self.reserve();
        Lease {
            value: self.value.lock().unwrap_or_else(PoisonError::into_inner),
            _reservation: Some(reservation),
        }
    }

    /// A foreground caller's place ahead of every background caller.
    fn reserve(&self) -> Reservation<'_, T> {
        *self.count() += 1;
        Reservation(self)
    }

    /// The value for a background caller, or `None` while another caller holds it or a foreground
    /// caller waits for it.
    fn try_background(&self) -> Option<Lease<'_, T>> {
        let value = self.try_value()?;
        (*self.count() == 0).then_some(Lease {
            value,
            _reservation: None,
        })
    }

    /// Waits until no foreground caller holds the value or waits for it, and its holder is done.
    fn wait_idle(&self) {
        let busy = self
            .idle
            .wait_while(self.count(), |foreground| *foreground > 0);
        drop(busy);
        self.wait_free();
    }

    /// Waits until the value's holder is done.
    fn wait_free(&self) {
        drop(self.value.lock());
    }

    /// The value, or `None` while another caller holds it. A panicked call leaves the value usable,
    /// so later calls still run.
    fn try_value(&self) -> Option<MutexGuard<'_, T>> {
        match self.value.try_lock() {
            Ok(value) => Some(value),
            Err(TryLockError::Poisoned(value)) => Some(value.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    fn count(&self) -> MutexGuard<'_, usize> {
        self.foreground
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

struct Reservation<'a, T>(&'a PriorityLock<T>);

impl<'a, T> Reservation<'a, T> {
    /// The value, or this reservation again while another caller holds it.
    fn try_lock(self) -> Result<Lease<'a, T>, Self> {
        match self.0.try_value() {
            Some(value) => Ok(Lease {
                value,
                _reservation: Some(self),
            }),
            None => Err(self),
        }
    }
}

impl<T> Drop for Reservation<'_, T> {
    fn drop(&mut self) {
        let mut foreground = self.0.count();
        *foreground -= 1;
        if *foreground == 0 {
            self.0.idle.notify_all();
        }
    }
}

/// A caller's hold on the value; a foreground caller's keeps its reservation.
struct Lease<'a, T> {
    // Fields drop in order, so a background caller this wakes finds the value free.
    value: MutexGuard<'a, T>,
    _reservation: Option<Reservation<'a, T>>,
}

impl<T> Deref for Lease<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> DerefMut for Lease<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use pyo3::types::PyDict;
    use std::ffi::CStr;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// An opened one-chip device, for objects that need a device but run no entry.
    fn open() -> Device {
        let topology = furiosa_opt_std::Topology { chips: 1, pes: 8 };
        let placement = Placement(furiosa_opt_std::Placement {
            chips: vec![0],
            pes: 0..8,
        });
        Device::with_opened(furiosa_opt_kernels::tests::open(topology), placement).unwrap()
    }

    /// Run `code` with the extension module, as `engine`, and an opened single-chip `device` in
    /// scope.
    pub(crate) fn run_on_device(code: &CStr) {
        Python::initialize();
        let device = open();
        Python::attach(|py| {
            let engine = PyModule::new(py, "furiosa_opt_models").unwrap();
            crate::register(&engine).unwrap();
            let scope = PyDict::new(py);
            scope.set_item("engine", engine).unwrap();
            scope.set_item("device", device).unwrap();
            let result = py.run(code, Some(&scope), None);
            // Functions `code` defines hold `scope` as their globals; clearing it breaks that cycle,
            // so the device closes before the next test opens it.
            scope.clear();
            result.unwrap();
        });
    }

    /// A batch copies rows between device tensors; unequal lengths raise `ValueError`.
    #[test]
    fn copies_rows_on_the_device() {
        run_on_device(
            c"
source = engine.Tensor([7, 8, 9]).to_device(device)
target = engine.Tensor([10, 20, 30, 40]).to_device(device)
copies = device.copy([
    (source[:2], target[1:3]),
    (source[2:], target[:1]),
])
copies.wait()
assert copies.done() and device.copy([]).done()
assert target.to_host(device).numpy().tolist() == [9, 7, 8, 40]
assert source.to_host(device).numpy().tolist() == [7, 8, 9]
try:
    device.copy([(source, target)])
except ValueError as error:
    assert str(error) == 'a copy of 12 bytes has a target of 16 bytes', error
else:
    raise AssertionError('a pair of unequal lengths must be refused')
",
        );
    }

    /// A bulk batch of more pairs than one part moves what the same batch moves at once, waits for a
    /// foreground caller that holds the device, and refuses overlapping host bytes in any two parts.
    #[test]
    fn moves_bulk_batches_behind_foreground_work() {
        run_on_device(
            c"
import threading
count = 4200
data = engine.Tensor(list(range(count)), dtype='int64')
target = engine.Tensor.empty([count], 'int64', device=device)
back = engine.Tensor.empty([count], 'int64')
places = [(i, i * 11 % count) for i in range(count)]
loads = [(data[a:a + 1], target[b:b + 1]) for a, b in places]
stores = [(target[b:b + 1], back[a:a + 1]) for a, b in places]
def move():
    device.to_device(loads, bulk=True).wait()
    device.to_host(stores, bulk=True).wait()
mover = threading.Thread(target=move)
mover.start()
while mover.is_alive():
    assert device.available > 0
mover.join()
assert bytes(back) == bytes(data)
assert device.to_host([], bulk=True).done() and device.to_device([]).done()
for bulk in (False, True):
    try:
        device.to_host([*stores, (target[:1], back[:1])], bulk=bulk)
    except ValueError as error:
        assert str(error) == 'invalid request: batched host destinations overlap', error
    else:
        raise AssertionError('overlapping host bytes must be refused')
    try:
        device.to_device([*loads, (data[:2], target[:1])], bulk=bulk)
    except ValueError:
        assert data.done()
    else:
        raise AssertionError('a pair of unequal lengths must be refused')
",
        );
    }

    /// A transfer that waits for its host memory leaves the device to other callers.
    #[test]
    fn waits_for_host_memory_without_the_device() {
        Python::initialize();
        let device = open();
        let host = HostView::from(prelude::HostBuffer::from_vec(vec![0; 8]));
        let busy = host.memory.lock();
        thread::scope(|scope| {
            let transfer = scope.spawn(|| {
                Python::attach(|py| {
                    let owners = std::slice::from_ref(&host.memory);
                    device.transfer(py, owners, false, |_, _| Ok(()))
                })
            });
            // The transfer started once its reservation keeps background callers out.
            while device.device.try_background().is_some() {
                thread::yield_now();
            }
            let free = device.device.reserve().try_lock().is_ok();
            drop(busy);
            transfer.join().unwrap().unwrap();
            assert!(free);
        });
    }

    /// A wait for submitted work leaves the device to the call of another thread.
    #[test]
    fn waits_for_submitted_work_without_the_device() {
        Python::initialize();
        let device = open();
        let ran = AtomicBool::new(false);
        thread::scope(|scope| {
            scope.spawn(|| {
                Python::attach(|py| {
                    let call = device.with(py, |_| {
                        ran.store(true, Ordering::Release);
                        Ok::<_, Error>(())
                    });
                    call.unwrap();
                });
            });
            device.settle(std::future::poll_fn(|context| {
                context.waker().wake_by_ref();
                match ran.load(Ordering::Acquire) {
                    true => Poll::Ready(()),
                    false => Poll::Pending,
                }
            }));
        });
    }

    /// A thread that holds the device cannot take it again; another waits for its turn.
    #[test]
    fn refuses_reentry_until_call_ends() {
        Python::initialize();
        let device = open();
        let idle = |py: Python<'_>| device.with(py, |_| Ok::<_, Error>(()));
        Python::attach(|py| {
            thread::scope(|scope| {
                let ran = device.with(py, |_| {
                    Python::attach(|py| {
                        let error = PyErr::from(idle(py).unwrap_err());
                        assert!(error.is_instance_of::<PyRuntimeError>(py), "{error}");
                    });
                    Ok::<_, Error>(scope.spawn(move || Python::attach(idle).is_ok()))
                });
                assert!(py.detach(|| ran.unwrap().join()).unwrap());
            });
            idle(py).unwrap();
        });
    }

    /// `Placement.PE_COUNT` is the PEs of a chip, and every one of them is a placement.
    #[test]
    fn counts_the_pes_of_a_chip() {
        run_on_device(
            c"
whole = engine.Placement([0], range(engine.Placement.PE_COUNT))
assert engine.Placement.PE_COUNT == 8 and whole == device.placement
",
        );
    }

    /// A placement is distinct chips and consecutive PEs of a chip; others raise `ValueError`.
    #[test]
    fn refuses_strided_pes() {
        Python::initialize();
        Python::attach(|py| {
            let placement = py.get_type::<Placement>();
            let pes = |start, stop, step| PyRange::new_with_step(py, start, stop, step).unwrap();
            assert!(placement.call1((vec![0usize, 1], pes(2, 6, 1))).is_ok());
            let refused = |chips: Vec<usize>, pes| {
                let error = placement.call1((chips, pes)).unwrap_err();
                assert!(error.is_instance_of::<PyValueError>(py));
                error.value(py).to_string()
            };
            let chips = "chips must name one or more distinct chips";
            let range = "pes must be a nonempty range of consecutive PEs within a chip's 8";
            assert_eq!(refused(vec![], pes(0, 8, 1)), chips);
            assert_eq!(refused(vec![1, 1], pes(0, 8, 1)), chips);
            assert_eq!(refused(vec![0], pes(0, 8, 2)), range);
            assert_eq!(refused(vec![0], pes(4, 2, 1)), range);
            assert_eq!(refused(vec![0], pes(0, 9, 1)), range);
            let error = placement.call1((vec![256usize], pes(0, 8, 1))).unwrap_err();
            assert!(error.is_instance_of::<PyOverflowError>(py), "{error}");
        });
    }

    /// A background caller is refused while a foreground one holds the value or waits for it, and
    /// takes it once none does, also after a holder panicked.
    #[test]
    fn yields_to_foreground_callers() {
        let lock = PriorityLock::new(0);
        let held = lock.lock();
        assert!(lock.try_background().is_none());
        let waiting = lock.reserve().try_lock().err().unwrap();
        drop(held);
        assert!(lock.try_background().is_none());
        thread::scope(|scope| {
            let background = scope.spawn(|| {
                lock.wait_idle();
                *lock.try_background().unwrap()
            });
            *waiting.try_lock().ok().unwrap() = 1;
            assert_eq!(background.join().unwrap(), 1);
            let panicked = scope.spawn(|| {
                let _held = lock.lock();
                panic!("a holder panics");
            });
            assert!(panicked.join().is_err());
        });
        assert_eq!(*lock.try_background().unwrap(), 1);
        assert_eq!(*lock.lock(), 1);
    }
}
