//! Where a device opens, the opened device, and its batched copies.

use super::host::{HostAllocation, HostView, Submitted};
use super::{Tensor, nbytes};
use crate::Error;
use furiosa_opt_models as models;
use furiosa_opt_std::{ToPlacements, prelude};
use pyo3::exceptions::{
    PyIndexError, PyOSError, PyOverflowError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::HashSet;
use std::env::{self, VarError};
use std::ops::{Deref, DerefMut, Range};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::thread::{self, ThreadId};
use tokio::runtime::Runtime;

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
        // The runtime lists the installed chips; one placement a chip and PE names each chip once.
        let installed = || {
            let topology = furiosa_opt_std::Topology { chips: 1, pes: 1 };
            let placements = <furiosa_opt_std::Topology as ToPlacements>::to_placements(&topology)
                .map_err(|why| PyOSError::new_err(why.to_string()))?;
            let mut chips: Vec<usize> = placements
                .into_iter()
                .flat_map(|placement| placement.chips)
                .map(usize::from)
                .collect();
            chips.dedup();
            Ok(chips)
        };
        Self::new(
            Self::listed(env::var("FURIOSA_VISIBLE_CHIPS"), installed, &positions)?,
            pes,
        )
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

impl Placement {
    /// The chips `Placement.visible` places at `positions` while `FURIOSA_VISIBLE_CHIPS` holds
    /// `value`, read as the runtime reads it: split at commas, entries trimmed, empty ones skipped;
    /// `installed` is read only while the variable lists none.
    fn listed(
        value: Result<String, VarError>,
        installed: impl FnOnce() -> PyResult<Vec<usize>>,
        positions: &[usize],
    ) -> PyResult<Vec<usize>> {
        let value = match value {
            Err(VarError::NotPresent) => String::new(),
            value => value
                .map_err(|why| PyValueError::new_err(format!("FURIOSA_VISIBLE_CHIPS: {why}")))?,
        };
        let listed = value
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
            .map(|entry| {
                entry.parse::<u8>().map(usize::from).map_err(|_| {
                    PyValueError::new_err(format!(
                        "FURIOSA_VISIBLE_CHIPS: `{entry}` is not a chip index"
                    ))
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let (chips, source) = if listed.is_empty() {
            (installed()?, "chips are installed")
        } else {
            (listed, "chips are listed in FURIOSA_VISIBLE_CHIPS")
        };
        positions
            .iter()
            .map(|&position| {
                chips.get(position).copied().ok_or_else(|| {
                    PyIndexError::new_err(format!(
                        "{} {source}, none at position {position}",
                        chips.len()
                    ))
                })
            })
            .collect()
    }
}

/// The runtime's device and the executor that drives its transfers and calls.
pub(crate) struct Context {
    pub(crate) device: prelude::Device,
    pub(crate) runtime: Runtime,
}

/// An opened device, which every transfer and call on it takes; its memory sizes are bytes per
/// chip. No tensor or model keeps it, so its chips close once nothing refers to it.
///
/// Its transfers and calls run one at a time. Another thread's wait their turn, while one that this
/// thread starts within another, as a logging handler may, is refused with `RuntimeError`.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models")]
pub(crate) struct Device {
    // Lock order: this, then a model, then the GIL; a GIL holder only try-locks it (`lock`).
    context: Mutex<Context>,
    /// The thread that holds `context`.
    holder: Mutex<Option<ThreadId>>,
    placement: Placement,
}

impl Device {
    fn with_opened(device: prelude::Device, placement: Placement) -> Result<Self, Error> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        Ok(Self {
            context: Mutex::new(Context { device, runtime }),
            holder: Mutex::default(),
            placement,
        })
    }

    /// The device `value` names, for a call on a `kind` in `device.Dram`, which needs one.
    pub(crate) fn require<'a>(value: Option<&'a Self>, kind: &str) -> PyResult<&'a Self> {
        value.ok_or_else(|| {
            PyTypeError::new_err(format!("{kind} is in device.Dram; pass its device"))
        })
    }

    /// Refuses a device `value` names for a call on a `kind` in host memory, which reads none.
    pub(crate) fn refuse(value: Option<&Self>, kind: &str) -> PyResult<()> {
        match value {
            Some(_) => Err(PyTypeError::new_err(format!(
                "{kind} is in host memory; pass no device"
            ))),
            None => Ok(()),
        }
    }

    /// Refuses a thread that already holds the device, which would wait for itself.
    fn refuse_reentry(&self) -> PyResult<()> {
        let holder = self.holder.lock().unwrap_or_else(PoisonError::into_inner);
        if *holder == Some(thread::current().id()) {
            return Err(PyRuntimeError::new_err(
                "cannot reenter a device while this thread runs a call on it",
            ));
        }
        Ok(())
    }

    /// The device for a thread that holds the GIL: while another thread holds the device, this one
    /// waits for it without the GIL.
    pub(crate) fn lock(&self, py: Python<'_>) -> PyResult<Held<'_>> {
        self.refuse_reentry()?;
        loop {
            match self.context.try_lock() {
                Ok(context) => return Ok(Held::new(context, &self.holder)),
                // A panicked call leaves the device and runtime usable, so later calls still run.
                Err(TryLockError::Poisoned(context)) => {
                    return Ok(Held::new(context.into_inner(), &self.holder));
                }
                Err(TryLockError::WouldBlock) => py.detach(|| drop(self.context.lock())),
            }
        }
    }

    /// Runs `task` on the device without the GIL.
    pub(crate) fn run<T: Send, E: Into<Error> + Send>(
        &self,
        py: Python<'_>,
        task: impl FnOnce(&mut Context) -> Result<T, E> + Send,
    ) -> Result<T, Error> {
        self.refuse_reentry()?;
        let outcome = py.detach(|| {
            let context = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            task(&mut Held::new(context, &self.holder))
        });
        outcome.map_err(Into::into)
    }

    /// Runs `task`, a host copy or a wait for the device, to completion without the GIL.
    pub(super) fn transfer<T: Send>(
        &self,
        py: Python<'_>,
        task: impl AsyncFnOnce(&mut prelude::Device) -> Result<T, Error> + Send,
    ) -> Result<T, Error> {
        self.run(py, |context| {
            context.runtime.block_on(task(&mut context.device))
        })
    }
}

/// The device while one thread holds it, which `Device::refuse_reentry` knows by its ID.
pub(crate) struct Held<'a> {
    context: MutexGuard<'a, Context>,
    holder: &'a Mutex<Option<ThreadId>>,
}

impl<'a> Held<'a> {
    fn new(context: MutexGuard<'a, Context>, holder: &'a Mutex<Option<ThreadId>>) -> Self {
        *holder.lock().unwrap_or_else(PoisonError::into_inner) = Some(thread::current().id());
        Self { context, holder }
    }
}

impl Deref for Held<'_> {
    type Target = Context;

    fn deref(&self) -> &Context {
        &self.context
    }
}

impl DerefMut for Held<'_> {
    fn deref_mut(&mut self) -> &mut Context {
        &mut self.context
    }
}

/// Clears the holder while the context is still locked, so no later holder's ID is lost.
impl Drop for Held<'_> {
    fn drop(&mut self) {
        *self.holder.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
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

    /// The placement used to open this device.
    #[getter]
    fn placement(&self) -> Placement {
        self.placement.clone()
    }

    /// Total device memory in bytes per chip.
    #[getter]
    fn capacity(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.lock(py)?.device.memory().capacity())
    }

    /// Unallocated device memory in bytes per chip.
    #[getter]
    fn available(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.lock(py)?.device.memory().usage().available)
    }

    /// Wait until every call submitted on the device before this one has ended.
    ///
    /// Raises:
    ///     RuntimeError: The device failed.
    fn synchronize(&self, py: Python<'_>) -> Result<(), Error> {
        self.transfer(py, async |device| {
            Ok::<_, Error>(device.synchronize().await?)
        })
    }

    /// Copy each `(source, host)` pair on this device in one batch; return once submitted. A `host`
    /// holds the bytes of its `source` on every chip in turn, so `source.nbytes` times the chip
    /// count.
    ///
    /// Raises:
    ///     TypeError: A `source` is not in `device.Dram`, or a `host` not in `host.Dram`.
    ///     BufferError: A `memoryview` or another export of a host tensor's memory is held.
    ///     ValueError: A tensor lies on another device, a pair has unequal chip and host lengths,
    ///         or two host tensors overlap.
    ///     RuntimeError: A transfer, or a call that writes the bytes, failed before this returns;
    ///         the `Submitted` handle raises a later failure.
    fn to_host(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[tuple[Tensor[device.Dram], Tensor[host.Dram]]]",
            imports = ("collections.abc",)
        ))]
        pairs: Vec<(PyRef<'_, Tensor>, PyRef<'_, Tensor>)>,
    ) -> PyResult<Submitted> {
        let (sources, hosts) = moved(pairs.iter().map(|(source, host)| (source, host)))?;
        drop(pairs);
        if hosts.is_empty() {
            return Ok(Submitted::ended());
        }
        let owners = host_owners(&hosts);
        let ranges: Vec<_> = hosts
            .iter()
            .map(|host| (owner_index(&owners, &host.memory), host.bytes.clone()))
            .collect();
        let copy = self.transfer(py, async move |device| {
            let mut guards = owners
                .iter()
                .map(|owner| owner.lend())
                .collect::<PyResult<Vec<_>>>()?;
            let mut slices: Vec<Option<prelude::HostBufferSliceMut<'_>>> =
                ranges.iter().map(|_| None).collect();
            for (owner, guard) in guards.iter_mut().enumerate() {
                let mut entries: Vec<(usize, Range<usize>)> = ranges
                    .iter()
                    .enumerate()
                    .filter(|(_, (held, _))| *held == owner)
                    .map(|(index, (_, range))| (index, range.clone()))
                    .collect();
                entries.sort_by_key(|(_, range)| (range.start, range.end));
                let mut rest = guard.slice_mut(..)?;
                let mut cursor = 0;
                for (index, range) in entries {
                    if range.start < cursor {
                        return Err(
                            prelude::Error::Invalid("batched host destinations overlap").into()
                        );
                    }
                    let (_, tail) = rest.split_at(range.start - cursor)?;
                    let (piece, next) = tail.split_at(range.len())?;
                    rest = next;
                    cursor = range.end;
                    slices[index] = Some(piece);
                }
            }
            let slices = (slices.into_iter()).map(|slice| slice.expect("every pair has a slice"));
            Ok::<_, Error>(models::to_host(device, sources.iter().zip(slices))?)
        })?;
        Submitted::on(py, copy, &hosts)
    }

    /// Copy each `(host, target)` pair on this device in one batch; return once submitted. A `host`
    /// holds the bytes of its `target` on every chip in turn, so `target.nbytes` times the chip
    /// count.
    ///
    /// Raises:
    ///     TypeError: A `host` is not in `host.Dram`, or a `target` not in `device.Dram`.
    ///     BufferError: A `memoryview` or another export of a host tensor's memory is held.
    ///     ValueError: A tensor lies on another device, or a pair has unequal host and chip lengths.
    ///     RuntimeError: A transfer failed before this returns; the `Submitted` handle raises a
    ///         later failure.
    fn to_device(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[tuple[Tensor[host.Dram], Tensor[device.Dram]]]",
            imports = ("collections.abc",)
        ))]
        pairs: Vec<(PyRef<'_, Tensor>, PyRef<'_, Tensor>)>,
    ) -> PyResult<Submitted> {
        let (mut targets, hosts) = moved(pairs.iter().map(|(host, target)| (target, host)))?;
        drop(pairs);
        if hosts.is_empty() {
            return Ok(Submitted::ended());
        }
        let owners = host_owners(&hosts);
        let ranges: Vec<_> = hosts
            .iter()
            .map(|host| (owner_index(&owners, &host.memory), host.bytes.clone()))
            .collect();
        let copy = self.transfer(py, async move |device| {
            let guards = owners
                .iter()
                .map(|owner| owner.lend())
                .collect::<PyResult<Vec<_>>>()?;
            let slices = ranges
                .iter()
                .map(|(owner, range)| guards[*owner].slice(range.clone()))
                .collect::<Result<Vec<_>, prelude::Error>>()?;
            let pairs = slices.into_iter().zip(&mut targets);
            Ok::<_, Error>(models::to_device(device, pairs)?)
        })?;
        Submitted::on(py, copy, &hosts)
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
        let copy = self.run(py, |context| {
            let pairs = items.iter_mut().map(|(source, target)| (&*source, target));
            models::copy(&mut context.device, pairs)
        })?;
        Submitted::new(py, copy)
    }
}

/// The device and host tensors of a batch, without the pairs that move no bytes.
fn moved<'a, 'py: 'a>(
    pairs: impl Iterator<Item = (&'a PyRef<'py, Tensor>, &'a PyRef<'py, Tensor>)>,
) -> PyResult<(Vec<models::Tensor>, Vec<HostView>)> {
    let pairs = pairs
        .map(|(placed, host)| Ok((placed.as_device()?.clone(), host.as_host()?.0.clone())))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((pairs.into_iter())
        .filter(|(placed, host)| nbytes(placed) != 0 || host.len() != 0)
        .unzip())
}

fn host_owners(hosts: &[HostView]) -> Vec<Arc<HostAllocation>> {
    let mut owners: Vec<_> = hosts.iter().map(|host| Arc::clone(&host.memory)).collect();
    owners.sort_by_key(|owner| Arc::as_ptr(owner).addr());
    owners.dedup_by(|a, b| Arc::ptr_eq(a, b));
    owners
}

fn owner_index(owners: &[Arc<HostAllocation>], memory: &Arc<HostAllocation>) -> usize {
    let addr = Arc::as_ptr(memory).addr();
    owners
        .binary_search_by_key(&addr, |owner| Arc::as_ptr(owner).addr())
        .expect("every host tensor's owner was collected")
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use pyo3::types::PyDict;
    use std::ffi::CStr;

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

    /// A batch copies rows between device tensors in place and its handle ends with the copies; no
    /// pairs end at once, and unequal lengths are refused with `ValueError`.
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

    /// A thread that holds the device is refused it again with `RuntimeError`, however it took it,
    /// until its call ends; another thread waits for its turn.
    #[test]
    fn refuses_reentry_until_call_ends() {
        Python::initialize();
        let device = open();
        let idle = |py: Python<'_>| device.run(py, |_| Ok::<_, Error>(()));
        let refused = |py: Python<'_>| {
            let lock = device.lock(py).map(drop);
            for error in [lock.unwrap_err(), idle(py).unwrap_err().into()] {
                assert!(error.is_instance_of::<PyRuntimeError>(py), "{error}");
            }
        };
        Python::attach(|py| {
            let held = device.lock(py).unwrap();
            refused(py);
            drop(held);
            thread::scope(|scope| {
                let ran = device.run(py, |_| {
                    Python::attach(refused);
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

    /// A placement takes distinct chips and a nonempty range of consecutive PEs within a chip, and
    /// refuses others with `ValueError`.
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

    /// A visible placement takes the `i`-th listed chip for position `i`, or the `i`-th installed
    /// chip while none is listed, reads the list as the runtime does and refuses a bad entry or a
    /// position past the chips it chose from.
    #[test]
    fn places_positions_on_visible_chips() {
        Python::initialize();
        let placed = |value: Option<&str>, positions: &[usize]| {
            let value = value.map(str::to_owned).ok_or(VarError::NotPresent);
            Placement::listed(value, || Ok(vec![4, 5, 6, 7]), positions)
                .map_err(|error| error.to_string())
        };
        let refused = |reason: &str| Err(reason.to_owned());
        assert_eq!(placed(None, &[0, 1]), Ok(vec![4, 5]));
        assert_eq!(placed(None, &[2, 3]), Ok(vec![6, 7]));
        assert_eq!(placed(Some(""), &[1]), Ok(vec![5]));
        assert_eq!(
            placed(None, &[4]),
            refused("IndexError: 4 chips are installed, none at position 4"),
        );
        assert_eq!(placed(Some("5,3"), &[0, 1]), Ok(vec![5, 3]));
        assert_eq!(placed(Some("5,3"), &[1]), Ok(vec![3]));
        assert_eq!(placed(Some(" 5, ,3,"), &[0, 1]), Ok(vec![5, 3]));
        assert_eq!(
            placed(Some("0-3"), &[0]),
            refused("ValueError: FURIOSA_VISIBLE_CHIPS: `0-3` is not a chip index"),
        );
        assert_eq!(
            placed(Some("5,a"), &[0]),
            refused("ValueError: FURIOSA_VISIBLE_CHIPS: `a` is not a chip index"),
        );
        assert_eq!(
            placed(Some("5,3"), &[2]),
            refused("IndexError: 2 chips are listed in FURIOSA_VISIBLE_CHIPS, none at position 2"),
        );
    }
}
