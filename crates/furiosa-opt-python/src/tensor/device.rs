//! The opened device, its batched copies, and where it opens.

use super::Tensor;
use super::host::{HostAllocation, HostView, Submitted};
use crate::Error;
use furiosa_opt_models as models;
use furiosa_opt_std::prelude;
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::HashSet;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, ThreadId};
use tokio::runtime::Runtime;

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
    device: Mutex<prelude::Device>,
    /// The thread that holds `device`.
    holder: Mutex<Option<ThreadId>>,
    /// Drives the transfers and calls of the thread that holds `device`.
    runtime: Runtime,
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
        let (mut targets, hosts) = Self::moved(pairs.iter().map(|(host, target)| (target, host)))?;
        drop(pairs);
        if hosts.is_empty() {
            return Ok(Submitted::ended());
        }
        let (owners, ranges) = Self::owners(&hosts);
        let copy = self.block_on(py, async move |device| {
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
        let (sources, hosts) = Self::moved(pairs.iter().map(|(source, host)| (source, host)))?;
        drop(pairs);
        if hosts.is_empty() {
            return Ok(Submitted::ended());
        }
        let (owners, ranges) = Self::owners(&hosts);
        let copy = self.block_on(py, async move |device| {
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
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        Ok(Self {
            device: Mutex::new(device),
            holder: Mutex::default(),
            runtime,
            placement,
        })
    }

    /// Runs `task` on the device in its turn, without the GIL; refuses a thread that already holds
    /// the device, which would wait for itself.
    pub(crate) fn with<T: Send, E: Into<Error> + Send>(
        &self,
        py: Python<'_>,
        task: impl FnOnce(&mut prelude::Device) -> Result<T, E> + Send,
    ) -> Result<T, Error> {
        let holder = *self.holder.lock().unwrap_or_else(PoisonError::into_inner);
        if holder == Some(thread::current().id()) {
            return Err(PyRuntimeError::new_err(
                "cannot reenter a device while this thread runs a call on it",
            )
            .into());
        }
        let outcome = py.detach(|| {
            let _entered = self.runtime.enter();
            task(&mut Guard::new(self).device)
        });
        outcome.map_err(Into::into)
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

    /// The device and host tensors of a batch, without the pairs that move no bytes.
    fn moved<'a, 'py: 'a>(
        pairs: impl Iterator<Item = (&'a PyRef<'py, Tensor>, &'a PyRef<'py, Tensor>)>,
    ) -> PyResult<(Vec<models::Tensor>, Vec<HostView>)> {
        let pairs = pairs
            .map(|(placed, host)| Ok((placed.as_device()?.clone(), host.as_host()?.0.clone())))
            .collect::<PyResult<Vec<_>>>()?;
        Ok((pairs.into_iter())
            .filter(|(placed, host)| placed.nbytes() != 0 || host.len() != 0)
            .unzip())
    }

    /// The distinct allocations of `hosts` in address order, which every batch locks them in, and each
    /// one's place among them and bytes of it.
    fn owners(hosts: &[HostView]) -> (Vec<Arc<HostAllocation>>, Vec<(usize, Range<usize>)>) {
        let address = |owner: &Arc<HostAllocation>| Arc::as_ptr(owner).addr();
        let mut owners: Vec<_> = hosts.iter().map(|host| Arc::clone(&host.memory)).collect();
        owners.sort_by_key(address);
        owners.dedup_by(|a, b| Arc::ptr_eq(a, b));
        let ranges = (hosts.iter())
            .map(|host| {
                let owner = owners.binary_search_by_key(&address(&host.memory), address);
                let owner = owner.expect("every host tensor's owner was collected");
                (owner, host.bytes.clone())
            })
            .collect();
        (owners, ranges)
    }
}

/// The device while one thread holds it, whose ID `holder` names for as long.
struct Guard<'a> {
    device: MutexGuard<'a, prelude::Device>,
    holder: &'a Mutex<Option<ThreadId>>,
}

impl<'a> Guard<'a> {
    fn new(Device { device, holder, .. }: &'a Device) -> Self {
        // A panicked call leaves the device usable, so later calls still run.
        let device = device.lock().unwrap_or_else(PoisonError::into_inner);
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
}
