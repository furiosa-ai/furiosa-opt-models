//! Where a device opens, the opened device, and its batched copies.

use super::buffer::{HbmBuffer, HostBuffer, Running, Submitted};
use crate::{Context, Error, Shared};
use furiosa_opt_std::{ToPlacements, prelude};
use pyo3::exceptions::{PyIndexError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::HashSet;
use std::env::{self, VarError};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

/// Physical chips, in rank order, and the PEs used on each: where a `Device` opens.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine")]
#[derive(Clone, PartialEq)]
pub(crate) struct Placement(furiosa_opt_std::Placement);

impl Placement {
    /// The PEs of an RNGD chip.
    const PES: u8 = 8;
}

#[gen_stub_pymethods]
#[pymethods]
impl Placement {
    /// The distinct chips `chips`, in rank order, with the PEs `pes` on each.
    ///
    /// Raises:
    ///     ValueError: `chips` is empty or names a chip twice, or `pes` is no nonempty range of
    ///         consecutive PEs within a chip's 8.
    ///     OverflowError: A chip or PE index is past 255.
    #[new]
    fn new(
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        chips: Vec<u8>,
        #[gen_stub(override_type(type_repr = "range"))] pes: &Bound<'_, PyRange>,
    ) -> PyResult<Self> {
        let distinct = chips.iter().collect::<HashSet<_>>().len() == chips.len();
        if chips.is_empty() || !distinct {
            return Err(PyValueError::new_err(
                "chips must name one or more distinct chips",
            ));
        }
        let bound = |name: &str| pes.getattr(name)?.extract::<u8>();
        let step = pes.step()?;
        let pes = bound("start")?..bound("stop")?;
        if step != 1 || pes.is_empty() || pes.end > Self::PES {
            return Err(PyValueError::new_err(format!(
                "pes must be a nonempty range of consecutive PEs within a chip's {}",
                Self::PES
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
        positions: Vec<u8>,
        #[gen_stub(override_type(type_repr = "range"))] pes: &Bound<'_, PyRange>,
    ) -> PyResult<Self> {
        // The runtime lists the installed chips; one placement a chip and PE names each chip once.
        let installed = || {
            let topology = furiosa_opt_std::Topology { chips: 1, pes: 1 };
            let placements = <furiosa_opt_std::Topology as ToPlacements>::to_placements(&topology)
                .map_err(|why| PyOSError::new_err(why.to_string()))?;
            let mut chips: Vec<u8> = placements
                .into_iter()
                .flat_map(|placement| placement.chips)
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
        installed: impl FnOnce() -> PyResult<Vec<u8>>,
        positions: &[u8],
    ) -> PyResult<Vec<u8>> {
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
                entry.parse().map_err(|_| {
                    PyValueError::new_err(format!(
                        "FURIOSA_VISIBLE_CHIPS: `{entry}` is not a chip index"
                    ))
                })
            })
            .collect::<PyResult<Vec<u8>>>()?;
        let (chips, source) = if listed.is_empty() {
            (installed()?, "chips are installed")
        } else {
            (listed, "chips are listed in FURIOSA_VISIBLE_CHIPS")
        };
        positions
            .iter()
            .map(|&position| {
                chips.get(usize::from(position)).copied().ok_or_else(|| {
                    PyIndexError::new_err(format!(
                        "{} {source}, none at position {position}",
                        chips.len()
                    ))
                })
            })
            .collect()
    }
}

/// An opened device, which every tensor, buffer and cache on it keeps open; its memory sizes are
/// bytes per chip.
#[gen_stub_pyclass]
#[pyclass(module = "engine")]
#[derive(Clone)]
pub(crate) struct Device {
    pub(crate) shared: Shared,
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
        let opened = placement.clone();
        let placement = placement.0.clone();
        Ok(Self {
            shared: py.detach(|| Context::open(placement))?,
            placement: opened,
        })
    }

    /// The placement used to open this device.
    #[getter]
    fn placement(&self) -> Placement {
        self.placement.clone()
    }

    /// Total device memory in bytes per chip.
    #[getter]
    fn capacity(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(Context::lock(&self.shared, py).device.memory().capacity())
    }

    /// Unallocated device memory in bytes per chip.
    #[getter]
    fn available(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(Context::lock(&self.shared, py)
            .device
            .memory()
            .usage()
            .available)
    }

    /// Wait until every call submitted on the device before this one has ended.
    ///
    /// Raises:
    ///     RuntimeError: The device failed.
    fn synchronize(&self, py: Python<'_>) -> Result<(), Error> {
        Context::transfer(&self.shared, py, async |device| device.synchronize().await)
    }

    /// Copy each `(source, host)` pair on this device in one batch; return once submitted.
    ///
    /// Raises:
    ///     ValueError: A buffer lies on another device, a pair has unequal chip and host lengths,
    ///         or two destinations overlap in the same `HostBuffer`.
    ///     RuntimeError: A transfer, or a call that writes the bytes, failed before this returns;
    ///         the `Submitted` handle raises a later failure.
    fn to_host(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[tuple[HbmBuffer, HostBuffer]]",
            imports = ("collections.abc",)
        ))]
        pairs: Vec<(PyRef<'_, HbmBuffer>, PyRef<'_, HostBuffer>)>,
    ) -> PyResult<Submitted> {
        if pairs.is_empty() {
            return Submitted::new(py, Box::pin(std::future::ready(Ok(()))));
        }
        let owners = host_owners(pairs.iter().map(|(_, host)| Arc::clone(&host.memory)));
        let items = pairs
            .iter()
            .map(|(source, host)| {
                if !Arc::ptr_eq(&source.context, &self.shared) {
                    return Err(PyValueError::new_err("a buffer lies on another device"));
                }
                let buffer = source.inner.alias(..).map_err(Error::from)?;
                Ok((
                    buffer,
                    owner_index(&owners, &host.memory),
                    host.bytes.clone(),
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        drop(pairs);
        Submitted::new(
            py,
            Context::transfer(&self.shared, py, async move |device| {
                let mut guards = owners
                    .iter()
                    .map(|owner| owner.lock().unwrap_or_else(PoisonError::into_inner))
                    .collect::<Vec<_>>();
                let mut host_slices: Vec<Option<prelude::HostBufferSliceMut<'_>>> =
                    (0..items.len()).map(|_| None).collect();
                for (owner_idx, guard) in guards.iter_mut().enumerate() {
                    let mut entries: Vec<(usize, Range<usize>)> = items
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, (_, owner, range))| {
                            (*owner == owner_idx).then(|| (idx, range.clone()))
                        })
                        .collect();
                    entries.sort_by_key(|(_, range)| (range.start, range.end));
                    let mut rest = guard.slice_mut(..)?;
                    let mut cursor = 0;
                    for (idx, range) in entries {
                        if range.start < cursor {
                            return Err(prelude::Error::Invalid(
                                "batched host destinations overlap",
                            ));
                        }
                        let (_, tail) = rest.split_at(range.start - cursor)?;
                        let (piece, next) = tail.split_at(range.len())?;
                        rest = next;
                        cursor = range.end;
                        host_slices[idx] = Some(piece);
                    }
                }
                let batch = items.iter().zip(host_slices).map(|((source, _, _), host)| {
                    (source, host.expect("every pair receives a host slice"))
                });
                Ok::<Running, _>(Box::pin(device.pdma.to_host(batch).submit()))
            })?,
        )
    }

    /// Copy each `(host, target)` pair on this device in one batch; return once submitted.
    ///
    /// Raises:
    ///     ValueError: A buffer lies on another device, or a pair has unequal host and chip lengths.
    ///     RuntimeError: A transfer failed before this returns; the `Submitted` handle raises a
    ///         later failure.
    fn to_hbm(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[tuple[HostBuffer, HbmBuffer]]",
            imports = ("collections.abc",)
        ))]
        pairs: Vec<(PyRef<'_, HostBuffer>, PyRef<'_, HbmBuffer>)>,
    ) -> PyResult<Submitted> {
        if pairs.is_empty() {
            return Submitted::new(py, Box::pin(std::future::ready(Ok(()))));
        }
        let owners = host_owners(pairs.iter().map(|(host, _)| Arc::clone(&host.memory)));
        let mut items = pairs
            .iter()
            .map(|(host, target)| {
                if !Arc::ptr_eq(&target.context, &self.shared) {
                    return Err(PyValueError::new_err("a buffer lies on another device"));
                }
                let buffer = target.inner.alias(..).map_err(Error::from)?;
                Ok((
                    owner_index(&owners, &host.memory),
                    host.bytes.clone(),
                    buffer,
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        drop(pairs);
        Submitted::new(
            py,
            Context::transfer(&self.shared, py, async move |device| {
                let guards = owners
                    .iter()
                    .map(|owner| owner.lock().unwrap_or_else(PoisonError::into_inner))
                    .collect::<Vec<_>>();
                let batch = items
                    .iter_mut()
                    .map(|(owner, range, target)| {
                        Ok((guards[*owner].slice(range.clone())?, &mut *target))
                    })
                    .collect::<Result<Vec<_>, prelude::Error>>()?;
                Ok::<Running, _>(Box::pin(device.pdma.to_hbm(batch).submit()))
            })?,
        )
    }
}

fn host_owners(
    hosts: impl Iterator<Item = Arc<Mutex<prelude::HostBuffer>>>,
) -> Vec<Arc<Mutex<prelude::HostBuffer>>> {
    let mut owners: Vec<_> = hosts.collect();
    owners.sort_by_key(|owner| Arc::as_ptr(owner).addr());
    owners.dedup_by(|a, b| Arc::ptr_eq(a, b));
    owners
}

fn owner_index(
    owners: &[Arc<Mutex<prelude::HostBuffer>>],
    memory: &Arc<Mutex<prelude::HostBuffer>>,
) -> usize {
    let addr = Arc::as_ptr(memory).addr();
    owners
        .binary_search_by_key(&addr, |owner| Arc::as_ptr(owner).addr())
        .expect("every host buffer owner was collected")
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::tests::context;
    use pyo3::types::PyDict;
    use std::ffi::CStr;

    /// Run `code` with the `engine` module and an opened single-chip `device` in scope.
    pub(crate) fn run_on_device(code: &CStr) {
        Python::initialize();
        let context = context();
        Python::attach(|py| {
            let engine = PyModule::new(py, "engine").unwrap();
            crate::register(&engine).unwrap();
            let scope = PyDict::new(py);
            scope.set_item("engine", engine).unwrap();
            scope
                .set_item(
                    "device",
                    Py::new(
                        py,
                        Device {
                            shared: context,
                            placement: Placement(furiosa_opt_std::Placement {
                                chips: vec![0],
                                pes: 0..8,
                            }),
                        },
                    )
                    .unwrap(),
                )
                .unwrap();
            let result = py.run(code, Some(&scope), None);
            // Functions `code` defines hold `scope` as their globals; clearing it breaks that cycle,
            // so the device closes before the next test opens it.
            scope.clear();
            result.unwrap();
        });
    }

    /// A placement takes distinct chips and a nonempty range of consecutive PEs within a chip, and
    /// refuses others with `ValueError`.
    #[test]
    fn refuses_strided_pes() {
        Python::initialize();
        Python::attach(|py| {
            let placement = py.get_type::<Placement>();
            let pes = |start, stop, step| PyRange::new_with_step(py, start, stop, step).unwrap();
            assert!(placement.call1((vec![0u8, 1], pes(2, 6, 1))).is_ok());
            let refused = |chips: Vec<u8>, pes| {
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
        });
    }

    /// A visible placement takes the `i`-th listed chip for position `i`, or the `i`-th installed
    /// chip while none is listed, reads the list as the runtime does and refuses a bad entry or a
    /// position past the chips it chose from.
    #[test]
    fn places_positions_on_visible_chips() {
        Python::initialize();
        let placed = |value: Option<&str>, positions: &[u8]| {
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
