//! Thin bindings of cache-page geometry and plans; native tensor transfers own every copy.

use super::{Device, HostView, Submitted, Tensor, TensorMemory};
use crate::Error;
use crate::models::decoder::cache::{Cache, Spec};
use furiosa_opt_models::{self as models, Dtype};
use models::decoder::cache::transfer::{ClaimError, Layout, Pages, Pending, RecordError, Route};
use pyo3::exceptions::{PyBlockingIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyTuple};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::{Arc, Mutex, PoisonError};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PagePlan>()?;
    module.add_class::<PageLayout>()?;
    module.add_class::<PagePool>()?;
    module.add_class::<PageTransfer>()?;
    module.add_class::<PageCopies>()?;
    Ok(())
}

/// One validated page-copy operation, with named route and byte-range fields.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder.cache")]
pub(crate) struct PagePlan {
    group: usize,
    layer_index: usize,
    layer_id: usize,
    entry: usize,
    host_offset: usize,
    byte_length: usize,
}

#[gen_stub_pymethods]
#[pymethods]
impl PagePlan {
    #[getter]
    fn group(&self) -> usize {
        self.group
    }
    #[getter]
    fn layer_index(&self) -> usize {
        self.layer_index
    }
    #[getter]
    fn layer_id(&self) -> usize {
        self.layer_id
    }
    #[getter]
    fn entry(&self) -> usize {
        self.entry
    }
    #[getter]
    fn host_offset(&self) -> usize {
        self.host_offset
    }
    #[getter]
    fn byte_length(&self) -> usize {
        self.byte_length
    }
}

/// A model-neutral whole-entry layout, computed and validated by opt-models.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder.cache")]
pub(crate) struct PageLayout {
    layout: Layout,
    caches: Vec<Py<Cache>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PageLayout {
    /// Describe specs before allocating device caches.
    #[staticmethod]
    fn from_specs(
        specs: Vec<PyRef<'_, Spec>>,
        counts: Vec<usize>,
        chips: usize,
    ) -> Result<Self, Error> {
        let specs = specs
            .iter()
            .map(|spec| models::decoder::cache::Spec::from(&**spec))
            .collect::<Vec<_>>();
        Ok(Self {
            layout: Layout::new(&specs, &counts, chips)?,
            caches: Vec::new(),
        })
    }

    /// Describe distinct allocated caches, including unequal entry counts.
    #[staticmethod]
    fn of(caches: Vec<PyRef<'_, Cache>>, chips: usize) -> Result<Self, Error> {
        let refs = caches.iter().map(|cache| &cache.0).collect::<Vec<_>>();
        let layout = Layout::of(&refs, chips)?;
        let caches = caches.into_iter().map(Into::into).collect();
        Ok(Self { layout, caches })
    }

    #[getter]
    #[gen_stub(override_return_type(type_repr = "tuple[furiosa_opt_models.decoder.Cache, ...]", imports = ("furiosa_opt_models",)))]
    fn caches<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.caches.iter().map(|cache| cache.clone_ref(py)))
    }

    #[getter]
    #[gen_stub(override_return_type(type_repr = "tuple[tuple[tuple[int, int], ...], ...]"))]
    fn layer_ranges<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let groups = self
            .layout
            .ranges()
            .into_iter()
            .map(|ranges| PyTuple::new(py, ranges))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, groups)
    }
    #[getter]
    fn buffer_bytes(&self) -> usize {
        self.layout.bytes()
    }
    #[getter]
    fn chips(&self) -> usize {
        self.layout.chips()
    }
    #[getter]
    fn fingerprint(&self) -> Result<String, Error> {
        self.layout.fingerprint().map_err(Into::into)
    }

    /// Inspect a validated plan without slicing tensors or opening a device.
    /// Each entry names its group, layer index and ID, cache entry, host offset and byte length.
    #[pyo3(signature = (pages, count, *, loading=true, layer_id=None))]
    fn plan(
        &self,
        pages: Vec<(i64, Vec<(i64, i64)>)>,
        count: usize,
        loading: bool,
        layer_id: Option<usize>,
    ) -> Result<Vec<PagePlan>, Error> {
        let routes = routes(pages);
        Ok(self
            .layout
            .plan(&routes, count, loading, layer_id)?
            .into_iter()
            .map(|copy| PagePlan {
                group: copy.key.group,
                layer_index: copy.layer_index,
                layer_id: copy.key.layer,
                entry: copy.key.entry,
                host_offset: copy.host.start,
                byte_length: copy.host.len(),
            })
            .collect())
    }
}

/// One continuous pinned host tensor, with native page bounds and stable region addresses.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder.cache")]
pub(crate) struct PagePool {
    geometry: Pages,
    view: HostView,
    address: usize,
}

#[gen_stub_pymethods]
#[pymethods]
impl PagePool {
    #[new]
    fn new(py: Python<'_>, buffer_bytes: usize, buffer_count: usize) -> Result<Self, Error> {
        let geometry = Pages::new(buffer_bytes, buffer_count)?;
        let buffer = py.detach(|| furiosa_opt_std::prelude::HostBuffer::zero(geometry.total()))?;
        let view = HostView::from(buffer);
        if !view.is_pinned(py) {
            return Err(PyRuntimeError::new_err(
                "KV storage adapters require page-locked host memory",
            )
            .into());
        }
        // The allocation never resizes and this object owns it. Foreign registrations must
        // retain this object until deregistration, as the framework adapters do.
        let address = view.export(py)?.expose_provenance();
        view.memory.release();
        Ok(Self {
            geometry,
            view,
            address,
        })
    }

    #[staticmethod]
    fn buffer_count_for_budget(buffer_bytes: usize, budget_bytes: usize) -> Result<usize, Error> {
        Pages::for_budget(buffer_bytes, budget_bytes).map_err(Into::into)
    }
    fn __len__(&self) -> usize {
        self.geometry.count()
    }
    #[getter]
    fn buffer_bytes(&self) -> usize {
        self.geometry.bytes()
    }
    #[getter]
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.host.Dram]", imports = ("furiosa_opt_models",)))]
    fn tensor(&self) -> Tensor {
        host_tensor(self.view.clone())
    }
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.host.Dram]", imports = ("furiosa_opt_models",)))]
    fn buffer(&self, index: usize) -> Result<Tensor, Error> {
        Ok(host_tensor(self.view.slice(self.geometry.range(index)?)))
    }
    #[gen_stub(override_return_type(type_repr = "list[furiosa_opt_models.Tensor[furiosa_opt_models.host.Dram]]", imports = ("furiosa_opt_models",)))]
    fn buffers(&self, indices: Vec<usize>) -> Result<Vec<Tensor>, Error> {
        let ranges = indices
            .into_iter()
            .map(|index| self.geometry.range(index))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ranges
            .into_iter()
            .map(|range| host_tensor(self.view.slice(range)))
            .collect())
    }
    /// Return the address and byte size of one pinned page.
    fn region(&self, index: usize) -> Result<(usize, usize), Error> {
        let range = self.geometry.range(index)?;
        let address = self.address.checked_add(range.start).ok_or_else(|| {
            Error::from(std::io::Error::other("host page address overflows usize"))
        })?;
        Ok((address, range.len()))
    }
    fn regions(&self) -> Vec<(usize, usize)> {
        (0..self.geometry.count())
            .map(|page| {
                (
                    self.address + page * self.geometry.bytes(),
                    self.geometry.bytes(),
                )
            })
            .collect()
    }
}

fn host_tensor(view: HostView) -> Tensor {
    let shape = vec![view.len()];
    Tensor(TensorMemory::Host {
        view,
        shape,
        dtype: Dtype::U8,
    })
}

/// A native completion plus its Python I/O owners; owners end at the same boundary as before.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder.cache")]
#[derive(Clone)]
pub(crate) struct PageTransfer {
    copy: Submitted,
    owners: Arc<Mutex<Option<Py<PyAny>>>>,
}

impl PageTransfer {
    fn owned(copy: Submitted, owner: Py<PyAny>) -> Self {
        Self {
            copy,
            owners: Arc::new(Mutex::new(Some(owner))),
        }
    }
    fn identity(&self) -> usize {
        Arc::as_ptr(&self.owners).addr()
    }
    fn finish(&self) {
        let owners = self
            .owners
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        // A Python destructor may reenter the caller; never hold this mutex while dropping it.
        drop(owners);
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PageTransfer {
    #[new]
    fn new(copy: &Submitted, owner: Py<PyAny>) -> Self {
        Self::owned(copy.clone(), owner)
    }
    fn done(&self, py: Python<'_>) -> PyResult<bool> {
        if self.copy.done(py)? {
            self.finish();
            Ok(true)
        } else {
            Ok(false)
        }
    }
    fn wait(&self, py: Python<'_>) -> PyResult<()> {
        let result = self.copy.wait(py);
        self.finish();
        result
    }
}

/// Native route planning and one batched tensor transfer. No worker or runtime is created here.
#[gen_stub_pyclass]
#[pyclass(module = "furiosa_opt_models.decoder.cache")]
pub(crate) struct PageCopies {
    layout: Py<PageLayout>,
    layers: Vec<Vec<models::Tensor>>,
    pending: Pending<PageTransfer>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PageCopies {
    #[new]
    #[pyo3(signature = (caches, device, *, layout=None))]
    fn new(
        py: Python<'_>,
        caches: Vec<PyRef<'_, Cache>>,
        device: &Device,
        layout: Option<Py<PageLayout>>,
    ) -> Result<Self, Error> {
        let chips = device.placement.chip_count();
        let refs = caches.iter().map(|cache| &cache.0).collect::<Vec<_>>();
        // Validate object identity even when only a subset appears in a supplied layout.
        let actual = Layout::of(&refs, chips)?;
        let (layout, selected) = match layout {
            Some(layout) => {
                let held = layout.borrow(py);
                let (expected, selected) = if held.caches.is_empty() {
                    (
                        actual,
                        caches
                            .iter()
                            .map(|cache| cache.0.layers().to_vec())
                            .collect(),
                    )
                } else {
                    if held.caches.iter().any(|selected| {
                        !caches
                            .iter()
                            .any(|cache| cache.as_ptr() == selected.as_ptr())
                    }) {
                        return Err(PyValueError::new_err(
                            "page layout names a cache outside this device cache set",
                        )
                        .into());
                    }
                    let borrowed = held
                        .caches
                        .iter()
                        .map(|cache| cache.borrow(py))
                        .collect::<Vec<_>>();
                    let refs = borrowed.iter().map(|cache| &cache.0).collect::<Vec<_>>();
                    (
                        Layout::of(&refs, chips)?,
                        borrowed
                            .iter()
                            .map(|cache| cache.0.layers().to_vec())
                            .collect(),
                    )
                };
                if held.layout != expected {
                    return Err(PyValueError::new_err(
                        "page layout differs from cache geometry and device placement",
                    )
                    .into());
                }
                drop(held);
                (layout, selected)
            }
            None => {
                let selected = caches
                    .iter()
                    .map(|cache| cache.0.layers().to_vec())
                    .collect();
                let caches = caches.into_iter().map(Into::into).collect();
                (
                    Py::new(
                        py,
                        PageLayout {
                            layout: actual,
                            caches,
                        },
                    )?,
                    selected,
                )
            }
        };
        Ok(Self {
            layout,
            layers: selected,
            pending: Pending::default(),
        })
    }

    #[getter]
    fn layout(&self, py: Python<'_>) -> Py<PageLayout> {
        self.layout.clone_ref(py)
    }

    #[pyo3(signature = (device, host, count, pages, owner, *, layer_id=None))]
    fn copy_in(
        &mut self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.host.Dram]", imports = ("furiosa_opt_models",)))]
        host: &Tensor,
        count: usize,
        pages: Vec<(i64, Vec<(i64, i64)>)>,
        owner: Py<PyAny>,
        layer_id: Option<usize>,
    ) -> PyResult<PageTransfer> {
        self.submit(py, device, host, count, pages, owner, true, layer_id)
    }

    #[pyo3(signature = (device, host, count, pages, owner, *, layer_id=None))]
    fn copy_out(
        &mut self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.host.Dram]", imports = ("furiosa_opt_models",)))]
        host: &Tensor,
        count: usize,
        pages: Vec<(i64, Vec<(i64, i64)>)>,
        owner: Py<PyAny>,
        layer_id: Option<usize>,
    ) -> PyResult<PageTransfer> {
        self.submit(py, device, host, count, pages, owner, false, layer_id)
    }

    fn shutdown(&mut self, py: Python<'_>) -> PyResult<()> {
        let copies = self.pending.close(PageTransfer::identity);
        let mut failure = None;
        for copy in copies {
            if let Err(error) = copy.wait(py) {
                failure.get_or_insert(error);
            }
        }
        failure.map_or(Ok(()), Err)
    }
}

impl PageCopies {
    fn submit(
        &mut self,
        py: Python<'_>,
        device: &Device,
        host: &Tensor,
        count: usize,
        pages: Vec<(i64, Vec<(i64, i64)>)>,
        owner: Py<PyAny>,
        loading: bool,
        layer_id: Option<usize>,
    ) -> PyResult<PageTransfer> {
        let layout = self.layout.borrow(py);
        if layout.layout.chips() != device.placement.chip_count() {
            return Err(PyValueError::new_err(
                "page layout differs from device placement",
            ));
        }
        let held = host.as_host()?.0;
        if layout.layout.bytes().checked_mul(count) != Some(held.len()) {
            return Err(PyValueError::new_err(
                "host page size differs from the cache page layout",
            ));
        }
        let plan = layout
            .layout
            .plan(&routes(pages), count, loading, layer_id)
            .map_err(Error::from)?;
        self.pending
            .check(&plan, PageTransfer::identity, |copy| copy.done(py))
            .map_err(|error| match error {
                ClaimError::Closed => PyRuntimeError::new_err("cache page transfers are shut down"),
                ClaimError::Busy => {
                    PyBlockingIOError::new_err("cache transfer overlaps an in-flight layer entry")
                }
                ClaimError::Transfer(error) => error,
            })?;
        let mut tensors = Vec::with_capacity(plan.len());
        let mut hosts = Vec::with_capacity(plan.len());
        for copy in &plan {
            tensors.push(
                self.layers[copy.key.group][copy.layer_index]
                    .slice(copy.key.entry..copy.key.entry + 1)
                    .map_err(Error::from)?,
            );
            hosts.push(held.slice(copy.host.clone()));
        }
        drop(layout);
        let copy = if loading {
            device.upload_views(py, tensors, hosts)?
        } else {
            device.download_views(py, tensors, hosts)?
        };
        let transfer = PageTransfer::owned(copy, owner);
        match self.pending.record(&plan, transfer.clone()) {
            Ok(()) => {}
            Err(RecordError::Closed) => {
                transfer.wait(py)?;
                return Err(PyRuntimeError::new_err(
                    "cache page transfers are shut down",
                ));
            }
        }
        Ok(transfer)
    }
}

fn routes(pages: Vec<(i64, Vec<(i64, i64)>)>) -> Vec<Route> {
    pages
        .into_iter()
        .map(|(page, entries)| Route { page, entries })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::Poll;

    #[test]
    fn retains_python_owners_until_native_terminal_completion() {
        Python::initialize();
        for failure in [false, true] {
            Python::attach(|py| {
                let code = std::ffi::CString::new("class Owner: pass\n").unwrap();
                let module = PyModule::from_code(py, &code, c"owners.py", c"owners").unwrap();
                let owner = module.getattr("Owner").unwrap().call0().unwrap();
                let weak = py
                    .import("weakref")
                    .unwrap()
                    .getattr("ref")
                    .unwrap()
                    .call1((&owner,))
                    .unwrap();
                let ready = Arc::new(AtomicBool::new(false));
                let complete = Arc::clone(&ready);
                let copy = Submitted::new(
                    py,
                    std::future::poll_fn(move |_| {
                        if !complete.load(Ordering::Acquire) {
                            return Poll::Pending;
                        }
                        if failure {
                            Poll::Ready(Err(PyRuntimeError::new_err("terminal copy failure")))
                        } else {
                            Poll::Ready(Ok::<_, PyErr>(()))
                        }
                    }),
                )
                .unwrap();
                let transfer = PageTransfer::owned(copy, owner.unbind());
                assert!(!transfer.done(py).unwrap());
                assert!(!weak.call0().unwrap().is_none());
                ready.store(true, Ordering::Release);
                if failure {
                    assert!(transfer.wait(py).is_err());
                } else {
                    assert!(transfer.done(py).unwrap());
                }
                assert!(weak.call0().unwrap().is_none());
            });
        }
    }
}
