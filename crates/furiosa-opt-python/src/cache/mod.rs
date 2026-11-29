//! Python bindings for pinned host-pool slots and transfer submission.

use std::collections::{BTreeMap, HashSet};
use std::ffi::c_int;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use furiosa_opt_std::prelude::HostBuffer;
use pyo3::exceptions::{PyBlockingIOError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyMemoryView;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use crate::Context;
use crate::decoder::Cache;

mod huge;
mod layout;
mod queue;
mod staging;

use layout::TransferLayout;
use queue::{Chunk, Completion, Core, DevicePage, Pool, Queue, Slot, Transfers};

const ALLOCATORS: usize = 8;
const ALLOCATION_GROUP_BYTES: usize = 256 << 20;

/// Python handle for asynchronous device-cache copies. Submit calls from one caller at a time;
/// returned `Copy` handles can be waited or queried from worker threads.
///
/// `copy_in` and `copy_out` return a `Copy` handle without waiting for its DMA. The caller owns
/// host-slot and device-page lifetimes: before submitting work that reuses either, it must wait
/// for the earlier `Copy` to finish. An in-flight device-page overlap through this copier raises
/// `BlockingIOError` and queues no work; host-slot reuse is serialized by its per-slot gate. Page
/// reservations are local to this copier. Callers using multiple copiers over one cache must
/// coordinate writes to the same layer and device block with every other transfer touching it.
/// A failed copy leaves its device pages unavailable for this copier's lifetime.
/// Device-to-host DMA reads the selected HBM ranges, so the runtime orders it after earlier writes
/// to those ranges; the API does not need a separate serving `Forward` token. Keep the device pages
/// assigned until the returned `Copy` finishes because the queue submits DMA asynchronously.
/// Coalescing gathers or scatters through temporary pinned buffers to reduce DMA commands.
/// Routes number groups from zero in the layout's selected logical-group order.
#[gen_stub_pyclass]
#[pyclass(name = "Copier", module = "engine")]
pub(crate) struct PyCopier {
    core: Arc<Core>,
    queue: Queue,
    pending: Transfers,
}

/// Immutable cache-page byte layout shared by copiers and host pools.
#[gen_stub_pyclass]
#[pyclass(name = "TransferLayout", module = "engine", frozen)]
pub(crate) struct PyTransferLayout {
    layout: Arc<TransferLayout>,
}

/// A pool that owns page-locked host slots for one transfer layout.
#[gen_stub_pyclass]
#[pyclass(name = "HostPool", module = "engine", frozen)]
pub(crate) struct PyHostPool {
    pool: Arc<Pool>,
}

/// The buffer exporter retained by a slot's memoryviews until the last view is released.
#[pyclass(frozen)]
struct HostSlotAccess {
    pool: Arc<Pool>,
    index: usize,
}

/// Completion handle for asynchronous cache copies.
#[gen_stub_pyclass]
#[pyclass(name = "Copy", module = "engine", frozen)]
#[derive(Clone)]
pub(crate) struct PyCopy(Arc<Completion>);

impl Drop for HostSlotAccess {
    fn drop(&mut self) {
        self.pool.slots[self.index].release_lease();
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyCopier {
    /// Bind a transfer queue to an allocated decoder cache.
    ///
    /// By default the copier uses every cache logical group in ascending ID order. Pass a layout
    /// from `Cache.layout` to transfer only selected groups or use a custom group order. Page
    /// routes use group indexes in that layout's group order.
    ///
    /// Raises:
    ///     ValueError: The layout does not match complete logical groups and page geometry of the
    ///         cache.
    #[new]
    #[pyo3(signature = (cache, *, layout=None))]
    fn new(py: Python<'_>, cache: &Cache, layout: Option<&PyTransferLayout>) -> PyResult<Self> {
        let layout = match layout {
            Some(layout) => {
                layout.validate_for_cache(py, cache)?;
                Arc::clone(&layout.layout)
            }
            None => transfer_layout_for_cache(py, cache, None)?.layout,
        };
        let layers = layout
            .layers
            .iter()
            .map(|entry| {
                cache.inner.layers()[entry.id]
                    .alias(..)
                    .map_err(crate::Error::from)
            })
            .collect::<Result<Vec<_>, crate::Error>>()?;
        let core = Arc::new(Core {
            context: Arc::clone(&cache.context),
            layers,
            layout,
            blocks: cache.inner.blocks(),
        });
        let queue = Queue::start(Arc::clone(&core)).map_err(crate::Error::from)?;
        Ok(Self {
            core,
            queue,
            pending: Transfers::default(),
        })
    }

    /// Queue device-to-host copies for host slots and their `(group, device_block)` routes.
    ///
    /// The runtime tracks reads of the selected HBM ranges and orders them after earlier writes
    /// to those ranges. Keep each source page assigned until the returned copy completes.
    #[pyo3(signature = (pages, host, *, coalesce=false))]
    fn copy_out(
        &mut self,
        pages: Vec<(usize, Vec<(usize, u32)>)>,
        host: PyRef<'_, PyHostPool>,
        coalesce: bool,
    ) -> PyResult<PyCopy> {
        self.submit(pages, &host.pool, false, coalesce)
    }

    /// Queue host-to-device copies for host slots and their `(group, device_block)` routes.
    #[pyo3(signature = (pages, host, *, coalesce=false))]
    fn copy_in(
        &mut self,
        pages: Vec<(usize, Vec<(usize, u32)>)>,
        host: PyRef<'_, PyHostPool>,
        coalesce: bool,
    ) -> PyResult<PyCopy> {
        self.submit(pages, &host.pool, true, coalesce)
    }

    /// Wait for every submitted copy and stop the workers. Drop all host-slot access leases first.
    fn shutdown(&mut self, py: Python<'_>) -> PyResult<()> {
        let result = py.detach(|| {
            let result = self.pending.drain();
            self.queue.shutdown();
            result
        });
        result.map_err(crate::Error::from)?;
        Ok(())
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyTransferLayout {
    /// Bytes in one host slot.
    #[getter]
    fn slot_bytes(&self) -> usize {
        self.layout.slot_bytes
    }

    /// Host-slot byte offsets and lengths in transfer group and layer order.
    #[getter]
    fn layer_ranges(&self) -> Vec<Vec<(usize, usize)>> {
        self.layout
            .groups
            .iter()
            .map(|group| {
                group
                    .clone()
                    .map(|layer| {
                        let range = &self.layout.layers[layer].host_range;
                        (range.start, range.len())
                    })
                    .collect()
            })
            .collect()
    }
}

impl PyTransferLayout {
    /// Check that each packed group is a complete logical group of this cache.
    fn validate_for_cache(&self, py: Python<'_>, cache: &Cache) -> PyResult<()> {
        let cache_groups = logical_layer_groups(cache);
        let mut selected_groups = Vec::with_capacity(self.layout.groups.len());
        for group in &self.layout.groups {
            let layer_ids = self.layout.layers[group.clone()]
                .iter()
                .map(|layer| layer.id)
                .collect::<HashSet<_>>();
            let logical_group = cache_groups
                .iter()
                .find(|(_, layers)| {
                    layers.len() == layer_ids.len()
                        && layers.iter().all(|layer| layer_ids.contains(layer))
                })
                .map(|(logical_group, _)| *logical_group)
                .ok_or_else(|| {
                    PyValueError::new_err(
                        "transfer layout groups must match complete cache logical groups",
                    )
                })?;
            selected_groups.push(logical_group);
        }
        if selected_groups
            .iter()
            .copied()
            .collect::<HashSet<_>>()
            .len()
            != selected_groups.len()
        {
            return Err(PyValueError::new_err(
                "transfer layout repeats a cache logical group",
            ));
        }

        let expected = transfer_layout_for_cache(py, cache, Some(selected_groups))?;
        if !Arc::ptr_eq(&expected.layout, &self.layout) {
            return Err(PyValueError::new_err(
                "transfer layout does not match decoder cache page geometry",
            ));
        }
        Ok(())
    }
}

fn logical_layer_groups(cache: &Cache) -> Vec<(usize, Vec<usize>)> {
    let mut groups = BTreeMap::<usize, Vec<usize>>::new();
    for group in &cache.inner.spec().groups {
        groups
            .entry(group.logical_group)
            .or_default()
            .extend(group.layers.iter().copied());
    }
    groups.into_iter().collect()
}

pub(crate) fn transfer_layout_for_cache(
    py: Python<'_>,
    cache: &Cache,
    logical_groups: Option<Vec<usize>>,
) -> PyResult<PyTransferLayout> {
    let available = logical_layer_groups(cache);
    let selected = match logical_groups {
        Some(logical_groups) => {
            let mut seen = HashSet::with_capacity(logical_groups.len());
            logical_groups
                .into_iter()
                .map(|logical_group| {
                    if !seen.insert(logical_group) {
                        return Err(PyValueError::new_err(format!(
                            "cache layout repeats logical group {logical_group}"
                        )));
                    }
                    available
                        .iter()
                        .find(|(available, _)| *available == logical_group)
                        .map(|(_, layers)| layers.clone())
                        .ok_or_else(|| {
                            PyValueError::new_err(format!(
                                "cache has no logical group {logical_group}"
                            ))
                        })
                })
                .collect::<PyResult<Vec<_>>>()?
        }
        None => available.iter().map(|(_, layers)| layers.clone()).collect(),
    };
    let chips = usize::from(Context::lock(&cache.context, py).device.topology().chips);
    let layout = layout::pack(cache.inner.layer_page_bytes(), &selected, chips)
        .map_err(PyValueError::new_err)?;
    Ok(PyTransferLayout { layout })
}

impl PyCopier {
    fn submit(
        &mut self,
        mut pages: Vec<(usize, Vec<(usize, u32)>)>,
        pool: &Arc<Pool>,
        loading: bool,
        coalesce: bool,
    ) -> PyResult<PyCopy> {
        if !Arc::ptr_eq(&pool.layout, &self.core.layout) {
            return Err(PyValueError::new_err(
                "host pool transfer layout does not match copier layout",
            ));
        }
        if !loading {
            let mut host_slots = HashSet::new();
            for (slot, _) in &pages {
                if !host_slots.insert(*slot) {
                    return Err(PyValueError::new_err(format!(
                        "cache store repeats host slot {slot}"
                    )));
                }
            }
        }

        let mut device_pages = Vec::new();
        for (slot, routes) in &mut pages {
            if *slot >= pool.slots.len() {
                return Err(PyValueError::new_err(format!(
                    "cache transfer names host slot {slot}, but host pool has {} slots",
                    pool.slots.len()
                )));
            }
            if routes.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "cache transfer for host slot {slot} has no device routes"
                )));
            }
            // Adapters commonly emit routes in copier order; keep that path to one scan.
            if !routes.windows(2).all(|pair| pair[0].0 < pair[1].0) {
                routes.sort_unstable_by_key(|&(group, _)| group);
                if let Some(pair) = routes.windows(2).find(|pair| pair[0].0 == pair[1].0) {
                    return Err(PyValueError::new_err(format!(
                        "cache transfer for host slot {slot} repeats group {}",
                        pair[0].0
                    )));
                }
            }
            for &(group, block) in routes.iter() {
                if group >= self.core.layout.groups.len() {
                    return Err(PyValueError::new_err(format!(
                        "cache transfer names unknown group {group}"
                    )));
                }
                if block as usize >= self.core.blocks {
                    return Err(PyValueError::new_err(format!(
                        "cache transfer for host slot {slot} names block {block} outside group {group}"
                    )));
                }
                device_pages.push(DevicePage(group, block));
            }
        }
        device_pages.sort_unstable();
        for pair in device_pages.windows(2) {
            if pair[0] != pair[1] || !loading {
                continue;
            }
            let DevicePage(group, block) = pair[0];
            return Err(PyValueError::new_err(format!(
                "cache load writes group {group} block {block} more than once"
            )));
        }
        device_pages.dedup();
        if self
            .pending
            .conflicts(&device_pages)
            .map_err(crate::Error::from)?
        {
            return Err(PyBlockingIOError::new_err(
                "cache transfer overlaps an in-flight device page; wait for the prior Copy before reusing it",
            ));
        }

        let completion = Arc::new(Completion::submitted());
        let chunks = Chunk::split(pages, pool, loading, coalesce, &completion);
        let mut chunks = chunks.into_iter();
        let mut submitted = false;
        while let Some(chunk) = chunks.next() {
            if let Err(error) = self.queue.send(chunk) {
                for chunk in chunks {
                    chunk.fail(io::Error::other(error.to_string()));
                }
                let error = match completion.done(None) {
                    Ok(_) => error,
                    Err(drain_error) => io::Error::new(
                        error.kind(),
                        format!(
                            "{error}; draining earlier cache copies also failed: {drain_error}"
                        ),
                    ),
                };
                // Earlier chunks may have touched these pages even though this request failed.
                if submitted {
                    self.pending.insert(&device_pages, Arc::clone(&completion));
                }
                return Err(crate::Error::from(error).into());
            }
            submitted = true;
        }
        self.pending.insert(&device_pages, Arc::clone(&completion));
        Ok(PyCopy(completion))
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyHostPool {
    /// Allocate pinned host slots for the given transfer layout.
    #[new]
    fn new(py: Python<'_>, layout: &PyTransferLayout, slots: usize) -> PyResult<Self> {
        let slot_bytes = layout.layout.slot_bytes;
        if slots == 0 {
            return Err(PyValueError::new_err("host pool needs at least one slot"));
        }
        let total = slots
            .checked_mul(slot_bytes)
            .ok_or_else(|| PyValueError::new_err("host pool allocation size overflows"))?;
        let slots_per_group = (ALLOCATION_GROUP_BYTES / slot_bytes).max(1);
        let allocator_count = ((slots - 1) / slots_per_group + 1).min(ALLOCATORS);
        let next = AtomicUsize::new(0);
        let allocate = || -> io::Result<Vec<(usize, Vec<HostBuffer>)>> {
            let mut groups = Vec::new();
            loop {
                let first = next.fetch_add(slots_per_group, Ordering::Relaxed);
                if first >= slots {
                    break;
                }
                let count = slots_per_group.min(slots - first);
                // Faulting and releasing THPs compacts memory before the dma-heap allocates slots.
                drop(huge::Pages::fault(count * slot_bytes)?);
                let pinned = (0..count)
                    .map(|_| {
                        let buffer = HostBuffer::zero(slot_bytes);
                        if !buffer.is_pinned() {
                            return Err(io::Error::other(
                                "the runtime did not provide page-locked host memory",
                            ));
                        }
                        Ok(buffer)
                    })
                    .collect::<io::Result<Vec<_>>>()?;
                groups.push((first, pinned));
            }
            Ok(groups)
        };
        let mut groups = py
            .detach(|| {
                std::thread::scope(|scope| {
                    let allocators = (0..allocator_count)
                        .map(|_| std::thread::Builder::new().spawn_scoped(scope, allocate))
                        .collect::<io::Result<Vec<_>>>()?;
                    let mut groups = Vec::new();
                    for allocator in allocators {
                        groups.extend(
                            allocator.join().map_err(|_| {
                                io::Error::other("a host slot allocator panicked")
                            })??,
                        );
                    }
                    groups.sort_unstable_by_key(|(first, _)| *first);
                    Ok::<_, io::Error>(groups)
                })
            })
            .map_err(crate::Error::from)?;
        let allocated = groups.iter().map(|(_, slots)| slots.len()).sum::<usize>();
        if allocated != slots || total != allocated * slot_bytes {
            return Err(PyValueError::new_err("host pool allocation is incomplete"));
        }
        let slots = groups
            .iter_mut()
            .flat_map(|(_, buffers)| std::mem::take(buffers))
            .map(Slot::new)
            .collect();
        Ok(Self {
            pool: Arc::new(Pool::new(slots, Arc::clone(&layout.layout))),
        })
    }

    /// Bytes in one slot.
    #[getter]
    fn slot_bytes(&self) -> usize {
        self.pool.layout.slot_bytes
    }

    /// Borrow one slot as a writable memoryview. DMA waits until every view of this borrow is
    /// released. Coordinate other host users yourself and wait for relevant copies before reuse.
    #[gen_stub(override_return_type(type_repr = "builtins.memoryview"))]
    fn access<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyMemoryView>> {
        let slot = self
            .pool
            .slots
            .get(index)
            .ok_or_else(|| PyValueError::new_err("host slot is outside the pool"))?;
        py.detach(|| slot.acquire_lease())
            .map_err(crate::Error::from)?;
        let lease = Bound::new(
            py,
            HostSlotAccess {
                pool: Arc::clone(&self.pool),
                index,
            },
        )?;
        PyMemoryView::from(lease.as_any())
    }
}

#[pymethods]
impl HostSlotAccess {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let lease = slf.get();
        let length = ffi::Py_ssize_t::try_from(lease.pool.layout.slot_bytes)
            .map_err(|_| PyValueError::new_err("host slot is too large for Python"))?;
        lease.pool.slots[lease.index].with_buffer(|buffer| {
            let mut bytes = buffer
                .slice_mut(..)
                .and_then(|slice| slice.into_bytes())
                .map_err(crate::Error::from)?;
            // SAFETY: the exported view retains slf, which owns the pool and holds the slot lease.
            match unsafe {
                ffi::PyBuffer_FillInfo(
                    view,
                    slf.as_ptr(),
                    bytes.as_mut_ptr().cast(),
                    length,
                    0,
                    flags,
                )
            } {
                0 => Ok(()),
                _ => Err(PyErr::fetch(slf.py())),
            }
        })
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyCopy {
    /// Return whether the copy finished before `timeout` elapsed.
    #[pyo3(signature = (timeout=Some(0.0)))]
    fn done(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<bool> {
        let timeout = timeout
            .map(Duration::try_from_secs_f64)
            .transpose()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(py
            .detach(|| self.0.done(timeout))
            .map_err(crate::Error::from)?)
    }

    /// Wait for the whole request and raise its transfer error, if any.
    fn wait(&self, py: Python<'_>) -> PyResult<()> {
        Ok(py
            .detach(|| self.0.done(None).map(drop))
            .map_err(crate::Error::from)?)
    }

    /// When the copy was submitted, began moving and ended (CLOCK_MONOTONIC ns, 0 until then).
    fn times(&self) -> (u64, u64, u64) {
        let times = self.0.times();
        (times.submitted, times.started, times.ended)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_engine::decoder::{
        Cache as DeviceCache, CacheSpec, Group, Kind, PageFormat, Pool as Format,
    };
    use pyo3::types::PyDict;

    fn test_layout(slot_bytes: usize) -> Arc<TransferLayout> {
        TransferLayout::intern(Vec::new(), Vec::new(), 1, slot_bytes)
    }

    #[test]
    fn host_view_keeps_slot_alive() {
        let cache = PyHostPool {
            pool: Arc::new(Pool::new(
                vec![Slot::new(HostBuffer::zero(8))],
                test_layout(8),
            )),
        };
        let pool = Arc::downgrade(&cache.pool);
        Python::initialize();
        Python::attach(|py| {
            assert!(cache.access(py, 1).is_err());
            let view = cache.access(py, 0).unwrap();
            let slice = view.call_method1("cast", ("B",)).unwrap();
            view.call_method0("release").unwrap();
            drop(cache);
            assert!(pool.upgrade().is_some());
            slice.call_method0("release").unwrap();
            assert!(pool.upgrade().is_none());
        });
    }

    #[test]
    fn python_host_cache_copies_after_access_ends() {
        Python::initialize();
        let context = crate::tests::context();
        Python::attach(|py| {
            let engine = PyModule::new(py, "engine").unwrap();
            crate::register(&engine).unwrap();
            let spec = CacheSpec {
                layer_count: 1,
                pools: vec![Format {
                    block: 1,
                    bytes: 8,
                    format: PageFormat::contiguous(vec![1, 8], 1).unwrap(),
                }],
                groups: vec![Group {
                    pool: 0,
                    layers: vec![0],
                    logical_group: 0,
                    kind: Kind::Paged { window: None },
                }],
            };
            let inner = DeviceCache::new(&Context::lock(&context, py).device, &spec, 2).unwrap();
            let scope = PyDict::new(py);
            scope.set_item("engine", engine).unwrap();
            scope
                .set_item("cache", Py::new(py, Cache { inner, context }).unwrap())
                .unwrap();
            let setup = py.run(
                c"
layout = cache.layout()
copier = engine.Copier(cache)
assert layout.slot_bytes == 8
assert layout.layer_ranges == [[(0, 8)]]
",
                Some(&scope),
                None,
            );
            setup.unwrap();

            let copier = scope
                .get_item("copier")
                .unwrap()
                .unwrap()
                .extract::<PyRef<'_, PyCopier>>()
                .unwrap();
            let layout = scope
                .get_item("layout")
                .unwrap()
                .unwrap()
                .extract::<PyRef<'_, PyTransferLayout>>()
                .unwrap();
            let pinned = HostBuffer::zero(8).is_pinned();
            let (host, coalescing) = match PyHostPool::new(py, &layout, 2) {
                Ok(host) => {
                    assert!(pinned, "HostPool unexpectedly allocated pageable memory");
                    (host, true)
                }
                Err(error) => {
                    assert!(
                        !pinned,
                        "HostPool failed despite available pinned memory: {error}"
                    );
                    assert!(error.to_string().contains("page-locked"), "{error}");
                    let pool = Arc::new(Pool::new(
                        (0..2)
                            .map(|_| Slot::new(HostBuffer::from_vec(vec![0; 8])))
                            .collect(),
                        Arc::clone(&copier.core.layout),
                    ));
                    (PyHostPool { pool }, false)
                }
            };
            scope.set_item("pool", Py::new(py, host).unwrap()).unwrap();
            scope.set_item("coalescing_supported", coalescing).unwrap();
            drop(copier);

            let result = py.run(
                c"
assert pool.slot_bytes == 8
payload = bytes(range(1, 9))
view = pool.access(0)
view[:] = payload
copy = copier.copy_in([(0, [(0, 0)])], pool)
pending = not copy.done()
view.release()
assert pending
copy.wait()

for coalesced in ((False, True) if coalescing_supported else (False,)):
    copier.copy_in([(0, [(0, 0)])], pool, coalesce=coalesced).wait()
    copier.copy_out([(1, [(0, 0)])], pool, coalesce=coalesced).wait()
    with pool.access(1) as restored:
        assert bytes(restored) == payload
copier.shutdown()
",
                Some(&scope),
                None,
            );
            scope.clear();
            result.unwrap();
        });
    }
}
