//! Python bindings for cache transfer submission.

use std::collections::{BTreeMap, HashSet};
use std::io;
use std::sync::Arc;
use std::time::Duration;

use pyo3::exceptions::{PyBlockingIOError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use crate::Context;
use crate::decoder::Cache;
use crate::host_buffer_pool::PyHostBufferPool;

mod layout;
mod queue;
mod staging;

use layout::{LayerPageSpec, TransferLayout};
use queue::{Chunk, Completion, Core, LayerPage, Queue, Transfers};

/// Python handle for asynchronous device-cache copies. Submit calls from one caller at a time;
/// returned `Copy` handles can be waited or queried from worker threads.
///
/// `copy_in` and `copy_out` return a `Copy` handle without waiting for its DMA. The caller owns
/// host-buffer and device-layer-page lifetimes: before submitting work that reuses either, it must
/// wait for the earlier `Copy` to finish. An in-flight device-layer-page overlap raises
/// `BlockingIOError` and queues no work; managed host access is serialized with DMA. Page
/// reservations are local to this copier. Callers using multiple copiers over one cache must
/// coordinate writes to the same layer and device block with every other transfer touching it.
/// A failed copy leaves its selected layer pages unavailable for this copier's lifetime.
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

/// Immutable cache-page byte layout used by copiers.
#[gen_stub_pyclass]
#[pyclass(name = "TransferLayout", module = "engine", frozen)]
pub(crate) struct PyTransferLayout {
    layout: Arc<TransferLayout>,
}

/// Completion handle for asynchronous cache copies.
#[gen_stub_pyclass]
#[pyclass(name = "Copy", module = "engine", frozen)]
#[derive(Clone)]
pub(crate) struct PyCopy(Arc<Completion>);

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

    /// Queue device-to-host copies for host-buffer indexes and their `(group, device_block)` routes.
    ///
    /// The runtime tracks reads of the selected HBM ranges and orders them after earlier writes
    /// to those ranges. Set `layer_id` to copy only that model layer in each route, or omit it to
    /// copy every layer in the routed groups.
    /// Keep each source page assigned until the returned copy completes.
    #[pyo3(signature = (pages, host, *, coalesce=false, layer_id=None))]
    fn copy_out(
        &mut self,
        pages: Vec<(usize, Vec<(usize, u32)>)>,
        host: PyRef<'_, PyHostBufferPool>,
        coalesce: bool,
        layer_id: Option<usize>,
    ) -> PyResult<PyCopy> {
        self.submit(pages, &host, false, coalesce, layer_id)
    }

    /// Queue host-to-device copies for host-buffer indexes and their `(group, device_block)` routes.
    /// Set `layer_id` to copy only that model layer in each route, or omit it to copy every layer
    /// in the routed groups.
    #[pyo3(signature = (pages, host, *, coalesce=false, layer_id=None))]
    fn copy_in(
        &mut self,
        pages: Vec<(usize, Vec<(usize, u32)>)>,
        host: PyRef<'_, PyHostBufferPool>,
        coalesce: bool,
        layer_id: Option<usize>,
    ) -> PyResult<PyCopy> {
        self.submit(pages, &host, true, coalesce, layer_id)
    }

    /// Wait for every submitted copy and stop the workers. Drop accessed host-buffer views first.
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
    /// Bytes in one host buffer.
    #[getter]
    fn buffer_bytes(&self) -> usize {
        self.layout.buffer_bytes
    }

    /// Host-buffer byte offsets and lengths in transfer group and layer order.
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
        if expected.layout.as_ref() != self.layout.as_ref() {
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
    let page_sizes = cache.inner.layer_page_bytes();
    let mut layers = vec![None; cache.inner.spec().layer_count];
    for group in &cache.inner.spec().groups {
        let format = cache.inner.spec().pools[group.pool].format.clone();
        for &layer in &group.layers {
            layers[layer] = Some(LayerPageSpec {
                page_bytes: page_sizes[layer],
                format: format.clone(),
            });
        }
    }
    let layout = layout::pack(layers, &selected, chips).map_err(PyValueError::new_err)?;
    Ok(PyTransferLayout { layout })
}

impl PyCopier {
    fn submit(
        &mut self,
        mut pages: Vec<(usize, Vec<(usize, u32)>)>,
        host: &PyHostBufferPool,
        loading: bool,
        coalesce: bool,
        layer_id: Option<usize>,
    ) -> PyResult<PyCopy> {
        if host.buffer_bytes() != self.core.layout.buffer_bytes {
            return Err(PyValueError::new_err(
                "host buffer size does not match copier transfer layout",
            ));
        }
        if let Some(layer_id) = layer_id
            && !self
                .core
                .layout
                .layers
                .iter()
                .any(|layer| layer.id == layer_id)
        {
            return Err(PyValueError::new_err(format!(
                "cache transfer layout has no layer {layer_id}"
            )));
        }
        if !loading {
            let mut host_buffers = HashSet::new();
            for (buffer, _) in &pages {
                if !host_buffers.insert(*buffer) {
                    return Err(PyValueError::new_err(format!(
                        "cache store repeats host buffer {buffer}"
                    )));
                }
            }
        }

        let mut device_pages = Vec::new();
        let mut transfer_pages = Vec::with_capacity(pages.len());
        let mut selected_layer_found = false;
        for (buffer_index, routes) in &mut pages {
            if *buffer_index >= host.buffer_count() {
                return Err(PyValueError::new_err(format!(
                    "cache transfer names host buffer {buffer_index}, but pool has {} buffers",
                    host.buffer_count()
                )));
            }
            if routes.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "cache transfer for host buffer {buffer_index} has no device routes"
                )));
            }
            // Adapters commonly emit routes in copier order; keep that path to one scan.
            if !routes.windows(2).all(|pair| pair[0].0 < pair[1].0) {
                routes.sort_unstable_by_key(|&(group, _)| group);
                if let Some(pair) = routes.windows(2).find(|pair| pair[0].0 == pair[1].0) {
                    return Err(PyValueError::new_err(format!(
                        "cache transfer for host buffer {buffer_index} repeats group {}",
                        pair[0].0
                    )));
                }
            }
            let mut page_has_selected_layer = layer_id.is_none();
            for &(group, block) in routes.iter() {
                if group >= self.core.layout.groups.len() {
                    return Err(PyValueError::new_err(format!(
                        "cache transfer names unknown group {group}"
                    )));
                }
                if block as usize >= self.core.blocks {
                    return Err(PyValueError::new_err(format!(
                        "cache transfer for host buffer {buffer_index} names block {block} outside group {group}"
                    )));
                }
                for layer_index in self.core.layout.groups[group].clone() {
                    let layer = &self.core.layout.layers[layer_index];
                    if layer_id.is_none_or(|selected| selected == layer.id) {
                        selected_layer_found = true;
                        page_has_selected_layer = true;
                        device_pages.push(LayerPage(layer.id, block));
                    }
                }
            }
            if page_has_selected_layer {
                transfer_pages.push(queue::TransferPage {
                    buffer_index: *buffer_index,
                    buffer: host.buffer(*buffer_index)?,
                    routes: std::mem::take(routes),
                });
            }
        }
        if layer_id.is_some() && !selected_layer_found {
            return Err(PyValueError::new_err(
                "cache transfer routes do not include the selected layer",
            ));
        }
        device_pages.sort_unstable();
        for pair in device_pages.windows(2) {
            if pair[0] != pair[1] || !loading {
                continue;
            }
            let LayerPage(layer, block) = pair[0];
            return Err(PyValueError::new_err(format!(
                "cache load writes layer {layer} block {block} more than once"
            )));
        }
        device_pages.dedup();
        if self
            .pending
            .conflicts(&device_pages)
            .map_err(crate::Error::from)?
        {
            return Err(PyBlockingIOError::new_err(
                "cache transfer overlaps an in-flight layer page; wait for the prior Copy before reusing it",
            ));
        }

        let completion = Arc::new(Completion::submitted());
        let chunks = Chunk::split(transfer_pages, loading, coalesce, layer_id, &completion);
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
impl PyCopy {
    #[gen_stub(skip)]
    fn _trace_id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    /// Return whether the copy finished before `timeout` elapsed.
    #[pyo3(
        signature = (timeout=Some(0.0)),
        text_signature = "($self, timeout=0.0)"
    )]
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
    use furiosa_opt_std::prelude::HostBuffer;
    use pyo3::types::PyDict;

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
assert layout.buffer_bytes == 8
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
            let pinned = HostBuffer::zero(8).is_pinned();
            let (host, coalescing) = match PyHostBufferPool::new(py, 8, 2) {
                Ok(host) => {
                    assert!(
                        pinned,
                        "HostBufferPool unexpectedly allocated pageable memory"
                    );
                    (host, true)
                }
                Err(error) => {
                    assert!(
                        !pinned,
                        "HostBufferPool failed despite available pinned memory: {error}"
                    );
                    assert!(error.to_string().contains("page-locked"), "{error}");
                    (PyHostBufferPool::unpinned_for_test(8, 2), false)
                }
            };
            scope.set_item("pool", Py::new(py, host).unwrap()).unwrap();
            scope.set_item("coalescing_supported", coalescing).unwrap();
            drop(copier);

            let result = py.run(
                c"
assert pool.buffer_bytes == 8
payload = bytes(range(1, 9))
view = pool.buffer(0).access()
view[:] = payload
copy = copier.copy_in([(0, [(0, 0)])], pool)
pending = not copy.done()
view.release()
assert pending
copy.wait()

for coalesced in ((False, True) if coalescing_supported else (False,)):
    copier.copy_in([(0, [(0, 0)])], pool, coalesce=coalesced).wait()
    copier.copy_out([(1, [(0, 0)])], pool, coalesce=coalesced).wait()
    with pool.buffer(1).access() as restored:
        assert bytes(restored) == payload

second_payload = bytes(range(11, 19))
with pool.buffer(0).access() as first:
    first[:] = payload
with pool.buffer(1).access() as second:
    second[:] = second_payload
first_copy = copier.copy_in([(0, [(0, 0)])], pool)
second_copy = copier.copy_in([(1, [(0, 1)])], pool)
first_copy.wait()
second_copy.wait()
first_copy = copier.copy_out([(0, [(0, 0)])], pool)
second_copy = copier.copy_out([(1, [(0, 1)])], pool)
first_copy.wait()
second_copy.wait()
with pool.buffer(0).access() as restored:
    assert bytes(restored) == payload
with pool.buffer(1).access() as restored:
    assert bytes(restored) == second_payload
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
