//! Pinned host allocations shared by equal-sized logical buffers.

use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use furiosa_opt_std::prelude::HostBuffer;
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use crate::tensor::{BufferAccess, HostBuffer as PyHostBuffer};

mod huge;

// Keep each runtime DMA-BUF allocation at the current driver-safe size. Raise this only after
// the PDMA large-allocation ENOMEM failure is fixed and verified in the runtime.
pub(super) const MAX_HOST_ALLOCATION_BYTES: usize = 256 << 20;
const ALLOCATORS: usize = 8;

/// Fixed-size pinned host buffers, packed into same-sized pinned allocations.
#[gen_stub_pyclass]
#[pyclass(name = "HostBufferPool", module = "engine", frozen)]
pub(crate) struct PyHostBufferPool {
    buffers: Vec<PyHostBuffer>,
    allocations: Vec<Arc<Mutex<HostBuffer>>>,
    buffer_allocations: Vec<usize>,
    pub(super) buffer_bytes: usize,
}

struct Allocation {
    first_buffer: usize,
    buffer_count: usize,
    memory: Arc<Mutex<HostBuffer>>,
}

fn validate_pool(
    buffer_bytes: usize,
    buffer_count: usize,
    max_allocation_bytes: usize,
) -> PyResult<usize> {
    if buffer_bytes == 0 || buffer_count == 0 {
        return Err(PyValueError::new_err(
            "host buffer pool needs positive buffer size and count",
        ));
    }
    if buffer_bytes > MAX_HOST_ALLOCATION_BYTES || max_allocation_bytes > MAX_HOST_ALLOCATION_BYTES
    {
        return Err(PyValueError::new_err(format!(
            "host buffer allocation exceeds the {MAX_HOST_ALLOCATION_BYTES}-byte limit"
        )));
    }
    if max_allocation_bytes < buffer_bytes {
        return Err(PyValueError::new_err(
            "maximum host allocation is smaller than one logical buffer",
        ));
    }
    buffer_bytes
        .checked_mul(buffer_count)
        .ok_or_else(|| PyValueError::new_err("host buffer pool size overflows"))?;
    Ok(max_allocation_bytes / buffer_bytes)
}

fn budgeted_buffer_count(buffer_bytes: usize, budget_bytes: usize) -> PyResult<usize> {
    if buffer_bytes == 0 || budget_bytes == 0 {
        return Err(PyValueError::new_err(
            "host buffer size and budget must be positive",
        ));
    }
    if buffer_bytes > MAX_HOST_ALLOCATION_BYTES {
        return Err(PyValueError::new_err(format!(
            "host buffer exceeds the {MAX_HOST_ALLOCATION_BYTES}-byte allocation limit"
        )));
    }

    let buffers_per_allocation = MAX_HOST_ALLOCATION_BYTES / buffer_bytes;
    let allocation_count = budget_bytes.div_ceil(MAX_HOST_ALLOCATION_BYTES);
    allocation_count
        .checked_mul(buffers_per_allocation)
        .ok_or_else(|| PyValueError::new_err("host buffer count overflows"))
}

#[gen_stub_pymethods]
#[pymethods]
impl PyHostBufferPool {
    /// Allocate equal-sized logical buffers in fixed-size pinned allocation slabs.
    ///
    /// Args:
    ///     max_allocation_bytes: Slab allocation size. Each allocation uses this exact size,
    ///         including padding in the final allocation. Defaults to `buffer_bytes`, which keeps
    ///         each logical buffer in its own allocation.
    ///
    /// Raises:
    ///     ValueError: A size or count is zero, the slab is smaller than a logical buffer or larger
    ///         than 256 MiB, or total size overflows.
    ///     MemoryError: The pool metadata cannot be allocated.
    ///     RuntimeError: Host memory could not be allocated or page-locked.
    #[new]
    #[pyo3(signature = (buffer_bytes, buffer_count, *, max_allocation_bytes=None))]
    pub(super) fn new(
        py: Python<'_>,
        buffer_bytes: usize,
        buffer_count: usize,
        max_allocation_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let max_allocation_bytes = max_allocation_bytes.unwrap_or(buffer_bytes);
        let buffers_per_allocation =
            validate_pool(buffer_bytes, buffer_count, max_allocation_bytes)?;
        let memories = py
            .detach(|| allocate(buffer_count, buffers_per_allocation, max_allocation_bytes))
            .map_err(|error| {
                if error.kind() == io::ErrorKind::OutOfMemory {
                    PyMemoryError::new_err(error.to_string())
                } else {
                    crate::Error::from(error).into()
                }
            })?;
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(buffer_count)
            .map_err(|error| PyMemoryError::new_err(error.to_string()))?;
        let mut allocations = Vec::new();
        allocations
            .try_reserve_exact(memories.len())
            .map_err(|error| PyMemoryError::new_err(error.to_string()))?;
        let mut buffer_allocations = Vec::new();
        buffer_allocations
            .try_reserve_exact(buffer_count)
            .map_err(|error| PyMemoryError::new_err(error.to_string()))?;
        for allocation in memories {
            let allocation_index = allocations.len();
            for buffer_index in 0..allocation.buffer_count {
                let start = buffer_index * buffer_bytes;
                buffers.push(PyHostBuffer::from_shared(
                    Arc::clone(&allocation.memory),
                    start..start + buffer_bytes,
                    Some(Arc::new(BufferAccess::default())),
                ));
                buffer_allocations.push(allocation_index);
            }
            allocations.push(allocation.memory);
        }
        Ok(Self {
            buffers,
            allocations,
            buffer_allocations,
            buffer_bytes,
        })
    }

    /// Maximum supported size of one pinned allocation slab.
    #[classattr]
    const MAX_ALLOCATION_BYTES: usize = MAX_HOST_ALLOCATION_BYTES;

    /// Number of whole buffers fitting in a budget rounded up to 256 MiB allocations.
    #[staticmethod]
    fn buffer_count_for_budget(buffer_bytes: usize, budget_bytes: usize) -> PyResult<usize> {
        budgeted_buffer_count(buffer_bytes, budget_bytes)
    }

    /// Number of host buffers.
    fn __len__(&self) -> usize {
        self.buffer_count()
    }

    /// Bytes in each logical host buffer.
    #[getter]
    fn buffer_bytes(&self) -> usize {
        self.buffer_bytes
    }

    /// Return one zero-copy host buffer. Use its `access()` view for CPU or external I/O.
    pub(super) fn buffer(&self, index: usize) -> PyResult<PyHostBuffer> {
        self.buffers
            .get(index)
            .cloned()
            .ok_or_else(|| PyValueError::new_err("host buffer is outside the pool"))
    }

    /// Address and exact slab size of each pinned allocation; valid while this pool is alive.
    fn regions(&self) -> PyResult<Vec<(usize, usize)>> {
        self.allocations
            .iter()
            .map(|allocation| {
                let mut memory = allocation
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut bytes = memory
                    .slice_mut(..)
                    .and_then(|slice| slice.into_bytes())
                    .map_err(crate::Error::from)?;
                Ok((bytes.as_mut_ptr() as usize, bytes.len()))
            })
            .collect()
    }
}

impl PyHostBufferPool {
    pub(super) fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    #[cfg(test)]
    fn allocation_count(&self) -> usize {
        self.allocations.len()
    }

    pub(super) fn allocation_index(&self, buffer: usize) -> usize {
        self.buffer_allocations[buffer]
    }

    #[cfg(test)]
    pub(super) fn unpinned_grouped_for_test(
        buffer_bytes: usize,
        buffer_count: usize,
        buffers_per_allocation: usize,
        allocation_bytes: usize,
    ) -> Self {
        let mut allocations = Vec::new();
        let mut buffers = Vec::with_capacity(buffer_count);
        let mut buffer_allocations = Vec::with_capacity(buffer_count);
        let mut first_buffer = 0;
        while first_buffer < buffer_count {
            let allocation_buffers = buffers_per_allocation.min(buffer_count - first_buffer);
            let memory = Arc::new(Mutex::new(HostBuffer::from_vec(vec![0; allocation_bytes])));
            let allocation_index = allocations.len();
            for index in 0..allocation_buffers {
                let start = index * buffer_bytes;
                buffers.push(PyHostBuffer::from_shared(
                    Arc::clone(&memory),
                    start..start + buffer_bytes,
                    Some(Arc::new(BufferAccess::default())),
                ));
                buffer_allocations.push(allocation_index);
            }
            allocations.push(memory);
            first_buffer += allocation_buffers;
        }
        Self {
            buffers,
            allocations,
            buffer_allocations,
            buffer_bytes,
        }
    }
}

/// Fault each backing allocation before allocating its pinned buffer slab.
fn allocate(
    buffer_count: usize,
    buffers_per_allocation: usize,
    allocation_bytes: usize,
) -> io::Result<Vec<Allocation>> {
    let next = AtomicUsize::new(0);
    let allocation_count = buffer_count.div_ceil(buffers_per_allocation);
    let mut allocated = std::thread::scope(|scope| {
        let workers = allocation_count.min(ALLOCATORS);
        let mut allocated = Vec::new();
        allocated
            .try_reserve_exact(allocation_count)
            .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
        let allocators = (0..workers)
            .map(|_| {
                let next = &next;
                std::thread::Builder::new().spawn_scoped(scope, move || -> io::Result<Vec<_>> {
                    let mut allocations = Vec::new();
                    allocations
                        .try_reserve_exact(allocation_count.div_ceil(workers))
                        .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
                    loop {
                        let allocation_index = next.fetch_add(1, Ordering::Relaxed);
                        let first_buffer = allocation_index * buffers_per_allocation;
                        if first_buffer >= buffer_count {
                            break;
                        }
                        let count = buffers_per_allocation.min(buffer_count - first_buffer);
                        huge::fault(allocation_bytes)?;
                        let buffer = HostBuffer::zero(allocation_bytes);
                        if !buffer.is_pinned() {
                            return Err(io::Error::other(
                                "the runtime did not provide page-locked host memory",
                            ));
                        }
                        allocations.push(Allocation {
                            first_buffer,
                            buffer_count: count,
                            memory: Arc::new(Mutex::new(buffer)),
                        });
                    }
                    Ok(allocations)
                })
            })
            .collect::<io::Result<Vec<_>>>()?;

        for allocator in allocators {
            allocated.extend(
                allocator
                    .join()
                    .map_err(|_| io::Error::other("a host-buffer allocator panicked"))??,
            );
        }
        Ok::<_, io::Error>(allocated)
    })?;
    allocated.sort_unstable_by_key(|allocation| allocation.first_buffer);
    let mut expected = 0;
    for allocation in &allocated {
        if allocation.first_buffer != expected || allocation.buffer_count == 0 {
            return Err(io::Error::other("host-buffer allocation is incomplete"));
        }
        expected += allocation.buffer_count;
    }
    if expected != buffer_count {
        return Err(io::Error::other("host-buffer allocation is incomplete"));
    }

    Ok(allocated)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn address(buffer: &PyHostBuffer) -> usize {
        let mut memory = buffer
            .memory
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut bytes = memory
            .slice_mut(buffer.bytes.clone())
            .and_then(|slice| slice.into_bytes())
            .unwrap();
        bytes.as_mut_ptr() as usize
    }

    #[test]
    fn pool_buffers_are_independent_allocations_and_keep_them_alive() {
        let first_memory = Arc::new(Mutex::new(HostBuffer::zero(8)));
        let second_memory = Arc::new(Mutex::new(HostBuffer::zero(8)));
        let pool = PyHostBufferPool {
            buffers: vec![
                PyHostBuffer::from_shared(
                    Arc::clone(&first_memory),
                    0..8,
                    Some(Arc::new(BufferAccess::default())),
                ),
                PyHostBuffer::from_shared(
                    Arc::clone(&second_memory),
                    0..8,
                    Some(Arc::new(BufferAccess::default())),
                ),
            ],
            allocations: vec![first_memory, second_memory],
            buffer_allocations: vec![0, 1],
            buffer_bytes: 8,
        };
        let first = pool.buffer(0).unwrap();
        let second = pool.buffer(1).unwrap();
        assert_eq!(pool.buffer_bytes(), 8);
        assert_eq!(pool.buffer_count(), 2);
        drop(pool);
        assert_ne!(address(&second), address(&first));
    }

    #[test]
    fn every_buffer_fits_allocation_limit() {
        assert_eq!(validate_pool(8, 5, 24).unwrap(), 3);
        assert!(validate_pool(2 << 20, 129, 2 << 20).is_ok());
        assert!(validate_pool(3 << 20, 86, 3 << 20).is_ok());
        assert!(validate_pool(0, 1, 8).is_err());
        assert!(
            validate_pool(MAX_HOST_ALLOCATION_BYTES + 1, 1, MAX_HOST_ALLOCATION_BYTES).is_err()
        );
        assert!(
            validate_pool(
                MAX_HOST_ALLOCATION_BYTES,
                usize::MAX,
                MAX_HOST_ALLOCATION_BYTES
            )
            .is_err()
        );
        assert!(validate_pool(8, 2, 7).is_err());
        assert!(validate_pool(8, 2, MAX_HOST_ALLOCATION_BYTES + 1).is_err());
    }

    #[test]
    fn budget_uses_only_whole_buffers_inside_rounded_allocations() {
        let allocation_bytes = MAX_HOST_ALLOCATION_BYTES;
        let page_bytes = 20 << 20;

        assert_eq!(budgeted_buffer_count(page_bytes, 250 << 20).unwrap(), 12);
        assert_eq!(budgeted_buffer_count(page_bytes, 257 << 20).unwrap(), 24);
        assert_eq!(
            budgeted_buffer_count(allocation_bytes, allocation_bytes).unwrap(),
            1
        );
        assert!(budgeted_buffer_count(allocation_bytes + 1, 1).is_err());
        assert!(budgeted_buffer_count(0, 1).is_err());
        assert!(budgeted_buffer_count(1, 0).is_err());
    }

    #[test]
    fn logical_buffers_share_only_the_requested_backing_allocations() {
        let pool = PyHostBufferPool::unpinned_grouped_for_test(8, 5, 3, 32);
        assert_eq!(pool.buffer_count(), 5);
        assert_eq!(pool.allocation_count(), 2);
        assert_eq!(pool.allocation_index(0), 0);
        assert_eq!(pool.allocation_index(1), 0);
        assert_eq!(pool.allocation_index(2), 0);
        assert_eq!(pool.allocation_index(3), 1);
        assert_eq!(pool.allocation_index(4), 1);
        assert!(Arc::ptr_eq(
            &pool.buffer(0).unwrap().memory,
            &pool.buffer(2).unwrap().memory
        ));
        assert!(!Arc::ptr_eq(
            &pool.buffer(2).unwrap().memory,
            &pool.buffer(3).unwrap().memory
        ));
        assert_eq!(pool.buffer(2).unwrap().bytes, 16..24);
        assert_eq!(pool.buffer(3).unwrap().bytes, 0..8);
    }

    #[test]
    fn regions_report_one_address_and_size_per_allocation() {
        let pool = PyHostBufferPool::unpinned_grouped_for_test(8, 5, 3, 32);
        let regions = pool.regions().unwrap();

        assert_eq!(regions.len(), 2);
        assert_eq!(regions[0].1, 32);
        assert_eq!(regions[1].1, 32);
        assert_ne!(regions[0].0, regions[1].0);
    }
}
