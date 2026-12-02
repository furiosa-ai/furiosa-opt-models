//! Pinned allocations shared by equal-sized logical buffers.

use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use furiosa_opt_std::prelude::HostBuffer;
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

// This alias distinguishes the Python binding wrapper from the runtime allocation type above.
use crate::tensor::{BufferAccess, HostBuffer as PyHostBuffer};

mod thp;

// Keep packed runtime DMA-BUF allocations at the current workaround size. A logical page larger
// than this is allocated alone at its own size and may still hit the runtime's large-allocation
// ENOMEM failure.
pub(super) const MAX_PACKED_ALLOCATION_LIMIT_BYTES: usize = 256 << 20;
const ALLOCATORS: usize = 8;

/// Fixed-size pinned host buffers, packed as whole pages into bounded allocations.
#[gen_stub_pyclass]
#[pyclass(name = "HostBufferPool", module = "engine", frozen)]
pub(crate) struct PyHostBufferPool {
    /// One logical buffer view per index; views in one allocation share the same runtime memory.
    buffers: Vec<PyHostBuffer>,
    /// Consecutive buffer views per allocation; the final allocation may contain fewer.
    buffers_per_allocation: usize,
}

/// One parallel allocator result, converted to logical views in buffer-index order.
struct Allocation {
    /// First logical buffer backed by this allocation, after parallel allocation is reordered.
    first_buffer: usize,
    /// Consecutive logical buffers in this allocation; the final allocation may be shorter.
    buffer_count: usize,
    /// Runtime owner shared by the logical buffer views created for this allocation.
    memory: Arc<Mutex<HostBuffer>>,
}

fn validate_pool(
    buffer_bytes: usize,
    buffer_count: usize,
    max_packed_allocation_bytes: usize,
) -> PyResult<usize> {
    if buffer_bytes == 0 || buffer_count == 0 {
        return Err(PyValueError::new_err(
            "host buffer pool needs positive buffer size and count",
        ));
    }
    if max_packed_allocation_bytes == 0
        || max_packed_allocation_bytes > MAX_PACKED_ALLOCATION_LIMIT_BYTES
    {
        return Err(PyValueError::new_err(format!(
            "packed host allocation limit must be in 1..={MAX_PACKED_ALLOCATION_LIMIT_BYTES} bytes"
        )));
    }
    buffer_bytes
        .checked_mul(buffer_count)
        .ok_or_else(|| PyValueError::new_err("host buffer pool size overflows"))?;
    Ok((max_packed_allocation_bytes / buffer_bytes).max(1))
}

fn budgeted_buffer_count(buffer_bytes: usize, budget_bytes: usize) -> PyResult<usize> {
    if buffer_bytes == 0 || budget_bytes == 0 {
        return Err(PyValueError::new_err(
            "host buffer size and budget must be positive",
        ));
    }
    Ok(budget_bytes / buffer_bytes)
}

#[gen_stub_pymethods]
#[pymethods]
impl PyHostBufferPool {
    /// Allocate equal-sized pinned buffers, packing whole pages into backing allocations.
    ///
    /// Args:
    ///     max_packed_allocation_bytes: Maximum size of an allocation containing multiple buffers.
    ///         Each allocation uses an exact whole-page size. Buffers larger than this limit get
    ///         their own allocation at `buffer_bytes`.
    ///
    /// Raises:
    ///     ValueError: A size or count is zero, the packed allocation limit exceeds 256 MiB, or
    ///         total size overflows.
    ///     MemoryError: The pool metadata cannot be allocated.
    ///     RuntimeError: Host memory could not be allocated or page-locked.
    #[new]
    #[pyo3(signature = (buffer_bytes, buffer_count, *, max_packed_allocation_bytes=None))]
    pub(super) fn new(
        py: Python<'_>,
        buffer_bytes: usize,
        buffer_count: usize,
        max_packed_allocation_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let max_packed_allocation_bytes = max_packed_allocation_bytes
            .unwrap_or(buffer_bytes.min(MAX_PACKED_ALLOCATION_LIMIT_BYTES));
        let buffers_per_allocation =
            validate_pool(buffer_bytes, buffer_count, max_packed_allocation_bytes)?;
        let memories = py
            .detach(|| allocate(buffer_bytes, buffer_count, buffers_per_allocation))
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
        for allocation in memories {
            debug_assert_eq!(allocation.first_buffer, buffers.len());
            for buffer_index in 0..allocation.buffer_count {
                let start = buffer_index * buffer_bytes;
                buffers.push(PyHostBuffer::from_shared(
                    Arc::clone(&allocation.memory),
                    start..start + buffer_bytes,
                    Some(Arc::new(BufferAccess::default())),
                ));
            }
        }
        Ok(Self {
            buffers,
            buffers_per_allocation,
        })
    }

    /// Maximum size of a packed allocation; one larger page is allocated on its own.
    #[classattr]
    const MAX_PACKED_ALLOCATION_BYTES: usize = MAX_PACKED_ALLOCATION_LIMIT_BYTES;

    /// Number of whole buffers that fit within the requested budget.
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
    pub(super) fn buffer_bytes(&self) -> usize {
        self.buffers
            .first()
            .expect("a validated host buffer pool is nonempty")
            .bytes
            .len()
    }

    /// Return one zero-copy host buffer. Use its `access()` view for CPU or external I/O.
    pub(super) fn buffer(&self, index: usize) -> PyResult<PyHostBuffer> {
        self.buffers
            .get(index)
            .cloned()
            .ok_or_else(|| PyValueError::new_err("host buffer is outside the pool"))
    }

    /// Address and exact size of each pinned allocation; valid while this pool is alive.
    ///
    /// The first logical view in each allocation shares the whole runtime allocation, so this
    /// derives allocation regions without a second owner list.
    fn regions(&self) -> PyResult<Vec<(usize, usize)>> {
        let mut regions = Vec::with_capacity(self.allocation_count());
        for first_buffer in (0..self.buffer_count()).step_by(self.buffers_per_allocation) {
            let mut memory = self.buffers[first_buffer]
                .memory
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut bytes = memory
                .slice_mut(..)
                .and_then(|slice| slice.into_bytes())
                .map_err(crate::Error::from)?;
            regions.push((bytes.as_mut_ptr() as usize, bytes.len()));
        }
        Ok(regions)
    }
}

impl PyHostBufferPool {
    pub(super) fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    fn allocation_count(&self) -> usize {
        self.buffer_count().div_ceil(self.buffers_per_allocation)
    }

    /// Derive backing allocation from the fixed-width buffer groups.
    pub(super) fn allocation_index(&self, buffer: usize) -> usize {
        buffer / self.buffers_per_allocation
    }

    #[cfg(test)]
    pub(super) fn unpinned_grouped_for_test(
        buffer_bytes: usize,
        buffer_count: usize,
        buffers_per_allocation: usize,
    ) -> Self {
        let mut buffers = Vec::with_capacity(buffer_count);
        assert!(buffers_per_allocation > 0);
        let mut first_buffer = 0;
        while first_buffer < buffer_count {
            let allocation_buffers = buffers_per_allocation.min(buffer_count - first_buffer);
            let allocation_bytes = allocation_buffers * buffer_bytes;
            let memory = Arc::new(Mutex::new(HostBuffer::from_vec(vec![0; allocation_bytes])));
            for index in 0..allocation_buffers {
                let start = index * buffer_bytes;
                buffers.push(PyHostBuffer::from_shared(
                    Arc::clone(&memory),
                    start..start + buffer_bytes,
                    Some(Arc::new(BufferAccess::default())),
                ));
            }
            first_buffer += allocation_buffers;
        }
        Self {
            buffers,
            buffers_per_allocation,
        }
    }
}

/// Prefault each backing allocation before allocating its pinned buffer region.
fn allocate(
    buffer_bytes: usize,
    buffer_count: usize,
    buffers_per_allocation: usize,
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
                        let allocation_bytes = count
                            .checked_mul(buffer_bytes)
                            .ok_or_else(|| io::Error::other("host allocation size overflows"))?;
                        thp::prefault(allocation_bytes)?;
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
            buffers_per_allocation: 1,
        };
        let first = pool.buffer(0).unwrap();
        let second = pool.buffer(1).unwrap();
        assert_eq!(pool.buffer_bytes(), 8);
        assert_eq!(pool.buffer_count(), 2);
        drop(pool);
        assert_ne!(address(&second), address(&first));
    }

    #[test]
    fn packs_only_whole_pages_under_allocation_limit() {
        assert_eq!(validate_pool(8, 5, 24).unwrap(), 3);
        assert_eq!(validate_pool(2 << 20, 129, 256 << 20).unwrap(), 128);
        assert_eq!(validate_pool(3 << 20, 86, 256 << 20).unwrap(), 85);
        assert_eq!(validate_pool(256 << 20, 2, 256 << 20).unwrap(), 1);
        assert_eq!(
            validate_pool(
                MAX_PACKED_ALLOCATION_LIMIT_BYTES + 1,
                2,
                MAX_PACKED_ALLOCATION_LIMIT_BYTES
            )
            .unwrap(),
            1
        );
        assert!(validate_pool(0, 1, 8).is_err());
        assert!(validate_pool(8, usize::MAX, MAX_PACKED_ALLOCATION_LIMIT_BYTES).is_err());
        assert!(validate_pool(8, 2, 0).is_err());
        assert!(validate_pool(8, 2, MAX_PACKED_ALLOCATION_LIMIT_BYTES + 1).is_err());
    }

    #[test]
    fn budget_uses_only_whole_buffers_within_requested_capacity() {
        let allocation_bytes = MAX_PACKED_ALLOCATION_LIMIT_BYTES;
        let page_bytes = 20 << 20;

        assert_eq!(budgeted_buffer_count(page_bytes, 257 << 20).unwrap(), 12);
        assert_eq!(budgeted_buffer_count(page_bytes, 260 << 20).unwrap(), 13);
        assert_eq!(budgeted_buffer_count(page_bytes, 19 << 20).unwrap(), 0);
        assert_eq!(
            budgeted_buffer_count(allocation_bytes, allocation_bytes).unwrap(),
            1
        );
        assert_eq!(
            budgeted_buffer_count(allocation_bytes + 1, 1 << 30).unwrap(),
            3
        );
        assert!(budgeted_buffer_count(0, 1).is_err());
        assert!(budgeted_buffer_count(1, 0).is_err());
    }

    #[test]
    fn logical_buffers_share_only_the_requested_backing_allocations() {
        let pool = PyHostBufferPool::unpinned_grouped_for_test(8, 5, 3);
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
        let pool = PyHostBufferPool::unpinned_grouped_for_test(8, 5, 3);
        let regions = pool.regions().unwrap();

        assert_eq!(regions.len(), 2);
        assert_eq!(regions[0].1, 24);
        assert_eq!(regions[1].1, 16);
        assert_ne!(regions[0].0, regions[1].0);
    }
}
