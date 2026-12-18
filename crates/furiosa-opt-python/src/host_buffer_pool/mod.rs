//! Independently allocated pinned host buffers for cache pages.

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

const MAX_BUFFER_BYTES: usize = 64 << 20;
const PREFAULT_GROUP_BYTES: usize = 256 << 20;
const ALLOCATORS: usize = 8;

/// Fixed-size pinned host buffers, one runtime allocation per logical buffer.
#[gen_stub_pyclass]
#[pyclass(name = "HostBufferPool", module = "engine", frozen)]
pub(crate) struct PyHostBufferPool {
    buffers: Vec<PyHostBuffer>,
}

fn validate_pool(buffer_bytes: usize, buffer_count: usize) -> PyResult<()> {
    if buffer_bytes == 0 || buffer_count == 0 {
        return Err(PyValueError::new_err(
            "host buffer pool needs positive buffer size and count",
        ));
    }
    if buffer_bytes > MAX_BUFFER_BYTES {
        return Err(PyValueError::new_err(format!(
            "each host buffer must be at most {MAX_BUFFER_BYTES} bytes"
        )));
    }
    buffer_bytes
        .checked_mul(buffer_count)
        .ok_or_else(|| PyValueError::new_err("host buffer pool size overflows"))?;
    Ok(())
}

fn buffers_per_prefault_group(buffer_bytes: usize) -> usize {
    (PREFAULT_GROUP_BYTES / buffer_bytes).max(1)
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
    /// Allocate equal-sized pinned buffers, each backed by its own allocation.
    ///
    /// Raises:
    ///     ValueError: A size or count is zero, one buffer exceeds 64 MiB, or total size overflows.
    ///     MemoryError: The pool metadata cannot be allocated.
    ///     RuntimeError: Host memory could not be allocated or page-locked.
    #[new]
    pub(super) fn new(py: Python<'_>, buffer_bytes: usize, buffer_count: usize) -> PyResult<Self> {
        validate_pool(buffer_bytes, buffer_count)?;
        let memories = py
            .detach(|| allocate(buffer_bytes, buffer_count))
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
        for (buffer_index, memory) in memories.into_iter().enumerate() {
            buffers.push(PyHostBuffer::from_shared(
                Arc::new(Mutex::new(memory)),
                0..buffer_bytes,
                Some(Arc::new(BufferAccess::for_pool_buffer(buffer_index))),
            ));
        }
        Ok(Self { buffers })
    }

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
    fn regions(&self) -> PyResult<Vec<(usize, usize)>> {
        let mut regions = Vec::with_capacity(self.buffer_count());
        for buffer in &self.buffers {
            let mut memory = buffer
                .memory
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut bytes = memory
                .slice_mut(buffer.bytes.clone())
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

    #[cfg(test)]
    pub(super) fn unpinned_for_test(buffer_bytes: usize, buffer_count: usize) -> Self {
        let buffers = (0..buffer_count)
            .map(|_| {
                PyHostBuffer::from_shared(
                    Arc::new(Mutex::new(HostBuffer::from_vec(vec![0; buffer_bytes]))),
                    0..buffer_bytes,
                    Some(Arc::new(BufferAccess::default())),
                )
            })
            .collect();
        Self { buffers }
    }
}

/// Prefault in 256 MiB groups, then allocate each host buffer separately.
fn allocate(buffer_bytes: usize, buffer_count: usize) -> io::Result<Vec<HostBuffer>> {
    let group = buffers_per_prefault_group(buffer_bytes);
    let next = AtomicUsize::new(0);
    let groups = std::thread::scope(|scope| {
        let allocators = (0..ALLOCATORS)
            .map(|_| {
                let next = &next;
                std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut groups = Vec::new();
                    loop {
                        let first_buffer = next.fetch_add(group, Ordering::Relaxed);
                        if first_buffer >= buffer_count {
                            break;
                        }
                        let count = group.min(buffer_count - first_buffer);
                        let prefault_bytes = count
                            .checked_mul(buffer_bytes)
                            .ok_or_else(|| io::Error::other("host buffer size overflows"))?;
                        thp::prefault(prefault_bytes)?;
                        let memories = (0..count)
                            .map(|_| {
                                let buffer = HostBuffer::zero(buffer_bytes);
                                if !buffer.is_pinned() {
                                    return Err(io::Error::other(
                                        "the runtime did not provide page-locked host memory",
                                    ));
                                }
                                Ok(buffer)
                            })
                            .collect::<io::Result<Vec<_>>>()?;
                        groups.push((first_buffer, memories));
                    }
                    Ok::<_, io::Error>(groups)
                })
            })
            .collect::<io::Result<Vec<_>>>()?;

        let mut groups = Vec::new();
        for allocator in allocators {
            groups.extend(
                allocator
                    .join()
                    .map_err(|_| io::Error::other("a host-buffer allocator panicked"))??,
            );
        }
        Ok::<_, io::Error>(groups)
    })?;

    let mut groups = groups;
    groups.sort_unstable_by_key(|(first_buffer, _)| *first_buffer);
    let mut buffers = Vec::new();
    buffers
        .try_reserve_exact(buffer_count)
        .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
    let mut expected = 0;
    for (first_buffer, mut memories) in groups {
        if first_buffer != expected || memories.is_empty() {
            return Err(io::Error::other("host-buffer allocation is incomplete"));
        }
        expected += memories.len();
        buffers.append(&mut memories);
    }
    if expected != buffer_count {
        return Err(io::Error::other("host-buffer allocation is incomplete"));
    }
    Ok(buffers)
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
        let pool = PyHostBufferPool::unpinned_for_test(8, 2);
        let first = pool.buffer(0).unwrap();
        let second = pool.buffer(1).unwrap();
        assert_eq!(pool.buffer_bytes(), 8);
        assert_eq!(pool.buffer_count(), 2);
        let regions = pool.regions().unwrap();
        assert_eq!(regions.len(), 2);
        assert!(regions.iter().all(|(_, bytes)| *bytes == 8));
        assert_ne!(regions[0].0, regions[1].0);
        drop(pool);
        assert_ne!(address(&second), address(&first));
    }

    #[test]
    fn host_buffers_are_limited_and_prefault_groups_target_256_mib() {
        assert_eq!(buffers_per_prefault_group(8), 32 << 20);
        assert_eq!(buffers_per_prefault_group(2 << 20), 128);
        assert_eq!(buffers_per_prefault_group(64 << 20), 4);
        assert_eq!(buffers_per_prefault_group((64 << 20) + 1), 3);
        assert!(validate_pool(0, 1).is_err());
        assert!(validate_pool(8, 0).is_err());
        assert!(validate_pool(64 << 20, 1).is_ok());
        assert!(validate_pool((64 << 20) + 1, 1).is_err());
        assert!(validate_pool(8, usize::MAX).is_err());
    }

    #[test]
    fn budget_uses_only_whole_buffers_within_requested_capacity() {
        let page_bytes = 20 << 20;

        assert_eq!(budgeted_buffer_count(page_bytes, 257 << 20).unwrap(), 12);
        assert_eq!(budgeted_buffer_count(page_bytes, 260 << 20).unwrap(), 13);
        assert_eq!(budgeted_buffer_count(page_bytes, 19 << 20).unwrap(), 0);
        assert!(budgeted_buffer_count(0, 1).is_err());
        assert!(budgeted_buffer_count(1, 0).is_err());
    }
}
