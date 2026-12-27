//! Stored, host and device memory, and the submitted copies between and within the last two.

use super::device::Device;
use crate::Error;
use furiosa_opt_models as models;
use furiosa_opt_std::prelude;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::types::{PyInt, PyMemoryView};
use pyo3::{ffi, prelude::*};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::VecDeque;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::task::{Poll, Waker};

/// The bytes of a stored tensor: a range of a mapped checkpoint file, or of host memory. The buffer
/// protocol lets `memoryview` and NumPy read them without a copy.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
pub(crate) struct StorageBuffer(pub(super) models::StorageBuffer);

#[gen_stub_pymethods]
#[pymethods]
impl StorageBuffer {
    /// Size in bytes.
    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// A copy in host memory, which no later change to the mapped file reaches.
    fn detach(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.detach()))
    }

    /// Export the bytes, read-only, without a copy.
    #[gen_stub(skip)]
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let bytes = slf.get().0.as_slice();
        let (buf, len) = (
            bytes.as_ptr().cast_mut().cast::<c_void>(),
            bytes.len() as ffi::Py_ssize_t,
        );
        // SAFETY: the view is read-only and holds a reference to `slf`, whose bytes never move; the
        // static `B` format leaves nothing for a release to free.
        match unsafe { ffi::PyBuffer_FillInfo(view, slf.as_ptr(), buf, len, 1, flags) } {
            0 => Ok(()),
            _ => Err(PyErr::fetch(slf.py())),
        }
    }
}

/// Device memory of `len` bytes on each chip, freed once no object refers to it; a copy moves every
/// chip's bytes in chip order, so its host buffer holds `len(buffer)` times the chip count.
#[gen_stub_pyclass]
#[pyclass(module = "engine")]
pub(crate) struct DramBuffer(pub(crate) prelude::HbmBuffer);

#[gen_stub_pymethods]
#[pymethods]
impl DramBuffer {
    /// Allocate device memory.
    ///
    /// Args:
    ///     device: Device to allocate on.
    ///     size: Bytes per chip.
    ///
    /// Raises:
    ///     RuntimeError: The allocation fails.
    #[new]
    fn new(py: Python<'_>, device: &Device, size: usize) -> Result<Self, Error> {
        let context = device.lock(py);
        Ok(Self(prelude::HbmBuffer::alloc(&context.device, size)?))
    }

    /// Device HBM base address in bytes.
    #[getter]
    fn addr(&self) -> usize {
        self.0.addr()
    }

    /// Size in bytes per chip.
    fn __len__(&self) -> usize {
        self.0.size()
    }

    /// Return a view of a byte range that shares this storage; the range starts and ends on 8-byte
    /// boundaries, as every device operand does.
    ///
    /// Args:
    ///     offset: Start of the range in bytes per chip.
    ///     size: Length of the range in bytes per chip.
    ///
    /// Raises:
    ///     ValueError: `offset` or `size` is not a multiple of 8, or the range is outside the
    ///         allocation.
    fn slice(&self, offset: usize, size: usize) -> PyResult<Self> {
        if !offset.is_multiple_of(8) || !size.is_multiple_of(8) {
            return Err(PyValueError::new_err(
                "a buffer slice starts and ends at multiples of 8 bytes",
            ));
        }
        // An end past `usize::MAX` saturates, so the runtime refuses it as outside the buffer.
        let bytes = offset..offset.saturating_add(size);
        Ok(Self(self.0.alias(bytes).map_err(Error::from)?))
    }

    /// Copy the bytes on every chip of `device`, which holds this buffer, to host memory, chip
    /// after chip; return a new `HostBuffer` when `out` is `None`, or a `Submitted` handle once
    /// submitted into `out`.
    ///
    /// Raises:
    ///     BufferError: A `memoryview` or another export of the memory of `out` is held.
    ///     ValueError: This buffer lies on another device, or `len(out)` is not this buffer's `len`
    ///         times the chip count.
    ///     RuntimeError: The transfer, or a call that writes the bytes, failed before this
    ///         returns; the `Submitted` handle raises a later failure.
    #[pyo3(signature = (device, out=None))]
    #[gen_stub(override_return_type(type_repr = "HostBuffer | Submitted"))]
    fn to_host(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "HostBuffer | None"))] out: Option<&HostBuffer>,
    ) -> PyResult<Py<PyAny>> {
        if let Some(host) = out {
            return Py::new(py, self.submit_to_host(py, device, host)?).map(Py::into_any);
        }
        let chips = usize::from(device.lock(py).device.topology().chips);
        let host = HostBuffer::from(prelude::HostBuffer::zero(self.0.size() * chips));
        let _ = self.submit_to_host(py, device, &host)?;
        Py::new(py, host).map(Py::into_any)
    }

    /// Wait for the calls and copies submitted before this one that write the bytes, without
    /// copying them.
    ///
    /// Raises:
    ///     RuntimeError: One of them failed.
    pub(super) fn wait(&self, py: Python<'_>) -> PyResult<()> {
        Submitted::new(py, Box::pin(self.0.ready()))?.wait(py)
    }

    /// Whether the calls and copies that `wait` waits for ended, without waiting for them.
    ///
    /// Raises:
    ///     RuntimeError: One of them failed.
    pub(super) fn done(&self, py: Python<'_>) -> PyResult<bool> {
        Submitted::new(py, Box::pin(self.0.ready()))?.done(py)
    }
}

impl DramBuffer {
    fn submit_to_host(
        &self,
        py: Python<'_>,
        device: &Device,
        host: &HostBuffer,
    ) -> PyResult<Submitted> {
        let source = self.0.alias(..).map_err(Error::from)?;
        let memory = Arc::clone(&host.memory);
        let bytes = host.bytes.clone();
        let copy = device.transfer(py, async move |device| {
            let mut memory = memory.lend()?;
            Ok::<Running, Error>(Box::pin(
                source
                    .to_host(&mut device.pdma)
                    .output(memory.slice_mut(bytes)?)
                    .submit(),
            ))
        })?;
        Submitted::on(py, copy, [host])
    }
}

/// An allocation of host memory, which every view of its bytes shares.
pub(super) struct HostMemory {
    bytes: Mutex<prelude::HostBuffer>,
    /// Each copy that may still run, or failed, with the bytes it moves; never locked while
    /// waiting for a copy or for the GIL.
    copies: Mutex<VecDeque<(Range<usize>, Submitted)>>,
    /// The exports Python holds.
    exports: AtomicUsize,
}

impl HostMemory {
    /// The bytes, for the host to use.
    pub(super) fn lock(&self) -> MutexGuard<'_, prelude::HostBuffer> {
        self.bytes.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The bytes, for a transfer to use; refused while Python holds an export of them.
    pub(super) fn lend(&self) -> PyResult<MutexGuard<'_, prelude::HostBuffer>> {
        // An export begins under this lock, so none begins before the transfer is submitted.
        let bytes = self.lock();
        if self.exports.load(Ordering::Acquire) > 0 {
            return Err(PyBufferError::new_err(
                "cannot transfer host memory while Python holds an export of it",
            ));
        }
        Ok(bytes)
    }

    /// End an export that [`HostBuffer::export`] began, so transfers may use the memory again.
    pub(super) fn release(&self) {
        self.exports.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Host memory that copies read and write, page-locked where the system provides it; a `slice`
/// shares it, so one buffer holds the bytes of many copies. The buffer protocol lets `memoryview`,
/// NumPy and PyTorch read and change its bytes in place.
///
/// Exporting waits for the copies already submitted on the bytes, and only for those. A copy
/// through any view of the memory is refused with `BufferError` until every export is released.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
#[derive(Clone)]
pub(crate) struct HostBuffer {
    pub(super) memory: Arc<HostMemory>,
    pub(super) bytes: Range<usize>,
}

/// All of `memory`.
impl From<prelude::HostBuffer> for HostBuffer {
    fn from(memory: prelude::HostBuffer) -> Self {
        Self {
            bytes: 0..memory.len(),
            memory: Arc::new(HostMemory {
                bytes: Mutex::new(memory),
                copies: Mutex::default(),
                exports: AtomicUsize::new(0),
            }),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl HostBuffer {
    /// `source` zeroed bytes, or a copy of the bytes of a C-contiguous buffer such as `bytes` or a
    /// NumPy array.
    ///
    /// Raises:
    ///     OverflowError: `source` is a negative integer.
    ///     TypeError: `source` is neither an integer nor a C-contiguous buffer.
    #[new]
    fn new(
        #[gen_stub(override_type(type_repr = "int | typing_extensions.Buffer", imports = ("typing_extensions",)))]
        source: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        if source.is_instance_of::<PyInt>() {
            return Ok(prelude::HostBuffer::zero(source.extract()?).into());
        }
        let bytes = PyMemoryView::from(source)?.call_method1("cast", ("B",))?;
        let bytes = PyBuffer::<u8>::get(&bytes)?;
        let mut host = prelude::HostBuffer::zero(bytes.item_count());
        bytes.copy_to_slice(source.py(), &mut host)?;
        Ok(host.into())
    }

    /// Size in bytes.
    fn __len__(&self) -> usize {
        self.bytes.len()
    }

    /// Return a view of a byte range that shares this memory; views may overlap, and of two copies
    /// that write the same bytes, the one submitted later lands last.
    ///
    /// Args:
    ///     offset: Start of the range in bytes.
    ///     size: Length of the range in bytes.
    ///
    /// Raises:
    ///     ValueError: `size` is zero, or the range is outside the buffer.
    fn slice(&self, offset: usize, size: usize) -> PyResult<Self> {
        if size == 0 {
            return Err(PyValueError::new_err(
                "a host buffer slice holds at least one byte",
            ));
        }
        let end = offset
            .checked_add(size)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| PyValueError::new_err("the range is outside the host buffer"))?;
        Ok(Self {
            memory: Arc::clone(&self.memory),
            bytes: self.bytes.start + offset..self.bytes.start + end,
        })
    }

    /// Copy the bytes to the memory of `device`, chip after chip: allocate and return a new
    /// `DramBuffer` when `out` is `None`, or return a `Submitted` handle once submitted into `out`.
    ///
    /// Raises:
    ///     BufferError: A `memoryview` or another export of this memory is held.
    ///     ValueError: `out` lies on another device, or the byte length does not match `len(out)`
    ///         times the chip count or does not split evenly across the chips.
    ///     RuntimeError: The transfer failed before this returns; the `Submitted` handle raises a
    ///         later failure.
    #[pyo3(signature = (device, out=None))]
    #[gen_stub(override_return_type(type_repr = "DramBuffer | Submitted"))]
    fn to_device(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "DramBuffer | None"))] out: Option<&DramBuffer>,
    ) -> PyResult<Py<PyAny>> {
        if let Some(target) = out {
            return Py::new(py, self.submit_to_device(py, device, target)?).map(Py::into_any);
        }
        let buffer = {
            let context = device.lock(py);
            let chips = usize::from(context.device.topology().chips);
            if !self.bytes.len().is_multiple_of(chips) {
                return Err(PyValueError::new_err(
                    "the host bytes do not split evenly across the chips",
                ));
            }
            prelude::HbmBuffer::alloc(&context.device, self.bytes.len() / chips)
                .map_err(Error::from)?
        };
        let buffer = DramBuffer(buffer);
        let _ = self.submit_to_device(py, device, &buffer)?;
        Py::new(py, buffer).map(Py::into_any)
    }

    /// Read `size` bytes at `offset` from `path` into this host buffer.
    ///
    /// Raises:
    ///     ValueError: `size` does not match the buffer length.
    ///     OSError: Opening, seeking, or reading `path` fails.
    fn read_from_file(
        &self,
        py: Python<'_>,
        path: PathBuf,
        offset: usize,
        size: usize,
    ) -> Result<(), Error> {
        if size != self.bytes.len() {
            return Err(PyValueError::new_err(format!(
                "read size {size} does not match host buffer length {}",
                self.bytes.len()
            ))
            .into());
        }
        py.detach(|| -> Result<(), Error> {
            let mut file = File::open(&path)?;
            let position = u64::try_from(offset)
                .map_err(|_| PyValueError::new_err("file offset overflows u64"))?;
            file.seek(SeekFrom::Start(position))?;
            let mut memory = self.memory.lock();
            let mut bytes = memory
                .slice_mut(self.bytes.clone())
                .and_then(|slice| slice.into_bytes())?;
            file.read_exact(&mut bytes)?;
            Ok(())
        })
    }

    /// Wait for every copy submitted before this call that reads or writes these bytes.
    ///
    /// Raises:
    ///     RuntimeError: One of them failed.
    pub(super) fn wait(&self, py: Python<'_>) -> PyResult<()> {
        // Every copy ends before the first failure raises.
        let ended: Vec<_> = self.copies().iter().map(|copy| copy.wait(py)).collect();
        ended.into_iter().collect()
    }

    /// Whether every copy that `wait` waits for ended, without waiting for them.
    ///
    /// Raises:
    ///     RuntimeError: One of them failed.
    pub(super) fn done(&self, py: Python<'_>) -> PyResult<bool> {
        self.copies()
            .iter()
            .try_fold(true, |ended, copy| Ok(copy.done(py)? && ended))
    }

    /// Export the bytes, writable, without a copy, once the copies writing or reading them ended.
    ///
    /// Raises:
    ///     RuntimeError: A copy that wrote the bytes failed.
    #[gen_stub(skip)]
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let host = slf.get();
        let buf = host.export(slf.py())?.cast::<c_void>();
        let len = host.bytes.len() as ffi::Py_ssize_t;
        // SAFETY: the view holds a reference to `slf`, whose memory never moves or resizes; the
        // static `B` format leaves nothing for a release to free.
        match unsafe { ffi::PyBuffer_FillInfo(view, slf.as_ptr(), buf, len, 0, flags) } {
            0 => Ok(()),
            _ => {
                host.memory.release();
                Err(PyErr::fetch(slf.py()))
            }
        }
    }

    /// End an export, so transfers may use the memory again.
    #[gen_stub(skip)]
    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {
        self.memory.release();
    }
}

impl HostBuffer {
    /// Begin an export of the bytes at the returned address, once the copies writing or reading
    /// them ended; transfers of the memory are refused until [`HostMemory::release`] ends it.
    pub(super) fn export(&self, py: Python<'_>) -> PyResult<*mut u8> {
        let address = py
            .detach(|| -> Result<usize, prelude::Error> {
                let mut memory = self.memory.lock();
                let mut bytes = memory
                    .slice_mut(self.bytes.clone())
                    .and_then(|bytes| bytes.into_bytes())?;
                self.memory.exports.fetch_add(1, Ordering::AcqRel);
                Ok(bytes.as_mut_ptr().expose_provenance())
            })
            .map_err(Error::from)?;
        Ok(std::ptr::with_exposed_provenance_mut(address))
    }

    /// The copies on these bytes that run or failed.
    fn copies(&self) -> Vec<Submitted> {
        let copies = &self.memory.copies;
        let mut copies = copies.lock().unwrap_or_else(PoisonError::into_inner);
        copies.retain(|(_, copy)| !copy.succeeded());
        copies
            .iter()
            .filter(|(bytes, _)| bytes.start < self.bytes.end && self.bytes.start < bytes.end)
            .map(|(_, copy)| copy.clone())
            .collect()
    }

    fn submit_to_device(
        &self,
        py: Python<'_>,
        device: &Device,
        buffer: &DramBuffer,
    ) -> PyResult<Submitted> {
        let mut target = buffer.0.alias(..).map_err(Error::from)?;
        let memory = Arc::clone(&self.memory);
        let bytes = self.bytes.clone();
        let copy = device.transfer(py, async move |device| {
            let memory = memory.lend()?;
            Ok::<Running, Error>(Box::pin(
                memory
                    .slice(bytes)?
                    .to_hbm(&mut device.pdma)
                    .output(&mut target)
                    .submit(),
            ))
        })?;
        Submitted::on(py, copy, [self])
    }
}

/// A submitted copy between host and device memory, or within device memory. It runs to its end
/// whether or not anyone keeps this handle or asks it.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
#[derive(Clone)]
pub(crate) struct Submitted(Arc<Mutex<State>>);

impl Submitted {
    /// The handle of `copy`, which raises here when the copy already failed.
    pub(super) fn new(py: Python<'_>, copy: Running) -> PyResult<Self> {
        let submitted = Self(Arc::new(Mutex::new(State::Running(copy))));
        submitted.done(py)?;
        Ok(submitted)
    }

    /// The handle of `copy`, which `wait` and `done` of each of `hosts`, the bytes it moves, ask
    /// too.
    pub(super) fn on<'a>(
        py: Python<'_>,
        copy: Running,
        hosts: impl IntoIterator<Item = &'a HostBuffer>,
    ) -> PyResult<Self> {
        let submitted = Self::new(py, copy)?;
        for host in hosts {
            let copies = &host.memory.copies;
            let mut copies = copies.lock().unwrap_or_else(PoisonError::into_inner);
            // Copies end about in turn, so dropping the oldest that ended keeps few of them.
            while copies.front().is_some_and(|(_, copy)| copy.succeeded()) {
                copies.pop_front();
            }
            copies.push_back((host.bytes.clone(), submitted.clone()));
        }
        Ok(submitted)
    }

    /// The state after asking the copy once, or `None` while a thread waits for it.
    fn ask(&self) -> Option<MutexGuard<'_, State>> {
        let mut state = match self.0.try_lock() {
            Ok(state) => state,
            Err(TryLockError::Poisoned(state)) => state.into_inner(),
            // A thread that waits holds the state until the copy ended.
            Err(TryLockError::WouldBlock) => return None,
        };
        let _ = state.poll(&mut std::task::Context::from_waker(Waker::noop()));
        Some(state)
    }

    /// Whether the copy ended and did not fail. Unlike `done` it never releases the GIL, so a
    /// caller may hold a lock that another thread takes with the GIL.
    fn succeeded(&self) -> bool {
        self.ask()
            .is_some_and(|state| matches!(*state, State::Ended(Ok(()))))
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Submitted {
    /// Whether the copy ended, without waiting for it.
    ///
    /// Raises:
    ///     RuntimeError: The copy failed.
    fn done(&self, py: Python<'_>) -> PyResult<bool> {
        self.ask().map_or(Ok(false), |state| state.ended(py))
    }

    /// Wait until the copy ended.
    ///
    /// Raises:
    ///     RuntimeError: The copy failed.
    pub(super) fn wait(&self, py: Python<'_>) -> PyResult<()> {
        // A thread that waits holds the state and takes the GIL to end, so this one waits for the
        // state without the GIL.
        let mut state = loop {
            match self.0.try_lock() {
                Ok(state) => break state,
                Err(TryLockError::Poisoned(state)) => break state.into_inner(),
                Err(TryLockError::WouldBlock) => py.detach(|| drop(self.0.lock())),
            }
        };
        if state
            .poll(&mut std::task::Context::from_waker(Waker::noop()))
            .is_pending()
        {
            let running = &mut *state;
            py.detach(|| {
                tokio::runtime::Builder::new_current_thread()
                    .build()?
                    .block_on(std::future::poll_fn(|context| running.poll(context)));
                io::Result::Ok(())
            })?;
        }
        state.ended(py).map(drop)
    }
}

/// A submitted copy until it ended, then its outcome, kept to raise again.
enum State {
    Running(Running),
    Ended(PyResult<()>),
}

/// A submitted copy, which borrows nothing.
pub(super) type Running = Pin<Box<dyn Future<Output = Result<(), prelude::Error>> + Send>>;

impl State {
    fn poll(&mut self, context: &mut std::task::Context<'_>) -> Poll<()> {
        if let Self::Running(running) = self {
            *self = Self::Ended(
                std::task::ready!(running.as_mut().poll(context))
                    .map_err(|error| Error::from(error).into()),
            );
        }
        Poll::Ready(())
    }

    fn ended(&self, py: Python<'_>) -> PyResult<bool> {
        match self {
            Self::Running(_) => Ok(false),
            Self::Ended(Ok(())) => Ok(true),
            Self::Ended(Err(error)) => Err(error.clone_ref(py)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::tests::{run, run_on_device};
    use furiosa_opt_std::runtime::DeviceError;
    use pyo3::exceptions::PyRuntimeError;
    use std::sync::atomic::AtomicBool;

    /// `done` returns `False` at once while a copy runs.
    #[test]
    fn reports_pending() {
        Python::initialize();
        Python::attach(|py| {
            assert!(
                !Bound::new(
                    py,
                    Submitted::new(py, Box::pin(std::future::pending())).unwrap(),
                )
                .unwrap()
                .call_method0("done")
                .unwrap()
                .extract::<bool>()
                .unwrap()
            );
        });
    }

    /// A host buffer and its copy's handle end together, in whichever order they are asked, and a
    /// view of other bytes ends at once.
    #[test]
    fn observes_copies_on_its_bytes() {
        Python::initialize();
        Python::attach(|py| {
            let host = HostBuffer::from(prelude::HostBuffer::zero(16));
            let (head, tail) = (host.slice(0, 8).unwrap(), host.slice(8, 8).unwrap());
            let ended = Arc::new(AtomicBool::new(false));
            let end = Arc::clone(&ended);
            let copy: Running = Box::pin(std::future::poll_fn(move |_| {
                match end.load(Ordering::Acquire) {
                    true => Poll::Ready(Ok(())),
                    false => Poll::Pending,
                }
            }));
            let submitted = Submitted::on(py, copy, [&head]).unwrap();
            assert!(!submitted.done(py).unwrap());
            assert!(!head.done(py).unwrap() && !host.done(py).unwrap());
            assert!(tail.done(py).unwrap());
            tail.wait(py).unwrap();
            ended.store(true, Ordering::Release);
            head.wait(py).unwrap();
            submitted.wait(py).unwrap();
            assert!(submitted.done(py).unwrap() && host.done(py).unwrap());
        });
    }

    /// A failed copy raises `RuntimeError` with its reason from `wait` and `done` of its handle
    /// and of its host buffer every time they are asked.
    #[test]
    fn preserves_failure() {
        Python::initialize();
        Python::attach(|py| {
            let mut polled = false;
            let host = HostBuffer::from(prelude::HostBuffer::zero(8));
            let failing = Submitted::on(
                py,
                Box::pin(std::future::poll_fn(move |context| {
                    context.waker().wake_by_ref();
                    if std::mem::replace(&mut polled, true) {
                        Poll::Ready(Err(DeviceError::Poisoned.into()))
                    } else {
                        Poll::Pending
                    }
                })),
                [&host],
            )
            .and_then(|submitted| Bound::new(py, submitted))
            .unwrap()
            .into_any();
            let host = Bound::new(py, host).unwrap().into_any();
            for (asked, ask) in [&host, &failing, &host]
                .into_iter()
                .flat_map(|asked| ["wait", "done"].map(|ask| (asked, ask)))
            {
                let failure = asked.call_method0(ask).unwrap_err();
                assert!(
                    failure.is_instance_of::<PyRuntimeError>(py),
                    "{ask}: {failure}"
                );
                assert_eq!(
                    failure.value(py).to_string(),
                    DeviceError::Poisoned.to_string()
                );
            }
        });
    }

    /// A buffer slice starts and ends at whole 8-byte words inside the buffer; another range is
    /// refused with `ValueError` and why.
    #[test]
    fn slices_buffers_at_whole_words() {
        run_on_device(
            c"
buffer = engine.DramBuffer(device, 16)
buffer.slice(8, 8)
aligned = 'a buffer slice starts and ends at multiples of 8 bytes'
outside = 'invalid request: the range is outside the buffer'
for offset, size, reason in ((1, 8, aligned), (0, 4, aligned), (8, 16, outside), (8, 2**64 - 8, outside)):
    try:
        buffer.slice(offset, size)
    except ValueError as error:
        assert str(error) == reason, (offset, size, error)
    else:
        raise AssertionError(f'{offset}, {size} must be refused')
",
        );
    }

    /// A host slice is a nonempty range inside the buffer or view it is cut from; any other is
    /// refused with `ValueError`.
    #[test]
    fn refuses_empty_and_outside_host_slices() {
        run(c"
host = HostBuffer(32)
view = host.slice(8, 16)
assert (len(host.slice(0, 32)), len(view), len(view.slice(4, 12))) == (32, 16, 12)
for buffer, offset, size in ((host, 0, 0), (host, 24, 16), (host, 2**63, 2**63), (view, 8, 16)):
    try:
        buffer.slice(offset, size)
    except ValueError:
        pass
    else:
        raise AssertionError(f'a slice of {size} bytes at {offset} must be refused')
");
    }

    /// Copies through host slices move exactly the slices' bytes, which the slices' buffer protocol
    /// reads back, across allocating, `out=`, and batched `Device` forms.
    #[test]
    fn copies_through_host_slices() {
        run_on_device(
            c"
data = engine.HostBuffer(bytes(range(64)))
buffer = data.slice(8, 32).to_device(device)
assert bytes(buffer.to_host(device)) == bytes(range(8, 40))
back = engine.HostBuffer(64)
buffer.slice(8, 16).to_host(device, out=back.slice(40, 16)).wait()
assert bytes(back) == bytes(40) + bytes(range(16, 32)) + bytes(8)
assert bytes(back.slice(40, 16)) == bytes(range(16, 32))
target = engine.DramBuffer(device, 32)
data.slice(0, 32).to_device(device, out=target).wait()
assert bytes(target.to_host(device)) == bytes(range(32))
batch_out = engine.HostBuffer(32)
device.to_device([(data.slice(0, 16), target.slice(0, 16)), (data.slice(32, 16), target.slice(16, 16))]).wait()
device.to_host([(target.slice(0, 16), batch_out.slice(16, 16)), (target.slice(16, 16), batch_out.slice(0, 16))]).wait()
assert bytes(batch_out) == bytes(range(32, 48)) + bytes(range(16))
src_tensor = engine.Tensor([10, 20, 30, 40])
dst_tensor = engine.Tensor.empty([4], dtype='int32')
placed = src_tensor.to_device(device)
placed.to_host(device, out=dst_tensor).wait()
assert dst_tensor.numpy().tolist() == [10, 20, 30, 40]
engine.Tensor([40, 30, 20, 10]).to_device(device, out=placed).wait()
assert placed.to_host(device).numpy().tolist() == [40, 30, 20, 10]
",
        );
    }

    /// A transfer of host memory Python holds an export of is refused with `BufferError`, through
    /// any view of the memory, and runs once the export is released.
    #[test]
    fn refuses_transfers_of_exported_memory() {
        run_on_device(
            c"
data, tensor = engine.HostBuffer(16), engine.Tensor([1, 2, 3, 4])
target = engine.DramBuffer(device, 16)
placed = engine.Tensor.from_buffer(target, [4], 'int32')
for host, transfers in (
    (data, (
        lambda: data.to_device(device),
        lambda: data.slice(8, 8).to_device(device),
        lambda: target.to_host(device, data),
        lambda: device.to_device([(data, target)]),
        lambda: device.to_host([(target, data)]),
    )),
    (tensor.buffer, (
        lambda: tensor.to_device(device),
        lambda: placed.to_host(device, tensor),
    )),
):
    view = memoryview(host)
    for transfer in transfers:
        try:
            transfer()
        except BufferError as error:
            reason = 'cannot transfer host memory while Python holds an export of it'
            assert str(error) == reason, error
        else:
            raise AssertionError('a transfer of exported memory must be refused')
    view.release()
    for transfer in transfers:
        transfer().wait()
    host.wait()
    assert host.done()
",
        );
    }

    /// A stored buffer exports exactly its tensor's bytes, read-only, and a detached one the same.
    #[test]
    fn exports_stored_bytes_read_only() {
        run(c"
buffer = Tensor.from_bytes('uint8', [3], b'abc').buffer
for stored in (buffer, buffer.detach()):
    view = memoryview(stored)
    assert (len(stored), view.readonly, bytes(view)) == (3, True, b'abc')
");
    }

    /// Of two copies into overlapping host slices, the one submitted later lands last, even when
    /// the earlier one runs longer.
    #[test]
    fn lands_overlapping_host_writes_in_submission_order() {
        run_on_device(
            c"
size = 64 << 20
ones = engine.DramBuffer(device, size)
engine.HostBuffer(bytes([1]) * size).to_device(device, ones).wait()
twos = engine.DramBuffer(device, 8)
engine.HostBuffer(bytes([2]) * 8).to_device(device, twos).wait()
host = engine.HostBuffer(size)
copies = [ones.to_host(device, host), twos.to_host(device, host.slice(size - 8, 8))]
for copy in copies:
    copy.wait()
assert bytes(host.slice(size - 16, 16)) == bytes([1]) * 8 + bytes([2]) * 8
",
        );
    }
}
