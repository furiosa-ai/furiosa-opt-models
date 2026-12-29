//! Host memory that transfers and Python share, and the handles of submitted copies.

use crate::Error;
use furiosa_opt_std::prelude;
use pyo3::exceptions::PyBufferError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::VecDeque;
use std::io;
use std::ops::Range;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::task::{Poll, Waker};

/// An allocation of host memory, which every view of its bytes shares.
pub(super) struct HostAllocation {
    bytes: Mutex<prelude::HostBuffer>,
    /// Never locked while waiting for a copy or for the GIL.
    copies: Mutex<Copies>,
    /// The exports Python holds.
    exports: AtomicUsize,
}

impl HostAllocation {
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

    /// End an export that [`HostView::export`] began, so transfers may use the memory again.
    pub(super) fn release(&self) {
        self.exports.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The copies submitted on an allocation, each with the bytes it moves, oldest first.
#[derive(Default)]
struct Copies {
    /// Kept to raise again. Lying apart, they keep no later success from being dropped.
    failed: Vec<(Range<usize>, Submitted)>,
    /// Submitted after every one of `failed`.
    running: VecDeque<(Range<usize>, Submitted)>,
}

impl Copies {
    /// Drop the oldest copies that succeeded and set aside those that failed, up to the first that
    /// runs. Copies end about in turn, so this keeps few that ended.
    fn settle(&mut self) {
        while let Some(succeeded) = self.running.front().and_then(|(_, copy)| copy.succeeded()) {
            let ended = self.running.pop_front();
            self.failed.extend(ended.filter(|_| !succeeded));
        }
    }
}

/// A range of an allocation of host memory. A slice shares the allocation, so one holds the bytes
/// of many copies.
///
/// Exporting waits for the copies already submitted on the bytes, and only for those. A copy
/// through any view of the memory is refused until every export is released.
#[derive(Clone)]
pub(crate) struct HostView {
    pub(super) memory: Arc<HostAllocation>,
    pub(super) bytes: Range<usize>,
}

/// All of `memory`.
impl From<prelude::HostBuffer> for HostView {
    fn from(memory: prelude::HostBuffer) -> Self {
        Self {
            bytes: 0..memory.len(),
            memory: Arc::new(HostAllocation {
                bytes: Mutex::new(memory),
                copies: Mutex::default(),
                exports: AtomicUsize::new(0),
            }),
        }
    }
}

impl HostView {
    pub(super) fn len(&self) -> usize {
        self.bytes.len()
    }

    /// The view of `bytes`, a range of this one.
    pub(super) fn slice(&self, bytes: Range<usize>) -> Self {
        assert!(bytes.start <= bytes.end && bytes.end <= self.len());
        Self {
            memory: Arc::clone(&self.memory),
            bytes: self.bytes.start + bytes.start..self.bytes.start + bytes.end,
        }
    }

    pub(super) fn is_pinned(&self, py: Python<'_>) -> bool {
        py.detach(|| self.memory.lock().is_pinned())
    }

    /// Runs `read` on the bytes without the GIL, once no copy writes them.
    pub(super) fn read<T: Send>(
        &self,
        py: Python<'_>,
        read: impl FnOnce(&[u8]) -> T + Send,
    ) -> Result<T, Error> {
        py.detach(|| {
            let memory = self.memory.lock();
            let view = memory.slice(self.bytes.clone())?;
            let bytes = view.bytes()?;
            Ok(read(&bytes))
        })
    }

    /// Runs `write` on the bytes without the GIL, once no copy reads or writes them.
    fn write<T: Send>(
        &self,
        py: Python<'_>,
        write: impl FnOnce(&mut [u8]) -> T + Send,
    ) -> Result<T, Error> {
        py.detach(|| {
            let mut memory = self.memory.lock();
            let mut bytes = memory.slice_mut(self.bytes.clone())?.into_bytes()?;
            Ok(write(&mut bytes))
        })
    }

    /// Wait for every copy submitted before this call that reads or writes these bytes.
    pub(super) fn wait(&self, py: Python<'_>) -> PyResult<()> {
        // Every copy ends before the first failure raises.
        let ended: Vec<_> = self.copies().iter().map(|copy| copy.wait(py)).collect();
        ended.into_iter().collect()
    }

    /// Whether every copy that `wait` waits for ended, without waiting for them.
    pub(super) fn done(&self, py: Python<'_>) -> PyResult<bool> {
        self.copies()
            .iter()
            .try_fold(true, |ended, copy| Ok(copy.done(py)? && ended))
    }

    /// Begin an export of the bytes at the returned address, once the copies writing or reading
    /// them ended; transfers of the memory are refused until [`HostAllocation::release`] ends it.
    pub(super) fn export(&self, py: Python<'_>) -> Result<*mut u8, Error> {
        let address = self.write(py, |bytes| {
            // Counted under the memory's lock, which a transfer takes to look for exports.
            self.memory.exports.fetch_add(1, Ordering::AcqRel);
            bytes.as_mut_ptr().expose_provenance()
        })?;
        Ok(std::ptr::with_exposed_provenance_mut(address))
    }

    /// The copies on these bytes that run or failed.
    fn copies(&self) -> Vec<Submitted> {
        let copies = &self.memory.copies;
        let mut copies = copies.lock().unwrap_or_else(PoisonError::into_inner);
        copies.settle();
        (copies.failed.iter())
            .chain(&copies.running)
            .filter(|(bytes, _)| bytes.start < self.bytes.end && self.bytes.start < bytes.end)
            .map(|(_, copy)| copy.clone())
            .collect()
    }
}

/// A submitted copy between host and device memory, or within device memory. It runs to its end
/// whether or not anyone keeps this handle or asks it.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models")]
#[derive(Clone)]
pub(crate) struct Submitted(Arc<Mutex<State>>);

impl Submitted {
    /// The handle of `copy`, which raises here when the copy already failed.
    pub(super) fn new<E: Into<Error> + Send + 'static>(
        py: Python<'_>,
        copy: impl Future<Output = Result<(), E>> + Send + 'static,
    ) -> PyResult<Self> {
        let copy = async move { copy.await.map_err(Into::<Error>::into) };
        let submitted = Self(Arc::new(Mutex::new(State::Running(Box::pin(copy)))));
        submitted.done(py)?;
        Ok(submitted)
    }

    /// The handle of a copy of no bytes.
    pub(super) fn ended() -> Self {
        Self(Arc::new(Mutex::new(State::Ended(Ok(())))))
    }

    /// The handle of `copy`, which `wait` and `done` of each of `hosts`, the bytes it moves, ask
    /// too.
    pub(super) fn on<'a, E: Into<Error> + Send + 'static>(
        py: Python<'_>,
        copy: impl Future<Output = Result<(), E>> + Send + 'static,
        hosts: impl IntoIterator<Item = &'a HostView>,
    ) -> PyResult<Self> {
        let submitted = Self::new(py, copy)?;
        for host in hosts {
            let copies = &host.memory.copies;
            let mut copies = copies.lock().unwrap_or_else(PoisonError::into_inner);
            copies.settle();
            (copies.running).push_back((host.bytes.clone(), submitted.clone()));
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

    /// Whether the copy that ended did not fail, or `None` while it runs. Unlike `done` it never
    /// releases the GIL, so a caller may hold a lock that another thread takes with the GIL.
    fn succeeded(&self) -> Option<bool> {
        match &*self.ask()? {
            State::Running(_) => None,
            State::Ended(outcome) => Some(outcome.is_ok()),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Submitted {
    /// Whether the copy ended, without waiting for it.
    ///
    /// Raises:
    ///     RuntimeError: The copy failed.
    pub(super) fn done(&self, py: Python<'_>) -> PyResult<bool> {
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
    Running(Pin<Box<dyn Future<Output = Result<(), Error>> + Send>>),
    Ended(PyResult<()>),
}

impl State {
    fn poll(&mut self, context: &mut std::task::Context<'_>) -> Poll<()> {
        if let Self::Running(running) = self {
            *self =
                Self::Ended(std::task::ready!(running.as_mut().poll(context)).map_err(PyErr::from));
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
    use crate::tensor::Tensor;
    use crate::tensor::tests::{run, run_on_device};
    use furiosa_opt_models::Dtype;
    use furiosa_opt_std::runtime::DeviceError;
    use pyo3::exceptions::PyRuntimeError;
    use std::sync::atomic::AtomicBool;

    /// `done` returns `False` at once while a copy runs.
    #[test]
    fn reports_pending() {
        Python::initialize();
        Python::attach(|py| {
            let pending = std::future::pending::<Result<(), Error>>();
            let submitted = Bound::new(py, Submitted::new(py, pending).unwrap()).unwrap();
            let done = submitted.call_method0("done").unwrap();
            assert!(!done.extract::<bool>().unwrap());
        });
    }

    /// Host memory and its copy's handle end together, in whichever order they are asked, and a
    /// view of other bytes ends at once.
    #[test]
    fn observes_copies_on_its_bytes() {
        Python::initialize();
        Python::attach(|py| {
            let host = HostView::from(prelude::HostBuffer::zero(16));
            let (head, tail) = (host.slice(0..8), host.slice(8..16));
            let ended = Arc::new(AtomicBool::new(false));
            let end = Arc::clone(&ended);
            let copy = std::future::poll_fn(move |_| match end.load(Ordering::Acquire) {
                true => Poll::Ready(Ok::<_, Error>(())),
                false => Poll::Pending,
            });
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
    /// and of its host tensor every time they are asked.
    #[test]
    fn preserves_failure() {
        Python::initialize();
        Python::attach(|py| {
            let mut polled = false;
            let host = Tensor::from_host_buffer(prelude::HostBuffer::zero(8), vec![8], Dtype::U8);
            let copy = std::future::poll_fn(move |context| {
                context.waker().wake_by_ref();
                if std::mem::replace(&mut polled, true) {
                    Poll::Ready(Err(prelude::Error::from(DeviceError::Poisoned)))
                } else {
                    Poll::Pending
                }
            });
            let failing = Submitted::on(py, copy, [host.as_host().unwrap().0])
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

    /// A failed copy keeps raising from its bytes, while the copies after it leave no record once
    /// they succeeded, even when only their handles are asked.
    #[test]
    fn forgets_successes_after_a_failure() {
        Python::initialize();
        Python::attach(|py| {
            let host = HostView::from(prelude::HostBuffer::zero(16));
            let (head, tail) = (host.slice(0..8), host.slice(8..16));
            let mut polled = false;
            let copy = std::future::poll_fn(move |_| match std::mem::replace(&mut polled, true) {
                true => Poll::Ready(Err(prelude::Error::from(DeviceError::Poisoned))),
                false => Poll::Pending,
            });
            Submitted::on(py, copy, [&head]).unwrap();
            for _ in 0..64 {
                let copy = std::future::ready(Ok::<_, Error>(()));
                Submitted::on(py, copy, [&host]).unwrap().wait(py).unwrap();
            }
            let copies = host.memory.copies.lock().unwrap();
            assert_eq!((copies.failed.len(), copies.running.len()), (1, 1));
            drop(copies);
            assert!(head.wait(py).is_err() && host.done(py).is_err());
            tail.wait(py).unwrap();
        });
    }

    /// Copies through host slices move exactly the slices' bytes, across allocating, `out=`, and
    /// batched `Device` forms.
    #[test]
    fn copies_through_host_slices() {
        run_on_device(
            c"
def host(values):
    return engine.Tensor(list(values), dtype='uint8')
data = host(range(64))
placed = data[8:40].to_device(device)
assert bytes(placed.to_host(device)) == bytes(range(8, 40))
back = engine.Tensor.empty([64], 'uint8')
placed[8:24].to_host(device, out=back[40:56]).wait()
assert bytes(back) == bytes(40) + bytes(range(16, 32)) + bytes(8)
assert bytes(back[40:56]) == bytes(range(16, 32))
target = engine.Tensor.empty([32], 'uint8', device=device)
data[:32].to_device(device, out=target).wait()
assert bytes(target.to_host(device)) == bytes(range(32))
gathered = engine.Tensor.empty([32], 'uint8')
device.to_device([(data[:16], target[:16]), (data[32:48], target[16:])]).wait()
device.to_host([(target[:16], gathered[16:]), (target[16:], gathered[:16])]).wait()
assert bytes(gathered) == bytes(range(32, 48)) + bytes(range(16))
assert device.to_host([(target[:0], gathered[:0])]).done()
try:
    device.to_host([(target[:16], gathered[:16]), (target[16:], gathered[8:24])])
except ValueError as error:
    assert str(error) == 'invalid request: batched host destinations overlap', error
else:
    raise AssertionError('overlapping destinations must be refused')
values = engine.Tensor.empty([4], 'int32')
placed = engine.Tensor([10, 20, 30, 40]).to_device(device)
placed.to_host(device, out=values).wait()
assert values.numpy().tolist() == [10, 20, 30, 40]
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
data = engine.Tensor([1, 2, 3, 4])
placed = engine.Tensor.empty([4], 'int32', device=device)
transfers = (
    lambda: data.to_device(device),
    lambda: data[2:].to_device(device),
    lambda: placed.to_host(device, data),
    lambda: device.to_device([(data, placed)]),
    lambda: device.to_host([(placed, data)]),
)
for exported in (data, data[:1]):
    view = memoryview(exported)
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
    data.wait()
    assert data.done()
",
        );
    }

    /// `memoryview` changes a host tensor in place and reads a stored one, read-only; a device
    /// tensor exports nothing.
    #[test]
    fn exports_bytes_of_host_tensors() {
        run(c"
host = Tensor([1, 2, 3, 4], dtype='uint8')
memoryview(host[1:3])[:] = b'ab'
assert (bytes(host), host.nbytes) == (b'\\x01ab\\x04', 4)
stored = Tensor.from_bytes('uint8', [3], b'abc')
for tensor in (stored, stored.detach()):
    view = memoryview(tensor)
    assert (tensor.nbytes, view.readonly, bytes(view)) == (3, True, b'abc')
");
        run_on_device(
            c"
placed = engine.Tensor.empty([2], 'int32', device=device)
assert placed.nbytes == 8
try:
    memoryview(placed)
except BufferError as error:
    assert str(error) == 'only a tensor in host memory exports its bytes', error
else:
    raise AssertionError('a device tensor must be refused')
",
        );
    }

    /// Of two copies into overlapping host slices, the one submitted later lands last, even when
    /// the earlier one runs longer.
    #[test]
    fn lands_overlapping_host_writes_in_submission_order() {
        run_on_device(
            c"
size = 64 << 20
def filled(value, size):
    host = engine.Tensor.empty([size], 'uint8')
    memoryview(host)[:] = bytes([value]) * size
    return host.to_device(device)
ones, twos = filled(1, size), filled(2, 8)
host = engine.Tensor.empty([size], 'uint8')
for copy in [ones.to_host(device, host), twos.to_host(device, host[size - 8:])]:
    copy.wait()
assert bytes(host[size - 16:]) == bytes([1]) * 8 + bytes([2]) * 8
",
        );
    }
}
