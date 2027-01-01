//! Host memory that transfers and Python share, and the handles of submitted copies.

use crate::Error;
use furiosa_opt_std::prelude;
use pyo3::exceptions::PyBufferError;
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::VecDeque;
use std::io;
use std::ops::Range;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::task::{Context, Poll, Waker};

/// A range of an allocation of host memory. A slice shares the allocation, so one holds the bytes
/// of many copies.
///
/// Exporting waits for the copies already submitted on the bytes, and only for those. Python may
/// write exported bytes, so until the release a read or another export of them is refused, and so
/// is a copy through any view of the memory.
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
                exports: Mutex::default(),
            }),
        }
    }
}

impl HostView {
    /// Runs `read` on the bytes without the GIL, once no copy writes them; refused while Python
    /// holds an export of any of them.
    pub(super) fn read<T: Send>(
        &self,
        py: Python<'_>,
        read: impl FnOnce(&[u8]) -> T + Send,
    ) -> Result<T, Error> {
        py.detach(|| {
            // An export begins under this lock, so none begins before `read` ends.
            let memory = self.memory.lock();
            self.check_exports("read")?;
            let view = memory.slice(self.bytes.clone())?;
            let bytes = view.bytes()?;
            Ok(read(&bytes))
        })
    }

    /// Runs `write` on the bytes without the GIL, once no copy reads or writes them; refused while
    /// Python holds an export of any of them.
    pub(super) fn write<T: Send>(
        &self,
        py: Python<'_>,
        write: impl FnOnce(&mut [u8]) -> T + Send,
    ) -> Result<T, Error> {
        py.detach(|| {
            let mut memory = self.memory.lock();
            self.check_exports("write")?;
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
    /// them ended, until [`HostView::release`] ends it; refused while Python holds another export
    /// of any of them.
    pub(super) fn export(&self, py: Python<'_>) -> Result<*mut u8, Error> {
        let address = py.detach(|| {
            let mut memory = self.memory.lock();
            self.check_exports("export")?;
            let mut bytes = memory.slice_mut(self.bytes.clone())?.into_bytes()?;
            // Added under the memory's lock, which a read or a transfer takes to look for exports.
            self.memory.exports().push(self.bytes.clone());
            Ok::<_, Error>(bytes.as_mut_ptr().expose_provenance())
        })?;
        Ok(std::ptr::with_exposed_provenance_mut(address))
    }

    /// End an export of the bytes that [`HostView::export`] began.
    pub(super) fn release(&self) {
        let mut exports = self.memory.exports();
        let ended = exports.iter().position(|held| *held == self.bytes);
        exports.swap_remove(ended.expect("an export began before its release"));
    }

    /// The view of `bytes`, a range of this one.
    pub(super) fn slice(&self, bytes: Range<usize>) -> Self {
        assert!(bytes.start <= bytes.end && bytes.end <= self.len());
        Self {
            memory: Arc::clone(&self.memory),
            bytes: self.bytes.start + bytes.start..self.bytes.start + bytes.end,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.bytes.len()
    }

    pub(super) fn is_pinned(&self, py: Python<'_>) -> bool {
        py.detach(|| self.memory.lock().is_pinned())
    }

    /// Refuses to `act` on the bytes while Python holds an export of any of them.
    fn check_exports(&self, act: &str) -> PyResult<()> {
        let overlaps =
            |held: &Range<usize>| held.start < self.bytes.end && self.bytes.start < held.end;
        if self.memory.exports().iter().any(overlaps) {
            return Err(PyBufferError::new_err(format!(
                "cannot {act} host memory while Python holds a writable export of it"
            )));
        }
        Ok(())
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

/// An allocation of host memory, which every view of its bytes shares.
pub(super) struct HostAllocation {
    bytes: Mutex<prelude::HostBuffer>,
    /// Never locked while waiting for a copy or for the GIL.
    copies: Mutex<Copies>,
    /// The bytes of each export Python holds. Never locked while waiting for a copy or for the GIL.
    exports: Mutex<Vec<Range<usize>>>,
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
        if !self.exports().is_empty() {
            return Err(PyBufferError::new_err(
                "cannot transfer host memory while Python holds an export of it",
            ));
        }
        Ok(bytes)
    }

    fn exports(&self) -> MutexGuard<'_, Vec<Range<usize>>> {
        self.exports.lock().unwrap_or_else(PoisonError::into_inner)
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
        let succeeded = |(_, copy): &(Range<usize>, Submitted)| match &*copy.poll()? {
            State::Running(_) => None,
            State::Ended(outcome) => Some(outcome.is_ok()),
        };
        while let Some(succeeded) = self.running.front().and_then(succeeded) {
            let ended = self.running.pop_front();
            self.failed.extend(ended.filter(|_| !succeeded));
        }
    }
}

/// A submitted copy between host and device memory, or within device memory. It runs to its end
/// whether or not anyone keeps this handle or asks it.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models")]
#[derive(Clone)]
pub(crate) struct Submitted(Arc<Mutex<State>>);

#[gen_stub_pymethods]
#[pymethods]
impl Submitted {
    /// Wait until the copy ended.
    ///
    /// Raises:
    ///     RuntimeError: The copy failed.
    pub(super) fn wait(&self, py: Python<'_>) -> PyResult<()> {
        let mut state = (self.0.lock_py_attached(py)).unwrap_or_else(PoisonError::into_inner);
        if (state.poll(&mut Context::from_waker(Waker::noop()))).is_pending() {
            let running = &mut *state;
            py.detach(|| {
                tokio::runtime::Builder::new_current_thread()
                    .build()?
                    .block_on(std::future::poll_fn(|context| running.poll(context)));
                io::Result::Ok(())
            })?;
        }
        state.succeeded(py).map(drop)
    }

    /// Whether the copy ended, without waiting for it.
    ///
    /// Raises:
    ///     RuntimeError: The copy failed.
    pub(super) fn done(&self, py: Python<'_>) -> PyResult<bool> {
        self.poll().map_or(Ok(false), |state| state.succeeded(py))
    }
}

impl Submitted {
    /// The handle of `copy`, which raises here when the copy already failed.
    pub(crate) fn new<E: Into<Error> + Send + 'static>(
        py: Python<'_>,
        copy: impl Future<Output = Result<(), E>> + Send + 'static,
    ) -> PyResult<Self> {
        let copy = async move { copy.await.map_err(Into::<Error>::into) };
        let submitted = Self(Arc::new(Mutex::new(State::Running(Box::pin(copy)))));
        submitted.done(py)?;
        Ok(submitted)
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

    /// The handle of a copy of no bytes.
    pub(super) fn ended() -> Self {
        Self(Arc::new(Mutex::new(State::Ended(Ok(())))))
    }

    /// The state after asking the copy once, or `None` while a thread waits for it. It releases no
    /// GIL, so a caller may hold a lock that another thread takes with the GIL.
    fn poll(&self) -> Option<MutexGuard<'_, State>> {
        let mut state = match self.0.try_lock() {
            Ok(state) => state,
            Err(TryLockError::Poisoned(state)) => state.into_inner(),
            // A thread that waits holds the state until the copy ended.
            Err(TryLockError::WouldBlock) => return None,
        };
        let _ = state.poll(&mut Context::from_waker(Waker::noop()));
        Some(state)
    }
}

/// A submitted copy until it ended, then its outcome, kept to raise again.
enum State {
    Running(Pin<Box<dyn Future<Output = Result<(), Error>> + Send>>),
    Ended(PyResult<()>),
}

impl State {
    fn poll(&mut self, context: &mut Context<'_>) -> Poll<()> {
        if let Self::Running(running) = self {
            *self =
                Self::Ended(std::task::ready!(running.as_mut().poll(context)).map_err(PyErr::from));
        }
        Poll::Ready(())
    }

    /// Whether the copy ended, raising its failure.
    fn succeeded(&self, py: Python<'_>) -> PyResult<bool> {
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
    use std::sync::atomic::{AtomicBool, Ordering};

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

    /// Host memory and its copy's handle end together; a view of other bytes ends at once.
    #[test]
    fn observes_copies_on_its_bytes() {
        Python::initialize();
        Python::attach(|py| {
            let host = HostView::from(prelude::HostBuffer::from_vec(vec![0; 16]));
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

    /// A failed copy raises `RuntimeError` from its handle and its tensor every time.
    #[test]
    fn preserves_failure() {
        Python::initialize();
        Python::attach(|py| {
            let mut polled = false;
            let host = Tensor::from_host_buffer(
                prelude::HostBuffer::from_vec(vec![0; 8]),
                vec![8],
                Dtype::U8,
            );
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

    /// A failed copy keeps raising from its bytes, while later copies leave no record.
    #[test]
    fn forgets_successes_after_a_failure() {
        Python::initialize();
        Python::attach(|py| {
            let host = HostView::from(prelude::HostBuffer::from_vec(vec![0; 16]));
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

    /// Copies through host slices move exactly the slices' bytes, in every form.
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

    /// A transfer of memory Python holds an export of raises `BufferError` until its release.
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

    /// Bytes Python holds an export of are neither read nor exported again until its release, while
    /// the other bytes of the memory stay free.
    #[test]
    fn refuses_reads_and_exports_of_exported_bytes() {
        run(c"
def refused(action, *calls):
    for call in calls:
        try:
            call()
        except BufferError as error:
            reason = f'cannot {action} host memory while Python holds a writable export of it'
            assert str(error) == reason, error
        else:
            raise AssertionError(f'{action} of exported bytes must be refused')
host = Tensor([1, 2, 3, 4], dtype='uint8')
for exported in (host, host[:2]):
    view = memoryview(exported)
    refused('read', host.numpy, host[1:3].numpy, lambda: host.__dlpack__(copy=True))
    refused('export', lambda: memoryview(host), lambda: memoryview(host[1:3]), host.__dlpack__)
    view[0] += 1
    view.release()
    assert bytes(host) == bytes(host.numpy())
assert host.numpy().tolist() == [3, 2, 3, 4]
with memoryview(host[:2]) as head, memoryview(host[2:]) as tail:
    head[0], tail[0] = 7, 8
assert host.numpy().tolist() == [7, 2, 8, 4]
array = np.from_dlpack(host)
refused('read', host.numpy)
refused('export', lambda: memoryview(host))
del array
assert memoryview(host).tolist() == [7, 2, 8, 4]
");
    }

    /// `memoryview` writes a host tensor, only reads a stored one, and refuses a device one.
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

    /// Of two copies into overlapping host slices, the one submitted later lands last.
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
