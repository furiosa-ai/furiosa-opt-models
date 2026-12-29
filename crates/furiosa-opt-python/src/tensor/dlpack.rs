//! The `dlpack.h` C ABI: the copy of an exporter's capsule into a host tensor, and the capsule that
//! shares a host tensor's memory with a consumer.

use super::host::{HostAllocation, HostView};
use super::{Dtype, Element};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::IntoPyDict;
use pyo3::{ffi, prelude::*};
use std::ffi::{CStr, c_void};
use std::slice;
use std::sync::Arc;

/// `kDLCPU`, and its one device.
pub(super) const HOST: (i32, i32) = (1, 0);

/// Set in a versioned capsule whose values no one else holds.
const IS_COPIED: u64 = 1 << 1;

/// Copy the host tensor `value` exports as a DLPack capsule.
pub(super) fn import(value: &Bound<'_, PyAny>) -> PyResult<super::Tensor> {
    let py = value.py();
    // Versioned capsules also carry read-only arrays; older exporters only know the legacy one.
    let capsule = match value.call_method(
        "__dlpack__",
        (),
        Some(&[("max_version", (1, 0))].into_py_dict(py)?),
    ) {
        Err(error) if error.is_instance_of::<PyTypeError>(py) => {
            value.call_method0("__dlpack__")?
        }
        capsule => capsule?,
    };
    // SAFETY: the capsule names select the DLPack struct layout the exporter promises; the
    // capsule is renamed after copying so ownership passes to this call exactly once.
    unsafe {
        let versioned = ffi::PyCapsule_GetPointer(capsule.as_ptr(), Versioned::NAME.as_ptr());
        if !versioned.is_null() {
            let managed = versioned.cast::<Versioned>();
            // Another major version may lay out the tensor differently; the exporter still owns it.
            if (*managed).version[0] != 1 {
                return Err(PyValueError::new_err("unsupported dlpack version"));
            }
            let tensor = (*managed).tensor.to_host();
            ffi::PyCapsule_SetName(capsule.as_ptr(), c"used_dltensor_versioned".as_ptr());
            if let Some(deleter) = (*managed).deleter {
                deleter(managed);
            }
            return tensor;
        }
        ffi::PyErr_Clear();
        let managed =
            ffi::PyCapsule_GetPointer(capsule.as_ptr(), Managed::NAME.as_ptr()).cast::<Managed>();
        if managed.is_null() {
            return Err(PyErr::fetch(py));
        }
        let tensor = (*managed).tensor.to_host();
        ffi::PyCapsule_SetName(capsule.as_ptr(), c"used_dltensor".as_ptr());
        if let Some(deleter) = (*managed).deleter {
            deleter(managed);
        }
        tensor
    }
}

/// An export of a host tensor's memory, and the axes its capsule points at.
pub(super) struct Export {
    memory: Arc<HostAllocation>,
    data: *const u8,
    dtype: [u8; 2],
    shape: Vec<i64>,
    strides: Vec<i64>,
}

impl Export {
    /// Begins the export of the values of `shape` and `dtype` that `host` holds, once the copies on
    /// them ended.
    pub(super) fn new(
        py: Python<'_>,
        host: &HostView,
        shape: &[usize],
        dtype: Dtype,
    ) -> PyResult<Self> {
        let dtype = Element(dtype).to_dlpack()?;
        // Nothing fails between the start of the export and the value whose drop ends it.
        let strides = contiguous(shape)?;
        let shape = shape.iter().copied().map(axis).collect::<PyResult<_>>()?;
        Ok(Self {
            data: host.export(py)?,
            memory: Arc::clone(&host.memory),
            dtype,
            shape,
            strides,
        })
    }

    /// The capsule of consumers that ask for DLPack 1.0 or later.
    pub(super) fn versioned(self, py: Python<'_>, copied: bool) -> PyResult<Py<PyAny>> {
        Versioned {
            version: [1, 0],
            tensor: self.tensor(),
            context: self.into_context(),
            deleter: Some(Versioned::free),
            flags: if copied { IS_COPIED } else { 0 },
        }
        .into_capsule(py)
    }

    /// The capsule of consumers that name no version.
    pub(super) fn legacy(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Managed {
            tensor: self.tensor(),
            context: self.into_context(),
            deleter: Some(Managed::free),
        }
        .into_capsule(py)
    }

    /// The tensor these axes describe, which stays valid until this export drops.
    fn tensor(&self) -> Tensor {
        Tensor {
            data: self.data,
            device: HOST.into(),
            ndim: self.shape.len() as i32,
            dtype: self.dtype,
            lanes: 1,
            shape: self.shape.as_ptr(),
            strides: self.strides.as_ptr(),
            offset: 0,
        }
    }

    fn into_context(self) -> *mut c_void {
        Box::into_raw(Box::new(self)).cast()
    }
}

impl Drop for Export {
    fn drop(&mut self) {
        self.memory.release();
    }
}

/// A `dlpack.h` struct that a capsule points at, whose context is a boxed [`Export`].
trait Exchange: Sized {
    /// The capsule's name until a consumer takes the struct and renames it.
    const NAME: &'static CStr;

    fn context(&self) -> *mut c_void;

    /// The capsule that owns this struct until a consumer takes it.
    fn into_capsule(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let managed = Box::into_raw(Box::new(self));
        // SAFETY: the pointer and the static name outlive the capsule, which frees the struct
        // unless a consumer took it.
        unsafe {
            let capsule =
                ffi::PyCapsule_New(managed.cast(), Self::NAME.as_ptr(), Some(Self::release));
            Py::from_owned_ptr_or_err(py, capsule).inspect_err(|_| Self::free(managed))
        }
    }

    /// The deleter a consumer calls once, on any thread.
    ///
    /// # Safety
    /// `managed` came from `into_capsule` and is not used again.
    unsafe extern "C" fn free(managed: *mut Self) {
        // SAFETY: `into_capsule` boxed the struct and `into_context` its context.
        unsafe {
            let managed = Box::from_raw(managed);
            drop(Box::from_raw(managed.context().cast::<Export>()));
        }
    }

    /// The capsule's destructor, which frees a struct no consumer took.
    ///
    /// # Safety
    /// Python calls it once, with a capsule that `into_capsule` made.
    unsafe extern "C" fn release(capsule: *mut ffi::PyObject) {
        // SAFETY: a capsule that kept its name still owns the struct it points at.
        unsafe {
            if ffi::PyCapsule_IsValid(capsule, Self::NAME.as_ptr()) == 1 {
                Self::free(ffi::PyCapsule_GetPointer(capsule, Self::NAME.as_ptr()).cast());
            }
        }
    }
}

impl Exchange for Managed {
    const NAME: &'static CStr = c"dltensor";

    fn context(&self) -> *mut c_void {
        self.context
    }
}

impl Exchange for Versioned {
    const NAME: &'static CStr = c"dltensor_versioned";

    fn context(&self) -> *mut c_void {
        self.context
    }
}

/// The strides, in elements, of a C-contiguous tensor of `shape`.
fn contiguous(shape: &[usize]) -> PyResult<Vec<i64>> {
    let mut strides = vec![1_i64; shape.len()];
    for at in (1..shape.len()).rev() {
        strides[at - 1] = strides[at]
            .checked_mul(axis(shape[at])?.max(1))
            .ok_or_else(too_large)?;
    }
    Ok(strides)
}

/// `size` as DLPack counts an axis.
fn axis(size: usize) -> PyResult<i64> {
    i64::try_from(size).map_err(|_| too_large())
}

fn too_large() -> PyErr {
    PyValueError::new_err("the tensor's shape exceeds DLPack's 64-bit axes")
}

#[repr(C)]
struct Managed {
    tensor: Tensor,
    context: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut Managed)>,
}

#[repr(C)]
struct Versioned {
    version: [u32; 2],
    context: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut Versioned)>,
    flags: u64,
    tensor: Tensor,
}

#[repr(C)]
struct Tensor {
    data: *const u8,
    device: [i32; 2],
    ndim: i32,
    dtype: [u8; 2],
    lanes: u16,
    shape: *const i64,
    strides: *const i64,
    offset: u64,
}

impl Tensor {
    /// Copy the elements in logical order into a new host `Tensor`.
    ///
    /// # Safety
    /// `self` points at live exporter memory described by its shape and strides.
    unsafe fn to_host(&self) -> PyResult<super::Tensor> {
        if self.device[0] != HOST.0 {
            return Err(PyValueError::new_err("from_dlpack requires host memory"));
        }
        if self.lanes != 1 {
            return Err(PyValueError::new_err("unsupported tensor dtype"));
        }
        let element = Element::from_dlpack(self.dtype)?;
        let ndim =
            usize::try_from(self.ndim).map_err(|_| PyValueError::new_err("negative rank"))?;
        // SAFETY: a non-null `shape` holds `ndim` axes, by this function's contract.
        let shape = unsafe { Self::axes(self.shape, ndim) }?
            .iter()
            .map(|&axis| usize::try_from(axis).map_err(|_| PyValueError::new_err("negative axis")))
            .collect::<PyResult<Vec<_>>>()?;
        let length = element.bytes(&shape)?;
        let Element(dtype) = element;
        if length == 0 {
            return Ok(super::Tensor::from_host_buffer(
                Vec::new().into(),
                shape,
                dtype,
            ));
        }
        if self.data.is_null() {
            return Err(PyValueError::new_err("null dlpack data"));
        }
        let start = isize::try_from(self.offset)
            .map_err(|_| PyValueError::new_err("invalid dlpack byte offset"))?;
        let width = dtype.size();
        let contiguous = contiguous(&shape)?;
        let strides = if self.strides.is_null() {
            contiguous.as_slice()
        } else {
            // SAFETY: a non-null `strides` holds `ndim` axes, by this function's contract.
            unsafe { Self::axes(self.strides, ndim) }?
        };
        // The lowest and the highest element bound every offset, so the copies cannot overflow.
        shape
            .iter()
            .zip(strides)
            .try_fold((0isize, 0isize), |(low, high), (&axis, &stride)| {
                let step = isize::try_from(stride)
                    .ok()?
                    .checked_mul(isize::try_from(axis).ok()? - 1)?;
                Some((
                    low.checked_add(step.min(0))?,
                    high.checked_add(step.max(0))?,
                ))
            })
            .and_then(|(low, high)| {
                let first = self.data.addr().checked_add_signed(start)?;
                first.checked_add_signed(low.checked_mul(width as isize)?)?;
                first.checked_add_signed(high.checked_add(1)?.checked_mul(width as isize)?)
            })
            .ok_or_else(|| PyValueError::new_err("invalid dlpack strides"))?;
        // SAFETY: `data` is not null, and the exporter's memory spans its byte offset.
        let base = unsafe { self.data.offset(start) };
        let bytes = if strides == contiguous || shape.iter().all(|&axis| axis <= 1) {
            unsafe { slice::from_raw_parts(base, length) }.to_vec()
        } else {
            (0..length / width)
                .flat_map(|index| {
                    let offset = shape
                        .iter()
                        .zip(strides)
                        .rev()
                        .scan(index, |rest, (&axis, &stride)| {
                            let position = *rest % axis;
                            *rest /= axis;
                            Some(position as isize * stride as isize)
                        })
                        .sum::<isize>();
                    unsafe { slice::from_raw_parts(base.offset(offset * width as isize), width) }
                })
                .copied()
                .collect()
        };
        Ok(super::Tensor::from_host_buffer(bytes.into(), shape, dtype))
    }

    /// The `ndim` values at `pointer`, which a scalar may leave null.
    ///
    /// # Safety
    /// `pointer` is null, unaligned, or points at `ndim` values that live for `'a`.
    unsafe fn axes<'a>(pointer: *const i64, ndim: usize) -> PyResult<&'a [i64]> {
        if ndim == 0 {
            return Ok(&[]);
        }
        if pointer.is_null() || !pointer.is_aligned() {
            return Err(PyValueError::new_err("invalid dlpack pointer"));
        }
        // SAFETY: `pointer` is not null and is aligned, so it points at `ndim` live values.
        Ok(unsafe { slice::from_raw_parts(pointer, ndim) })
    }
}

#[cfg(test)]
mod tests {
    use super::Tensor;
    use crate::tensor::tests::{run, run_on_device};
    use pyo3::Python;
    use std::ptr;

    /// A scalar is copied although its exporter leaves the shape and strides null.
    #[test]
    fn copies_scalar_without_shape() {
        let value = 7i32;
        let scalar = Tensor {
            data: ptr::from_ref(&value).cast(),
            device: [1, 0],
            ndim: 0,
            dtype: [0, 32],
            lanes: 1,
            shape: ptr::null(),
            strides: ptr::null(),
            offset: 0,
        };
        Python::initialize();
        Python::attach(|py| {
            // SAFETY: `data` points at `value`, the scalar's one element.
            let host = unsafe { scalar.to_host() }.unwrap();
            assert!(host.as_host().unwrap().1.is_empty());
            assert_eq!(host.read_host_bytes(py).unwrap(), value.to_le_bytes());
        });
    }

    /// DLPack exporters are read through the versioned capsule, which carries read-only arrays,
    /// and through the legacy capsule of exporters that do not take `max_version`.
    #[test]
    fn imports_dlpack_capsules() {
        run(c"
class Legacy:
    def __init__(self, array):
        self.array = array
    def __dlpack__(self):
        return self.array.__dlpack__()

frozen = np.frombuffer(np.arange(4, dtype=np.int32).tobytes(), dtype=np.int32)
np.testing.assert_array_equal(Tensor.from_dlpack(frozen).numpy(), frozen)
legacy = Legacy(np.arange(3, dtype=np.int32))
np.testing.assert_array_equal(Tensor.from_dlpack(legacy).numpy(), [0, 1, 2])
");
    }

    /// A capsule `from_dlpack` cannot copy is refused with `ValueError` and why, from memory off
    /// the host to strides outside the address space; unchanged, it copies.
    #[test]
    fn refuses_capsules_it_cannot_copy() {
        run(c"
import ctypes

class DlTensor(ctypes.Structure):
    _fields_ = [
        ('data', ctypes.c_void_p), ('device', ctypes.c_int32 * 2), ('ndim', ctypes.c_int32),
        ('dtype', ctypes.c_uint8 * 2), ('lanes', ctypes.c_uint16),
        ('shape', ctypes.POINTER(ctypes.c_int64)), ('strides', ctypes.POINTER(ctypes.c_int64)),
        ('offset', ctypes.c_uint64),
    ]

class Managed(ctypes.Structure):
    _fields_ = [('tensor', DlTensor), ('context', ctypes.c_void_p), ('deleter', ctypes.c_void_p)]

class Versioned(ctypes.Structure):
    _fields_ = [
        ('version', ctypes.c_uint32 * 2), ('context', ctypes.c_void_p),
        ('deleter', ctypes.c_void_p), ('flags', ctypes.c_uint64), ('tensor', DlTensor),
    ]

capsule = ctypes.pythonapi.PyCapsule_New
capsule.restype = ctypes.py_object
capsule.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]

class Exporter:
    # Three int32 values on the host as a legacy capsule, `edit` applied to its tensor. The
    # exporter owns everything the capsule points at, and the capsule frees nothing.
    def __init__(self, edit):
        self.values = np.arange(3, dtype=np.int32)
        self.shape = (ctypes.c_int64 * 1)(3)
        self.name = ctypes.create_string_buffer(b'dltensor')
        self.managed = Managed()
        tensor = self.managed.tensor
        tensor.data, tensor.ndim, tensor.lanes = self.values.ctypes.data, 1, 1
        tensor.device[0], tensor.dtype[0], tensor.dtype[1] = 1, 0, 32
        tensor.shape = self.shape
        edit(tensor)

    def __dlpack__(self):
        return capsule(ctypes.addressof(self.managed), ctypes.addressof(self.name), None)

class NextMajor:
    def __init__(self):
        self.name = ctypes.create_string_buffer(b'dltensor_versioned')
        self.managed = Versioned()
        self.managed.version[0] = 2

    def __dlpack__(self, max_version):
        return capsule(ctypes.addressof(self.managed), ctypes.addressof(self.name), None)

def device(tensor):
    tensor.device[0] = 2
def rank(tensor):
    tensor.ndim = -1
def axis(tensor):
    tensor.shape[0] = -1
def lanes(tensor):
    tensor.lanes = 2
def shape(tensor):
    tensor.shape = None
def unaligned(tensor):
    address = ctypes.addressof(tensor.shape.contents) + 1
    tensor.shape = ctypes.cast(address, ctypes.POINTER(ctypes.c_int64))
def data(tensor):
    tensor.data = None
def offset(tensor):
    tensor.offset = 2**63
def backward(tensor):
    tensor.strides = (ctypes.c_int64 * 1)(-(2**60))
def overflow(tensor):
    tensor.strides = (ctypes.c_int64 * 1)(2**62)

np.testing.assert_array_equal(Tensor.from_dlpack(Exporter(lambda _: None)).numpy(), [0, 1, 2])
for exporter, reason in (
    (NextMajor(), 'unsupported dlpack version'),
    (Exporter(device), 'from_dlpack requires host memory'),
    (Exporter(rank), 'negative rank'),
    (Exporter(axis), 'negative axis'),
    (Exporter(lanes), 'unsupported tensor dtype'),
    (Exporter(shape), 'invalid dlpack pointer'),
    (Exporter(unaligned), 'invalid dlpack pointer'),
    (Exporter(data), 'null dlpack data'),
    (Exporter(offset), 'invalid dlpack byte offset'),
    (Exporter(backward), 'invalid dlpack strides'),
    (Exporter(overflow), 'invalid dlpack strides'),
):
    try:
        Tensor.from_dlpack(exporter)
    except ValueError as error:
        assert str(error) == reason, error
    else:
        raise AssertionError(f'must be refused: {reason}')
");
    }

    /// A strided DLPack source is copied in logical element order, a reversed axis from its end.
    #[test]
    fn copies_strided_dlpack_in_order() {
        run(c"
values = np.arange(12, dtype=np.float32).reshape(3, 4)
for source in (values.T, np.flip(values), np.flip(values, 0), values[::-2, 1:], values.T[:, ::-1]):
    host = Tensor.from_dlpack(source)
    assert host.shape == list(source.shape)
    np.testing.assert_array_equal(host.numpy(), source)
");
    }

    /// A host tensor's versioned and legacy capsules share its memory, name its dtype and shape, and
    /// give back its values; `copy=True` exports a copy instead.
    #[test]
    fn exports_host_tensors() {
        run(c"
class Legacy:
    def __init__(self, host):
        self.host = host
    def __dlpack__(self):
        return self.host.__dlpack__()

for host in (
    Tensor([[1, 2, 3], [4, 5, 6]]),
    Tensor([[1.5, -2.0]], dtype='bfloat16'),
    Tensor([0.5], dtype='float64'),
    Tensor([True, False], dtype='bool'),
    Tensor(7),
    Tensor.empty([2, 0, 3], 'float32'),
):
    assert host.__dlpack_device__() == (1, 0)
    for exporter in (host, Legacy(host)):
        back = Tensor.from_dlpack(exporter)
        assert (back.dtype, back.shape) == (host.dtype, host.shape)
        np.testing.assert_array_equal(back.numpy(), host.numpy())

host = Tensor([1, 2, 3])
names = [
    repr(host.__dlpack__(max_version=version)).split()[2]
    for version in (None, (0, 8), (1, 0), (2, 0))
]
assert names == ['\"dltensor\"'] * 2 + ['\"dltensor_versioned\"'] * 2, names

class Fresh:
    def __dlpack__(self, max_version=None):
        return host.__dlpack__(max_version=max_version, copy=True)

class Host:
    def __init__(self, exporter):
        self.exporter = exporter
    def __dlpack_device__(self):
        return (1, 0)
    def __dlpack__(self, **options):
        return self.exporter.__dlpack__(max_version=options.get('max_version'))

shared, copied = np.from_dlpack(host), np.from_dlpack(Host(Fresh()))
memoryview(host)[:] = np.array([4, 5, 6], dtype=np.int32).tobytes()
assert (shared.tolist(), copied.tolist()) == ([4, 5, 6], [1, 2, 3])
");
    }

    /// An axis or a stride past DLPack's signed 64 bits is refused with `ValueError`, and leaves the
    /// memory free for transfers and later exports.
    #[test]
    fn refuses_axes_past_dlpack() {
        run_on_device(
            c"
for shape in ([0, 2**63], [2**63, 0], [0, 2**62, 4]):
    host = engine.Tensor.empty(shape, 'uint8')
    for version in (None, (1, 0)):
        try:
            host.__dlpack__(max_version=version)
        except ValueError as error:
            assert str(error) == \"the tensor's shape exceeds DLPack's 64-bit axes\", error
        else:
            raise AssertionError(f'{shape} must be refused')
    device.to_device([(host, engine.Tensor.empty([0], 'uint8', device=device))]).wait()
engine.Tensor.empty([0, 2**62, 1], 'uint8').__dlpack__()
",
        );
    }

    /// A stream, another device, and a tensor outside host memory are refused, each with why.
    #[test]
    fn refuses_exports_off_the_host() {
        run_on_device(
            c"
stored = engine.Tensor.from_bytes('uint8', [2], b'ab')
host = stored.to_host()
memory = 'only a Tensor[host.Dram] exports DLPack; call to_host() first'
for call, kind, reason in (
    (lambda: host.__dlpack__(stream=1), BufferError, 'host memory takes no DLPack stream'),
    (
        lambda: host.__dlpack__(dl_device=(2, 0)),
        BufferError,
        'a host tensor exports DLPack only to host memory',
    ),
    *(
        (call, TypeError, memory)
        for tensor in (stored, host.to_device(device))
        for call in (tensor.__dlpack__, tensor.__dlpack_device__)
    ),
):
    try:
        call()
    except kind as error:
        assert str(error) == reason, error
    else:
        raise AssertionError(reason)
host.__dlpack__(dl_device=(1, 0), copy=False)
",
        );
    }

    /// Transfers of exported memory are refused while a capsule or its consumer lives, and run once
    /// either is freed; a copy leaves the tensor free.
    #[test]
    fn holds_transfers_until_an_export_ends() {
        run_on_device(
            c"
import numpy as np

host = engine.Tensor([1, 2, 3, 4])
placed = host.to_device(device)

def refused():
    for transfer in (lambda: host.to_device(device), lambda: placed.to_host(device, host)):
        try:
            transfer()
        except BufferError:
            continue
        return False
    return True

for version in (None, (1, 0)):
    capsule = host.__dlpack__(max_version=version)
    assert refused()
    del capsule
    assert not refused()
array = np.from_dlpack(host)
assert refused()
part = array[1:]
del array
assert refused() and part.tolist() == [2, 3, 4]
del part
assert not refused()
copied = host.__dlpack__(copy=True)
assert not refused()
",
        );
    }
}
