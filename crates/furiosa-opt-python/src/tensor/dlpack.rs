//! The `dlpack.h` C ABI, and the copy of an exporter's capsule into a host tensor.

use super::Element;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::IntoPyDict;
use pyo3::{ffi, prelude::*};
use std::ffi::c_void;
use std::slice;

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
        let versioned = ffi::PyCapsule_GetPointer(capsule.as_ptr(), c"dltensor_versioned".as_ptr());
        if !versioned.is_null() {
            let managed = versioned.cast::<Versioned>();
            let tensor = (*managed).tensor.to_host();
            ffi::PyCapsule_SetName(capsule.as_ptr(), c"used_dltensor_versioned".as_ptr());
            if let Some(deleter) = (*managed).deleter {
                deleter(managed);
            }
            return tensor;
        }
        ffi::PyErr_Clear();
        let managed =
            ffi::PyCapsule_GetPointer(capsule.as_ptr(), c"dltensor".as_ptr()).cast::<Managed>();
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
        const CPU: i32 = 1;
        if self.device[0] != CPU {
            return Err(PyValueError::new_err("from_dlpack requires host memory"));
        }
        if self.lanes != 1 {
            return Err(PyValueError::new_err("unsupported tensor dtype"));
        }
        let element = Element::from_dlpack(self.dtype)?;
        let ndim =
            usize::try_from(self.ndim).map_err(|_| PyValueError::new_err("negative rank"))?;
        let axes = |pointer: *const i64| unsafe { slice::from_raw_parts(pointer, ndim) };
        let shape = axes(self.shape)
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
        let width = dtype.size();
        let base = unsafe { self.data.add(self.offset as usize) };
        let contiguous = shape
            .iter()
            .rev()
            .scan(1, |stride, &axis| {
                let current = *stride;
                *stride *= axis;
                Some(current as i64)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>();
        let strides = if self.strides.is_null() {
            &contiguous
        } else {
            axes(self.strides)
        };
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
}

#[cfg(test)]
mod tests {
    use crate::tensor::tests::run;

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

    /// A capsule `from_dlpack` cannot copy is refused with `ValueError` and why: memory off the
    /// host, a negative rank, a negative axis and lanes of a vector dtype; unchanged, it copies.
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

def device(tensor):
    tensor.device[0] = 2
def rank(tensor):
    tensor.ndim = -1
def axis(tensor):
    tensor.shape[0] = -1
def lanes(tensor):
    tensor.lanes = 2

np.testing.assert_array_equal(Tensor.from_dlpack(Exporter(lambda _: None)).numpy(), [0, 1, 2])
for edit, reason in (
    (device, 'from_dlpack requires host memory'),
    (rank, 'negative rank'),
    (axis, 'negative axis'),
    (lanes, 'unsupported tensor dtype'),
):
    try:
        Tensor.from_dlpack(Exporter(edit))
    except ValueError as error:
        assert str(error) == reason, error
    else:
        raise AssertionError(f'{edit.__name__} must be refused')
");
    }

    /// A strided DLPack source is copied in logical element order.
    #[test]
    fn copies_strided_dlpack_in_order() {
        run(c"
source = np.arange(12, dtype=np.float32).reshape(3, 4).T
host = Tensor.from_dlpack(source)
assert host.shape == [4, 3]
np.testing.assert_array_equal(host.numpy(), source)
");
    }
}
