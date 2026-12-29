//! Devices, and the tensors a framework moves between its host and a device.
//!
//! A framework copies inputs to the device before a call and reads results back after it.
//! `to_device` and `to_host` copy a tensor between host and device memory, returning a new tensor or
//! a `Submitted` handle for in-place copies; `Device` copies many in one batch, and also within
//! device memory. For example, `Tensor.from_dlpack(rows).to_device(device)` copies a PyTorch tensor
//! to `device`. A slice of a tensor's leading axis shares its memory.
//! Device memory belongs to one `Device`, and a transfer refuses that of another.
//!
//! The device runs a call's launches after those of the calls submitted before it, and after the
//! copies submitted before it on their bytes. A copy runs after the earlier calls and copies that
//! write its bytes, through whichever tensor or slice names them, and also after those that read the
//! bytes it writes. A copy of pinned host memory or within device memory may return before it ends;
//! `wait` of its `Submitted` handle or of a tensor, every other copy and `Device.synchronize` wait
//! for the device, and nothing else waits for a launch. `done` asks what `wait` waits for without
//! waiting.

use super::Error;
use furiosa_opt_models::{self as models, Dtype};
use furiosa_opt_std::prelude;
use half::bf16;
use host::HostView;
use numpy::IntoPyArray;
use pyo3::IntoPyObjectExt;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::types::{
    PyByteArray, PyInt, PyList, PyMemoryView, PySlice, PySliceMethods, PyString, PyTuple,
};
use pyo3::{ffi, prelude::*};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;

mod device;
mod dlpack;
mod host;
pub(crate) mod memory;

pub(super) use device::{Context, Device, Placement};
pub(super) use host::Submitted;

enum TensorMemory {
    Storage(models::Tensor<models::host::Storage>),
    Host {
        /// Exactly its values.
        view: HostView,
        shape: Vec<usize>,
        dtype: Dtype,
    },
    Device(models::Tensor),
}

/// Bytes the values of `tensor` span, on each chip.
fn nbytes<X: models::Memory>(tensor: &models::Tensor<X>) -> usize {
    (tensor.shape().iter()).fold(tensor.dtype().size(), |size, &axis| size * axis)
}

/// Runtime-typed tensor in the memory its type names, of dtype `bool`, `uint8`, `int8`, `int16`,
/// `int32`, `int64`, `float16`, `bfloat16`, `float32`, `float64`, `float8_e4m3fn` or
/// `float8_e5m2`.
///
/// `memoryview` and NumPy read the bytes of a tensor in host memory without a copy, and change those
/// of one in `host.Dram`. A copy of its memory is refused with `BufferError` until every such export
/// is released.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models")]
pub(super) struct Tensor(TensorMemory);

#[gen_stub_pymethods]
#[pymethods]
impl Tensor {
    /// Size of each axis.
    #[getter]
    fn shape(&self) -> Vec<usize> {
        match &self.0 {
            TensorMemory::Storage(tensor) => tensor.shape().to_vec(),
            TensorMemory::Host { shape, .. } => shape.clone(),
            TensorMemory::Device(tensor) => tensor.shape().to_vec(),
        }
    }

    /// Element type name.
    #[getter]
    fn dtype(&self) -> Element {
        match &self.0 {
            TensorMemory::Storage(tensor) => Element(tensor.dtype()),
            TensorMemory::Host { dtype, .. } => Element(*dtype),
            TensorMemory::Device(tensor) => Element(tensor.dtype()),
        }
    }

    /// Bytes the values span, on each chip.
    #[getter]
    fn nbytes(&self) -> usize {
        match &self.0 {
            TensorMemory::Storage(tensor) => nbytes(tensor),
            TensorMemory::Host { view, .. } => view.len(),
            TensorMemory::Device(tensor) => nbytes(tensor),
        }
    }

    /// Whether the memory is page-locked, so transfers use it directly and asynchronously.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Dram`.
    #[getter]
    fn is_pinned(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(self.as_host()?.0.is_pinned(py))
    }

    /// The mappings of the chips and of the elements each chip holds, as text: `("2", "(d0, d1)")`
    /// is a two-dimensional tensor in row-major order, the same on both of two chips.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `device.Dram`.
    #[getter]
    fn mapping(&self) -> PyResult<(String, String)> {
        let (chip, element) = self.as_device()?.mapping();
        Ok((chip.to_string(), element.to_string()))
    }

    /// Copy nested Python lists or tuples of numbers into a host tensor as `dtype`, by default
    /// int32, the index type of a call, when every value is an integer and float32 otherwise.
    ///
    /// Raises:
    ///     ValueError: The nesting is ragged, a value does not fit `dtype`, or `dtype` is
    ///         `float8_e4m3fn` or `float8_e5m2` (use `from_dlpack`).
    #[new]
    #[pyo3(signature = (values, *, dtype=None))]
    #[gen_stub(override_return_type(type_repr = "Tensor[host.Dram]"))]
    fn new(
        #[gen_stub(override_type(type_repr = "list[object] | tuple[object, ...] | float"))]
        values: &Bound<'_, PyAny>,
        dtype: Option<Element>,
    ) -> PyResult<Self> {
        fn walk<'py>(
            value: &Bound<'py, PyAny>,
            depth: usize,
            shape: &mut Vec<usize>,
            leaves: &mut Vec<Bound<'py, PyAny>>,
        ) -> PyResult<()> {
            let items = match value.cast::<PyList>() {
                Ok(list) => list.iter().collect::<Vec<_>>(),
                Err(_) => match value.cast::<PyTuple>() {
                    Ok(tuple) => tuple.iter().collect(),
                    Err(_) if depth == shape.len() => {
                        leaves.push(value.clone());
                        return Ok(());
                    }
                    Err(_) => return Err(PyValueError::new_err("values must not be ragged")),
                },
            };
            if depth == shape.len() && leaves.is_empty() {
                shape.push(items.len());
            } else if shape.get(depth) != Some(&items.len()) {
                return Err(PyValueError::new_err("values must not be ragged"));
            }
            items
                .iter()
                .try_for_each(|item| walk(item, depth + 1, shape, leaves))
        }
        let (mut shape, mut leaves) = (Vec::new(), Vec::new());
        walk(values, 0, &mut shape, &mut leaves)?;
        let dtype = match dtype {
            Some(Element(dtype)) => dtype,
            None if leaves.iter().all(|leaf| leaf.is_instance_of::<PyInt>()) => Dtype::I32,
            None => Dtype::F32,
        };
        let range = |_| PyValueError::new_err("value does not fit the tensor dtype");
        let bytes = leaves
            .iter()
            .map(|leaf| {
                let integer = || leaf.extract::<i64>();
                Ok(match dtype {
                    Dtype::Bool => vec![u8::from(leaf.extract::<bool>()?)],
                    Dtype::U8 => vec![u8::try_from(integer()?).map_err(range)?],
                    Dtype::I8 => i8::try_from(integer()?)
                        .map_err(range)?
                        .to_le_bytes()
                        .to_vec(),
                    Dtype::I16 => i16::try_from(integer()?)
                        .map_err(range)?
                        .to_le_bytes()
                        .to_vec(),
                    Dtype::I32 => i32::try_from(integer()?)
                        .map_err(range)?
                        .to_le_bytes()
                        .to_vec(),
                    Dtype::I64 => integer()?.to_le_bytes().to_vec(),
                    Dtype::F16 => half::f16::from_f64(leaf.extract()?).to_le_bytes().to_vec(),
                    Dtype::Bf16 => bf16::from_f64(leaf.extract()?).to_le_bytes().to_vec(),
                    Dtype::F32 => (leaf.extract::<f64>()? as f32).to_le_bytes().to_vec(),
                    Dtype::F64 => leaf.extract::<f64>()?.to_le_bytes().to_vec(),
                    _ => return Err(PyValueError::new_err("use from_dlpack for this dtype")),
                })
            })
            .collect::<PyResult<Vec<_>>>()?
            .concat();
        Ok(Self::from_host_buffer(bytes.into(), shape, dtype))
    }

    /// A tensor of `shape` on each chip of `device`, whose values are undefined until written, or a
    /// zeroed one in host memory, page-locked where the system provides it.
    ///
    /// Raises:
    ///     ValueError: The size of `shape` overflows, or `dtype` is unsupported.
    ///     RuntimeError: The allocation on `device` fails.
    #[staticmethod]
    #[pyo3(signature = (shape, dtype, *, device=None))]
    #[gen_stub(override_return_type(type_repr = "Tensor[host.Dram] | Tensor[device.Dram]"))]
    fn empty(
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "list[int]"))] shape: Vec<usize>,
        dtype: Element,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        let Element(dtype) = dtype;
        let Some(device) = device else {
            let host = models::Tensor::<models::host::Dram>::empty(shape, dtype)?;
            return Ok(Self::from_host(host));
        };
        let context = device.lock(py)?;
        let placed = models::Tensor::<models::device::Dram>::empty(&context.device, shape, dtype)?;
        Ok(Self::from_device(placed))
    }

    /// Copy any host tensor that exports DLPack (NumPy, PyTorch, JAX); a strided source, also one
    /// that runs backward such as `numpy.flip` gives, is copied in logical order.
    ///
    /// Raises:
    ///     ValueError: The tensor is not on the host or its dtype is unsupported.
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "Tensor[host.Dram]"))]
    fn from_dlpack(
        #[gen_stub(override_type(type_repr = "object"))] value: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        dlpack::import(value)
    }

    /// The DLPack device of the values: `(1, 0)`, the host's memory.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Dram`.
    fn __dlpack_device__(&self) -> PyResult<(i32, i32)> {
        self.exportable().map(|_| dlpack::HOST)
    }

    /// Export the values as a DLPack capsule, for example to `torch.from_dlpack`, once the copies
    /// on them ended. The consumer shares and may write this memory unless `copy` is `True`.
    ///
    /// A transfer of the memory is refused with `BufferError` until the consumer's tensor, or a
    /// capsule nobody consumed, is freed. `max_version` of 1.0 or later gives a versioned capsule.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Dram`.
    ///     BufferError: `stream` is not `None`, or `dl_device` is not the host's memory.
    ///     RuntimeError: A copy that wrote the values failed.
    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    #[gen_stub(override_return_type(type_repr = "typing_extensions.CapsuleType", imports = ("typing_extensions",)))]
    fn __dlpack__(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "object | None"))] stream: Option<&Bound<'_, PyAny>>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let (view, shape, dtype) = self.exportable()?;
        if stream.is_some() {
            return Err(PyBufferError::new_err("host memory takes no DLPack stream"));
        }
        if dl_device.is_some_and(|device| device != dlpack::HOST) {
            return Err(PyBufferError::new_err(
                "a host tensor exports DLPack only to host memory",
            ));
        }
        let copied = copy == Some(true);
        let export = if copied {
            let bytes = self.read_host_bytes(py)?;
            dlpack::Export::new(py, &prelude::HostBuffer::from(bytes).into(), shape, dtype)?
        } else {
            dlpack::Export::new(py, view, shape, dtype)?
        };
        match max_version {
            Some((1.., _)) => export.versioned(py, copied),
            _ => export.legacy(py),
        }
    }

    /// Build a stored tensor from `dtype`, `shape`, and raw little-endian bytes of a C-contiguous
    /// buffer such as `bytes`, `bytearray`, or `memoryview`.
    ///
    /// Raises:
    ///     TypeError: `data` is not a C-contiguous buffer.
    ///     ValueError: `dtype` is unsupported or the byte length does not match `dtype` and
    ///         `shape`.
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "Tensor[host.Storage]"))]
    fn from_bytes(
        dtype: Element,
        #[gen_stub(override_type(type_repr = "list[int]"))] shape: Vec<usize>,
        #[gen_stub(override_type(type_repr = "typing_extensions.Buffer", imports = ("typing_extensions",)))]
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let view = PyMemoryView::from(data)?.call_method1("cast", ("B",))?;
        let buffer = PyBuffer::<u8>::get(&view)?;
        let mut bytes = vec![0u8; buffer.item_count()];
        buffer.copy_to_slice(data.py(), &mut bytes)?;
        let tensor = models::Tensor::<models::host::Storage>::from_bytes(bytes, shape, dtype.0)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self::from_storage(tensor))
    }

    /// This tensor with its bytes copied into host memory, apart from its checkpoint file.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Storage`.
    #[gen_stub(override_return_type(type_repr = "Tensor[host.Storage]"))]
    fn detach(&self, py: Python<'_>) -> PyResult<Self> {
        let stored = self.as_storage()?;
        Ok(Self::from_storage(py.detach(|| stored.detach())))
    }

    /// Overwrite a host tensor's contents with raw little-endian `bytes`.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Dram`.
    ///     ValueError: `len(bytes)` differs from the tensor size.
    fn write(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "bytes"))] bytes: &[u8],
    ) -> PyResult<()> {
        let (view, _, _) = self.as_host()?;
        if bytes.len() != view.len() {
            return Err(PyValueError::new_err("host bytes do not match tensor size"));
        }
        Ok(view.write(py, |held| held.copy_from_slice(bytes))?)
    }

    /// Read `size` bytes at `offset` of the file `path` into this host tensor.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Dram`.
    ///     ValueError: `size` is not the tensor's `nbytes`.
    ///     OSError: Opening, seeking or reading `path` fails.
    fn read_from_file(
        &self,
        py: Python<'_>,
        path: PathBuf,
        offset: u64,
        size: usize,
    ) -> Result<(), Error> {
        let (view, _, _) = self.as_host()?;
        if size != view.len() {
            return Err(PyValueError::new_err(format!(
                "read size {size} does not match the tensor's {} bytes",
                view.len()
            ))
            .into());
        }
        view.write(py, |bytes| -> io::Result<()> {
            let mut file = File::open(&path)?;
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(bytes)
        })??;
        Ok(())
    }

    /// Return a host snapshot; NumPy observes BF16 values as lossless F32 values.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Dram`.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.generic]", imports = ("numpy", "numpy.typing")))]
    fn numpy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (view, shape, dtype) = self.as_host()?;
        if dtype == Dtype::Bf16 {
            let widen =
                |pair: &[u8]| bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32();
            return view
                .read(py, |bytes| {
                    bytes.chunks_exact(2).map(widen).collect::<Vec<_>>()
                })?
                .into_pyarray(py)
                .call_method1("reshape", (shape.to_vec(),))
                .map(Bound::unbind);
        }
        let snapshot = PyByteArray::new_with(py, view.len(), |snapshot| {
            Ok(view.read(py, |bytes| snapshot.copy_from_slice(bytes))?)
        })?;
        py.import("numpy")?
            .call_method1("frombuffer", (snapshot, Element(dtype).name()?))?
            .call_method1("reshape", (shape.to_vec(),))
            .map(Bound::unbind)
    }

    /// Wait, without copying the tensor, for the calls and copies submitted before this one that
    /// write a device tensor, or for the copies that read or write a host tensor.
    ///
    /// Raises:
    ///     TypeError: This tensor is in `host.Storage`.
    ///     RuntimeError: One of them failed.
    fn wait(&self, py: Python<'_>) -> PyResult<()> {
        match &self.0 {
            TensorMemory::Storage(_) => Err(Self::refuse_wait()),
            TensorMemory::Host { view, .. } => view.wait(py),
            TensorMemory::Device(tensor) => Submitted::new(py, tensor.ready())?.wait(py),
        }
    }

    /// Whether the calls and copies that `wait` waits for ended, without waiting for them.
    ///
    /// Raises:
    ///     TypeError: This tensor is in `host.Storage`.
    ///     RuntimeError: One of them failed.
    fn done(&self, py: Python<'_>) -> PyResult<bool> {
        match &self.0 {
            TensorMemory::Storage(_) => Err(Self::refuse_wait()),
            TensorMemory::Host { view, .. } => view.done(py),
            TensorMemory::Device(tensor) => Submitted::new(py, tensor.ready())?.done(py),
        }
    }

    /// Copy a stored tensor, or a device tensor's values on the first chip of `device`, to host
    /// memory; return a new `Tensor[host.Dram]` when `out` is `None`, or a `Submitted` handle once
    /// submitted into `out`.
    ///
    /// Raises:
    ///     TypeError: This tensor is already in `host.Dram`, `device` is given without a tensor in
    ///         `device.Dram` or missing with one, `out` is given with a tensor in `host.Storage`,
    ///         or `out` is not in `host.Dram`.
    ///     BufferError: A `memoryview` or another export of the memory of `out` is held.
    ///     ValueError: This tensor lies on another device, or `out` has another shape or dtype.
    ///     OSError: Reading a stored tensor fails.
    ///     RuntimeError: The transfer fails, or a call that writes a device tensor failed.
    #[pyo3(signature = (device=None, out=None))]
    #[gen_stub(override_return_type(type_repr = "Tensor[host.Dram] | Submitted"))]
    fn to_host(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
        #[gen_stub(override_type(type_repr = "Tensor[host.Dram] | None"))] out: Option<&Tensor>,
    ) -> PyResult<Py<PyAny>> {
        match &self.0 {
            TensorMemory::Storage(stored) => {
                Device::refuse(device, "tensor")?;
                if out.is_some() {
                    return Err(PyTypeError::new_err(
                        "tensor is in host.Storage; to_host() takes no out",
                    ));
                }
                Self::stage(stored, py)?.into_py_any(py)
            }
            TensorMemory::Device(tensor) => {
                let device = Device::require(device, "tensor")?;
                if let Some(host) = out {
                    return Self::submit_to_host(py, device, tensor, host)?.into_py_any(py);
                }
                let host = Self::from_host_buffer(
                    prelude::HostBuffer::zero(nbytes(tensor)),
                    tensor.shape().to_vec(),
                    tensor.dtype(),
                );
                let _ = Self::submit_to_host(py, device, tensor, &host)?;
                host.into_py_any(py)
            }
            TensorMemory::Host { .. } => {
                Err(PyTypeError::new_err("tensor is already in host.Dram"))
            }
        }
    }

    /// Copy to the memory of `device`, replicated on each chip: allocate and return a new
    /// `Tensor[device.Dram]` when `out` is `None`, or return a `Submitted` handle once submitted
    /// into `out`.
    ///
    /// Raises:
    ///     TypeError: This tensor is already in `device.Dram`, or `out` is not in `device.Dram`.
    ///     BufferError: A `memoryview` or another export of a host tensor's memory is held.
    ///     ValueError: `out` lies on another device, or has another shape or dtype.
    ///     OSError: Reading a stored tensor fails.
    ///     RuntimeError: The transfer fails.
    #[pyo3(signature = (device, out=None))]
    #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram] | Submitted"))]
    fn to_device(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "Tensor[device.Dram] | None"))] out: Option<&Tensor>,
    ) -> PyResult<Py<PyAny>> {
        let staged;
        let host = match &self.0 {
            TensorMemory::Storage(stored) => {
                staged = Self::stage(stored, py)?;
                &staged
            }
            TensorMemory::Host { .. } => self,
            TensorMemory::Device(_) => {
                return Err(PyTypeError::new_err("tensor is already in device.Dram"));
            }
        };
        if let Some(target) = out {
            return host
                .submit_to_device(py, device, target.as_device()?)?
                .into_py_any(py);
        }
        let (_, shape, dtype) = host.as_host()?;
        let placed = models::Tensor::<models::device::Dram>::empty(
            &device.lock(py)?.device,
            shape.to_vec(),
            dtype,
        )
        .map_err(Error::from)?;
        let _ = host.submit_to_device(py, device, &placed)?;
        Self::from_device(placed).into_py_any(py)
    }

    /// The rows `start:stop` of the leading axis, sharing this tensor's memory.
    ///
    /// Raises:
    ///     TypeError: This tensor is in `host.Storage`.
    ///     ValueError: The tensor has no axes, or the slice steps by other than one row.
    #[gen_stub(override_return_type(type_repr = "Tensor[host.Dram] | Tensor[device.Dram]"))]
    fn __getitem__(
        &self,
        #[gen_stub(override_type(type_repr = "slice"))] rows: &Bound<'_, PySlice>,
    ) -> PyResult<Self> {
        if matches!(self.0, TensorMemory::Storage(_)) {
            return Err(PyTypeError::new_err(
                "expected a Tensor[host.Dram] or a Tensor[device.Dram]",
            ));
        }
        let mut shape = self.shape();
        let leading = *shape
            .first()
            .ok_or_else(|| PyValueError::new_err("a scalar has no rows"))?;
        let rows = rows.indices(isize::try_from(leading)?)?;
        if rows.step != 1 {
            return Err(PyValueError::new_err("a row slice steps by one row"));
        }
        let start = usize::try_from(rows.start)?;
        let end = start + rows.slicelength;
        match &self.0 {
            TensorMemory::Device(tensor) => Ok(Self::from_device(
                tensor.slice(start..end).map_err(Error::from)?,
            )),
            TensorMemory::Host { view, dtype, .. } => {
                let row = Element(*dtype).bytes(&shape[1..])?;
                shape[0] = rows.slicelength;
                Ok(Self(TensorMemory::Host {
                    view: view.slice(start * row..end * row),
                    shape,
                    dtype: *dtype,
                }))
            }
            TensorMemory::Storage(_) => unreachable!("a stored tensor was refused"),
        }
    }

    /// Export the bytes without a copy: read-only for a stored tensor, and writable for one in
    /// `host.Dram` once the copies writing or reading them ended.
    #[gen_stub(skip)]
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let py = slf.py();
        let (address, readonly) = match &slf.get().0 {
            TensorMemory::Storage(tensor) => (tensor.bytes().as_ptr().cast_mut(), 1),
            TensorMemory::Host { view, .. } => (view.export(py)?, 0),
            TensorMemory::Device(_) => {
                return Err(PyBufferError::new_err(
                    "only a tensor in host memory exports its bytes",
                ));
            }
        };
        let len = slf.get().nbytes() as ffi::Py_ssize_t;
        // SAFETY: the view holds a reference to `slf`, whose memory never moves or resizes; the
        // static `B` format leaves nothing for a release to free.
        let filled = unsafe {
            ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr(),
                address.cast::<c_void>(),
                len,
                readonly,
                flags,
            )
        };
        if filled == 0 {
            return Ok(());
        }
        let error = PyErr::fetch(py);
        slf.get().release();
        Err(error)
    }

    /// End an export, so transfers may use the memory again.
    #[gen_stub(skip)]
    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {
        self.release();
    }
}

impl Tensor {
    /// Ends an export of the bytes; only one of `host.Dram` holds transfers off.
    fn release(&self) {
        if let TensorMemory::Host { view, .. } = &self.0 {
            view.memory.release();
        }
    }

    /// Refuses a wait for a stored tensor, which no transfer uses.
    fn refuse_wait() -> PyErr {
        PyTypeError::new_err("tensor is in host.Storage; no transfer uses it")
    }

    pub(super) fn from_storage(tensor: models::Tensor<models::host::Storage>) -> Self {
        Self(TensorMemory::Storage(tensor))
    }

    pub(super) fn as_storage(&self) -> PyResult<&models::Tensor<models::host::Storage>> {
        match &self.0 {
            TensorMemory::Storage(tensor) => Ok(tensor),
            _ => Err(PyTypeError::new_err("expected a Tensor[host.Storage]")),
        }
    }

    /// A stored tensor of these values: a stored tensor itself, or a copy of a host one.
    pub(super) fn to_storage(
        &self,
        py: Python<'_>,
    ) -> PyResult<models::Tensor<models::host::Storage>> {
        match &self.0 {
            TensorMemory::Storage(tensor) => Ok(tensor.clone()),
            TensorMemory::Host { shape, dtype, .. } => {
                let bytes = self.read_host_bytes(py)?;
                Ok(models::Tensor::<models::host::Storage>::from_bytes(
                    bytes,
                    shape.clone(),
                    *dtype,
                )
                .map_err(Error::from)?)
            }
            TensorMemory::Device(_) => Err(PyTypeError::new_err(
                "expected a Tensor[host.Storage] or a Tensor[host.Dram]",
            )),
        }
    }

    pub(super) fn from_host(tensor: models::Tensor<models::host::Dram>) -> Self {
        let (shape, dtype) = (tensor.shape().to_vec(), tensor.dtype());
        Self::from_host_buffer(tensor.into(), shape, dtype)
    }

    pub(super) fn from_device(tensor: models::Tensor) -> Self {
        Self(TensorMemory::Device(tensor))
    }

    pub(super) fn from_host_buffer(
        buffer: prelude::HostBuffer,
        shape: Vec<usize>,
        dtype: Dtype,
    ) -> Self {
        Self(TensorMemory::Host {
            view: buffer.into(),
            shape,
            dtype,
        })
    }

    pub(super) fn as_host(&self) -> PyResult<(&HostView, &[usize], Dtype)> {
        match &self.0 {
            TensorMemory::Host { view, shape, dtype } => Ok((view, shape, *dtype)),
            _ => Err(PyTypeError::new_err("expected a Tensor[host.Dram]")),
        }
    }

    /// The host tensor's parts, for DLPack, which names no other memory.
    fn exportable(&self) -> PyResult<(&HostView, &[usize], Dtype)> {
        self.as_host().map_err(|_| {
            PyTypeError::new_err("only a Tensor[host.Dram] exports DLPack; call to_host() first")
        })
    }

    pub(super) fn read_host_bytes(&self, py: Python<'_>) -> PyResult<Vec<u8>> {
        Ok(self.as_host()?.0.read(py, <[u8]>::to_vec)?)
    }

    pub(super) fn as_device(&self) -> PyResult<&models::Tensor> {
        match &self.0 {
            TensorMemory::Device(tensor) => Ok(tensor),
            _ => Err(PyTypeError::new_err("expected a Tensor[device.Dram]")),
        }
    }

    /// `stored` copied into host memory a transfer reads.
    fn stage(stored: &models::Tensor<models::host::Storage>, py: Python<'_>) -> PyResult<Self> {
        let host = py.detach(|| stored.to_host()).map_err(Error::from)?;
        Ok(Self::from_host(host))
    }

    fn submit_to_device(
        &self,
        py: Python<'_>,
        device: &Device,
        target: &models::Tensor,
    ) -> PyResult<Submitted> {
        let (source, shape, dtype) = self.as_host()?;
        Self::alike(target, shape, dtype)?;
        if source.len() == 0 {
            return Ok(Submitted::ended());
        }
        let (memory, mut target) = (Arc::clone(&source.memory), target.clone());
        let bytes = source.bytes.clone();
        let copy = device.transfer(py, async move |device| {
            let memory = memory.lend()?;
            let host = memory.slice(bytes)?;
            let copy = models::ToDevice::from_slice(host, shape, dtype, device);
            Ok::<_, Error>(copy.output(&mut target).submit())
        })?;
        Submitted::on(py, copy, [source])
    }

    fn submit_to_host(
        py: Python<'_>,
        device: &Device,
        source: &models::Tensor,
        target: &Tensor,
    ) -> PyResult<Submitted> {
        let (host, shape, dtype) = target.as_host()?;
        Self::alike(source, shape, dtype)?;
        if host.len() == 0 {
            return Ok(Submitted::ended());
        }
        let memory = Arc::clone(&host.memory);
        let bytes = host.bytes.clone();
        let copy = device.transfer(py, async move |device| {
            let mut memory = memory.lend()?;
            let host = memory.slice_mut(bytes)?;
            Ok::<_, Error>(source.to_host(device).output(host).submit())
        })?;
        Submitted::on(py, copy, [host])
    }

    /// Refuses `placed` unless it has the shape and dtype of the host values a copy moves.
    fn alike(placed: &models::Tensor, shape: &[usize], dtype: Dtype) -> Result<(), Error> {
        if placed.shape() != shape || placed.dtype() != dtype {
            let refused = "the host and device tensors differ in shape or dtype";
            return Err(prelude::Error::Invalid(refused).into());
        }
        Ok(())
    }
}

/// A tensor element type, which Python names as PyTorch names its dtypes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Element(pub(super) Dtype);

/// Every element type with its PyTorch name and its DLPack `(code, bits)`; the dtypes vLLM
/// exchanges with a platform.
const ELEMENTS: [(&str, Dtype, [u8; 2]); 12] = [
    ("bool", Dtype::Bool, [6, 8]),
    ("uint8", Dtype::U8, [1, 8]),
    ("int8", Dtype::I8, [0, 8]),
    ("int16", Dtype::I16, [0, 16]),
    ("int32", Dtype::I32, [0, 32]),
    ("int64", Dtype::I64, [0, 64]),
    ("float16", Dtype::F16, [2, 16]),
    ("bfloat16", Dtype::Bf16, [4, 16]),
    ("float32", Dtype::F32, [2, 32]),
    ("float64", Dtype::F64, [2, 64]),
    ("float8_e4m3fn", Dtype::F8E4M3, [10, 8]),
    ("float8_e5m2", Dtype::F8E5M2, [12, 8]),
];

impl Element {
    /// The element type of [`ELEMENTS`] that `matches`.
    fn find(
        matches: impl Fn(&(&str, Dtype, [u8; 2])) -> bool,
    ) -> PyResult<(&'static str, Dtype, [u8; 2])> {
        ELEMENTS
            .iter()
            .find(|element| matches(element))
            .copied()
            .ok_or_else(|| PyValueError::new_err("unsupported tensor dtype"))
    }

    pub(super) fn name(self) -> PyResult<&'static str> {
        Self::find(|&(_, dtype, _)| dtype == self.0).map(|(name, _, _)| name)
    }

    fn from_dlpack(code: [u8; 2]) -> PyResult<Self> {
        Self::find(|&(_, _, held)| held == code).map(|(_, dtype, _)| Self(dtype))
    }

    fn to_dlpack(self) -> PyResult<[u8; 2]> {
        Self::find(|&(_, dtype, _)| dtype == self.0).map(|(_, _, code)| code)
    }

    /// Bytes a contiguous tensor of `shape` spans.
    fn bytes(self, shape: &[usize]) -> PyResult<usize> {
        shape
            .iter()
            .try_fold(self.0.size(), |size, &axis| size.checked_mul(axis))
            .ok_or_else(|| PyValueError::new_err("tensor size overflows"))
    }
}

impl TryFrom<&str> for Element {
    type Error = PyErr;

    fn try_from(name: &str) -> PyResult<Self> {
        Self::find(|&(label, _, _)| label == name).map(|(_, dtype, _)| Self(dtype))
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Element {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Self::try_from(object.extract::<&str>()?)
    }
}

impl<'py> IntoPyObject<'py> for Element {
    type Target = PyString;
    type Output = Bound<'py, PyString>;

    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        Ok(PyString::new(py, self.name()?))
    }
}

impl PyStubType for Element {
    fn type_output() -> TypeInfo {
        TypeInfo::builtin("str")
    }
}

#[cfg(test)]
pub(super) mod tests {
    pub(crate) use super::device::tests::run_on_device;
    use super::*;
    use pyo3::types::PyDict;
    use std::ffi::CStr;

    /// Run `code` with `Tensor` and NumPy (`np`) in scope.
    pub(super) fn run(code: &CStr) {
        Python::initialize();
        Python::attach(|py| {
            let scope = PyDict::new(py);
            scope.set_item("Tensor", py.get_type::<Tensor>()).unwrap();
            scope.set_item("np", py.import("numpy").unwrap()).unwrap();
            py.run(code, Some(&scope), None).unwrap();
        });
    }

    /// Dtypes outside the supported element types are refused with `ValueError` by every way of
    /// making a host `Tensor`.
    #[test]
    fn refuses_unsupported_dtypes() {
        run(c"
for dtype in ('complex64',):
    for make in (
        lambda: Tensor([1], dtype=dtype),
        lambda: Tensor.empty([1], dtype=dtype),
        lambda: Tensor.from_dlpack(np.zeros(1, dtype=dtype)),
    ):
        try:
            make()
        except ValueError as error:
            assert str(error) == 'unsupported tensor dtype', error
        else:
            raise AssertionError(f'{dtype} must be refused')
");
    }

    /// Every NumPy dtype among the supported element types round-trips through lists, DLPack and
    /// `numpy`.
    #[test]
    fn round_trips_numpy_dtypes() {
        run(c"
for dtype in ('bool', 'uint8', 'int8', 'int16', 'int32', 'int64', 'float16', 'float32', 'float64'):
    values = np.array([0, 1, 1], dtype=dtype)
    for host in (Tensor(values.tolist(), dtype=dtype), Tensor.from_dlpack(values)):
        assert host.dtype == dtype
        np.testing.assert_array_equal(host.numpy(), values)
");
    }

    /// Nested lists take their shape from the nesting; integers default to int32, other numbers
    /// to float32, and bfloat16 snapshots read as float32.
    #[test]
    fn infers_list_shape_and_dtype() {
        run(c"
listed = Tensor([[1, 2, 3], (4, 5, 6)])
assert listed.shape == [2, 3] and listed.dtype == 'int32'
np.testing.assert_array_equal(listed.numpy(), [[1, 2, 3], [4, 5, 6]])
assert Tensor([1, 2.5]).dtype == 'float32'
halves = Tensor([1.0, -2.0], dtype='bfloat16').numpy()
assert halves.dtype == np.float32
np.testing.assert_array_equal(halves, [1.0, -2.0])
");
    }

    /// Ragged nesting, values outside the dtype and a dtype a list cannot spell are refused with
    /// `ValueError`, each with its reason.
    #[test]
    fn refuses_ragged_and_overflowing_lists() {
        run(c"
ragged, wide, dlpack = (
    'values must not be ragged',
    'value does not fit the tensor dtype',
    'use from_dlpack for this dtype',
)
for values, dtype, reason in (
    ([[1], [2, 3]], 'int32', ragged),
    ([[1], 2], 'int32', ragged),
    ([2**31], 'int32', wide),
    ([256], 'uint8', wide),
    ([128], 'int8', wide),
    ([2**15], 'int16', wide),
    ([1.0], 'float8_e4m3fn', dlpack),
    ([1.0], 'float8_e5m2', dlpack),
):
    try:
        Tensor(values, dtype=dtype)
    except ValueError as error:
        assert str(error) == reason, (values, dtype, error)
    else:
        raise AssertionError(f'{values} as {dtype} must be refused')
for values, dtype in (([255], 'uint8'), ([-128], 'int8'), ([2**15 - 1], 'int16')):
    assert Tensor(values, dtype=dtype).numpy().tolist() == values
");
    }

    /// An empty host tensor holds zeros of its shape, and a shape whose bytes overflow the address
    /// space is refused with `ValueError`.
    #[test]
    fn refuses_shapes_whose_size_overflows() {
        run(c"
empty = Tensor.empty([2, 3], 'float32')
assert empty.shape == [2, 3] and empty.dtype == 'float32'
np.testing.assert_array_equal(empty.numpy(), np.zeros((2, 3), dtype=np.float32))
for rows in (2**62, 2**61):
    try:
        Tensor.empty([rows], 'float32')
    except ValueError as error:
        assert str(error) == 'tensor size overflows', error
    else:
        raise AssertionError(f'{rows} float32 rows must be refused')
");
    }

    /// A copy or write between storage of unequal lengths is refused with `ValueError` and why,
    /// and a refused write leaves the tensor unchanged.
    #[test]
    fn refuses_transfers_of_unequal_length() {
        run_on_device(
            c"
placed = engine.Tensor.empty([4], 'int32', device=device)
short, host = engine.Tensor([1, 2]), engine.Tensor([1, 2, 3])
shape = 'invalid request: the host and device tensors differ in shape or dtype'
length = 'invalid request: the host bytes do not match the memory on its chips'
for transfer, reason in (
    (lambda: short.to_device(device, placed), shape),
    (lambda: placed.to_host(device, short), shape),
    (lambda: device.to_device([(short, placed)]), length),
    (lambda: device.to_host([(placed, short)]), length),
):
    try:
        transfer()
    except ValueError as error:
        assert str(error) == reason, error
    else:
        raise AssertionError('a transfer between unequal lengths must be refused')
try:
    host.write(b'x')
except ValueError as error:
    assert str(error) == 'host bytes do not match tensor size', error
else:
    raise AssertionError('a write of other bytes must be refused')
assert host.numpy().tolist() == [1, 2, 3]
",
        );
    }

    /// A tensor moves through all three memories with its values; a transfer refuses with `TypeError`
    /// a device or a tensor its memory does not call for.
    #[test]
    fn moves_through_each_memory() {
        run_on_device(
            c"
stored = engine.Tensor.from_bytes('uint8', [2], b'ab')
host = stored.to_host()
placed = host.to_device(device)
assert stored.to_device(device).to_host(device).numpy().tolist() == [97, 98]
assert placed.to_host(device).numpy().tolist() == [97, 98]
assert bytes(stored.detach()) == bytes(stored) == bytes(host) == b'ab'
assert stored.nbytes == host.nbytes == placed.nbytes == 2
assert host.is_pinned in (True, False)
back = placed.to_host(device)
for moved in (host, placed, back):
    moved.wait()
    assert moved.done() is True
for call, reason in (
    (lambda: stored.to_host(device), 'tensor is in host memory; pass no device'),
    (lambda: stored.to_host(out=host), 'tensor is in host.Storage; to_host() takes no out'),
    (lambda: host.to_host(), 'tensor is already in host.Dram'),
    (lambda: placed.to_host(), 'tensor is in device.Dram; pass its device'),
    (lambda: placed.to_device(device), 'tensor is already in device.Dram'),
    (lambda: host.detach(), 'expected a Tensor[host.Storage]'),
    (lambda: stored.wait(), 'tensor is in host.Storage; no transfer uses it'),
    (lambda: stored.done(), 'tensor is in host.Storage; no transfer uses it'),
    (lambda: stored[:1], 'expected a Tensor[host.Dram] or a Tensor[device.Dram]'),
    (lambda: placed.is_pinned, 'expected a Tensor[host.Dram]'),
    (lambda: host.mapping, 'expected a Tensor[device.Dram]'),
    (lambda: stored.mapping, 'expected a Tensor[device.Dram]'),
    (lambda: device.to_device([(stored, placed)]), 'expected a Tensor[host.Dram]'),
    (lambda: device.copy([(placed, host)]), 'expected a Tensor[device.Dram]'),
):
    try:
        call()
    except TypeError as error:
        assert str(error) == reason, error
    else:
        raise AssertionError(reason)
",
        );
    }

    /// A device tensor names its axes in row-major order on its one chip, also when a copy made it
    /// or it is a slice of another; a scalar has none.
    #[test]
    fn names_the_axes_of_a_device_tensor() {
        run_on_device(
            c"
empty = engine.Tensor.empty([3, 2], 'int32', device=device)
placed = engine.Tensor([[1, 2], [3, 4], [5, 6]]).to_device(device)
for tensor in (empty, placed, placed[1:]):
    assert tensor.mapping == ('1', '(d0, d1)'), tensor.mapping
assert engine.Tensor([1, 2]).to_device(device).mapping == ('1', 'd0')
assert engine.Tensor(7).to_device(device).mapping == ('1', '1')
",
        );
    }

    /// A host tensor reads exactly its bytes from a file at an offset; another size is refused with
    /// `ValueError` and a missing file raises its `OSError`.
    #[test]
    fn reads_a_file_into_host_memory() {
        run(c"
import pathlib
import tempfile

host = Tensor.empty([2, 2], 'uint8')
with tempfile.TemporaryDirectory() as tmp:
    path = pathlib.Path(tmp) / 'values'
    path.write_bytes(b'abcd')
    host[1:].read_from_file(path, 1, 2)
    assert bytes(host) == bytes(2) + b'bc'
    for call, error in (
        (lambda: host.read_from_file(path, 0, 2), ValueError),
        (lambda: host.read_from_file(path, 1, 4), EOFError),
        (lambda: host.read_from_file(path.with_name('none'), 0, 4), FileNotFoundError),
    ):
        try:
            call()
        except error:
            pass
        except OSError:
            assert error is EOFError
        else:
            raise AssertionError(f'must raise {error}')
");
    }

    /// A slice of a tensor's leading axis holds those rows and shares their memory; a tensor without
    /// axes and a slice stepping by other than one row are refused with `ValueError` and why.
    #[test]
    fn slices_consecutive_rows() {
        run_on_device(
            c"
host = engine.Tensor([[0, 1], [2, 3], [4, 5], [6, 7]])
rows = host.to_device(device)
assert host[1:3].shape == rows[1:3].shape == [2, 2]
assert host[1:3].numpy().tolist() == [[2, 3], [4, 5]]
assert rows[1:3].to_host(device).numpy().tolist() == [[2, 3], [4, 5]]
assert host[2:][-1:].numpy().tolist() == [[6, 7]] and host[3:1].shape == [0, 2]
engine.Tensor([[8, 9]]).to_device(device, rows[3:]).wait()
rows[3:].to_host(device, host[:1]).wait()
assert host.numpy().tolist() == [[8, 9], [2, 3], [4, 5], [6, 7]]
scalar = engine.Tensor(7)
for take, reason in (
    (lambda: scalar[0:1], 'a scalar has no rows'),
    (lambda: scalar.to_device(device)[0:1], 'a scalar has no rows'),
    (lambda: host[::2], 'a row slice steps by one row'),
    (lambda: rows[::2], 'a row slice steps by one row'),
):
    try:
        take()
    except ValueError as error:
        assert str(error) == reason, error
    else:
        raise AssertionError(f'{reason}: must be refused')
",
        );
    }
}
