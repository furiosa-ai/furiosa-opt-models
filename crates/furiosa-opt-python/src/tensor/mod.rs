//! Devices, and the tensors and buffers a framework moves between its host and a device.
//!
//! A framework copies inputs to the device before a call and reads results back after it. A
//! `StorageBuffer` holds a checkpoint's bytes, a `HostBuffer` host bytes and a `DramBuffer` device
//! bytes; `to_device` and `to_host` copy between the last two, returning a new buffer or a
//! `Submitted` handle for in-place copies, and `Device.copy` copies within the last. A `Tensor`
//! gives such bytes a shape and a dtype. For example, `Tensor.from_dlpack(rows).to_device(device)`
//! copies a PyTorch tensor to `device`.
//! Device memory belongs to one `Device`, and a transfer refuses that of another.
//!
//! The device runs a call's launches after those of the calls submitted before it, and after the
//! copies submitted before it on their bytes. A copy runs after the earlier calls and copies that
//! write its bytes, through whichever tensor, slice or buffer names them, and also after those
//! that read the bytes it writes. A copy of pinned `HostBuffer` memory or within device memory may
//! return before it ends; `wait` of its `Submitted` handle, of a tensor or of a buffer, every other
//! copy and `Device.synchronize` wait for the device, and nothing else waits for a launch. `done`
//! asks what `wait` waits for without waiting.

use super::Error;
use buffer::Running;
use furiosa_opt_models::{self as models, Dtype};
use furiosa_opt_std::prelude;
use half::bf16;
use numpy::IntoPyArray;
use pyo3::IntoPyObjectExt;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyBufferError, PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyByteArray, PyInt, PyList, PyMemoryView, PySlice, PySliceMethods, PyString, PyTuple,
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::ops::Range;
use std::sync::Arc;

mod buffer;
mod device;
mod dlpack;

pub(super) use buffer::{DramBuffer, HostBuffer, StorageBuffer, Submitted};
pub(super) use device::{Context, Device, Placement};

enum TensorMemory {
    Storage(models::Tensor<models::host::Storage>),
    Host {
        /// All of its memory.
        buffer: HostBuffer,
        shape: Vec<usize>,
        dtype: Dtype,
    },
    Device(models::Tensor),
}

/// Runtime-typed tensor in the memory its type names, of dtype `bool`, `uint8`, `int8`, `int16`,
/// `int32`, `int64`, `float16`, `bfloat16`, `float32`, `float64`, `float8_e4m3fn` or
/// `float8_e5m2`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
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

    /// The buffer of this tensor's memory that holds its values, sharing them: a `StorageBuffer` in
    /// `host.Storage`, a `HostBuffer` in `host.Dram` and a `DramBuffer` in `device.Dram`.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "StorageBuffer | HostBuffer | DramBuffer"))]
    fn buffer(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.0 {
            TensorMemory::Storage(tensor) => StorageBuffer(tensor.buffer().clone()).into_py_any(py),
            TensorMemory::Host { buffer, .. } => buffer.clone().into_py_any(py),
            TensorMemory::Device(tensor) => {
                DramBuffer(tensor.buffer().alias(..).map_err(Error::from)?).into_py_any(py)
            }
        }
    }

    /// Copy nested Python lists or tuples of numbers into a host tensor as `dtype`, by default
    /// int32, the engine's index type, when every value is an integer and float32 otherwise.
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

    /// Return a zero-filled host tensor.
    #[staticmethod]
    #[pyo3(signature = (shape, *, dtype))]
    #[gen_stub(override_return_type(type_repr = "Tensor[host.Dram]"))]
    fn empty(
        #[gen_stub(override_type(type_repr = "list[int]"))] shape: Vec<usize>,
        dtype: Element,
    ) -> PyResult<Self> {
        let size = dtype.bytes(&shape)?;
        let Element(dtype) = dtype;
        if size > isize::MAX as usize {
            let mut bytes = Vec::<u8>::new();
            bytes
                .try_reserve_exact(size)
                .map_err(|error| PyMemoryError::new_err(error.to_string()))?;
        }
        Ok(Self::from_host_buffer(
            prelude::HostBuffer::zero(size),
            shape,
            dtype,
        ))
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
        let (buffer, shape, dtype) = self.exportable()?;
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
            dlpack::Export::new(py, buffer, shape, dtype)?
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
        let tensor = models::Tensor::from_bytes(bytes, shape, dtype.0)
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

    /// View `buffer` as a device tensor of `shape` and `dtype` on each chip.
    ///
    /// Raises:
    ///     ValueError: The buffer is too small for `shape` and `dtype`.
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
    fn from_buffer(
        buffer: &DramBuffer,
        #[gen_stub(override_type(type_repr = "list[int]"))] shape: Vec<usize>,
        dtype: Element,
    ) -> PyResult<Self> {
        let bytes = dtype.bytes(&shape)?;
        if bytes > buffer.0.size() {
            return Err(PyValueError::new_err("tensor exceeds device storage"));
        }
        Self::view(&buffer.0, 0..bytes, shape, dtype.0)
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
        let (buffer, _, _) = self.as_host()?;
        let written = py.detach(|| -> Result<bool, prelude::Error> {
            let mut memory = buffer.memory.lock();
            if bytes.len() != memory.len() {
                return Ok(false);
            }
            memory
                .slice_mut(..)
                .and_then(|slice| slice.into_bytes())?
                .copy_from_slice(bytes);
            Ok(true)
        });
        match written.map_err(Error::from)? {
            true => Ok(()),
            false => Err(PyValueError::new_err("host bytes do not match tensor size")),
        }
    }

    /// Return a host snapshot; NumPy observes BF16 values as lossless F32 values.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Dram`.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.generic]", imports = ("numpy", "numpy.typing")))]
    fn numpy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (_, shape, dtype) = self.as_host()?;
        let bytes = self.read_host_bytes(py)?;
        if dtype == Dtype::Bf16 {
            return bytes
                .chunks_exact(2)
                .map(|chunk| bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32())
                .collect::<Vec<_>>()
                .into_pyarray(py)
                .call_method1("reshape", (shape.to_vec(),))
                .map(Bound::unbind);
        }
        py.import("numpy")?
            .call_method1(
                "frombuffer",
                (PyByteArray::new(py, &bytes), Element(dtype).name()?),
            )?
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
            TensorMemory::Host { buffer, .. } => buffer.wait(py),
            TensorMemory::Device(tensor) => {
                DramBuffer(tensor.buffer().alias(..).map_err(Error::from)?).wait(py)
            }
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
            TensorMemory::Host { buffer, .. } => buffer.done(py),
            TensorMemory::Device(tensor) => {
                DramBuffer(tensor.buffer().alias(..).map_err(Error::from)?).done(py)
            }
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
                    prelude::HostBuffer::zero(tensor.buffer().size()),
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
        let (memory, shape, dtype) = host.as_host()?;
        let size = memory.bytes.len();
        let buffer =
            prelude::HbmBuffer::alloc(&device.lock(py).device, size).map_err(Error::from)?;
        let placed = Self::view(&buffer, 0..size, shape.to_vec(), dtype)?;
        let _ = host.submit_to_device(py, device, placed.as_device()?)?;
        placed.into_py_any(py)
    }

    /// The rows `start:stop` of a device tensor's leading axis, sharing storage.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `device.Dram`.
    ///     ValueError: The tensor has no axes, or the slice steps by other than one row.
    #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
    fn __getitem__(
        &self,
        #[gen_stub(override_type(type_repr = "slice"))] rows: &Bound<'_, PySlice>,
    ) -> PyResult<Self> {
        let tensor = self.as_device()?;
        let (shape, dtype) = (tensor.shape(), tensor.dtype());
        let leading = *shape
            .first()
            .ok_or_else(|| PyValueError::new_err("row is out of bounds"))?;
        let rows = rows.indices(isize::try_from(leading)?)?;
        if rows.step != 1 {
            return Err(PyValueError::new_err("a row slice steps by one row"));
        }
        let start = usize::try_from(rows.start)?;
        let row = Element(dtype).bytes(&shape[1..])?;
        let mut sliced = shape.to_vec();
        sliced[0] = rows.slicelength;
        let bytes = start * row..(start + rows.slicelength) * row;
        Self::view(tensor.buffer(), bytes, sliced, dtype)
    }
}

impl Tensor {
    /// The device tensor of `shape` and `dtype` that `bytes` of `buffer` hold.
    fn view(
        buffer: &prelude::HbmBuffer,
        bytes: Range<usize>,
        shape: Vec<usize>,
        dtype: Dtype,
    ) -> PyResult<Self> {
        let buffer = buffer.alias(bytes).map_err(Error::from)?;
        let tensor = models::Tensor::<models::device::Dram>::new(buffer, shape, dtype);
        Ok(Self::from_device(tensor.map_err(Error::from)?))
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
                Ok(
                    models::Tensor::from_bytes(bytes, shape.clone(), *dtype)
                        .map_err(Error::from)?,
                )
            }
            TensorMemory::Device(_) => Err(PyTypeError::new_err(
                "expected a Tensor[host.Storage] or a Tensor[host.Dram]",
            )),
        }
    }

    pub(super) fn from_host(tensor: models::Tensor<models::host::Dram>) -> Self {
        let (shape, dtype) = (tensor.shape().to_vec(), tensor.dtype());
        let buffer = Arc::unwrap_or_clone(tensor.into_buffer().into_arc());
        Self::from_host_buffer(buffer, shape, dtype)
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
            buffer: buffer.into(),
            shape,
            dtype,
        })
    }

    pub(super) fn as_host(&self) -> PyResult<(&HostBuffer, &[usize], Dtype)> {
        match &self.0 {
            TensorMemory::Host {
                buffer,
                shape,
                dtype,
            } => Ok((buffer, shape, *dtype)),
            _ => Err(PyTypeError::new_err("expected a Tensor[host.Dram]")),
        }
    }

    /// The host tensor's parts, for DLPack, which names no other memory of the engine.
    fn exportable(&self) -> PyResult<(&HostBuffer, &[usize], Dtype)> {
        self.as_host().map_err(|_| {
            PyTypeError::new_err("only a Tensor[host.Dram] exports DLPack; call to_host() first")
        })
    }

    pub(super) fn read_host_bytes(&self, py: Python<'_>) -> PyResult<Vec<u8>> {
        let (buffer, _, _) = self.as_host()?;
        let bytes = py.detach(|| -> Result<Vec<u8>, prelude::Error> {
            let memory = buffer.memory.lock();
            let slice = memory.slice(..)?;
            Ok(slice.bytes()?.to_vec())
        });
        bytes.map_err(|error| Error::from(error).into())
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
        if target.shape() != shape || target.dtype() != dtype {
            return Err(PyValueError::new_err(
                "host tensor shape or dtype does not match device tensor",
            ));
        }
        let mut dest = target.buffer().alias(..).map_err(Error::from)?;
        if dest.size() == 0 {
            return Submitted::new(py, Box::pin(std::future::ready(Ok(()))));
        }
        let memory = Arc::clone(&source.memory);
        let copy = device.transfer(py, async move |device| {
            let memory = memory.lend()?;
            let chips = usize::from(device.topology().chips);
            let copy: Running = if chips == 1 {
                Box::pin(
                    memory
                        .slice(..)?
                        .to_hbm(&mut device.pdma)
                        .output(&mut dest)
                        .submit(),
                )
            } else {
                let slice = memory.slice(..)?;
                let bytes = slice.bytes()?;
                let copies = prelude::HostBuffer::from(bytes.repeat(chips).as_slice());
                Box::pin(copies.to_hbm(&mut device.pdma).output(&mut dest).submit())
            };
            Ok::<_, Error>(copy)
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
        if source.shape() != shape || source.dtype() != dtype {
            return Err(PyValueError::new_err(
                "host tensor shape or dtype does not match device tensor",
            ));
        }
        let source = source.buffer().alias(..).map_err(Error::from)?;
        if source.size() == 0 {
            return Submitted::new(py, Box::pin(std::future::ready(Ok(()))));
        }
        let memory = Arc::clone(&host.memory);
        let copy = device.transfer(py, async move |device| {
            let mut memory = memory.lend()?;
            Ok::<Running, Error>(Box::pin(
                source
                    .slice(0, ..)?
                    .to_host(&mut device.pdma)
                    .output(memory.slice_mut(..)?)
                    .submit(),
            ))
        })?;
        Submitted::on(py, copy, [host])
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

    /// Run `code` with `Tensor`, `HostBuffer` and NumPy (`np`) in scope.
    pub(super) fn run(code: &CStr) {
        Python::initialize();
        Python::attach(|py| {
            let scope = PyDict::new(py);
            scope.set_item("Tensor", py.get_type::<Tensor>()).unwrap();
            scope
                .set_item("HostBuffer", py.get_type::<HostBuffer>())
                .unwrap();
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

    /// An empty tensor holds zeros of its shape; a shape whose bytes overflow the address space is
    /// refused with `ValueError`, and one past what an allocation can hold with `MemoryError`.
    #[test]
    fn refuses_shapes_whose_size_overflows() {
        run(c"
empty = Tensor.empty([2, 3], dtype='float32')
assert empty.shape == [2, 3] and empty.dtype == 'float32'
np.testing.assert_array_equal(empty.numpy(), np.zeros((2, 3), dtype=np.float32))
try:
    Tensor.empty([2**62], dtype='float32')
except ValueError as error:
    assert str(error) == 'tensor size overflows', error
else:
    raise AssertionError('a shape of 2**64 bytes must be refused')
try:
    Tensor.empty([2**61], dtype='float32')
except MemoryError as error:
    reason = \"memory allocation failed because the computed capacity exceeded the collection's maximum\"
    assert str(error) == reason, error
else:
    raise AssertionError('a shape of 2**63 bytes must be refused')
");
    }

    /// A copy or write between storage of unequal lengths is refused with `ValueError` and why,
    /// and a refused write leaves the tensor unchanged.
    #[test]
    fn refuses_transfers_of_unequal_length() {
        run_on_device(
            c"
buffer = engine.DramBuffer(device, 16)
host = engine.Tensor([1, 2, 3])
for transfer in (
    lambda: engine.HostBuffer(8).to_device(device, buffer),
    lambda: buffer.to_host(device, engine.HostBuffer(8)),
):
    try:
        transfer()
    except ValueError as error:
        reason = 'invalid request: the host bytes do not match the memory on its chips'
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

    /// A tensor moves through all three memories with its values, and names in each the buffer that
    /// holds them; a transfer refuses with `TypeError` a device its memory does not call for.
    #[test]
    fn moves_through_each_memory() {
        run_on_device(
            c"
stored = engine.Tensor.from_bytes('uint8', [2], b'ab')
host = stored.to_host()
placed = host.to_device(device)
assert stored.to_device(device).to_host(device).numpy().tolist() == [97, 98]
assert placed.to_host(device).numpy().tolist() == [97, 98]
assert bytes(stored.detach().buffer) == bytes(stored.buffer) == bytes(host.buffer) == b'ab'
assert bytes(placed.buffer.to_host(device)) == b'ab'
back = placed.to_host(device)
for moved in (host, placed, back, host.buffer, placed.buffer, back.buffer):
    moved.wait()
    assert moved.done() is True
buffers = [type(tensor.buffer) for tensor in (stored, host, placed)]
assert buffers == [engine.StorageBuffer, engine.HostBuffer, engine.DramBuffer]
for call, reason in (
    (lambda: stored.to_host(device), 'tensor is in host memory; pass no device'),
    (lambda: stored.to_host(out=host), 'tensor is in host.Storage; to_host() takes no out'),
    (lambda: host.to_host(), 'tensor is already in host.Dram'),
    (lambda: placed.to_host(), 'tensor is in device.Dram; pass its device'),
    (lambda: placed.to_device(device), 'tensor is already in device.Dram'),
    (lambda: host.detach(), 'expected a Tensor[host.Storage]'),
    (lambda: stored.wait(), 'tensor is in host.Storage; no transfer uses it'),
    (lambda: stored.done(), 'tensor is in host.Storage; no transfer uses it'),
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

    /// A tensor over a buffer views its bytes up to the buffer's end, and one element past it is
    /// refused with `ValueError` and why.
    #[test]
    fn refuses_a_tensor_past_its_storage() {
        run_on_device(
            c"
import struct

buffer = engine.DramBuffer(device, 16)
engine.HostBuffer(struct.pack('<4i', 4, 3, 2, 1)).to_device(device, buffer)
placed = engine.Tensor.from_buffer(buffer, [4], 'int32')
assert placed.to_host(device).numpy().tolist() == [4, 3, 2, 1]
try:
    engine.Tensor.from_buffer(buffer, [5], 'int32')
except ValueError as error:
    assert str(error) == 'tensor exceeds device storage', error
else:
    raise AssertionError('a tensor past its buffer must be refused')
",
        );
    }

    /// A slice of a tensor's leading axis holds those rows; a tensor without axes has no rows and
    /// a slice stepping by other than one row is refused, each with `ValueError` and why.
    #[test]
    fn slices_consecutive_rows() {
        run_on_device(
            c"
rows = engine.Tensor([[0, 1], [2, 3], [4, 5], [6, 7]]).to_device(device)
assert rows[1:3].shape == [2, 2]
assert rows[1:3].to_host(device).numpy().tolist() == [[2, 3], [4, 5]]
scalar = engine.Tensor.from_buffer(engine.DramBuffer(device, 8), [], 'int64')
for take, reason in (
    (lambda: scalar[0:1], 'row is out of bounds'),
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
