//! Devices, and the tensors a framework moves between its host and a device.
//!
//! A framework copies inputs to the device before a call and reads results back after it.
//! `to_device` and `to_host` copy a tensor between host and device memory, returning a new tensor or
//! a `Submitted` handle for in-place copies; `Device` copies many in one batch, and also within
//! device memory. For example, `Tensor.from_dlpack(rows).to_device(device)` copies a PyTorch tensor
//! to `device`. A slice of a tensor's leading axis shares its memory.
//! Device memory belongs to one `Device`, and a transfer refuses that of another.
//!
//! The device runs a call after the calls submitted before it, and after the copies submitted
//! before it on the bytes it reads or writes. A copy runs after the earlier calls and copies that
//! write its bytes, through whichever tensor or slice names them, and also after those that read the
//! bytes it writes. A copy of pinned host memory or within device memory may return before it ends;
//! `wait` of its `Submitted` handle or of a tensor, every other copy, `Device.synchronize` and a
//! decoder's call whose last part returns no row wait for the device, and nothing else does. `done`
//! asks what `wait` waits for without waiting.

use super::Error;
use furiosa_opt_models::{self as models, Dtype};
use furiosa_opt_std::prelude;
use half::bf16;
use host::HostView;
use numpy::IntoPyArray;
use pyo3::IntoPyObjectExt;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::types::{PyByteArray, PyMemoryView, PySlice, PySliceMethods};
use pyo3::{ffi, prelude::*};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

mod device;
mod dlpack;
mod element;
mod host;
mod list;
pub(crate) mod memory;
mod transfer;

pub(super) use device::{Device, Placement};
pub(super) use element::Element;
pub(super) use host::Submitted;

/// Runtime-typed tensor in the memory its type names, of dtype `bool`, `uint8`, `int8`, `int16`,
/// `int32`, `int64`, `float16`, `bfloat16`, `float32`, `float64`, `float8_e4m3fn` or
/// `float8_e5m2`.
///
/// `memoryview` and NumPy read the bytes of a tensor in host memory without a copy, and change those
/// of one in `host.Dram`. Until such an export is released, a copy of the memory is refused with
/// `BufferError`, and so is `numpy` or another export of the exported bytes.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models")]
pub(super) struct Tensor(TensorMemory);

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

#[gen_stub_pymethods]
#[pymethods]
impl Tensor {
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
        Self::from_list(values, dtype)
    }

    /// A tensor of `shape` on each chip of `device`, whose values are undefined until written, or a
    /// zeroed one in host memory (`pinned=True` requires page-locked memory; `pinned=False`
    /// allocates pageable host memory).
    ///
    /// Raises:
    ///     ValueError: The size of `shape` overflows, `dtype` is unsupported, or `pinned=False` is
    ///         passed with a `device`.
    ///     RuntimeError: The allocation fails, including when `pinned=True` cannot page-lock memory.
    #[staticmethod]
    #[pyo3(signature = (shape, dtype, *, device=None, pinned=true))]
    #[gen_stub(override_return_type(type_repr = "Tensor[host.Dram] | Tensor[device.Dram]"))]
    fn empty(
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "list[int]"))] shape: Vec<usize>,
        dtype: Element,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
        pinned: bool,
    ) -> Result<Self, Error> {
        let Element(dtype) = dtype;
        let Some(device) = device else {
            let host = if pinned {
                models::Tensor::<models::host::Dram>::empty(shape, dtype)?
            } else {
                models::Tensor::<models::host::Dram>::pageable(shape, dtype)?
            };
            return Ok(Self::from_host(host));
        };
        if !pinned {
            return Err(
                models::Error::InvalidInput("pinned applies only to host memory".into()).into(),
            );
        }
        let placed = device.with(py, |device| {
            models::Tensor::<models::device::Dram>::empty(device, shape, dtype)
        })?;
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
    ) -> Result<Self, Error> {
        let view = PyMemoryView::from(data)?.call_method1("cast", ("B",))?;
        let buffer = PyBuffer::<u8>::get(&view)?;
        let mut bytes = vec![0u8; buffer.item_count()];
        buffer.copy_to_slice(data.py(), &mut bytes)?;
        let tensor = models::Tensor::<models::host::Storage>::from_bytes(bytes, shape, dtype.0)?;
        Ok(Self::from_storage(tensor))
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
        let placed = device.with(py, |device| {
            models::Tensor::<models::device::Dram>::empty(device, shape.to_vec(), dtype)
        })?;
        let _ = host.submit_to_device(py, device, &placed)?;
        Self::from_device(placed).into_py_any(py)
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
        match (&self.0, device) {
            (TensorMemory::Storage(stored), None) => {
                if out.is_some() {
                    return Err(PyTypeError::new_err(
                        "tensor is in host.Storage; to_host() takes no out",
                    ));
                }
                Self::stage(stored, py)?.into_py_any(py)
            }
            (TensorMemory::Device(tensor), Some(device)) => {
                if let Some(host) = out {
                    return Self::submit_to_host(py, device, tensor, host)?.into_py_any(py);
                }
                let host = Self::from_host_buffer(
                    prelude::HostBuffer::zero(tensor.nbytes()).map_err(Error::from)?,
                    tensor.shape().to_vec(),
                    tensor.dtype(),
                );
                let _ = Self::submit_to_host(py, device, tensor, &host)?;
                host.into_py_any(py)
            }
            (TensorMemory::Host { .. }, _) => {
                Err(PyTypeError::new_err("tensor is already in host.Dram"))
            }
            (TensorMemory::Storage(_), Some(_)) | (TensorMemory::Device(_), None) => {
                Err(Device::refusal(device, "tensor"))
            }
        }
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
                let row = dtype.nbytes(&shape[1..]).map_err(Error::from)?;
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

    /// Return a host snapshot; NumPy observes BF16 values as lossless F32 values.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Dram`.
    ///     BufferError: A `memoryview` or another export of the values is held.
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

    /// This tensor with its bytes copied into host memory, apart from its checkpoint file.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Storage`.
    #[gen_stub(override_return_type(type_repr = "Tensor[host.Storage]"))]
    fn detach(&self, py: Python<'_>) -> PyResult<Self> {
        let stored = self.as_storage()?;
        Ok(Self::from_storage(py.detach(|| stored.detach())))
    }

    /// Read `size` bytes at `offset` of the file `path` into this host tensor. Other threads and
    /// transfers use the tensor's memory while the file is read.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Dram`.
    ///     ValueError: `size` is not the tensor's `nbytes`.
    ///     BufferError: A `memoryview` or another export of the bytes is held.
    ///     OSError: Opening or reading `path` fails.
    fn read_from_file(
        &self,
        py: Python<'_>,
        path: PathBuf,
        offset: u64,
        size: usize,
    ) -> PyResult<()> {
        let (view, _, _) = self.as_host()?;
        if size != view.len() {
            return Err(PyValueError::new_err(format!(
                "read size {size} does not match the tensor's {} bytes",
                view.len()
            )));
        }
        let read = py.detach(|| -> io::Result<Vec<u8>> {
            let mut bytes = vec![0; size];
            File::open(path)?.read_exact_at(&mut bytes, offset)?;
            Ok(bytes)
        })?;
        Ok(view.write(py, |bytes| bytes.copy_from_slice(&read))?)
    }

    /// Write this host tensor's bytes to `path` from byte `offset` of the file on, which is created
    /// when missing and keeps its other bytes. Other threads and transfers use the tensor's memory
    /// while the file is written.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Dram`.
    ///     BufferError: A `memoryview` or another export of the bytes is held.
    ///     OSError: Opening or writing `path` fails.
    ///     RuntimeError: A copy that wrote the bytes failed.
    #[pyo3(signature = (path, offset=0))]
    fn write_to_file(&self, py: Python<'_>, path: PathBuf, offset: u64) -> PyResult<()> {
        let bytes = self.read_host_bytes(py)?;
        py.detach(|| -> io::Result<()> {
            let file = (File::options().create(true).truncate(false).write(true)).open(path)?;
            file.write_all_at(&bytes, offset)
        })?;
        Ok(())
    }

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
            TensorMemory::Storage(tensor) => tensor.nbytes(),
            TensorMemory::Host { view, .. } => view.len(),
            TensorMemory::Device(tensor) => tensor.nbytes(),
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

    /// Export the values as a DLPack capsule, for example to `torch.from_dlpack`, once the copies
    /// on them ended. The consumer shares and may write this memory unless `copy` is `True`.
    ///
    /// A transfer of the memory is refused with `BufferError` until the consumer's tensor, or a
    /// capsule nobody consumed, is freed. `max_version` of 1.0 or later gives a versioned capsule.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Dram`.
    ///     BufferError: `stream` is not `None`, `dl_device` is not the host's memory, or another
    ///         export of the values is held.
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
            dlpack::Export::new(
                py,
                &prelude::HostBuffer::from_vec(bytes.to_vec()).into(),
                shape,
                dtype,
            )?
        } else {
            dlpack::Export::new(py, view, shape, dtype)?
        };
        match max_version {
            Some((1.., _)) => export.versioned(py, copied),
            _ => export.legacy(py),
        }
    }

    /// The DLPack device of the values: `(1, 0)`, the host's memory.
    ///
    /// Raises:
    ///     TypeError: This tensor is not in `host.Dram`.
    fn __dlpack_device__(&self) -> PyResult<(i32, i32)> {
        self.exportable().map(|_| dlpack::HOST)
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

    /// End an export, so reads, other exports and transfers may use the bytes again.
    #[gen_stub(skip)]
    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {
        self.release();
    }
}

impl Tensor {
    pub(super) fn from_storage(tensor: models::Tensor<models::host::Storage>) -> Self {
        Self(TensorMemory::Storage(tensor))
    }

    pub(super) fn from_host(tensor: models::Tensor<models::host::Dram>) -> Self {
        let (shape, dtype) = (tensor.shape().to_vec(), tensor.dtype());
        Self::from_host_buffer(tensor.into(), shape, dtype)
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

    pub(super) fn from_device(tensor: models::Tensor) -> Self {
        Self(TensorMemory::Device(tensor))
    }

    pub(super) fn as_storage(&self) -> PyResult<&models::Tensor<models::host::Storage>> {
        match &self.0 {
            TensorMemory::Storage(tensor) => Ok(tensor),
            _ => Err(PyTypeError::new_err("expected a Tensor[host.Storage]")),
        }
    }

    pub(super) fn as_host(&self) -> PyResult<(&HostView, &[usize], Dtype)> {
        match &self.0 {
            TensorMemory::Host { view, shape, dtype } => Ok((view, shape, *dtype)),
            _ => Err(PyTypeError::new_err("expected a Tensor[host.Dram]")),
        }
    }

    pub(super) fn as_device(&self) -> PyResult<&models::Tensor> {
        match &self.0 {
            TensorMemory::Device(tensor) => Ok(tensor),
            _ => Err(PyTypeError::new_err("expected a Tensor[device.Dram]")),
        }
    }

    /// These values in memory no one else writes: a stored tensor's own, or a copy of a host one's,
    /// once no transfer writes them.
    pub(super) fn snapshot(
        &self,
        py: Python<'_>,
    ) -> Result<models::Tensor<models::host::Storage>, Error> {
        match &self.0 {
            TensorMemory::Storage(stored) => Ok(stored.clone()),
            TensorMemory::Host { view, shape, dtype } => Ok(view.read(py, |bytes| {
                let bytes = bytes.to_vec();
                models::Tensor::<models::host::Storage>::from_bytes(bytes, shape.clone(), *dtype)
            })??),
            TensorMemory::Device(_) => Err(PyTypeError::new_err(
                "expected a Tensor[host.Storage] or a Tensor[host.Dram]",
            )
            .into()),
        }
    }

    /// A copy of a host tensor, once no transfer writes it, which no one else writes.
    pub(super) fn host_copy(
        &self,
        py: Python<'_>,
    ) -> Result<models::Tensor<models::host::Dram>, Error> {
        let (view, shape, dtype) = self.as_host()?;
        Ok(view.read(py, |bytes| {
            models::Tensor::<models::host::Dram>::from_bytes(bytes, shape.to_vec(), dtype)
        })??)
    }

    pub(super) fn read_host_bytes(&self, py: Python<'_>) -> PyResult<Vec<u8>> {
        Ok(self.as_host()?.0.read(py, <[u8]>::to_vec)?)
    }

    /// `tensor` as a value's `repr` shows it: its dtype and shape, without its elements.
    pub(crate) fn describe(tensor: &models::Tensor) -> String {
        let dtype = tensor.dtype();
        let name = Element(dtype).name().map(str::to_owned);
        // Python names only the dtypes it can make a tensor of.
        let name = name.unwrap_or_else(|_| dtype.to_string());
        format!("<{name} {:?}>", tensor.shape())
    }

    /// The host tensor's parts, for DLPack, which names no other memory.
    fn exportable(&self) -> PyResult<(&HostView, &[usize], Dtype)> {
        self.as_host().map_err(|_| {
            PyTypeError::new_err("only a Tensor[host.Dram] exports DLPack; call to_host() first")
        })
    }

    /// Ends an export of the bytes; only one of `host.Dram` keeps others off them.
    fn release(&self) {
        if let TensorMemory::Host { view, .. } = &self.0 {
            view.release();
        }
    }

    /// Refuses a wait for a stored tensor, which no transfer uses.
    fn refuse_wait() -> PyErr {
        PyTypeError::new_err("tensor is in host.Storage; no transfer uses it")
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

    /// An empty host tensor is zeros; a shape past the address space raises `ValueError`.
    #[test]
    fn refuses_shapes_whose_size_overflows() {
        run(c"
empty = Tensor.empty([2, 3], 'float32')
assert empty.shape == [2, 3] and empty.dtype == 'float32' and empty.is_pinned is True
np.testing.assert_array_equal(empty.numpy(), np.zeros((2, 3), dtype=np.float32))
pageable = Tensor.empty([2, 3], 'float32', pinned=False)
assert pageable.shape == [2, 3] and pageable.dtype == 'float32' and pageable.is_pinned is False
np.testing.assert_array_equal(pageable.numpy(), np.zeros((2, 3), dtype=np.float32))
for rows in (2**62, 2**61):
    try:
        Tensor.empty([rows], 'float32')
    except ValueError as error:
        assert str(error) == 'tensor size overflows', error
    else:
        raise AssertionError(f'{rows} float32 rows must be refused')
");
    }

    /// A device tensor names its axes in row-major order, also as a copy or a slice.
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

    /// A host slice writes its bytes at an offset of a file, keeps the file's other bytes, and
    /// reads them back; a path that cannot be opened or an offset no file has raises its `OSError`.
    #[test]
    fn stores_host_slices_in_files() {
        run(c"
import pathlib
import tempfile

with tempfile.TemporaryDirectory() as root:
    path = pathlib.Path(root) / 'blocks'
    host = Tensor(list(range(16)), dtype='uint8')
    host.write_to_file(path)
    host[12:16].write_to_file(str(path), 4)
    assert path.read_bytes() == bytes([*range(4), 12, 13, 14, 15, *range(8, 16)])
    back = Tensor.empty([8], 'uint8')
    back[2:6].read_from_file(path, 4, 4)
    assert bytes(back) == bytes([0, 0, 12, 13, 14, 15, 0, 0])
    for move, error in (
        (lambda: host.write_to_file(root), IsADirectoryError),
        (lambda: host.write_to_file(path, 2**63), OSError),
        (lambda: host.read_from_file(path, 2**63, 16), OSError),
        (lambda: host.read_from_file(path, 8, 16), OSError),
        (lambda: host.read_from_file(path, 0, 8), ValueError),
    ):
        try:
            move()
        except error:
            pass
        else:
            raise AssertionError(f'must be refused with {error}')
    with memoryview(host[:4]):
        host[4:8].read_from_file(path, 0, 4)
        for move in (lambda: host.write_to_file(path), lambda: host.read_from_file(path, 0, 16)):
            try:
                move()
            except BufferError:
                pass
            else:
                raise AssertionError('exported bytes must be refused')
    assert bytes(host[4:8]) == bytes(range(4))
");
    }

    /// A slice shares its rows; one that skips rows, or of a scalar, raises `ValueError`.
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
