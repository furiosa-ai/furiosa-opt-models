//! Where values lie: the public memories and the runtime-typed tensors in them.
//!
//! - A public memory is a place and its medium: [`host::Storage`], [`host::Dram`] or
//!   [`device::Dram`].
//! - The memories of kernel weight trees lie in [`weights`].
//! - [`Tensor`] gives a runtime [`Dtype`] and shape to bytes of its memory, which its clones and
//!   slices share; one on a device also names the [`Mapping`]s of its chips and elements.
//! - [`Rows`] types the rows a device tensor stores.
//! - A read of a stored tensor goes through a [`TensorView`] of its dtype, shape and bytes.
//! - A copy of one tensor between a host and a device is [`Prepared`] work: `.await` runs it,
//!   `.submit()` only starts it, and [`Prepared::output`] writes it into an existing tensor. It moves
//!   the tensor's values once, whichever chips hold them.
//! - [`to_host`], [`to_device`] and [`copy`] move the bytes of many tensors on every chip in one
//!   batch.

mod rows;
mod weights;

pub(crate) use rows::Rows;
pub(crate) use weights::{Delta, Image, Lazy, Source, Staged, StagedTensor, depth, layer};

use std::any::TypeId;
use std::collections::BTreeMap;
use std::fmt;
use std::future;
use std::io;
use std::ops::{Range, RangeBounds};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use furiosa_opt_std::prelude::{
    self, Device, HbmBuffer, HbmTensor, HostBuffer, HostBufferSlice, HostBufferSliceMut, Ident, M,
    Mapping, Scalar, bf16, f8e4m3,
};
use furiosa_opt_std::runtime::{IntoOutput, Prepared, Returned, Submitted, Work};

use crate::Error;
use crate::checkpoint::Entries;
use sealed::{Backing, HostBacking};

/// A started copy, which borrows nothing.
type Running<T> = Pin<Box<dyn Future<Output = Result<T, prelude::Error>> + Send>>;

/// The type of a tensor's elements, displayed as a safetensors header spells it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F8E4M3,
    F8E5M2,
    F16,
    Bf16,
    F32,
    F64,
}

impl Dtype {
    /// Bytes one element spans.
    pub const fn size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    /// Whether a load converts elements of this type to and from FP32.
    pub(crate) const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::Bf16 | Self::F16)
    }

    /// The element type a safetensors header declares; one this crate does not name is refused.
    pub(crate) fn from_safetensors(dtype: safetensors::Dtype) -> io::Result<Self> {
        Ok(match dtype {
            safetensors::Dtype::BOOL => Self::Bool,
            safetensors::Dtype::U8 => Self::U8,
            safetensors::Dtype::I8 => Self::I8,
            safetensors::Dtype::U16 => Self::U16,
            safetensors::Dtype::I16 => Self::I16,
            safetensors::Dtype::U32 => Self::U32,
            safetensors::Dtype::I32 => Self::I32,
            safetensors::Dtype::U64 => Self::U64,
            safetensors::Dtype::I64 => Self::I64,
            safetensors::Dtype::F8_E4M3 => Self::F8E4M3,
            safetensors::Dtype::F8_E5M2 => Self::F8E5M2,
            safetensors::Dtype::F16 => Self::F16,
            safetensors::Dtype::BF16 => Self::Bf16,
            safetensors::Dtype::F32 => Self::F32,
            safetensors::Dtype::F64 => Self::F64,
            dtype => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported dtype {dtype:?}"),
                ));
            }
        })
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::F64 => "F64",
        })
    }
}

/// A stored tensor's values, borrowed with their dtype and shape.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TensorView<'a> {
    dtype: Dtype,
    shape: Vec<usize>,
    data: &'a [u8],
}

impl<'a> TensorView<'a> {
    /// Views little-endian `data`, refused unless it is exactly `shape` elements of `dtype`.
    pub(crate) fn new(dtype: Dtype, shape: Vec<usize>, data: &'a [u8]) -> Result<Self, Error> {
        check_size(dtype, &shape, data.len())?;
        Ok(Self { dtype, shape, data })
    }

    pub(crate) fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub(crate) fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub(crate) fn data(&self) -> &'a [u8] {
        self.data
    }
}

/// Memories the host reads.
pub mod host {
    /// A checkpoint's own bytes: a mapped file, or bytes given in its place.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Storage;

    /// Host memory a transfer to a device reads.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Dram;
}

/// Memories a device reads.
pub mod device {
    /// The device's own memory, its HBM.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Dram;
}

/// The bytes of a stored tensor: a range of a mapped checkpoint file, or of host memory.
#[derive(Clone)]
pub struct StorageBuffer {
    bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    range: Range<usize>,
}

impl fmt::Debug for StorageBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StorageBuffer")
            .field("len", &self.range.len())
            .finish_non_exhaustive()
    }
}

/// What a memory implements, which no other crate names, so this one alone defines memories.
mod sealed {
    use super::{Entries, Tensor};
    use std::collections::BTreeMap;
    use std::fmt;

    /// What holds a tensor's bytes in a memory.
    pub trait Backing {
        type Buffer: fmt::Debug + Send + Sync;

        /// Another owner of the same bytes.
        fn share(buffer: &Self::Buffer) -> Self::Buffer;
    }

    /// A memory whose bytes the host reads without a device.
    pub trait HostBacking: super::Memory + Sized {
        fn bytes(buffer: &Self::Buffer) -> &[u8];

        /// The tensors a load reads by name.
        fn entries(tensors: &BTreeMap<String, Tensor<Self>>) -> Entries<'_>;
    }
}

impl Backing for host::Storage {
    type Buffer = StorageBuffer;

    fn share(buffer: &StorageBuffer) -> StorageBuffer {
        buffer.clone()
    }
}

/// Page-locked where the system provides it.
impl Backing for host::Dram {
    type Buffer = Arc<HostBuffer>;

    fn share(buffer: &Arc<HostBuffer>) -> Arc<HostBuffer> {
        Arc::clone(buffer)
    }
}

/// Device memory and where a tensor's elements lie in it.
#[derive(Debug)]
pub struct DeviceBuffer {
    buffer: HbmBuffer,
    /// The mappings of the chips and of the elements each holds, shared so that enums of tensors
    /// stay small.
    mapping: Arc<(Mapping, Mapping)>,
}

impl DeviceBuffer {
    /// `buffer`, whose every chip of `device` holds the row-major elements of `shape`.
    fn replicated(buffer: HbmBuffer, device: &Device, shape: &[usize]) -> Self {
        let chip = Mapping::Broadcast {
            size: device.topology().chips.into(),
        };
        Self {
            buffer,
            mapping: Arc::new((chip, axes(shape, 0))),
        }
    }
}

/// The axes of `shape`, the first of which is axis `from` of a tensor's shape, in row-major order.
fn axes(shape: &[usize], from: usize) -> Mapping {
    Mapping::pairs((from..).zip(shape).map(|(at, &size)| axis(at, size)))
}

/// Axis `at` of a tensor's shape, of `size` cells.
fn axis(at: usize, size: usize) -> Mapping {
    let symbol = Ident::try_from(format!("d{at}").as_str()).expect("a letter and digits");
    Mapping::Symbol { symbol, size }
}

/// Distinct chip shards `chip` addresses: `1` when broadcast across chips, or the shard count.
fn chip_shards(chip: &Mapping) -> usize {
    match chip {
        Mapping::Broadcast { .. } => 1,
        Mapping::Symbol { .. } | Mapping::Stride { .. } => chip.size(),
        Mapping::Pair { left, right } => chip_shards(left) * chip_shards(right),
        _ => 1,
    }
}

/// `element` with `rows` cells of its leading axis.
fn lead(element: &Mapping, rows: usize) -> Mapping {
    match element {
        Mapping::Pair { left, right } => lead(left, rows).pair((**right).clone()),
        Mapping::Symbol { symbol, .. } => Mapping::Symbol {
            symbol: *symbol,
            size: rows,
        },
        _ => unreachable!("the leading axis of a tensor is a symbol"),
    }
}

impl Backing for device::Dram {
    type Buffer = DeviceBuffer;

    fn share(buffer: &DeviceBuffer) -> DeviceBuffer {
        DeviceBuffer {
            buffer: share(&buffer.buffer),
            mapping: Arc::clone(&buffer.mapping),
        }
    }
}

impl HostBacking for host::Storage {
    fn bytes(buffer: &StorageBuffer) -> &[u8] {
        &(*buffer.bytes).as_ref()[buffer.range.clone()]
    }

    fn entries(tensors: &BTreeMap<String, Tensor<Self>>) -> Entries<'_> {
        Entries::Storage(tensors)
    }
}

impl HostBacking for host::Dram {
    fn bytes(buffer: &Arc<HostBuffer>) -> &[u8] {
        buffer
    }

    fn entries(tensors: &BTreeMap<String, Tensor<Self>>) -> Entries<'_> {
        Entries::Dram(tensors)
    }
}

/// A memory a [`Tensor`] lies in: [`host::Storage`], [`host::Dram`] or [`device::Dram`].
pub trait Memory: Backing + 'static {}

impl Memory for host::Storage {}
impl Memory for host::Dram {}
impl Memory for device::Dram {}

/// A memory whose bytes the host reads without a device.
pub trait HostMemory: Memory + HostBacking {}

impl HostMemory for host::Storage {}
impl HostMemory for host::Dram {}

/// A runtime-typed tensor in memory `X`: its values, its shape, and its dtype.
#[derive(Debug)]
pub struct Tensor<X: Memory = device::Dram> {
    buffer: X::Buffer,
    shape: Vec<usize>,
    dtype: Dtype,
}

/// Another owner of the same bytes.
impl<X: Memory> Clone for Tensor<X> {
    fn clone(&self) -> Self {
        self.with(X::share(&self.buffer))
    }
}

impl<X: Memory> Tensor<X> {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// The tensor `buffer` of `size` bytes holds, refused unless they are exactly `shape` of
    /// `dtype`.
    fn checked(
        buffer: X::Buffer,
        size: usize,
        shape: Vec<usize>,
        dtype: Dtype,
    ) -> Result<Self, Error> {
        check_size(dtype, &shape, size)?;
        Ok(Self {
            buffer,
            shape,
            dtype,
        })
    }

    /// `buffer`, which holds the same number of bytes, under this tensor's shape and dtype.
    fn with(&self, buffer: X::Buffer) -> Self {
        Self {
            buffer,
            shape: self.shape.clone(),
            dtype: self.dtype,
        }
    }
}

impl<X: HostMemory> Tensor<X> {
    pub(crate) fn view(&self) -> TensorView<'_> {
        TensorView {
            dtype: self.dtype,
            shape: self.shape.clone(),
            data: X::bytes(&self.buffer),
        }
    }
}

impl Tensor<host::Storage> {
    /// Constructs a stored tensor from raw little-endian `bytes`, refusing a length mismatch.
    pub fn from_bytes(bytes: Vec<u8>, shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        check_size(dtype, &shape, bytes.len())?;
        let range = 0..bytes.len();
        Ok(Self::from_mapped(dtype, shape, Arc::new(bytes), range))
    }

    /// The tensor's little-endian bytes.
    pub fn bytes(&self) -> &[u8] {
        host::Storage::bytes(&self.buffer)
    }

    /// This tensor with its bytes copied into host memory, which no later change to its checkpoint
    /// file reaches.
    pub fn detach(&self) -> Self {
        let bytes = self.bytes().to_vec();
        let range = 0..bytes.len();
        Self::from_mapped(self.dtype, self.shape.clone(), Arc::new(bytes), range)
    }

    /// Copies the bytes into page-locked memory.
    pub fn to_host(&self) -> Result<Tensor<host::Dram>, Error> {
        Tensor::<host::Dram>::from_bytes(self.bytes(), self.shape.clone(), self.dtype)
    }

    /// Stages the bytes in page-locked memory and prepares their copy to every chip of `device`.
    pub fn to_device<'a>(&'a self, device: &'a mut Device) -> Prepared<ToDevice<'a>> {
        Prepared::new(ToDevice {
            source: Bytes::Staged(HostBuffer::from(self.bytes())),
            shape: &self.shape,
            dtype: self.dtype,
            device,
            output: Returned,
        })
    }

    pub(crate) fn from_mapped(
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
        range: Range<usize>,
    ) -> Self {
        Self {
            buffer: StorageBuffer { bytes, range },
            shape,
            dtype,
        }
    }
}

impl Tensor<host::Dram> {
    /// A zeroed tensor of `shape`, page-locked where the system provides it.
    pub fn empty(shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        let size = byte_size(dtype, &shape)?;
        Self::new(HostBuffer::zero(size), shape, dtype)
    }

    /// A copy of little-endian `bytes`, refused unless they are exactly `shape` of `dtype`.
    pub fn from_bytes(bytes: &[u8], shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        Self::new(HostBuffer::from(bytes), shape, dtype)
    }

    /// The tensor `buffer` holds, refused unless its bytes are exactly `shape` of `dtype`.
    pub(crate) fn new(buffer: HostBuffer, shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        let size = buffer.len();
        Self::checked(Arc::new(buffer), size, shape, dtype)
    }

    /// The tensor's little-endian bytes, once no transfer writes them; refused if failed device
    /// work left them unknown.
    pub fn bytes(&self) -> Result<&[u8], Error> {
        (self.buffer.slice(..))
            .and_then(|bytes| bytes.bytes().map(drop))
            .map_err(device_error)?;
        // A transfer writes only memory it borrows mutably, so none starts during this borrow.
        Ok(&self.buffer)
    }

    /// Whether the memory is page-locked, so transfers use it directly and asynchronously.
    pub fn is_pinned(&self) -> bool {
        self.buffer.is_pinned()
    }

    /// Prepares a copy of this tensor to every chip of `device`.
    pub fn to_device<'a>(&'a self, device: &'a mut Device) -> Prepared<ToDevice<'a>> {
        ToDevice::from_slice(self.into(), &self.shape, self.dtype, device)
    }
}

impl Tensor<device::Dram> {
    /// An uninitialized tensor of `shape` on each chip of `device`.
    pub fn empty(device: &Device, shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        let buffer = allocate(device, byte_size(dtype, &shape)?).map_err(device_error)?;
        Self::new(device, buffer, shape, dtype)
    }

    /// An uninitialized tensor of `shape` whose first `outer` axes, in row-major order, split
    /// evenly over the chips of `device`.
    pub(crate) fn sharded(
        device: &Device,
        shape: Vec<usize>,
        outer: usize,
        dtype: Dtype,
    ) -> Result<Self, Error> {
        let chips = usize::from(device.topology().chips);
        let (split, inner) = shape.split_at(outer);
        let split = axes(split, 0);
        if split.size() == 0 || !split.size().is_multiple_of(chips) {
            return Err(Error::InvalidInput(format!(
                "the first {outer} axes of {shape:?} do not split over {chips} chips"
            )));
        }
        let held = split.size() / chips;
        let element = split.clone().modulo(held).pair(axes(inner, outer));
        let buffer = DeviceBuffer {
            buffer: allocate(device, byte_size(dtype, &shape)? / chips).map_err(device_error)?,
            mapping: Arc::new((split.stride(held), element)),
        };
        Self::mapped(buffer, shape, dtype)
    }

    /// The mappings of the chips and of the elements each chip holds, as an `HbmTensor` names them.
    ///
    /// Chips that hold the same elements are a broadcast. An axis of the shape is the symbol `d0`,
    /// `d1` and so on, unless a model's launch names it.
    pub fn mapping(&self) -> (&Mapping, &Mapping) {
        let (chip, element) = &*self.buffer.mapping;
        (chip, element)
    }

    pub(crate) fn buffer(&self) -> &HbmBuffer {
        &self.buffer.buffer
    }

    pub(crate) fn into_buffer(self) -> HbmBuffer {
        self.buffer.buffer
    }

    /// The rows `rows` of the leading axis, sharing this tensor's storage.
    pub fn slice(&self, rows: Range<usize>) -> Result<Self, Error> {
        if chip_shards(&self.buffer.mapping.0) > 1 {
            return Err(Error::InvalidInput(
                "cannot slice rows of a chip-sharded tensor".into(),
            ));
        }
        let Some((&leading, inner)) = self.shape.split_first() else {
            return Err(Error::InvalidInput("a scalar has no rows".into()));
        };
        if rows.start > rows.end || rows.end > leading {
            return Err(Error::InvalidInput(format!(
                "rows {rows:?} are outside a tensor of {leading} rows"
            )));
        }
        let row = byte_size(self.dtype, inner)?;
        let buffer = self.buffer().alias(rows.start * row..rows.end * row);
        let (chip, element) = self.mapping();
        let buffer = DeviceBuffer {
            buffer: buffer.map_err(device_error)?,
            mapping: Arc::new((chip.clone(), lead(element, rows.len()))),
        };
        let shape = [&[rows.len()], inner].concat();
        Self::mapped(buffer, shape, self.dtype)
    }

    /// Whether every chip holds the same elements (not sharded across chips).
    pub(crate) fn is_replicated(&self) -> bool {
        chip_shards(&self.buffer.mapping.0) == 1
    }

    /// Wraps a typed `HbmTensor`, preserving its exact chip and element mappings.
    pub(crate) fn from_hbm<D: Scalar, C: M, E: M>(
        tensor: HbmTensor<D, C, E>,
        shape: Vec<usize>,
    ) -> Result<Self, Error> {
        let buffer = DeviceBuffer {
            buffer: tensor.into_buffer(),
            mapping: Arc::new((C::to_value(), E::to_value())),
        };
        Self::mapped(buffer, shape, dtype::<D>()?)
    }

    /// The tensor `buffer` holds in row-major order on each chip of `device`, refused unless a
    /// chip's bytes are exactly `shape` of `dtype`.
    pub(crate) fn new(
        device: &Device,
        buffer: HbmBuffer,
        shape: Vec<usize>,
        dtype: Dtype,
    ) -> Result<Self, Error> {
        let buffer = DeviceBuffer::replicated(buffer, device, &shape);
        Self::mapped(buffer, shape, dtype)
    }

    /// The tensor `buffer` holds where its mappings say, refused unless its shards hold `shape`
    /// elements of `dtype`.
    fn mapped(buffer: DeviceBuffer, shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        let size = buffer
            .buffer
            .size()
            .checked_mul(chip_shards(&buffer.mapping.0))
            .ok_or_else(|| Error::InvalidInput("tensor size overflows".into()))?;
        Self::checked(buffer, size, shape, dtype)
    }

    /// Resolves once the launches and transfers submitted before this call that write the tensor
    /// ended, without copying it.
    pub fn ready(&self) -> impl Future<Output = Result<(), Error>> + Send + use<> {
        let ready = self.buffer().ready();
        async move { ready.await.map_err(device_error) }
    }

    /// Prepares a copy of the first chip's elements to page-locked host memory.
    pub fn to_host<'a>(&'a self, device: &'a mut Device) -> Prepared<ToHost<'a>> {
        Prepared::new(ToHost {
            source: self,
            device,
            output: Returned,
        })
    }
}

/// The host bytes a copy to a device reads: a caller's, or a stored tensor's own staged copy.
enum Bytes<'a> {
    Slice(HostBufferSlice<'a>),
    Staged(HostBuffer),
}

/// A copy of host values to every chip of a device, as a [`Prepared`] holds it: into a new tensor,
/// or into `output` once [`Prepared::output`] names it.
pub struct ToDevice<'a, Output = Returned> {
    source: Bytes<'a>,
    shape: &'a [usize],
    dtype: Dtype,
    device: &'a mut Device,
    output: Output,
}

impl<'a> ToDevice<'a> {
    /// Prepares a copy of `source`, the row-major `shape` elements of `dtype`, to `device`; it fails
    /// if they do not fill `source`.
    pub fn from_slice(
        source: HostBufferSlice<'a>,
        shape: &'a [usize],
        dtype: Dtype,
        device: &'a mut Device,
    ) -> Prepared<Self> {
        Prepared::new(Self {
            source: Bytes::Slice(source),
            shape,
            dtype,
            device,
            output: Returned,
        })
    }
}

impl Work for ToDevice<'_> {
    type Output = Tensor<device::Dram>;
    type Future = Running<Self::Output>;

    fn submit(self) -> Submitted<Self::Future> {
        let Self {
            source,
            shape,
            dtype,
            device,
            output: Returned,
        } = self;
        let copy = (|| {
            let size = byte_size(dtype, shape)
                .map_err(|_| prelude::Error::Invalid("the tensor's size overflows"))?;
            let mut target = Tensor::<device::Dram> {
                buffer: DeviceBuffer::replicated(allocate(device, size)?, device, shape),
                shape: shape.to_vec(),
                dtype,
            };
            let copy = upload(device, source, &mut target)?;
            Ok::<_, prelude::Error>((copy, target))
        })();
        submitted(async move {
            let (copy, target) = copy?;
            copy.await?;
            Ok(target)
        })
    }
}

impl Work for ToDevice<'_, &mut Tensor<device::Dram>> {
    type Output = ();
    type Future = Running<()>;

    fn submit(self) -> Submitted<Self::Future> {
        let Self {
            source,
            shape,
            dtype,
            device,
            output,
        } = self;
        let copy = alike(output, shape, dtype).and_then(|()| upload(device, source, output));
        submitted(async move { copy?.await })
    }
}

/// A copy of a device tensor's values to host memory, as a [`Prepared`] holds it: into a new
/// tensor, or into `output` once [`Prepared::output`] names it.
pub struct ToHost<'a, Output = Returned> {
    source: &'a Tensor<device::Dram>,
    device: &'a mut Device,
    output: Output,
}

impl Work for ToHost<'_> {
    type Output = Tensor<host::Dram>;
    type Future = Running<Self::Output>;

    fn submit(self) -> Submitted<Self::Future> {
        let Self {
            source,
            device,
            output: Returned,
        } = self;
        let copy = (|| {
            let shards = chip_shards(source.mapping().0);
            let mut host = HostBuffer::zero(source.buffer().size() * shards);
            let copy = download(device, source, host.slice_mut(..)?)?;
            Ok::<_, prelude::Error>((copy, host))
        })();
        let (shape, dtype) = (source.shape.clone(), source.dtype);
        submitted(async move {
            let (copy, host) = copy?;
            copy.await?;
            Ok(Tensor::<host::Dram> {
                buffer: Arc::new(host),
                shape,
                dtype,
            })
        })
    }
}

impl Work for ToHost<'_, &mut Tensor<host::Dram>> {
    type Output = ();
    type Future = Running<()>;

    fn submit(self) -> Submitted<Self::Future> {
        let Self {
            source,
            device,
            output,
        } = self;
        let copy = alike(source, &output.shape, output.dtype)
            .and_then(|()| HostBufferSliceMut::try_from(output))
            .and_then(|host| download(device, source, host));
        submitted(async move { copy?.await })
    }
}

impl Work for ToHost<'_, HostBufferSliceMut<'_>> {
    type Output = ();
    type Future = Running<()>;

    fn submit(self) -> Submitted<Self::Future> {
        let copy = download(self.device, self.source, self.output);
        submitted(async move { copy?.await })
    }
}

/// Fails if the target has another shape or dtype.
impl<'a, 'h> IntoOutput<&'h mut Tensor<device::Dram>> for ToDevice<'a> {
    type Write = ToDevice<'a, &'h mut Tensor<device::Dram>>;

    fn output(self, output: &'h mut Tensor<device::Dram>) -> Self::Write {
        let Self {
            source,
            shape,
            dtype,
            device,
            output: Returned,
        } = self;
        ToDevice {
            source,
            shape,
            dtype,
            device,
            output,
        }
    }
}

/// Fails if the target has another shape or dtype, or shares its host memory with another owner.
impl<'a, 'h> IntoOutput<&'h mut Tensor<host::Dram>> for ToHost<'a> {
    type Write = ToHost<'a, &'h mut Tensor<host::Dram>>;

    fn output(self, output: &'h mut Tensor<host::Dram>) -> Self::Write {
        ToHost {
            source: self.source,
            device: self.device,
            output,
        }
    }
}

/// Fails if the target is not as long as the tensor's values.
impl<'a, 'h> IntoOutput<HostBufferSliceMut<'h>> for ToHost<'a> {
    type Write = ToHost<'a, HostBufferSliceMut<'h>>;

    fn output(self, output: HostBufferSliceMut<'h>) -> Self::Write {
        ToHost {
            source: self.source,
            device: self.device,
            output,
        }
    }
}

/// `copy` as started work.
fn submitted<T>(
    copy: impl Future<Output = Result<T, prelude::Error>> + Send + 'static,
) -> Submitted<Running<T>> {
    Submitted::new(Box::pin(copy))
}

/// Refuses `tensor` unless it has the `shape` and `dtype` of the values a copy moves.
fn alike(tensor: &Tensor, shape: &[usize], dtype: Dtype) -> Result<(), prelude::Error> {
    if tensor.shape != shape || tensor.dtype != dtype {
        return Err(prelude::Error::Invalid(
            "the host and device tensors differ in shape or dtype",
        ));
    }
    Ok(())
}

/// Starts a copy of the values of `source` to `host`: the first chip's when every chip holds them,
/// or each chip's run in turn.
fn download(
    device: &mut Device,
    source: &Tensor,
    host: HostBufferSliceMut<'_>,
) -> Result<Running<()>, prelude::Error> {
    if source.buffer().size() == 0 {
        return Ok(Box::pin(future::ready(Ok(()))));
    }
    let values = match chip_shards(source.mapping().0) {
        1 => source.buffer().slice(0usize, ..)?,
        _ => source.buffer().slice(.., ..)?,
    };
    Ok(Box::pin(device.pdma.to_host([(values, host)]).submit()))
}

/// Starts a copy of the values `source` holds to every chip of `target`, or to each chip its run.
fn upload(
    device: &mut Device,
    source: Bytes<'_>,
    target: &mut Tensor,
) -> Result<Running<()>, prelude::Error> {
    let staged;
    let source = match source {
        Bytes::Slice(source) => source,
        Bytes::Staged(buffer) => {
            staged = buffer;
            HostBufferSlice::from(&staged)
        }
    };
    if target.buffer().size() == 0 {
        return match source.bytes()?.is_empty() {
            true => Ok(Box::pin(future::ready(Ok(())))),
            false => Err(prelude::Error::Invalid("the tensor holds no elements")),
        };
    }
    let chips = usize::from(device.topology().chips);
    let shards = chip_shards(target.mapping().0);
    if shards > 1 && shards != chips {
        return Err(prelude::Error::Invalid(
            "sharded tensor chip count does not match device",
        ));
    }
    let target = &mut target.buffer.buffer;
    if chips == 1 || shards == chips {
        return Ok(Box::pin(device.pdma.to_hbm([(source, target)]).submit()));
    }
    let copies = HostBuffer::from(source.bytes()?.repeat(chips).as_slice());
    let pairs = [(HostBufferSlice::from(&copies), target)];
    Ok(Box::pin(device.pdma.to_hbm(pairs).submit()))
}

/// Copies the bytes of each `(source, target)` pair on every chip of `device` as if in turn and
/// returns once submitted, with a future of their result; a later read of a target waits for its
/// copy, whether or not the future is awaited.
///
/// Refuses the whole batch when a pair's byte lengths differ or its target overlaps its own source.
pub fn copy<'a>(
    device: &mut Device,
    pairs: impl IntoIterator<Item = (&'a Tensor, &'a mut Tensor)>,
) -> Result<Submitted<Running<()>>, Error> {
    let pairs: Vec<(&HbmBuffer, &mut HbmBuffer)> = (pairs.into_iter())
        .map(|(source, target)| (source.buffer(), &mut target.buffer.buffer))
        .collect();
    // Each buffer's start, its end and whether the batch writes it.
    let mut spans = Vec::with_capacity(2 * pairs.len());
    for (source, target) in &pairs {
        let (from, to, size) = (source.addr(), target.addr(), source.size());
        if size != target.size() {
            return Err(Error::InvalidInput(format!(
                "a copy of {size} bytes has a target of {} bytes",
                target.size()
            )));
        }
        if from < to + size && to < from + size {
            return Err(Error::InvalidInput(
                "a copy's target overlaps its source".into(),
            ));
        }
        spans.extend([(from, from + size, false), (to, to + size, true)]);
    }
    spans.sort_unstable();
    let (mut read, mut written) = (0, 0);
    let dependent = spans.into_iter().any(|(start, end, write)| {
        let overlaps = start < written || (write && start < read);
        let last = if write { &mut written } else { &mut read };
        *last = end.max(*last);
        overlaps
    });
    // The runtime refuses a batch whose pairs conflict, so dependent pairs take a batch each.
    let batches = if dependent {
        pairs.into_iter().map(|pair| vec![pair]).collect()
    } else {
        vec![pairs]
    };
    let copies = (batches.into_iter())
        .map(|pairs| copy_buffers(device, pairs))
        .collect::<Result<Vec<_>, _>>()
        .map_err(Error::device("copy"))?;
    Ok(submitted(async move {
        for copy in copies {
            copy.await?;
        }
        Ok(())
    }))
}

/// Copies each `(source, target)` pair of independent buffers on every chip in one batch and returns
/// once submitted: a copy the device refuses fails here, and its future reports a later failure.
///
/// A copy that failed later also fails every later launch and transfer, so a caller may drop it.
pub(crate) fn copy_buffers<'a>(
    device: &'a mut Device,
    pairs: impl IntoIterator<Item = (&'a HbmBuffer, &'a mut HbmBuffer)>,
) -> Result<Running<()>, prelude::Error> {
    let mut copy: Running<()> = Box::pin(device.pdma.copy(pairs).submit());
    match copy.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(ended) => ended.map(|()| -> Running<()> { Box::pin(future::ready(Ok(()))) }),
        Poll::Pending => Ok(copy),
    }
}

/// Copies the bytes each source holds on every chip, chip after chip, to its host memory in one
/// batch, a tensor's or part of a [`HostBuffer`]; returns once submitted, with a future of the
/// result.
///
/// Refuses a host tensor whose memory another owner shares, and, through the future, the whole batch
/// when a pair's lengths differ.
pub fn to_host<'a, H>(
    device: &'a mut Device,
    pairs: impl IntoIterator<Item = (&'a Tensor, H)>,
) -> Result<Submitted<Running<()>>, Error>
where
    H: TryInto<HostBufferSliceMut<'a>>,
    Error: From<H::Error>,
{
    let pairs = (pairs.into_iter())
        .map(|(source, host)| Ok((source.buffer(), host.try_into()?)))
        .collect::<Result<Vec<(_, HostBufferSliceMut<'a>)>, Error>>()?;
    Ok(submitted(device.pdma.to_host(pairs).submit()))
}

/// Copies host memory, a tensor's or part of a [`HostBuffer`], that holds every chip's bytes in turn
/// to its target in one batch: the reverse of [`to_host`].
///
/// Refuses, through the future, the whole batch when a pair's lengths differ.
pub fn to_device<'a>(
    device: &'a mut Device,
    pairs: impl IntoIterator<Item = (impl Into<HostBufferSlice<'a>>, &'a mut Tensor)>,
) -> Submitted<Running<()>> {
    let pairs = pairs.into_iter();
    let pairs = pairs.map(|(host, target)| (host, &mut target.buffer.buffer));
    submitted(device.pdma.to_hbm(pairs).submit())
}

/// The tensor's memory, without a copy unless another owner shares it.
impl From<Tensor<host::Dram>> for HostBuffer {
    fn from(tensor: Tensor<host::Dram>) -> Self {
        Arc::unwrap_or_clone(tensor.buffer)
    }
}

/// The tensor's bytes, to copy to a device.
impl<'a> From<&'a Tensor<host::Dram>> for HostBufferSlice<'a> {
    fn from(tensor: &'a Tensor<host::Dram>) -> Self {
        Self::from(&*tensor.buffer)
    }
}

/// The tensor's memory, to copy from a device into; refused while another owner shares it.
impl<'a> TryFrom<&'a mut Tensor<host::Dram>> for HostBufferSliceMut<'a> {
    type Error = prelude::Error;

    fn try_from(tensor: &'a mut Tensor<host::Dram>) -> Result<Self, prelude::Error> {
        let buffer = Arc::get_mut(&mut tensor.buffer).ok_or(prelude::Error::Invalid(
            "another owner shares the target tensor's host memory",
        ))?;
        buffer.slice_mut(..)
    }
}

/// `size` uninitialized bytes on each chip of `device`.
fn allocate(device: &Device, size: usize) -> Result<HbmBuffer, prelude::Error> {
    // The runtime allocates whole words, also for a tensor without elements.
    HbmBuffer::alloc(device, size.max(size_of::<u64>())).and_then(|buffer| buffer.alias(..size))
}

/// The bytes `shape` elements of `dtype` span.
fn byte_size(dtype: Dtype, shape: &[usize]) -> Result<usize, Error> {
    shape
        .iter()
        .try_fold(dtype.size(), |bytes, &axis| bytes.checked_mul(axis))
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| Error::InvalidInput("tensor size overflows".into()))
}

/// Refuses `size` bytes that do not hold exactly `shape` elements of `dtype`.
fn check_size(dtype: Dtype, shape: &[usize], size: usize) -> Result<(), Error> {
    if byte_size(dtype, shape).ok() != Some(size) {
        return Err(Error::InvalidInput(format!(
            "{size} bytes do not hold {dtype} elements of shape {shape:?}"
        )));
    }
    Ok(())
}

fn device_error(source: furiosa_opt_std::Error) -> Error {
    Error::Device {
        path: "tensor".into(),
        source,
    }
}

/// Another owner of `buffer`'s whole storage.
pub(crate) fn share(buffer: &HbmBuffer) -> HbmBuffer {
    buffer
        .alias(..)
        .unwrap_or_else(|_| unreachable!("a buffer aliases itself"))
}

/// Return the storage dtype for supported device scalar types; refuse unsupported scalars.
pub(crate) fn dtype<D: Scalar>() -> io::Result<Dtype> {
    [
        (Dtype::Bf16, TypeId::of::<bf16>()),
        (Dtype::F16, TypeId::of::<half::f16>()),
        (Dtype::F32, TypeId::of::<f32>()),
        (Dtype::I32, TypeId::of::<i32>()),
        (Dtype::I64, TypeId::of::<i64>()),
        (Dtype::U8, TypeId::of::<u8>()),
        (Dtype::F8E4M3, TypeId::of::<f8e4m3>()),
    ]
    .into_iter()
    .find_map(|(dtype, scalar)| (scalar == TypeId::of::<D>()).then_some(dtype))
    .ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "unsupported tensor scalar"))
}

/// `range` of `buffer` as a tensor of its exact size: another owner of the same storage.
pub(crate) fn alias<D: Scalar, Chips: M, E: M>(
    buffer: &HbmBuffer,
    range: impl RangeBounds<usize>,
) -> io::Result<HbmTensor<D, Chips, E>> {
    HbmTensor::try_from(buffer.alias(range).map_err(io::Error::other)?).map_err(io::Error::other)
}

#[cfg(test)]
mod tests {
    use super::{Dtype, Tensor, copy, device, host, to_device, to_host};
    use crate::Error;
    use furiosa_opt_std::prelude::{self, Device, HbmBuffer, Ident, Mapping, Topology};
    use std::io;
    use std::ops::Range;
    use std::sync::Arc;

    /// Every element type a safetensors header declares keeps its spelling and its width.
    #[test]
    fn reads_every_safetensors_dtype() -> io::Result<()> {
        use safetensors::Dtype::*;
        for stored in [
            BOOL, U8, I8, U16, I16, U32, I32, U64, I64, F8_E4M3, F8_E5M2, F16, BF16, F32, F64,
        ] {
            let dtype = Dtype::from_safetensors(stored)?;
            assert_eq!(dtype.to_string(), format!("{stored:?}"));
            assert_eq!(dtype.size(), stored.size());
        }
        Ok(())
    }

    /// A tensor of any memory is refused unless its bytes are exactly its shape's elements, counted
    /// on each chip in HBM; a shape whose byte count overflows is refused too.
    #[test]
    fn refuses_bytes_that_do_not_fill_the_shape() -> Result<(), Error> {
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let build = |bytes: usize, shape: &[usize], dtype: Dtype| {
            let hbm = HbmBuffer::alloc(&device, 64)
                .and_then(|buffer| buffer.alias(..bytes))
                .map_err(io::Error::other)?;
            Ok::<_, Error>([
                Tensor::<host::Storage>::from_bytes(vec![0u8; bytes], shape.to_vec(), dtype)
                    .map(drop),
                Tensor::<host::Dram>::from_bytes(&vec![0; bytes], shape.to_vec(), dtype).map(drop),
                Tensor::<device::Dram>::new(&device, hbm, shape.to_vec(), dtype).map(drop),
            ])
        };
        for (bytes, shape, dtype) in [
            (4, &[][..], Dtype::F32),
            (0, &[0, 4], Dtype::Bf16),
            (12, &[2, 3], Dtype::Bf16),
            (6, &[2, 3], Dtype::F8E4M3),
        ] {
            for built in build(bytes, shape, dtype)? {
                built?;
            }
        }
        for (bytes, shape) in [(16, &[3][..]), (8, &[3]), (4, &[0]), (0, &[usize::MAX, 2])] {
            for built in build(bytes, shape, Dtype::I32)? {
                assert!(
                    matches!(built, Err(Error::InvalidInput(_))),
                    "{bytes} bytes of {shape:?}: {built:?}"
                );
            }
        }
        Ok(())
    }

    /// A detached tensor holds the same bytes, dtype and shape, and no longer its source.
    #[test]
    fn detaches_from_its_source() {
        let source = Arc::new(vec![0u8, 1, 2, 3, 4, 5]);
        let mapped = Tensor::from_mapped(Dtype::Bf16, vec![2], source.clone(), 1..5);
        let detached = mapped.detach();
        drop(mapped);
        assert_eq!(Arc::strong_count(&source), 1);
        assert_eq!(detached.bytes(), [1, 2, 3, 4]);
        assert_eq!(
            (detached.dtype(), detached.shape()),
            (Dtype::Bf16, &[2][..])
        );
    }

    /// A batch leaves on every chip the bytes its pairs copied in turn leave, also when a pair reads
    /// or writes bytes another writes; a pair it cannot copy is refused before any other moves.
    #[tokio::test]
    async fn copies_pairs_in_turn() -> Result<(), Error> {
        let chips = 2;
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips, pes: 8 });
        let bytes: Vec<u8> = (0..64).collect();
        let stored =
            Tensor::<host::Storage>::from_bytes(bytes.clone(), vec![bytes.len()], Dtype::U8)?;
        let submit =
            |device: &mut Device, values: &Tensor, batch: &[(Range<usize>, Range<usize>)]| {
                let mut pairs = batch
                    .iter()
                    .map(|(source, target)| {
                        Ok((values.slice(source.clone())?, values.slice(target.clone())?))
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                copy(
                    device,
                    pairs.iter_mut().map(|(source, target)| (&*source, target)),
                )
            };
        for batch in [
            vec![],
            vec![(0..4, 32..36), (4..20, 36..52)],
            vec![(1..4, 33..36), (5..12, 42..49), (3..3, 0..0)],
            // A longer second copy writes the first's target, reads it, or writes its source.
            vec![(0..4, 36..40), (4..20, 32..48)],
            vec![(0..4, 16..20), (16..32, 32..48)],
            vec![(16..20, 0..4), (32..48, 16..32)],
        ] {
            let values = stored.to_device(&mut device).await?;
            drop(submit(&mut device, &values, &batch)?);
            let mut expected = bytes.clone();
            for (source, target) in &batch {
                expected.copy_within(source.clone(), target.start);
            }
            let mut copied = prelude::HostBuffer::zero(usize::from(chips) * bytes.len());
            to_host(&mut device, [(&values, copied.slice_mut(..)?)])?.await?;
            assert_eq!(*copied, expected.repeat(chips.into()), "{batch:?}");
        }

        let values = stored.to_device(&mut device).await?;
        for pair in [(0..8, 16..20), (0..8, 4..12)] {
            let refused = submit(&mut device, &values, &[(0..4, 60..64), pair]).map(drop);
            assert!(
                matches!(refused, Err(Error::InvalidInput(_))),
                "{refused:?}"
            );
        }
        assert_eq!(values.to_host(&mut device).await?.bytes()?, bytes);
        Ok(())
    }

    /// A batch moves every chip's bytes in turn between device tensors and host memory, a tensor's or
    /// any other; a host tensor whose memory another owner shares is refused as a target.
    #[tokio::test]
    async fn moves_the_bytes_of_every_chip() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 2, pes: 8 });
        let bytes: Vec<u8> = (0..32).collect();
        let source = Tensor::<host::Dram>::from_bytes(&bytes, vec![2, 4], Dtype::I32)?;
        let mut placed = Tensor::<device::Dram>::empty(&device, vec![4], Dtype::I32)?;
        to_device(&mut device, [(&source, &mut placed)]).await?;

        let mut whole = Tensor::<host::Dram>::empty(vec![2, 4], Dtype::I32)?;
        to_host(&mut device, [(&placed, &mut whole)])?.await?;
        assert_eq!(whole.bytes()?, bytes);
        let mut first = [0; 16];
        let values = placed.to_host(&mut device);
        let target = prelude::HostBufferSliceMut::from(&mut first);
        values.output(target).await?;
        assert_eq!(first, bytes[..16]);

        let owner = whole.clone();
        assert!(to_host(&mut device, [(&placed, &mut whole)]).is_err());
        assert_eq!(owner.bytes()?, bytes);
        Ok(())
    }

    /// A copy between a host and a device, awaited or submitted first, moves the values into a new
    /// tensor of the same shape and dtype, or into an existing one.
    #[tokio::test]
    async fn copies_into_new_and_existing_tensors() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let stored = Tensor::<host::Storage>::from_bytes((0..16).collect(), vec![4], Dtype::I32)?;
        let mut placed = stored.to_device(&mut device).await?;
        placed.ready().await?;
        let submitted = placed.to_host(&mut device).submit();
        let mut host = submitted.await?;
        assert_eq!(host.bytes()?, stored.bytes());
        assert_eq!((host.dtype(), host.shape()), (Dtype::I32, &[4][..]));

        let ones = Tensor::<host::Storage>::from_bytes(vec![1; 16], vec![4], Dtype::I32)?;
        ones.to_device(&mut device).output(&mut placed).await?;
        placed.to_host(&mut device).output(&mut host).await?;
        assert_eq!(host.bytes()?, ones.bytes());

        let copied = host.to_device(&mut device).submit().await?;
        assert_eq!(copied.to_host(&mut device).await?.bytes()?, ones.bytes());
        Ok(())
    }

    /// Every chip of a device tensor holds its values in row-major order, as its mappings say; a
    /// slice keeps them with its own rows, and a scalar has no axis.
    #[tokio::test]
    async fn maps_row_major_values_on_every_chip() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let axis = |name, size| Mapping::Symbol {
            symbol: Ident::new(name),
            size,
        };
        let chips = Mapping::Broadcast { size: 4 };
        let stored =
            Tensor::<host::Storage>::from_bytes((0..24).collect(), vec![3, 2], Dtype::I32)?;
        let placed = stored.to_device(&mut device).await?;
        for tensor in [
            &placed,
            &placed.clone(),
            &Tensor::<device::Dram>::empty(&device, vec![3, 2], Dtype::I32)?,
        ] {
            let element = axis("d0", 3).pair(axis("d1", 2));
            assert_eq!(tensor.mapping(), (&chips, &element));
            let element = axis("d0", 2).pair(axis("d1", 2));
            assert_eq!(tensor.slice(1..3)?.mapping(), (&chips, &element));
        }
        let mut held = prelude::HostBuffer::zero(4 * stored.bytes().len());
        to_host(&mut device, [(&placed, held.slice_mut(..)?)])?.await?;
        assert_eq!(*held, stored.bytes().repeat(4));
        assert_eq!(placed.to_host(&mut device).await?.bytes()?, stored.bytes());

        let scalar = Tensor::<device::Dram>::empty(&device, vec![], Dtype::I32)?;
        assert_eq!(scalar.mapping(), (&chips, &Mapping::identity()));
        Ok(())
    }

    /// Each chip of a sharded tensor holds its own run of the leading axes, and a copy to the host
    /// joins the runs; axes that do not split over the chips are refused.
    #[tokio::test]
    async fn splits_leading_axes_over_chips() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let shape = vec![1, 3, 4, 2];
        let stored =
            Tensor::<host::Storage>::from_bytes((0..96).collect(), shape.clone(), Dtype::I32)?;
        let mut placed = Tensor::<device::Dram>::sharded(&device, shape.clone(), 3, Dtype::I32)?;
        assert_eq!(placed.buffer().size(), stored.bytes().len() / 4);
        assert!(!placed.is_replicated());
        stored.to_device(&mut device).output(&mut placed).await?;
        assert_eq!(placed.to_host(&mut device).await?.bytes()?, stored.bytes());
        let error = Tensor::<device::Dram>::sharded(&device, shape, 2, Dtype::I32).unwrap_err();
        assert!(matches!(error, Error::InvalidInput(_)));
        Ok(())
    }

    /// A copy into a tensor of another shape or dtype, or into host memory another tensor shares,
    /// fails and leaves the target as it was.
    #[tokio::test]
    async fn refuses_unfit_targets() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let values = Tensor::<host::Storage>::from_bytes(vec![1; 16], vec![4], Dtype::I32)?;
        let placed = values.to_device(&mut device).await?;
        let zeros = |shape, dtype| Tensor::<host::Storage>::from_bytes(vec![0; 16], shape, dtype);
        for other in [zeros(vec![2, 2], Dtype::I32)?, zeros(vec![4], Dtype::F32)?] {
            let mut target = other.to_device(&mut device).await?;
            let refused = values.to_device(&mut device).output(&mut target).await;
            assert!(matches!(refused, Err(prelude::Error::Invalid(_))));
            assert_eq!(target.to_host(&mut device).await?.bytes()?, other.bytes());

            let mut target = other.to_host()?;
            let refused = placed.to_host(&mut device).output(&mut target).await;
            assert!(matches!(refused, Err(prelude::Error::Invalid(_))));
            assert_eq!(target.bytes()?, other.bytes());
        }
        let mut shared = zeros(vec![4], Dtype::I32)?.to_host()?;
        let owner = shared.clone();
        let refused = placed.to_host(&mut device).output(&mut shared).await;
        assert!(matches!(refused, Err(prelude::Error::Invalid(_))));
        assert_eq!(owner.bytes()?, [0; 16]);
        Ok(())
    }

    /// A device tensor without elements copies to a new host tensor or an existing one.
    #[tokio::test]
    async fn copies_empty_tensors_to_the_host() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let empty = Tensor::<device::Dram>::empty(&device, vec![0, 4], Dtype::Bf16)?;
        let mut host = empty.to_host(&mut device).await?;
        assert_eq!((host.bytes()?.len(), host.shape()), (0, &[0, 4][..]));
        empty.to_host(&mut device).output(&mut host).await?;
        Ok(())
    }

    /// A slice holds its rows of the leading axis and shares the storage, so a write through it
    /// changes the tensor; rows past the axis and those of a scalar are refused.
    #[tokio::test]
    async fn slices_share_the_storage() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let mut whole = Tensor::<device::Dram>::empty(&device, vec![3, 2], Dtype::I32)?;
        let zeros = Tensor::<host::Dram>::empty(vec![3, 2], Dtype::I32)?;
        zeros.to_device(&mut device).output(&mut whole).await?;
        let mut rows = whole.slice(1..3)?;
        assert_eq!((rows.shape(), rows.dtype()), (&[2, 2][..], Dtype::I32));
        let ones = Tensor::<host::Dram>::from_bytes(&[1; 16], vec![2, 2], Dtype::I32)?;
        ones.to_device(&mut device).output(&mut rows).await?;
        let expected = [vec![0; 8], vec![1; 16]].concat();
        assert_eq!(whole.to_host(&mut device).await?.bytes()?, expected);
        let scalar = Tensor::<device::Dram>::empty(&device, vec![], Dtype::I64)?;
        for refused in [whole.slice(2..4), scalar.slice(0..1)] {
            assert!(
                matches!(refused, Err(Error::InvalidInput(_))),
                "{refused:?}"
            );
        }
        Ok(())
    }
}
