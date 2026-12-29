//! Where values lie: the memories of model weight trees and runtime-typed tensors.
//!
//! - A public memory is a place and its medium: [`host::Storage`], [`host::Dram`] or
//!   [`device::Dram`].
//! - [`Lazy`] weight trees keep validated [`Source`] leaf recipes holding no weight bytes.
//! - [`Staged`] weight trees keep shared, kernel-laid-out host bytes, one image of each leaf that
//!   every chip replicates ([`StagedTensor`]).
//! - [`Delta`] weight trees keep optional [`Source`] leaves of a partial update checkpoint.
//! - [`Tensor`] gives a runtime [`Dtype`] and shape to bytes of its memory, which its clones and
//!   slices share; one on a device also names the [`Mapping`]s of its chips and elements.
//! - [`Rows`] types the rows a device tensor stores.
//! - A read of a stored tensor goes through a [`TensorView`] of its dtype, shape and bytes.
//! - A copy between a host and a device is [`Prepared`] work: `.await` runs it, `.submit()` only
//!   starts it, and [`PreparedExt::output`] writes it into an existing tensor.
//! - Every such copy moves the values of a [`Replicated`] tensor, which each chip holds.

mod rows;

pub(crate) use rows::Rows;

use std::any::TypeId;
use std::borrow::{Borrow, BorrowMut, Cow};
use std::fmt;
use std::future;
use std::io;
use std::ops::{Range, RangeBounds};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use furiosa_opt_kernels::tensor::memory;
use furiosa_opt_std::prelude::{
    self, Chips, Device, HbmBuffer, HbmTensor, HostBuffer, HostBufferSlice, HostBufferSliceMut,
    HostTensor, Ident, M, Mapping, MaterializableScalar, Pair, Scalar, bf16, f8e4m3, m,
};
use furiosa_opt_std::runtime::{Prepared, Returned, Submitted, Work};

use crate::Error;

type LeafReader<D, C, S> =
    Arc<dyn Fn() -> Result<HostTensor<D, m![{ C }, { S }]>, Error> + Send + Sync>;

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
#[derive(Clone, Debug)]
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

/// Validated lazy recipe for one leaf tensor, holding no materialized weight bytes.
pub(crate) struct Source<D: MaterializableScalar, C: M + 'static, S: M + 'static> {
    read: LeafReader<D, C, S>,
    tie: Option<u64>,
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Source<D, C, S> {
    /// Wraps a lazy reader that materializes this leaf's host tensor on demand.
    pub(crate) fn new(
        read: impl Fn() -> Result<HostTensor<D, m![{ C }, { S }]>, Error> + Send + Sync + 'static,
    ) -> Self {
        Self {
            read: Arc::new(read),
            tie: None,
        }
    }

    /// Materializes this leaf's host tensor laid out as `m![{ C }, { S }]`.
    pub(crate) fn read(&self) -> Result<HostTensor<D, m![{ C }, { S }]>, Error> {
        (self.read)()
    }

    pub(crate) fn with_tie(mut self, group: u64) -> Self {
        self.tie = Some(group);
        self
    }

    pub(crate) fn tie_group(&self) -> Option<u64> {
        self.tie
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Clone for Source<D, C, S> {
    fn clone(&self) -> Self {
        Self {
            read: Arc::clone(&self.read),
            tie: self.tie,
        }
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> fmt::Debug for Source<D, C, S> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Source")
            .field("tie", &self.tie)
            .finish_non_exhaustive()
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

/// Weight tree memory of [`host::Storage`]: each leaf is a validated [`Source`] without bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Lazy;

impl memory::Memory for Lazy {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Source<D, C, S>;
}

/// Weight tree memory of [`host::Dram`]: each leaf is a shared, kernel-laid-out [`StagedTensor`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Staged;

impl memory::Memory for Staged {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = StagedTensor<D, C, S>;
}

/// The host bytes of one leaf for the chips `C`, which every clone shares.
pub(crate) enum StagedTensor<D: MaterializableScalar, C: M, S: M> {
    /// The image `S` that each of several chips holds, kept once.
    Replicated(Arc<HostBuffer>),
    /// Each chip's own image, chip after chip.
    Sharded(Arc<HostTensor<D, m![{ C }, { S }]>>),
}

impl<D: MaterializableScalar, C: M, S: M> StagedTensor<D, C, S> {
    /// Keeps one image of `host` when its chips hold equal bytes, whatever its mapping says.
    pub(crate) fn new(host: HostTensor<D, m![{ C }, { S }]>) -> Self {
        if C::SIZE <= 1 {
            return Self::Sharded(Arc::new(host));
        }
        let images = host.into_buffer();
        let (first, rest) = images.split_at(images.len() / C::SIZE);
        if rest.chunks(first.len().max(1)).all(|image| image == first) {
            return Self::Replicated(Arc::new(HostBuffer::from_vec(first.to_vec())));
        }
        Self::Sharded(Arc::new(
            HostTensor::try_from(images).expect("the buffer is the tensor's own"),
        ))
    }

    /// Runs `copy` on every chip's image; those of a replicated leaf exist for this call alone.
    pub(crate) fn with_chips<R>(
        &self,
        copy: impl FnOnce(&HostTensor<D, m![{ C }, { S }]>) -> R,
    ) -> R {
        match self {
            Self::Replicated(image) => {
                let images = HostBuffer::from_vec(image.repeat(C::SIZE));
                copy(&HostTensor::try_from(images).expect("one image for each chip"))
            }
            Self::Sharded(host) => copy(host),
        }
    }

    /// What names these bytes while another leaf or tree shares them.
    pub(crate) fn shared(&self) -> Option<u64> {
        let (owners, address) = match self {
            Self::Replicated(image) => (Arc::strong_count(image), Arc::as_ptr(image).addr()),
            Self::Sharded(host) => (Arc::strong_count(host), Arc::as_ptr(host).addr()),
        };
        (owners > 1).then_some(address as u64)
    }
}

/// Another owner of the same bytes.
impl<D: MaterializableScalar, C: M, S: M> Clone for StagedTensor<D, C, S> {
    fn clone(&self) -> Self {
        match self {
            Self::Replicated(image) => Self::Replicated(Arc::clone(image)),
            Self::Sharded(host) => Self::Sharded(Arc::clone(host)),
        }
    }
}

/// Weight tree memory of a partial update: each leaf is an optional validated [`Source`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Delta;

impl memory::Memory for Delta {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Option<Source<D, C, S>>;
}

/// The bytes of a stored tensor: a range of a mapped checkpoint file, or of host memory.
#[derive(Clone)]
pub(crate) struct StorageBuffer {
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

/// What holds a tensor's bytes in a memory; private, so no other crate adds a memory.
pub(crate) trait Backing {
    type Buffer: fmt::Debug + Send + Sync;

    /// Another owner of the same bytes.
    fn share(buffer: &Self::Buffer) -> Self::Buffer;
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
pub(crate) struct DeviceBuffer {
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

/// A buffer whose bytes the host reads without a device.
pub(crate) trait HostBacking: Backing {
    fn bytes(buffer: &Self::Buffer) -> &[u8];
}

impl HostBacking for host::Storage {
    fn bytes(buffer: &StorageBuffer) -> &[u8] {
        &(*buffer.bytes).as_ref()[buffer.range.clone()]
    }
}

impl HostBacking for host::Dram {
    fn bytes(buffer: &Arc<HostBuffer>) -> &[u8] {
        buffer
    }
}

/// A memory a [`Tensor`] lies in: [`host::Storage`], [`host::Dram`] or [`device::Dram`].
#[allow(private_bounds, reason = "the crate alone defines memories")]
pub trait Memory: Backing + 'static {}

impl Memory for host::Storage {}
impl Memory for host::Dram {}
impl Memory for device::Dram {}

/// A memory whose bytes the host reads without a device.
#[allow(private_bounds, reason = "the crate alone defines memories")]
pub trait HostMemory: Memory + HostBacking {}

impl HostMemory for host::Storage {}
impl HostMemory for host::Dram {}

/// The element type and shape of a tensor, without its values.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct TensorMeta {
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<usize>,
}

/// A runtime-typed tensor in memory `Space`: its values, its shape, and its dtype.
#[derive(Debug)]
pub struct Tensor<Space: Memory = device::Dram> {
    buffer: Space::Buffer,
    shape: Vec<usize>,
    dtype: Dtype,
}

/// Another owner of the same bytes.
impl<Space: Memory> Clone for Tensor<Space> {
    fn clone(&self) -> Self {
        self.with(Space::share(&self.buffer))
    }
}

impl<Space: Memory> Tensor<Space> {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// The tensor `buffer` of `size` bytes holds, refused unless they are exactly `shape` of
    /// `dtype`.
    fn checked(
        buffer: Space::Buffer,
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
    fn with(&self, buffer: Space::Buffer) -> Self {
        Self {
            buffer,
            shape: self.shape.clone(),
            dtype: self.dtype,
        }
    }
}

impl<Space: HostMemory> Tensor<Space> {
    pub(crate) fn view(&self) -> TensorView<'_> {
        TensorView {
            dtype: self.dtype,
            shape: self.shape.clone(),
            data: Space::bytes(&self.buffer),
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
            source: Cow::Owned(HostBuffer::from(self.bytes())),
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
        Prepared::new(ToDevice {
            source: Cow::Borrowed(&*self.buffer),
            shape: &self.shape,
            dtype: self.dtype,
            device,
            output: Returned,
        })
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

/// A copy of a host tensor to every chip of a device, as a [`Prepared`] holds it: into a new
/// tensor, or into `output` once [`PreparedExt::output`] names it.
#[doc(hidden)]
pub struct ToDevice<'a, Output = Returned> {
    source: Cow<'a, HostBuffer>,
    shape: &'a [usize],
    dtype: Dtype,
    device: &'a mut Device,
    output: Output,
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
            let buffer = allocate(device, source.len())?;
            let mut target = Tensor::<device::Dram> {
                buffer: DeviceBuffer::replicated(buffer, device, shape),
                shape: shape.to_vec(),
                dtype,
            };
            let copy = Replicated(&mut target).upload(device, source.slice(..)?)?;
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
        let copy = (|| -> Result<Running<()>, prelude::Error> {
            let mut target = Replicated::new(output, shape, dtype)?;
            target.upload(device, source.slice(..)?)
        })();
        submitted(async move { copy?.await })
    }
}

/// A copy of a device tensor's first chip to host memory, as a [`Prepared`] holds it: into a new
/// tensor, or into `output` once [`PreparedExt::output`] names it.
#[doc(hidden)]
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
            let copy = Replicated(source).download(device, host.slice_mut(..)?)?;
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
        let copy = (|| -> Result<Running<()>, prelude::Error> {
            let source = Replicated::new(source, &output.shape, output.dtype)?;
            let host = Arc::get_mut(&mut output.buffer).ok_or(prelude::Error::Invalid(
                "another owner shares the target tensor's host memory",
            ))?;
            source.download(device, host.slice_mut(..)?)
        })();
        submitted(async move { copy?.await })
    }
}

/// `output` of a [`Prepared`] tensor copy, beside the ones the runtime gives its own work.
pub trait PreparedExt<'a> {
    /// The memory the copy writes.
    type Memory: Memory;
    /// The copy into an existing tensor.
    type Work: Work<Output = ()>;

    /// Copies into `output` instead of a new tensor; the copy fails if `output` has another shape
    /// or dtype, or shares its host memory with another owner.
    fn output(self, output: &'a mut Tensor<Self::Memory>) -> Prepared<Self::Work>;
}

impl<'a> PreparedExt<'a> for Prepared<ToDevice<'a>> {
    type Memory = device::Dram;
    type Work = ToDevice<'a, &'a mut Tensor<device::Dram>>;

    fn output(self, output: &'a mut Tensor<device::Dram>) -> Prepared<Self::Work> {
        let ToDevice {
            source,
            shape,
            dtype,
            device,
            output: Returned,
        } = self.into_work();
        Prepared::new(ToDevice {
            source,
            shape,
            dtype,
            device,
            output,
        })
    }
}

impl<'a> PreparedExt<'a> for Prepared<ToHost<'a>> {
    type Memory = host::Dram;
    type Work = ToHost<'a, &'a mut Tensor<host::Dram>>;

    fn output(self, output: &'a mut Tensor<host::Dram>) -> Prepared<Self::Work> {
        let ToHost {
            source,
            device,
            output: Returned,
        } = self.into_work();
        Prepared::new(ToHost {
            source,
            device,
            output,
        })
    }
}

/// `copy` as started work.
fn submitted<T>(
    copy: impl Future<Output = Result<T, prelude::Error>> + Send + 'static,
) -> Submitted<Running<T>> {
    Submitted::new(Box::pin(copy))
}

/// A device tensor of the same shape and dtype as the host values a copy moves: every chip holds
/// the values, so they go to all of them and come back from the first.
#[doc(hidden)]
pub struct Replicated<T>(T);

impl<T: Borrow<Tensor>> Replicated<T> {
    /// `tensor`, refused unless it has the host values' `shape` and `dtype`.
    pub fn new(tensor: T, shape: &[usize], dtype: Dtype) -> Result<Self, prelude::Error> {
        let placed: &Tensor = tensor.borrow();
        if placed.shape != shape || placed.dtype != dtype {
            return Err(prelude::Error::Invalid(
                "the host and device tensors differ in shape or dtype",
            ));
        }
        Ok(Self(tensor))
    }

    /// Starts a copy of the values to `host`.
    pub fn download<'a>(
        &'a self,
        device: &'a mut Device,
        host: HostBufferSliceMut<'a>,
    ) -> Result<Running<()>, prelude::Error> {
        let source: &Tensor = self.0.borrow();
        if source.buffer().size() == 0 {
            return Ok(Box::pin(future::ready(Ok(()))));
        }
        if chip_shards(source.mapping().0) > 1 {
            download(device, .., [(source, host)])
        } else {
            download(device, 0usize, [(source, host)])
        }
    }

    /// Starts a copy of the values `host` holds to the tensor.
    pub fn upload<'a>(
        &'a mut self,
        device: &'a mut Device,
        host: HostBufferSlice<'a>,
    ) -> Result<Running<()>, prelude::Error>
    where
        T: BorrowMut<Tensor>,
    {
        let target: &mut Tensor = self.0.borrow_mut();
        if target.buffer().size() == 0 {
            return Ok(Box::pin(future::ready(Ok(()))));
        }
        let chips = usize::from(device.topology().chips);
        let shards = chip_shards(target.mapping().0);
        if shards > 1 && shards != chips {
            return Err(prelude::Error::Invalid(
                "sharded tensor chip count does not match device",
            ));
        }
        if chips == 1 || shards == chips {
            return Ok(upload(device, [(host, target)]));
        }
        let copies = HostBuffer::from(host.bytes()?.repeat(chips).as_slice());
        Ok(upload(device, [(copies.slice(..)?, target)]))
    }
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

/// Copies the bytes of each tensor on `chips`, chip after chip, to its host bytes in one batch, for
/// a host memory that is no [`Tensor`].
#[doc(hidden)]
pub fn download<'a>(
    device: &'a mut Device,
    chips: impl Into<Chips> + Copy,
    pairs: impl IntoIterator<Item = (&'a Tensor, HostBufferSliceMut<'a>)>,
) -> Result<Running<()>, prelude::Error> {
    let pairs = (pairs.into_iter())
        .map(|(source, host)| Ok((source.buffer().slice(chips, ..)?, host)))
        .collect::<Result<Vec<_>, prelude::Error>>()?;
    Ok(Box::pin(device.pdma.to_host(pairs).submit()))
}

/// Copies host bytes, every chip's share in turn, to each tensor in one batch; the reverse of
/// [`download`] from every chip.
#[doc(hidden)]
pub fn upload<'a>(
    device: &'a mut Device,
    pairs: impl IntoIterator<Item = (HostBufferSlice<'a>, &'a mut Tensor)>,
) -> Running<()> {
    let pairs = pairs.into_iter();
    let pairs = pairs.map(|(host, target)| (host, &mut target.buffer.buffer));
    Box::pin(device.pdma.to_hbm(pairs).submit())
}

/// The host memory `tensor` holds, without a copy unless another owner shares it.
#[doc(hidden)]
pub fn into_host(tensor: Tensor<host::Dram>) -> HostBuffer {
    Arc::unwrap_or_clone(tensor.buffer)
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
    use super::{Dtype, PreparedExt, Tensor, copy, device, download, host};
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
            download(&mut device, .., [(&values, copied.slice_mut(..)?)])?.await?;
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
        download(&mut device, .., [(&placed, held.slice_mut(..)?)])?.await?;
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
