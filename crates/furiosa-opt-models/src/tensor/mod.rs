//! Where values lie: the public memories and the runtime-typed tensors in them.
//!
//! - A public memory is a place and its medium: [`host::Storage`], [`host::Dram`] or
//!   [`device::Dram`].
//! - [`Tensor`] gives a runtime [`Dtype`] and shape to bytes of its memory, which its clones and
//!   slices share; one on a device also names the [`Mapping`]s of its chips and elements.
//! - [`Rows`] types the rows a device tensor stores.
//! - [`VisibleChips`] are the chips a process opens devices on.
//! - A copy of one tensor between a host and a device is [`Prepared`] work: `.await` runs it,
//!   `.submit()` only starts it, and [`Prepared::output`] writes it into an existing tensor. It moves
//!   the tensor's values once, whichever chips hold them.
//! - [`to_host`], [`to_device`] and [`copy`] move the bytes of many tensors on every chip in one
//!   batch.

mod bounds;
mod dtype;
mod placement;
mod rows;
mod transfer;

pub use dtype::Dtype;
pub use placement::VisibleChips;
pub(crate) use rows::Rows;
pub(crate) use transfer::{Running, accepted, block_on};
pub use transfer::{ToDevice, ToHost, copy, to_device, to_host};

use std::any::Any;
use std::fmt;
use std::io;
use std::ops::{Range, RangeBounds};
use std::sync::Arc;

use furiosa_opt_std::prelude::{
    self, Device, HbmBuffer, HbmTensor, HostBuffer, HostBufferSlice, Ident, M, Mapping, Scalar,
};
use furiosa_opt_std::runtime::Prepared;

use crate::{Checkpoint, Error};
use bounds::Bounds;
use sealed::Backing;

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
    pub use furiosa_opt_kernels::tensor::memory::Dram;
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
    use std::fmt;

    /// What holds a tensor's bytes, and a root's parameters with their type erased, in a memory.
    pub trait Backing {
        type Buffer: fmt::Debug + Send + Sync;
        type Parameters: Send + Sync;

        /// Another owner of the same bytes.
        fn share(buffer: &Self::Buffer) -> Self::Buffer;
    }
}

impl Backing for host::Storage {
    type Buffer = StorageBuffer;
    type Parameters = Checkpoint;

    fn share(buffer: &StorageBuffer) -> StorageBuffer {
        buffer.clone()
    }
}

/// Host memory for transfers: page-locked by default, or pageable when requested explicitly.
impl Backing for host::Dram {
    type Buffer = Arc<HostBuffer>;
    type Parameters = Box<dyn Any + Send + Sync>;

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
    bounds: Bounds,
    /// The memory of the tensor this one is a slice of.
    whole: Option<Arc<HbmBuffer>>,
}

impl DeviceBuffer {
    /// `buffer`, whose every chip of `device` holds the row-major elements of `shape`.
    fn replicated(buffer: HbmBuffer, device: &Device, shape: &[usize]) -> Self {
        let chip = Mapping::Broadcast {
            size: device.topology().chips.into(),
        };
        Self {
            buffer,
            mapping: Arc::new((chip, Self::axes(shape, 0))),
            bounds: Bounds::default(),
            whole: None,
        }
    }

    /// `size` uninitialized bytes on each chip of `device`.
    fn alloc(device: &Device, size: usize) -> Result<HbmBuffer, prelude::Error> {
        // The runtime allocates whole words, also for a tensor without elements.
        HbmBuffer::alloc(device, size.max(size_of::<u64>())).and_then(|buffer| buffer.alias(..size))
    }

    /// Distinct shards of the elements that the chips hold: one when every chip holds the same.
    fn shards(&self) -> usize {
        fn of(chip: &Mapping) -> usize {
            match chip {
                Mapping::Symbol { .. } | Mapping::Stride { .. } => chip.size(),
                Mapping::Pair { left, right } => of(left) * of(right),
                _ => 1,
            }
        }
        of(&self.mapping.0)
    }

    /// The axes of `shape`, the first of which is axis `from` of a tensor's shape, in row-major order.
    fn axes(shape: &[usize], from: usize) -> Mapping {
        Mapping::pairs((from..).zip(shape).map(|(at, &size)| Self::axis(at, size)))
    }

    /// Axis `at` of a tensor's shape, of `size` cells.
    fn axis(at: usize, size: usize) -> Mapping {
        let symbol = Ident::try_from(format!("d{at}").as_str()).expect("a letter and digits");
        Mapping::Symbol { symbol, size }
    }

    /// `element` with `rows` cells of its leading axis.
    fn lead(element: &Mapping, rows: usize) -> Mapping {
        match element {
            Mapping::Pair { left, right } => Self::lead(left, rows).pair((**right).clone()),
            Mapping::Symbol { symbol, .. } => Mapping::Symbol {
                symbol: *symbol,
                size: rows,
            },
            _ => unreachable!("the leading axis of a tensor is a symbol"),
        }
    }
}

impl Backing for device::Dram {
    type Buffer = DeviceBuffer;
    type Parameters = Box<dyn Any + Send + Sync>;

    fn share(buffer: &DeviceBuffer) -> DeviceBuffer {
        DeviceBuffer {
            buffer: share(&buffer.buffer),
            mapping: Arc::clone(&buffer.mapping),
            bounds: buffer.bounds.clone(),
            whole: buffer.whole.clone(),
        }
    }
}

/// A memory a [`Tensor`] lies in: [`host::Storage`], [`host::Dram`] or [`device::Dram`].
pub trait Memory: Backing + 'static {}

impl Memory for host::Storage {}
impl Memory for host::Dram {}
impl Memory for device::Dram {}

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

    /// Bytes the values span, on each chip.
    pub fn nbytes(&self) -> usize {
        self.shape.iter().product::<usize>() * self.dtype.size()
    }

    /// The tensor `buffer` of `size` bytes holds, refused unless they are exactly `shape` of
    /// `dtype`.
    fn checked(
        buffer: X::Buffer,
        size: usize,
        shape: Vec<usize>,
        dtype: Dtype,
    ) -> Result<Self, Error> {
        dtype.check_bytes(&shape, size)?;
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

impl Tensor<host::Storage> {
    /// Constructs a stored tensor from raw little-endian `bytes`, refusing a length mismatch.
    pub fn from_bytes(bytes: Vec<u8>, shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        dtype.check_bytes(&shape, bytes.len())?;
        let range = 0..bytes.len();
        Ok(Self::from_mapped(dtype, shape, Arc::new(bytes), range))
    }

    /// The tensor's little-endian bytes.
    pub fn bytes(&self) -> &[u8] {
        &(*self.buffer.bytes).as_ref()[self.buffer.range.clone()]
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

    /// Prepares a copy of the bytes, through page-locked memory of its own, to every chip of
    /// `device`.
    pub fn to_device<'a>(&'a self, device: &'a mut Device) -> Prepared<ToDevice<'a>> {
        ToDevice::from_bytes(self.bytes(), &self.shape, self.dtype, device)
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
    /// A zeroed tensor of `shape` in page-locked host memory.
    pub fn empty(shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        let size = dtype.nbytes(&shape)?;
        Self::new(HostBuffer::zero(size)?, shape, dtype)
    }

    /// A zeroed tensor of `shape` in ordinary (pageable) host memory.
    pub fn pageable(shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        let size = dtype.nbytes(&shape)?;
        Self::new(HostBuffer::from_vec(vec![0; size]), shape, dtype)
    }

    /// A copy of little-endian `bytes` in page-locked host memory, refused unless they are exactly
    /// `shape` of `dtype`.
    pub fn from_bytes(bytes: &[u8], shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        Self::new(HostBuffer::copy(bytes)?, shape, dtype)
    }

    /// The tensor `buffer` holds, refused unless its bytes are exactly `shape` of `dtype`.
    pub(crate) fn new(buffer: HostBuffer, shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        let size = buffer.len();
        Self::checked(Arc::new(buffer), size, shape, dtype)
    }

    /// The tensor's little-endian bytes, once no transfer writes them; refused if failed device
    /// work left them unknown.
    pub fn bytes(&self) -> Result<&[u8], Error> {
        (self.buffer.slice(..)).and_then(|bytes| bytes.bytes().map(drop))?;
        // A transfer writes only memory it borrows mutably, so none starts during this borrow.
        Ok(&self.buffer)
    }

    /// These values as a checkpoint's, sharing the memory; refused if failed device work left them
    /// unknown.
    pub fn to_storage(&self) -> Result<Tensor<host::Storage>, Error> {
        struct Shared(Arc<HostBuffer>);

        impl AsRef<[u8]> for Shared {
            fn as_ref(&self) -> &[u8] {
                &self.0
            }
        }

        let range = 0..self.bytes()?.len();
        let bytes = Arc::new(Shared(Arc::clone(&self.buffer)));
        Ok(Tensor::from_mapped(
            self.dtype,
            self.shape.clone(),
            bytes,
            range,
        ))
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
        let buffer = DeviceBuffer::alloc(device, dtype.nbytes(&shape)?)?;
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
        let split = DeviceBuffer::axes(split, 0);
        if split.size() == 0 || !split.size().is_multiple_of(chips) {
            return Err(Error::InvalidInput(format!(
                "the first {outer} axes of {shape:?} do not split over {chips} chips"
            )));
        }
        let held = split.size() / chips;
        let element = split
            .clone()
            .modulo(held)
            .pair(DeviceBuffer::axes(inner, outer));
        let buffer = DeviceBuffer {
            buffer: DeviceBuffer::alloc(device, dtype.nbytes(&shape)? / chips)?,
            mapping: Arc::new((split.stride(held), element)),
            bounds: Bounds::default(),
            whole: None,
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
        if self.buffer.shards() > 1 {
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
        let row = self.dtype.nbytes(inner)?;
        let buffer = self.buffer().alias(rows.start * row..rows.end * row);
        let (chip, element) = self.mapping();
        let buffer = DeviceBuffer {
            buffer: buffer?,
            mapping: Arc::new((chip.clone(), DeviceBuffer::lead(element, rows.len()))),
            bounds: self.buffer.bounds.clone(),
            whole: Some(match &self.buffer.whole {
                Some(whole) => Arc::clone(whole),
                None => Arc::new(share(self.buffer())),
            }),
        };
        let shape = [&[rows.len()], inner].concat();
        Self::mapped(buffer, shape, self.dtype)
    }

    /// The memory that consecutive slices of one tensor hold together, sharing it; refuses slices of
    /// several tensors, out of order or with a gap.
    pub(crate) fn joined(slices: &[Self]) -> Result<HbmBuffer, Error> {
        let apart = || Error::invalid("the tensors are no consecutive slices of one");
        let first = slices.first().ok_or_else(apart)?;
        let mut end = first.buffer().addr();
        for slice in slices {
            if !first.buffer.bounds.shares(&slice.buffer.bounds) || slice.buffer().addr() != end {
                return Err(apart());
            }
            end += slice.buffer().size();
        }
        let whole = (first.buffer.whole.as_deref()).unwrap_or_else(|| first.buffer());
        let at = |addr: usize| addr - whole.addr();
        Ok(whole.alias(at(first.buffer().addr())..at(end))?)
    }

    /// An I32 value of this tensor outside `0..end`, if one is. It waits for the values and reads
    /// them only when the copies and launches that wrote them did not tell their range.
    pub(crate) fn outside(&self, device: &mut Device, end: usize) -> Result<Option<i32>, Error> {
        if self.known_end().is_some_and(|known| known <= end) {
            return Ok(None);
        }
        let chips = usize::from(device.topology().chips);
        let mut host = HostBuffer::zero(self.buffer().size() * chips)?;
        block_on(to_host(device, [(self, host.slice_mut(..)?)])?)?;
        let mut values = (host.as_chunks::<4>().0.iter()).map(|&word| i32::from_le_bytes(word));
        let found = values.find(|&value| value < 0 || value as usize >= end);
        if found.is_none() {
            self.set_end(Some(end));
        }
        Ok(found)
    }

    /// Notes that the last write left I32 values of `0..end` here, or unknown ones.
    pub(crate) fn set_end(&self, end: Option<usize>) {
        self.buffer.bounds.write(self.span(), end);
    }

    /// An `end` that the values, if they are I32, are known to lie below, from 0.
    fn known_end(&self) -> Option<usize> {
        (self.buffer.bounds.end(self.span())).filter(|_| self.dtype == Dtype::I32)
    }

    /// What `set_end` notes once a copy of `source` fills this tensor.
    fn end_of(&self, source: &HostBufferSlice<'_>) -> Option<usize> {
        match self.dtype {
            Dtype::I32 => source.bytes().ok().map(|bytes| Bounds::of(&bytes)),
            _ => None,
        }
    }

    /// The device addresses of the values, the same on each chip.
    fn span(&self) -> Range<usize> {
        let start = self.buffer().addr();
        start..start + self.buffer().size()
    }

    /// Whether every chip holds the same elements (not sharded across chips).
    pub(crate) fn is_replicated(&self) -> bool {
        self.buffer.shards() == 1
    }

    /// Wraps a typed `HbmTensor`, preserving its exact chip and element mappings.
    pub(crate) fn from_dram<D: Scalar, C: M, E: M>(
        tensor: HbmTensor<D, C, E>,
        shape: Vec<usize>,
    ) -> Result<Self, Error> {
        let buffer = DeviceBuffer {
            buffer: tensor.into_buffer(),
            mapping: Arc::new((C::to_value(), E::to_value())),
            bounds: Bounds::default(),
            whole: None,
        };
        Self::mapped(buffer, shape, Dtype::of::<D>()?)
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
            .checked_mul(buffer.shards())
            .ok_or_else(|| Error::InvalidInput("tensor size overflows".into()))?;
        Self::checked(buffer, size, shape, dtype)
    }

    /// Resolves once the launches and transfers submitted before this call that write the tensor
    /// ended, without copying it.
    pub fn ready(&self) -> impl Future<Output = Result<(), Error>> + Send + use<> {
        let ready = self.buffer().ready();
        async move { Ok(ready.await?) }
    }

    /// Prepares a copy of the first chip's elements to page-locked host memory.
    pub fn to_host<'a>(&'a self, device: &'a mut Device) -> Prepared<ToHost<'a>> {
        ToHost::new(self, device)
    }

    /// Refuses the tensor unless it has the `shape` and `dtype` of the values a copy moves.
    fn check_alike(&self, shape: &[usize], dtype: Dtype) -> Result<(), prelude::Error> {
        if self.shape != shape || self.dtype != dtype {
            return Err(prelude::Error::Invalid(
                "the host and device tensors differ in shape or dtype",
            ));
        }
        Ok(())
    }
}

/// The tensor's memory, without a copy unless another owner shares it.
impl From<Tensor<host::Dram>> for HostBuffer {
    fn from(tensor: Tensor<host::Dram>) -> Self {
        Arc::unwrap_or_clone(tensor.buffer)
    }
}

/// Another owner of `buffer`'s whole storage.
pub(crate) fn share(buffer: &HbmBuffer) -> HbmBuffer {
    buffer
        .alias(..)
        .unwrap_or_else(|_| unreachable!("a buffer aliases itself"))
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
    use furiosa_opt_std::prelude::{self, HbmBuffer, Ident, Mapping, Topology};
    use std::sync::Arc;

    /// A tensor of any memory is refused unless its bytes are exactly its shape's elements, counted
    /// on each chip in HBM; a shape whose byte count overflows is refused too.
    #[test]
    fn refuses_bytes_that_do_not_fill_the_shape() -> Result<(), Error> {
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let build = |bytes: usize, shape: &[usize], dtype: Dtype| {
            let hbm = HbmBuffer::alloc(&device, 64).and_then(|buffer| buffer.alias(..bytes))?;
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
        let mut held = prelude::HostBuffer::zero(4 * stored.bytes().len())?;
        to_host(&mut device, [(&placed, held.slice_mut(..)?)])?.await?;
        assert_eq!(*held, stored.bytes().repeat(4));
        assert_eq!(placed.to_host(&mut device).await?.bytes()?, stored.bytes());

        let scalar = Tensor::<device::Dram>::empty(&device, vec![], Dtype::I32)?;
        assert_eq!(scalar.mapping(), (&chips, &Mapping::identity()));
        Ok(())
    }

    /// Copies from the host, slices and joins on the device keep the range of I32 values known;
    /// values of unknown range are read back.
    #[tokio::test]
    async fn finds_values_outside_a_range() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let bytes = |values: &[i32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        let stored = Tensor::<host::Storage>::from_bytes(bytes(&[3, 9]), vec![2], Dtype::I32)?;
        let placed = stored.to_device(&mut device).await?;
        assert_eq!(placed.slice(1..2)?.clone().known_end(), Some(10));
        assert_eq!(placed.outside(&mut device, 10)?, None);
        assert_eq!(placed.outside(&mut device, 9)?, Some(9));

        let joined = Tensor::<device::Dram>::empty(&device, vec![3], Dtype::I32)?;
        let mut rows = [joined.slice(0..2)?, joined.slice(2..3)?];
        copy(&mut device, [(&placed, &mut rows[0])])?.await?;
        assert_eq!(joined.known_end(), None);
        copy(&mut device, [(&placed.slice(0..1)?, &mut rows[1])])?.await?;
        assert_eq!(joined.known_end(), Some(10));

        let raw = Tensor::<host::Dram>::from_bytes(&bytes(&[1, -5]), vec![8], Dtype::U8)?;
        let mut untyped = Tensor::<device::Dram>::empty(&device, vec![8], Dtype::U8)?;
        to_device(&mut device, [(&raw, &mut untyped)])?.await?;
        copy(&mut device, [(&untyped, &mut rows[0])])?.await?;
        assert_eq!(joined.known_end(), None);
        assert_eq!(rows[1].known_end(), Some(10));
        assert_eq!(joined.outside(&mut device, 10)?, Some(-5));
        stored.to_device(&mut device).output(&mut rows[0]).await?;
        assert_eq!(joined.outside(&mut device, 10)?, None);
        Ok(())
    }

    /// Host values serve as a checkpoint's without a copy.
    #[test]
    fn stores_host_values_without_a_copy() -> Result<(), Error> {
        let host = Tensor::<host::Dram>::from_bytes(&[1, 2, 3, 4], vec![2], Dtype::Bf16)?;
        let stored = host.to_storage()?;
        assert_eq!(stored.bytes().as_ptr(), host.bytes()?.as_ptr());
        assert_eq!(
            (stored.shape(), stored.dtype()),
            (host.shape(), host.dtype())
        );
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

    /// Slices that follow each other join into the memory they share; slices of two tensors, out of
    /// order or apart do not.
    #[test]
    fn joins_consecutive_slices() -> Result<(), Error> {
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let empty = || Tensor::<device::Dram>::empty(&device, vec![4, 2], Dtype::I32);
        let (whole, other) = (empty()?, empty()?);
        let slice = |rows| whole.slice(rows);
        let joined = Tensor::joined(&[slice(1..2)?, slice(2..4)?])?;
        let first = whole.buffer().addr() + 8;
        assert_eq!((joined.addr(), joined.size()), (first, 24));
        let nested = whole.slice(1..4)?;
        let joined = Tensor::joined(&[nested.slice(0..1)?, nested.slice(1..3)?])?;
        assert_eq!((joined.addr(), joined.size()), (first, 24));
        assert_eq!(Tensor::joined(std::slice::from_ref(&whole))?.size(), 32);
        for apart in [
            vec![],
            vec![slice(2..3)?, slice(1..2)?],
            vec![slice(0..1)?, slice(2..3)?],
            vec![slice(0..4)?, other.clone()],
        ] {
            assert!(matches!(
                Tensor::joined(&apart),
                Err(Error::InvalidInput(_))
            ));
        }
        Ok(())
    }
}
