//! Where values lie: the memories of model weight trees and runtime-typed tensors.
//!
//! - A public memory is a place and its medium: [`host::Storage`], [`host::Dram`] or
//!   [`device::Dram`].
//! - [`Lazy`] weight trees keep validated [`Source`] leaf recipes holding no weight bytes.
//! - [`Staged`] weight trees keep shared, kernel-laid-out host tensors (`Arc<HostTensor<..>>`).
//! - [`Delta`] weight trees keep optional [`Source`] leaves of a partial update checkpoint.
//! - [`Tensor`] gives a runtime [`Dtype`] and shape to a buffer of its memory: a
//!   [`StorageBuffer`], a [`HostBuffer`] or a [`DramBuffer`], each cloned without copying bytes.
//! - A read of a stored tensor goes through a [`TensorView`] of its dtype, shape and bytes.

use std::any::TypeId;
use std::fmt;
use std::io;
use std::ops::{Range, RangeBounds};
use std::sync::Arc;

use furiosa_opt_kernels::ops::index::copy;
use furiosa_opt_kernels::tensor::memory;
use furiosa_opt_std::prelude::{
    self, Device, HbmBuffer, HbmTensor, HostTensor, M, MaterializableScalar, Pair, Scalar, bf16,
    f8e4m3, m,
};
use tokio::task;

use crate::Error;
use crate::model::diffusion::block_on;

type LeafReader<D, C, S> =
    Arc<dyn Fn() -> Result<HostTensor<D, m![{ C }, { S }]>, Error> + Send + Sync>;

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

/// Weight tree memory of [`host::Dram`]: each leaf is a shared, kernel-laid-out host tensor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Staged;

impl memory::Memory for Staged {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> =
        Arc<HostTensor<D, m![{ C }, { S }]>>;
}

/// Weight tree memory of a partial update: each leaf is an optional validated [`Source`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Delta;

impl memory::Memory for Delta {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Option<Source<D, C, S>>;
}

/// The bytes of a stored tensor: a range of a mapped checkpoint file, or of host memory.
#[derive(Clone)]
pub struct StorageBuffer {
    bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    range: Range<usize>,
}

impl StorageBuffer {
    pub fn as_slice(&self) -> &[u8] {
        &(*self.bytes).as_ref()[self.range.clone()]
    }

    pub fn len(&self) -> usize {
        self.range.len()
    }

    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    /// A copy in host memory, which no later change to the mapped file reaches.
    pub fn detach(&self) -> Self {
        let bytes = self.as_slice().to_vec();
        Self {
            range: 0..bytes.len(),
            bytes: Arc::new(bytes),
        }
    }
}

impl fmt::Debug for StorageBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StorageBuffer")
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

/// Bytes in host memory, page-locked where the system provides it, that every clone shares.
#[derive(Clone, Debug)]
pub struct HostBuffer(Arc<prelude::HostBuffer>);

impl HostBuffer {
    pub fn new(inner: prelude::HostBuffer) -> Self {
        Self(Arc::new(inner))
    }

    pub fn from_arc(inner: Arc<prelude::HostBuffer>) -> Self {
        Self(inner)
    }

    /// The bytes, once no transfer uses them.
    ///
    /// # Panics
    ///
    /// Panics if failed device work left the bytes unknown.
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether the memory is page-locked, so transfers use it directly and asynchronously.
    pub fn is_pinned(&self) -> bool {
        self.0.is_pinned()
    }

    /// The runtime's buffer, for a transfer to read.
    pub fn as_std(&self) -> &prelude::HostBuffer {
        &self.0
    }

    pub fn into_arc(self) -> Arc<prelude::HostBuffer> {
        self.0
    }
}

/// Bytes in a device's memory.
pub type DramBuffer = HbmBuffer;

mod sealed {
    pub trait Sealed {}

    impl Sealed for super::host::Storage {}
    impl Sealed for super::host::Dram {}
    impl Sealed for super::device::Dram {}
}

/// A memory a [`Tensor`] lies in, and the buffer that holds its bytes there.
pub trait Memory: sealed::Sealed + 'static {
    type Buffer: fmt::Debug + Send + Sync;
}

impl Memory for host::Storage {
    type Buffer = StorageBuffer;
}

impl Memory for host::Dram {
    type Buffer = HostBuffer;
}

impl Memory for device::Dram {
    type Buffer = DramBuffer;
}

/// A memory whose bytes the host reads without a device.
pub trait HostMemory: Memory<Buffer: Clone> {
    fn bytes(buffer: &Self::Buffer) -> &[u8];
}

impl HostMemory for host::Storage {
    fn bytes(buffer: &StorageBuffer) -> &[u8] {
        buffer.as_slice()
    }
}

impl HostMemory for host::Dram {
    fn bytes(buffer: &HostBuffer) -> &[u8] {
        buffer.as_slice()
    }
}

/// The element type and shape of a tensor, without its values.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct TensorMeta {
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<usize>,
}

/// A runtime-typed tensor in memory `M`: the buffer that holds its values, its shape, and its
/// dtype.
#[derive(Debug)]
pub struct Tensor<M: Memory = device::Dram> {
    buffer: M::Buffer,
    shape: Vec<usize>,
    dtype: Dtype,
}

/// Another owner of the same bytes.
impl<M: HostMemory> Clone for Tensor<M> {
    fn clone(&self) -> Self {
        self.with(self.buffer.clone())
    }
}

/// Another owner of the same device storage.
impl Clone for Tensor<device::Dram> {
    fn clone(&self) -> Self {
        self.with(share(&self.buffer))
    }
}

impl<M: Memory> Tensor<M> {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn buffer(&self) -> &M::Buffer {
        &self.buffer
    }

    pub fn into_buffer(self) -> M::Buffer {
        self.buffer
    }

    /// The tensor `buffer` of `size` bytes holds, refused unless they are exactly `shape` of
    /// `dtype`.
    fn checked(
        buffer: M::Buffer,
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
    fn with(&self, buffer: M::Buffer) -> Self {
        Self {
            buffer,
            shape: self.shape.clone(),
            dtype: self.dtype,
        }
    }
}

impl<M: HostMemory> Tensor<M> {
    /// The tensor's little-endian bytes.
    pub fn bytes(&self) -> &[u8] {
        M::bytes(&self.buffer)
    }

    pub(crate) fn view(&self) -> TensorView<'_> {
        TensorView {
            dtype: self.dtype,
            shape: self.shape.clone(),
            data: self.bytes(),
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

    /// This tensor with its bytes copied into host memory, apart from its checkpoint file.
    pub fn detach(&self) -> Self {
        self.with(self.buffer.detach())
    }

    /// Copies bytes into a page-locked [`HostBuffer`].
    pub fn to_host(&self) -> Result<Tensor<host::Dram>, Error> {
        let host = HostBuffer::new(prelude::HostBuffer::from(self.bytes()));
        Tensor::<host::Dram>::new(host, self.shape.clone(), self.dtype)
    }

    /// Stages bytes into host memory and uploads them into the memory of `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Tensor<device::Dram>, Error> {
        self.to_host()?.to_device(device)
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
    /// The tensor `buffer` holds, refused unless its bytes are exactly `shape` of `dtype`.
    pub fn new(buffer: HostBuffer, shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        let size = buffer.len();
        Self::checked(buffer, size, shape, dtype)
    }

    /// Uploads this host tensor into the memory of `device`, replicating across chips when needed.
    pub fn to_device(&self, device: &mut Device) -> Result<Tensor<device::Dram>, Error> {
        let buffer = self.buffer.as_std();
        let copies;
        let source = match usize::from(device.topology().chips) {
            1 => buffer,
            chips => {
                let slice = buffer.slice(..).map_err(device_error)?;
                let bytes = slice.bytes().map_err(device_error)?;
                copies = prelude::HostBuffer::from(bytes.repeat(chips));
                &copies
            }
        };
        let buffer = block_on(task::unconstrained(async {
            source.to_hbm(&mut device.pdma).await
        }))
        .map_err(device_error)?;
        Tensor::<device::Dram>::new(buffer, self.shape.clone(), self.dtype)
    }
}

impl Tensor<device::Dram> {
    /// The tensor `buffer` holds on each chip, refused unless a chip's bytes are exactly `shape` of
    /// `dtype`.
    pub fn new(buffer: DramBuffer, shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        let size = buffer.size();
        Self::checked(buffer, size, shape, dtype)
    }

    /// Downloads this device tensor's first-chip elements into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Tensor<host::Dram>, Error> {
        let source = &self.buffer;
        let mut host = vec![0u8; source.size()];
        if !host.is_empty() {
            block_on(task::unconstrained(async {
                source
                    .slice(0, ..)?
                    .to_host(&mut device.pdma)
                    .output(&mut host[..])
                    .await
            }))
            .map_err(device_error)?;
        }
        let host = HostBuffer::new(prelude::HostBuffer::from(host));
        Tensor::<host::Dram>::new(host, self.shape.clone(), self.dtype)
    }

    /// One-dimensional I32 values on `device` with `runs`, each the row it starts at and its I32
    /// values, copied over them in turn; this tensor keeps its own values.
    pub async fn splice(&self, device: &mut Device, runs: &[(usize, Self)]) -> Result<Self, Error> {
        let counted = |values: &Self| match (values.dtype, values.shape()) {
            (Dtype::I32, &[count]) if count > 0 => Ok(count),
            (dtype, shape) => Err(Error::InvalidInput(format!(
                "spliced values are non-empty one-dimensional I32, not {dtype} {shape:?}"
            ))),
        };
        let rows = counted(self)?;
        let mut spans: Vec<Range<usize>> = Vec::with_capacity(runs.len());
        for (offset, run) in runs {
            let count = counted(run)?;
            let end = offset
                .checked_add(count)
                .filter(|&end| end <= rows)
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "{count} values spliced at {offset} pass the {rows} values"
                    ))
                })?;
            spans.push(*offset..end);
        }
        if device.topology().chips != 1 {
            return Err(Error::Unsupported {
                name: "splice".into(),
                reason: "values are spliced on one chip".into(),
            });
        }

        let mut buffer = HbmBuffer::alloc(device, self.buffer.size()).map_err(device_error)?;
        copy(device, [(&self.buffer, &mut buffer)])?;
        let word = size_of::<i32>();
        let mut targets = spans
            .iter()
            .map(|span| buffer.alias(span.start * word..span.end * word))
            .collect::<Result<Vec<_>, _>>()
            .map_err(device_error)?;
        let mut pairs = runs.iter().map(|(_, run)| &run.buffer).zip(&mut targets);
        spans.sort_unstable_by_key(|span| span.start);
        if spans.windows(2).any(|pair| pair[1].start < pair[0].end) {
            // One launch orders its copies by length, so overlapping runs take a launch each.
            pairs.try_for_each(|pair| copy(device, [pair]))?;
        } else {
            copy(device, pairs)?;
        }
        Ok(self.with(buffer))
    }
}

/// Refuses `size` bytes that do not hold exactly `shape` elements of `dtype`.
fn check_size(dtype: Dtype, shape: &[usize], size: usize) -> Result<(), Error> {
    let bytes = shape
        .iter()
        .try_fold(dtype.size(), |bytes, &axis| bytes.checked_mul(axis));
    if bytes != Some(size) {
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
    use super::{Dtype, HostBuffer, Tensor, device, device_error, host};
    use crate::Error;
    use crate::model::diffusion::block_on;
    use furiosa_opt_std::prelude::{self, Device, HbmBuffer, Topology};
    use std::io;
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
                Tensor::<host::Dram>::new(
                    HostBuffer::new(prelude::HostBuffer::from(vec![0u8; bytes])),
                    shape.to_vec(),
                    dtype,
                )
                .map(drop),
                Tensor::<device::Dram>::new(hbm, shape.to_vec(), dtype).map(drop),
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

    /// Spliced runs replace the values they cover, a later run over an earlier one, and leave the
    /// source unchanged; values that are not one-dimensional I32 or pass the last are refused.
    #[test]
    fn splices_runs_on_the_device() -> Result<(), Error> {
        let upload = |device: &mut Device, values: &[i32]| {
            let bytes = values.iter().flat_map(|value| value.to_le_bytes());
            Tensor::from_bytes(bytes.collect(), vec![values.len()], Dtype::I32)?.to_device(device)
        };
        let read = |device: &mut Device, values: &Tensor| {
            let host = values.to_host(device)?.into_buffer();
            let words = host.as_slice().as_chunks::<4>().0.iter();
            Ok::<_, Error>(
                words
                    .map(|&word| i32::from_le_bytes(word))
                    .collect::<Vec<_>>(),
            )
        };
        let hold = |device: &Device, shape: &[usize], dtype: Dtype| {
            let bytes = shape.iter().product::<usize>() * dtype.size();
            let buffer = HbmBuffer::alloc(device, 64)
                .and_then(|buffer| buffer.alias(..bytes))
                .map_err(device_error)?;
            Tensor::<device::Dram>::new(buffer, shape.to_vec(), dtype)
        };
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let source = upload(&mut device, &[10, 20, 30, 40, 50, 60])?;
        let long = upload(&mut device, &[91, 92, 93])?;
        let short = upload(&mut device, &[77])?;
        for (runs, expected) in [
            (
                [(2, long.clone()), (0, short.clone())],
                [77, 20, 91, 92, 93, 60],
            ),
            (
                [(2, long.clone()), (3, short.clone())],
                [10, 20, 91, 77, 93, 60],
            ),
        ] {
            let spliced = block_on(source.splice(&mut device, &runs))?;
            assert_eq!(read(&mut device, &spliced)?, expected);
            assert_eq!(read(&mut device, &source)?, [10, 20, 30, 40, 50, 60]);
        }

        let matrix = hold(&device, &[2, 2], Dtype::I32)?;
        let empty = hold(&device, &[0], Dtype::I32)?;
        let floats = hold(&device, &[2], Dtype::F32)?;
        for (target, offset, run) in [
            (&source, 4, &long),
            (&source, usize::MAX, &short),
            (&source, 0, &matrix),
            (&source, 0, &empty),
            (&source, 0, &floats),
            (&matrix, 0, &short),
            (&floats, 0, &short),
        ] {
            let refused = block_on(target.splice(&mut device, &[(offset, run.clone())]));
            assert!(
                matches!(refused, Err(Error::InvalidInput(_))),
                "{refused:?}"
            );
        }
        Ok(())
    }
}
