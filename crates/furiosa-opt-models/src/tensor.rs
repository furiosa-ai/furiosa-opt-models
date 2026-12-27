//! Host and storage memory markers for model weight trees and runtime-typed tensors.
//!
//! - [`Lazy`] weight trees keep validated [`Source`] leaf recipes holding no weight bytes.
//! - [`Staged`] weight trees keep shared, kernel-laid-out host tensors (`Arc<HostTensor<..>>`).
//! - [`Delta`] weight trees keep optional [`Source`] leaves of a partial update checkpoint.
//! - [`Tensor`] gives a runtime [`Dtype`] and shape to the buffer it owns: [`StorageBytes`], a
//!   shared [`HostBuffer`], or an [`HbmBuffer`].
//! - A read of a stored tensor goes through a [`TensorView`] of its dtype, shape and bytes.

use std::any::TypeId;
use std::fmt;
use std::io;
use std::ops::{Range, RangeBounds};
use std::sync::Arc;

pub use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::{
    Device, HbmBuffer, HbmTensor, HostBuffer, HostTensor, M, MaterializableScalar, Pair, Scalar,
    bf16, f8e4m3, m,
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

/// Checkpoint storage: a model or adapter whose values still lie in its checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Storage;

/// Host memory: a model or adapter whose values are staged for upload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Host;

/// Weight tree memory of [`Storage`]: each leaf is a validated [`Source`] holding no weight bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Lazy;

impl Memory for Lazy {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Source<D, C, S>;
}

/// Weight tree memory of [`Host`]: each leaf is a shared, kernel-laid-out host tensor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Staged;

impl Memory for Staged {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> =
        Arc<HostTensor<D, m![{ C }, { S }]>>;
}

/// Weight tree memory of a partial update: each leaf is an optional validated [`Source`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Delta;

impl Memory for Delta {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Option<Source<D, C, S>>;
}

/// The bytes of a stored tensor: a range of a mapped checkpoint file, or of host memory.
#[derive(Clone)]
pub struct StorageBytes {
    bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
    range: Range<usize>,
}

impl StorageBytes {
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

impl fmt::Debug for StorageBytes {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StorageBytes")
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

/// The element type and shape of a tensor, without its values.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorMeta {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

/// A runtime-typed tensor: the buffer `B` that holds its values, its shape, and its dtype.
#[derive(Debug)]
pub struct Tensor<B = HbmBuffer> {
    buffer: B,
    shape: Vec<usize>,
    dtype: Dtype,
}

impl Clone for Tensor<StorageBytes> {
    fn clone(&self) -> Self {
        self.with(self.buffer.clone())
    }
}

impl Clone for Tensor<Arc<HostBuffer>> {
    fn clone(&self) -> Self {
        self.with(Arc::clone(&self.buffer))
    }
}

/// Another owner of the same device storage.
impl Clone for Tensor<HbmBuffer> {
    fn clone(&self) -> Self {
        self.with(share(&self.buffer))
    }
}

impl<B> Tensor<B> {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn meta(&self) -> TensorMeta {
        TensorMeta {
            dtype: self.dtype,
            shape: self.shape.clone(),
        }
    }

    pub fn buffer(&self) -> &B {
        &self.buffer
    }

    pub fn into_buffer(self) -> B {
        self.buffer
    }

    /// `buffer`, which holds the same number of bytes, under this tensor's shape and dtype.
    fn with(&self, buffer: B) -> Self {
        Self {
            buffer,
            shape: self.shape.clone(),
            dtype: self.dtype,
        }
    }
}

impl Tensor<StorageBytes> {
    /// Constructs a stored tensor from raw little-endian `bytes`, refusing a length mismatch.
    pub fn from_bytes(dtype: Dtype, shape: Vec<usize>, bytes: Vec<u8>) -> Result<Self, Error> {
        check_size(dtype, &shape, bytes.len())?;
        let range = 0..bytes.len();
        Ok(Self::from_mapped(dtype, shape, Arc::new(bytes), range))
    }

    /// The tensor's little-endian bytes.
    pub fn bytes(&self) -> &[u8] {
        self.buffer.as_slice()
    }

    /// This tensor with its bytes copied into host memory, apart from its checkpoint file.
    pub fn detach(&self) -> Self {
        self.with(self.buffer.detach())
    }

    /// Copies bytes into a page-locked [`HostBuffer`].
    pub fn to_host(&self) -> Result<Tensor<Arc<HostBuffer>>, Error> {
        let host = HostBuffer::from(self.bytes());
        Tensor::<Arc<HostBuffer>>::new(Arc::new(host), self.shape.clone(), self.dtype)
    }

    /// Stages bytes into host memory and uploads them into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Tensor<HbmBuffer>, Error> {
        self.to_host()?.to_hbm(device)
    }

    pub(crate) fn from_mapped(
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
        range: Range<usize>,
    ) -> Self {
        Self {
            buffer: StorageBytes { bytes, range },
            shape,
            dtype,
        }
    }

    pub(crate) fn view(&self) -> TensorView<'_> {
        TensorView {
            dtype: self.dtype,
            shape: self.shape.clone(),
            data: self.bytes(),
        }
    }
}

impl Tensor<Arc<HostBuffer>> {
    /// The tensor `buffer` holds, refused unless its bytes are exactly `shape` of `dtype`.
    pub fn new(buffer: Arc<HostBuffer>, shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        check_size(dtype, &shape, buffer.len())?;
        Ok(Self {
            buffer,
            shape,
            dtype,
        })
    }

    /// Uploads this host tensor into HBM of `device`, replicating across chips when needed.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Tensor<HbmBuffer>, Error> {
        let buffer = &self.buffer;
        let copies;
        let source: &HostBuffer = match usize::from(device.topology().chips) {
            1 => buffer,
            chips => {
                let slice = buffer.slice(..).map_err(device_error)?;
                let bytes = slice.bytes().map_err(device_error)?;
                copies = HostBuffer::from(bytes.repeat(chips));
                &copies
            }
        };
        let buffer = block_on(task::unconstrained(async {
            source.to_hbm(&mut device.pdma).await
        }))
        .map_err(device_error)?;
        Tensor::<HbmBuffer>::new(buffer, self.shape.clone(), self.dtype)
    }
}

impl Tensor<HbmBuffer> {
    /// The tensor `buffer` holds on each chip, refused unless a chip's bytes are exactly `shape` of
    /// `dtype`.
    pub fn new(buffer: HbmBuffer, shape: Vec<usize>, dtype: Dtype) -> Result<Self, Error> {
        check_size(dtype, &shape, buffer.size())?;
        Ok(Self {
            buffer,
            shape,
            dtype,
        })
    }

    /// Downloads this HBM tensor's first-chip elements into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Tensor<Arc<HostBuffer>>, Error> {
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
        Tensor::<Arc<HostBuffer>>::new(
            Arc::new(HostBuffer::from(host)),
            self.shape.clone(),
            self.dtype,
        )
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
    use super::{Dtype, StorageBytes, Tensor};
    use crate::Error;
    use furiosa_opt_std::prelude::{HbmBuffer, HostBuffer, Topology};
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
                Tensor::<StorageBytes>::from_bytes(dtype, shape.to_vec(), vec![0u8; bytes])
                    .map(drop),
                Tensor::<Arc<HostBuffer>>::new(
                    Arc::new(HostBuffer::from(vec![0u8; bytes])),
                    shape.to_vec(),
                    dtype,
                )
                .map(drop),
                Tensor::<HbmBuffer>::new(hbm, shape.to_vec(), dtype).map(drop),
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
}
