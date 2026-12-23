//! Storage backends for weight trees, typed device tensors, and scalar storage dtypes.
//!
//! - A tree is generic over its memory `X: Memory`; its leaves are `X::Tensor<D, C, S>` (scalar
//!   `D`, chip mapping `C`, element mapping `S`).
//! - [`Storage`] keeps validated lazy [`Source`] leaf recipes with no materialized weight bytes;
//!   [`Host`] keeps shared, kernel-laid-out host tensors (`Arc<HostTensor<..>>`); [`Hbm`] keeps
//!   every leaf in device memory; `&X` borrows the leaves of a tree in `X`. Kernels run on
//!   `T<&Hbm>`.
//! - A [`Tensor`] carries a runtime [`Dtype`] and shape in one of the three memory tiers
//!   ([`Storage`], [`Host`], or [`Hbm`]).
//! - [`residency`] maps and visits trees over other memory backends. An optional residency
//!   backend can retain prepared host sources alongside device copies that may be evicted and
//!   reloaded. That backend owns the retention and lifecycle policy; [`Memory`] itself supplies
//!   neither and does not change ordinary eager loading.

use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::ops::{Range, RangeBounds};
use std::sync::Arc;

use furiosa_opt_std::prelude::{
    Device, HbmBuffer, HbmTensor, HostBuffer, HostTensor, M, MaterializableScalar, Pair, Scalar, m,
};
pub use safetensors::Dtype;
use safetensors::tensor::TensorView;
use tokio::task;

use crate::load::LoadError;

pub mod residency;

/// Where every leaf of a tree lives.
pub trait Memory {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static>;
}

/// Validated lazy recipe for one leaf tensor, holding no materialized weight bytes.
pub struct Source<D: MaterializableScalar, C: M + 'static, S: M + 'static> {
    read: Arc<dyn Fn() -> Result<HostTensor<D, m![{ C }, { S }]>, LoadError> + Send + Sync>,
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Source<D, C, S> {
    /// Wraps a lazy reader that materializes this leaf's host tensor on demand.
    pub fn new(
        read: impl Fn() -> Result<HostTensor<D, m![{ C }, { S }]>, LoadError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            read: Arc::new(read),
        }
    }

    /// Materializes this leaf's host tensor laid out as `m![{ C }, { S }]`.
    pub fn read(&self) -> Result<HostTensor<D, m![{ C }, { S }]>, LoadError> {
        (self.read)()
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Clone for Source<D, C, S> {
    fn clone(&self) -> Self {
        Self {
            read: Arc::clone(&self.read),
        }
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> fmt::Debug for Source<D, C, S> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Source").finish_non_exhaustive()
    }
}

/// Unloaded checkpoint memory: each leaf is a validated lazy [`Source`] holding no weight bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Storage;

impl Memory for Storage {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Source<D, C, S>;
}

/// Host memory: each leaf is a shared, kernel-laid-out host tensor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Host;

impl Memory for Host {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> =
        Arc<HostTensor<D, m![{ C }, { S }]>>;
}

/// Device memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hbm;

impl Memory for Hbm {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = HbmTensor<D, C, S>;
}

impl<'a, X: Memory> Memory for &'a X {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = &'a X::Tensor<D, C, S>;
}

enum TensorBacking {
    Storage(Option<(Arc<dyn AsRef<[u8]> + Send + Sync>, Range<usize>)>),
    Host(Arc<HostBuffer>),
    Hbm(HbmBuffer),
}

impl fmt::Debug for TensorBacking {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(bytes) => formatter
                .debug_tuple("Storage")
                .field(&bytes.as_ref().map(|(_, range)| range.len()))
                .finish(),
            Self::Host(buffer) => formatter.debug_tuple("Host").field(&buffer.len()).finish(),
            Self::Hbm(buffer) => formatter.debug_tuple("Hbm").field(buffer).finish(),
        }
    }
}

impl Clone for TensorBacking {
    fn clone(&self) -> Self {
        match self {
            Self::Storage(bytes) => Self::Storage(bytes.clone()),
            Self::Host(buffer) => Self::Host(Arc::clone(buffer)),
            Self::Hbm(buffer) => Self::Hbm(
                buffer
                    .alias(..)
                    .unwrap_or_else(|_| unreachable!("a buffer aliases itself")),
            ),
        }
    }
}

/// A runtime-typed tensor in tier `M`: its backing buffer, logical shape, and element dtype.
pub struct Tensor<M = Hbm> {
    backing: TensorBacking,
    shape: Vec<usize>,
    dtype: Dtype,
    _tier: PhantomData<fn() -> M>,
}

impl<M> fmt::Debug for Tensor<M> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Tensor")
            .field("backing", &self.backing)
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .finish()
    }
}

impl<M> Clone for Tensor<M> {
    fn clone(&self) -> Self {
        Self {
            backing: self.backing.clone(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            _tier: PhantomData,
        }
    }
}

impl<M> Tensor<M> {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }
}

impl Tensor<Storage> {
    /// Constructs a stored tensor from raw little-endian `bytes`, refusing a length mismatch.
    pub fn from_bytes(dtype: Dtype, shape: Vec<usize>, bytes: Vec<u8>) -> io::Result<Self> {
        TensorView::new(dtype, shape.clone(), &bytes)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
        let range = 0..bytes.len();
        Ok(Self::from_mapped(dtype, shape, Arc::new(bytes), range))
    }

    /// Little-endian bytes, or `None` for a header-only declared tensor.
    pub fn bytes(&self) -> Option<&[u8]> {
        match &self.backing {
            TensorBacking::Storage(bytes) => bytes
                .as_ref()
                .map(|(bytes, range)| &(**bytes).as_ref()[range.clone()]),
            _ => unreachable!("Tensor<Storage> holds Storage backing"),
        }
    }

    /// Copies bytes into a page-locked [`HostBuffer`], refusing a header-only declared tensor.
    pub fn to_host(&self) -> io::Result<Tensor<Host>> {
        let bytes = self.bytes().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "tensor is declared without values",
            )
        })?;
        let mut host = HostBuffer::zero(bytes.len());
        host.copy_from_slice(bytes);
        Ok(Tensor::<Host>::new(
            Arc::new(host),
            self.shape.clone(),
            self.dtype,
        ))
    }

    /// Stages bytes into host memory and uploads them into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> io::Result<Tensor<Hbm>> {
        self.to_host()?.to_hbm(device)
    }

    pub(crate) fn from_mapped(
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: Arc<dyn AsRef<[u8]> + Send + Sync>,
        range: Range<usize>,
    ) -> Self {
        Self {
            backing: TensorBacking::Storage(Some((bytes, range))),
            shape,
            dtype,
            _tier: PhantomData,
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn declared(dtype: Dtype, shape: Vec<usize>) -> Self {
        Self {
            backing: TensorBacking::Storage(None),
            shape,
            dtype,
            _tier: PhantomData,
        }
    }

    /// The tensor stored as `name`, with its values; a header-only tensor has none to read.
    pub(crate) fn view(&self, name: &str) -> TensorView<'_> {
        let Some(bytes) = self.bytes() else {
            panic!(
                "{name} is declared without values: its checkpoint holds names, dtypes and shapes"
            );
        };
        TensorView::new(self.dtype, self.shape.clone(), bytes).expect("checked when stored")
    }
}

impl Tensor<Host> {
    pub fn new(buffer: Arc<HostBuffer>, shape: Vec<usize>, dtype: Dtype) -> Self {
        Self {
            backing: TensorBacking::Host(buffer),
            shape,
            dtype,
            _tier: PhantomData,
        }
    }

    pub fn buffer(&self) -> &Arc<HostBuffer> {
        match &self.backing {
            TensorBacking::Host(buffer) => buffer,
            _ => unreachable!("Tensor<Host> holds Host backing"),
        }
    }

    pub fn into_buffer(self) -> Arc<HostBuffer> {
        match self.backing {
            TensorBacking::Host(buffer) => buffer,
            _ => unreachable!("Tensor<Host> holds Host backing"),
        }
    }

    /// Uploads this host tensor into HBM of `device`, replicating across chips when needed.
    pub fn to_hbm(&self, device: &mut Device) -> io::Result<Tensor<Hbm>> {
        let buffer = self.buffer();
        let copies;
        let source: &HostBuffer = match usize::from(device.topology().chips) {
            1 => buffer,
            chips => {
                let slice = buffer.slice(..).map_err(io::Error::other)?;
                let bytes = slice.bytes().map_err(io::Error::other)?;
                copies = HostBuffer::from(bytes.repeat(chips));
                &copies
            }
        };
        let buffer = futures_executor::block_on(task::unconstrained(async {
            source.to_hbm(&mut device.pdma).await
        }))
        .map_err(io::Error::other)?;
        Ok(Tensor::<Hbm>::new(buffer, self.shape.clone(), self.dtype))
    }
}

impl Tensor<Hbm> {
    pub fn new(buffer: HbmBuffer, shape: Vec<usize>, dtype: Dtype) -> Self {
        Self {
            backing: TensorBacking::Hbm(buffer),
            shape,
            dtype,
            _tier: PhantomData,
        }
    }

    pub fn buffer(&self) -> &HbmBuffer {
        match &self.backing {
            TensorBacking::Hbm(buffer) => buffer,
            _ => unreachable!("Tensor<Hbm> holds Hbm backing"),
        }
    }

    pub fn into_buffer(self) -> HbmBuffer {
        match self.backing {
            TensorBacking::Hbm(buffer) => buffer,
            _ => unreachable!("Tensor<Hbm> holds Hbm backing"),
        }
    }

    /// Downloads this HBM tensor's first-chip elements into host memory.
    pub fn to_host(&self, device: &mut Device) -> io::Result<Tensor<Host>> {
        let source = self.buffer().alias(..).map_err(io::Error::other)?;
        let mut host = vec![0u8; source.size()];
        if !host.is_empty() {
            futures_executor::block_on(task::unconstrained(async {
                source
                    .slice(0, ..)?
                    .to_host(&mut device.pdma)
                    .output(&mut host[..])
                    .await
            }))
            .map_err(io::Error::other)?;
        }
        Ok(Tensor::<Host>::new(
            Arc::new(HostBuffer::from(host)),
            self.shape.clone(),
            self.dtype,
        ))
    }
}

/// Return the storage dtype for supported device scalar types; refuse unsupported scalars.
pub fn dtype<D: Scalar>() -> io::Result<Dtype> {
    use std::any::TypeId;

    [
        (Dtype::BF16, TypeId::of::<furiosa_opt_std::prelude::bf16>()),
        (Dtype::F16, TypeId::of::<half::f16>()),
        (Dtype::F32, TypeId::of::<f32>()),
        (Dtype::I32, TypeId::of::<i32>()),
        (Dtype::I64, TypeId::of::<i64>()),
        (Dtype::U8, TypeId::of::<u8>()),
        (
            Dtype::F8_E4M3,
            TypeId::of::<furiosa_opt_std::prelude::f8e4m3>(),
        ),
    ]
    .into_iter()
    .find_map(|(dtype, scalar)| (scalar == TypeId::of::<D>()).then_some(dtype))
    .ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "unsupported tensor scalar"))
}

/// `range` of `buffer` as a tensor of its exact size: another owner of the same storage.
pub fn alias<D: Scalar, Chips: M, E: M>(
    buffer: &HbmBuffer,
    range: impl RangeBounds<usize>,
) -> io::Result<HbmTensor<D, Chips, E>> {
    HbmTensor::try_from(buffer.alias(range).map_err(io::Error::other)?).map_err(io::Error::other)
}

/// Split storage into consecutive `bytes`-sized blocks; refuse a partial or unaligned block.
pub fn blocks<T>(buffer: HbmBuffer, bytes: usize) -> io::Result<Vec<T>>
where
    T: TryFrom<HbmBuffer, Error = furiosa_opt_std::Error>,
{
    if bytes == 0
        || !bytes.is_multiple_of(8)
        || !buffer.addr().is_multiple_of(8)
        || !buffer.size().is_multiple_of(bytes)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "storage does not contain complete aligned blocks",
        ));
    }
    let count = buffer.size() / bytes;
    let (blocks, _) = (0..count).try_fold(
        (Vec::with_capacity(count), buffer),
        |(mut blocks, rest), _| {
            let (block, rest) = rest.split_at(bytes).map_err(io::Error::other)?;
            blocks.push(block.try_into().map_err(io::Error::other)?);
            io::Result::Ok((blocks, rest))
        },
    )?;
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::axis::Eight;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::{Broadcast, Symbol, Topology, m};

    /// Storage splits only into whole, nonempty blocks that start 8-byte aligned and span whole
    /// 8-byte words.
    #[test]
    fn refuses_partial_or_unaligned_blocks() -> io::Result<()> {
        let _lease = DEVICE.blocking_lock();
        let device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let buffer = HbmBuffer::alloc(&device, 72).map_err(io::Error::other)?;
        let split = |range: Range<usize>, bytes| {
            let buffer = buffer.alias(range).map_err(io::Error::other)?;
            blocks::<HbmTensor<f32, m![1], m![Eight]>>(buffer, bytes)
        };
        assert_eq!(split(0..64, 32)?.len(), 2);
        for (range, bytes) in [(0..72, 32), (4..36, 32), (0..64, 0), (0..72, 36)] {
            let error = split(range, bytes).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(
                error.to_string(),
                "storage does not contain complete aligned blocks"
            );
        }
        Ok(())
    }
}
