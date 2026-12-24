//! Device storage backends for weight trees and layer-stacked HBM tensors.
//!
//! - A tree is generic over its memory `X: Memory`; its leaves are `X::Tensor<D, C, S>` (scalar
//!   `D`, chip mapping `C`, element mapping `S`).
//! - [`Hbm`] keeps every leaf in device memory; [`Symbolic`] holds host-only non-ZST leaves with
//!   unique field addresses and zero HBM allocation; `&X` borrows the leaves of a tree in `X`;
//!   [`Layered`] stacks `N` layers along [`Depth`] so `Hbm` leaves become [`StackedTensor`]s.

use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::ops::RangeBounds;

use furiosa_opt_std::prelude::{
    AxisName, Broadcast, DeviceSend, HbmBuffer, HbmTensor, Ident, M, MaterializableScalar, Padding,
    PaddingKind, Pair, Resize, Scalar, Symbol, m,
};

/// Where every leaf of a tree lives.
pub trait Memory {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static>;
    type Layered<const N: usize, D: MaterializableScalar, C: M + 'static, S: M + 'static> =
        [Self::Tensor<D, C, S>; N];
}

/// Device memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hbm;

impl Memory for Hbm {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = HbmTensor<D, C, S>;
    type Layered<const N: usize, D: MaterializableScalar, C: M + 'static, S: M + 'static> =
        StackedTensor<D, C, S, N>;
}

/// Host-only symbolic memory whose non-ZST leaves give every tree field a unique address without
/// allocating device storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Symbolic;

impl Memory for Symbolic {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = SymbolicTensor<D, C, S>;
    type Layered<const N: usize, D: MaterializableScalar, C: M + 'static, S: M + 'static> =
        SymbolicStacked<D, C, S, N>;
}

type Marker<D, C, S> = PhantomData<fn() -> (D, C, S)>;

/// Non-ZST symbolic leaf representing an `HbmTensor<D, C, S>` on the host without device storage.
pub struct SymbolicTensor<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
    u8,
    Marker<D, C, S>,
);

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Default for SymbolicTensor<D, C, S> {
    fn default() -> Self {
        Self(0, PhantomData)
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Clone for SymbolicTensor<D, C, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Copy for SymbolicTensor<D, C, S> {}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> PartialEq
    for SymbolicTensor<D, C, S>
{
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Eq for SymbolicTensor<D, C, S> {}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> fmt::Debug
    for SymbolicTensor<D, C, S>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SymbolicTensor")
    }
}

/// Non-ZST symbolic leaf representing a [`StackedTensor<D, C, S, N>`] on the host.
pub struct SymbolicStacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
    u8,
    Marker<D, C, S>,
);

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> Default
    for SymbolicStacked<D, C, S, N>
{
    fn default() -> Self {
        Self(0, PhantomData)
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> Clone
    for SymbolicStacked<D, C, S, N>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> Copy
    for SymbolicStacked<D, C, S, N>
{
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> PartialEq
    for SymbolicStacked<D, C, S, N>
{
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> Eq
    for SymbolicStacked<D, C, S, N>
{
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> fmt::Debug
    for SymbolicStacked<D, C, S, N>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SymbolicStacked")
    }
}

impl<'a, X: Memory> Memory for &'a X {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = &'a X::Tensor<D, C, S>;
    type Layered<const N: usize, D: MaterializableScalar, C: M + 'static, S: M + 'static> =
        &'a X::Layered<N, D, C, S>;
}

/// Outermost axis of a layer-major parameter tensor.
#[derive(Debug, Clone)]
pub struct Depth<const N: usize>;

impl<const N: usize> AxisName for Depth<N> {
    const NAME: Ident = Ident::new("Layers");
    const SIZE: usize = N;
}

/// One contiguous HBM backing holding `N` layers of `HbmTensor<D, C, S>`, layer after layer.
#[derive(DeviceSend)]
pub struct StackedTensor<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> {
    tensor: HbmTensor<D, C, m![{ Symbol<Depth<N>> }, { S }]>,
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> fmt::Debug
    for StackedTensor<D, C, S, N>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StackedTensor")
            .field("tensor", &self.tensor)
            .finish()
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>
    StackedTensor<D, C, S, N>
{
    pub fn new(backing: HbmBuffer) -> Self {
        Self::from_backing(backing)
    }

    pub fn from_backing(backing: HbmBuffer) -> Self {
        Self {
            tensor: HbmTensor::try_from(backing)
                .expect("stacked backing matches layered tensor layout"),
        }
    }

    pub fn backing(&self) -> HbmBuffer {
        // SAFETY: parameters are read-only; the alias retains a handle to the full stacked backing.
        unsafe {
            self.tensor
                .view()
                .alias::<C, m![{ Symbol<Depth<N>> }, { S }]>()
        }
        .into_buffer()
    }

    pub fn into_backing(self) -> HbmBuffer {
        self.tensor.into_buffer()
    }

    pub fn layer(&self, index: usize) -> HbmTensor<D, C, S> {
        // SAFETY: parameters are read-only; the selected outer-axis tile retains one layer's order.
        unsafe {
            self.tensor
                .view()
                .tile::<m![{ Symbol<Depth<N>> }], 1, m![
                    { Symbol<Depth<N>> } = 1 # ({ Symbol<Depth<N>> }),
                    { S }
                ]>(index)
                .alias::<C, S>()
        }
    }
}

/// Layer-stacked memory: each leaf holds `N` layers contiguously in `X`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layered<const N: usize, X = Hbm>(PhantomData<fn() -> X>);

impl<const N: usize, X> Default for Layered<N, X> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<const N: usize, X: Memory> Memory for Layered<N, X> {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = X::Layered<N, D, C, S>;
}

/// Device memory whose layered leaves slice directly to [`HbmTensor`]s (`Hbm` and `&Hbm`).
pub(crate) trait StackedMemory: Memory {
    fn slice<const N: usize, D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        tensor: &Self::Layered<N, D, C, S>,
        index: usize,
    ) -> HbmTensor<D, C, S>;
}

impl StackedMemory for Hbm {
    fn slice<const N: usize, D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        tensor: &StackedTensor<D, C, S, N>,
        index: usize,
    ) -> HbmTensor<D, C, S> {
        tensor.layer(index)
    }
}

impl<X: StackedMemory> StackedMemory for &X {
    fn slice<const N: usize, D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        tensor: &&X::Layered<N, D, C, S>,
        index: usize,
    ) -> HbmTensor<D, C, S> {
        X::slice(*tensor, index)
    }
}

pub(crate) fn alias<D: Scalar, Chips: M, E: M>(
    buffer: &HbmBuffer,
    range: impl RangeBounds<usize>,
) -> io::Result<HbmTensor<D, Chips, E>> {
    HbmTensor::try_from(buffer.alias(range).map_err(io::Error::other)?).map_err(io::Error::other)
}

pub(crate) fn blocks<T>(buffer: HbmBuffer, bytes: usize) -> io::Result<Vec<T>>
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
