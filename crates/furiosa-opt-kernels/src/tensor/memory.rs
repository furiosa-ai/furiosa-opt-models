//! Device storage backends for weight trees and layer-stacked HBM tensors.
//!
//! - A tree is generic over its memory `Space: Memory`; its leaves are
//!   `Space::Tensor<D, Chips, Map>` (scalar `D`, chip mapping `Chips`, element mapping `Map`).
//! - [`Hbm`] keeps every leaf in device memory; `&Space` borrows the leaves of a tree in `Space`;
//!   [`Layered`] stacks `N` layers along [`Depth`] so `Hbm` leaves become [`StackedTensor`]s.

use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::ops::RangeBounds;

use furiosa_opt_std::prelude::{
    AxisName, Broadcast, DeviceSend, HbmBuffer, HbmTensor, Ident, M, MaterializableScalar, Padding,
    PaddingKind, Pair, Resize, Scalar, Symbol, m,
};

/// One FP32 value: a norm's epsilon, an attention scale or a learned gate.
pub type ScalarTensor = HbmTensor<f32, m![1], m![1]>;

/// One signed token, position or segment index per row of `Count`.
pub type Ids<Count> = HbmTensor<i32, m![1], m![Count]>;

/// Where every leaf of a tree lives.
pub trait Memory {
    type Tensor<D: MaterializableScalar, Chips: M + 'static, Map: M + 'static>;
    type Layered<const N: usize, D: MaterializableScalar, Chips: M + 'static, Map: M + 'static> =
        [Self::Tensor<D, Chips, Map>; N];
}

/// Device memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hbm;

impl Memory for Hbm {
    type Tensor<D: MaterializableScalar, Chips: M + 'static, Map: M + 'static> =
        HbmTensor<D, Chips, Map>;
    type Layered<const N: usize, D: MaterializableScalar, Chips: M + 'static, Map: M + 'static> =
        StackedTensor<D, Chips, Map, N>;
}

impl<'a, Space: Memory> Memory for &'a Space {
    type Tensor<D: MaterializableScalar, Chips: M + 'static, Map: M + 'static> =
        &'a Space::Tensor<D, Chips, Map>;
    type Layered<const N: usize, D: MaterializableScalar, Chips: M + 'static, Map: M + 'static> =
        &'a Space::Layered<N, D, Chips, Map>;
}

/// Outermost axis of a layer-major parameter tensor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Depth<const N: usize>;

impl<const N: usize> AxisName for Depth<N> {
    const NAME: Ident = Ident::new("Layers");
    const SIZE: usize = N;
}

/// One contiguous HBM backing holding `N` layers of `HbmTensor<D, Chips, Map>`, layer after layer.
#[derive(DeviceSend)]
pub struct StackedTensor<
    D: MaterializableScalar,
    Chips: M + 'static,
    Map: M + 'static,
    const N: usize,
> {
    tensor: HbmTensor<D, Chips, m![{ Symbol<Depth<N>> }, { Map }]>,
}

impl<D: MaterializableScalar, Chips: M + 'static, Map: M + 'static, const N: usize> fmt::Debug
    for StackedTensor<D, Chips, Map, N>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StackedTensor")
            .field("tensor", &self.tensor)
            .finish()
    }
}

impl<D: MaterializableScalar, Chips: M + 'static, Map: M + 'static, const N: usize>
    StackedTensor<D, Chips, Map, N>
{
    pub fn backing(&self) -> HbmBuffer {
        // SAFETY: parameters are read-only; the alias retains a handle to the full stacked backing.
        unsafe {
            self.tensor
                .view()
                .alias::<Chips, m![{ Symbol<Depth<N>> }, { Map }]>()
        }
        .into_buffer()
    }

    pub fn layer(&self, index: usize) -> HbmTensor<D, Chips, Map> {
        // SAFETY: parameters are read-only; the selected outer-axis tile retains one layer's order.
        unsafe {
            self.tensor
                .view()
                .tile::<m![{ Symbol<Depth<N>> }], 1, m![
                    { Symbol<Depth<N>> } = 1 # ({ Symbol<Depth<N>> }),
                    { Map }
                ]>(index)
                .alias::<Chips, Map>()
        }
    }
}

impl<D: MaterializableScalar, Chips: M + 'static, Map: M + 'static, const N: usize>
    TryFrom<HbmBuffer> for StackedTensor<D, Chips, Map, N>
{
    type Error = furiosa_opt_std::Error;

    fn try_from(backing: HbmBuffer) -> Result<Self, Self::Error> {
        Ok(Self {
            tensor: HbmTensor::try_from(backing)?,
        })
    }
}

/// Layer-stacked memory: each leaf holds `N` layers contiguously in `Space`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layered<const N: usize, Space = Hbm>(PhantomData<fn() -> Space>);

impl<const N: usize, Space> Default for Layered<N, Space> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<const N: usize, Space: Memory> Memory for Layered<N, Space> {
    type Tensor<D: MaterializableScalar, Chips: M + 'static, Map: M + 'static> =
        Space::Layered<N, D, Chips, Map>;
}

/// Device memory whose layered leaves slice directly to [`HbmTensor`]s (`Hbm` and `&Hbm`).
pub(crate) trait StackedMemory: Memory {
    fn slice<const N: usize, D: MaterializableScalar, Chips: M + 'static, Map: M + 'static>(
        tensor: &Self::Layered<N, D, Chips, Map>,
        index: usize,
    ) -> HbmTensor<D, Chips, Map>;
}

impl StackedMemory for Hbm {
    fn slice<const N: usize, D: MaterializableScalar, Chips: M + 'static, Map: M + 'static>(
        tensor: &StackedTensor<D, Chips, Map, N>,
        index: usize,
    ) -> HbmTensor<D, Chips, Map> {
        tensor.layer(index)
    }
}

impl<Space: StackedMemory> StackedMemory for &Space {
    fn slice<const N: usize, D: MaterializableScalar, Chips: M + 'static, Map: M + 'static>(
        tensor: &&Space::Layered<N, D, Chips, Map>,
        index: usize,
    ) -> HbmTensor<D, Chips, Map> {
        Space::slice(*tensor, index)
    }
}

pub(crate) fn alias<D: Scalar, Chips: M, E: M>(
    buffer: &HbmBuffer,
    range: impl RangeBounds<usize>,
) -> io::Result<HbmTensor<D, Chips, E>> {
    HbmTensor::try_from(buffer.alias(range).map_err(io::Error::other)?).map_err(io::Error::other)
}

pub(crate) fn blocks<T>(buffer: HbmBuffer, bytes: usize) -> Result<Vec<T>, crate::Error>
where
    T: TryFrom<HbmBuffer, Error = furiosa_opt_std::Error>,
{
    if bytes == 0
        || !bytes.is_multiple_of(8)
        || !buffer.addr().is_multiple_of(8)
        || !buffer.size().is_multiple_of(bytes)
    {
        return Err(crate::Error::invalid(
            "storage does not contain complete aligned blocks",
        ));
    }
    let count = buffer.size() / bytes;
    let (blocks, _) = (0..count).try_fold(
        (Vec::with_capacity(count), buffer),
        |(mut blocks, rest), _| {
            let (block, rest) = rest.split_at(bytes)?;
            blocks.push(T::try_from(block)?);
            Ok::<_, crate::Error>((blocks, rest))
        },
    )?;
    Ok(blocks)
}
