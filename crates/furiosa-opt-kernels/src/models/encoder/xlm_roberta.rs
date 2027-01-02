//! XLM-RoBERTa encoding with independently callable dense, ColBERT and sparse heads.
use super::{L2Norm, bert};
use crate::Module;
use crate::modules::language;
use crate::modules::linear;
use crate::tensor::{layout::Single, memory::Transfer, prelude::*};
use core::marker::PhantomData;

/// Shared encoder with the requested retrieval heads.
pub type Model<B, W, V> =
    language::Pooler<B, RetrievalHead<Option<Dense>, Option<Tokens<W>>, Option<Sparse<W, V>>>>;

/// Encoder with all three retrieval heads.
pub type Retrieval<V, P, S, W, I, H, const L: usize> =
    language::Pooler<bert::Body<V, P, S, W, I, H, L>, Head<W, V>>;

/// Caller-selected row normalized to a dense retrieval vector.
#[derive(DeviceSend)]
pub struct Dense {
    pub norm: L2Norm,
}

impl<In: Scalar, W: AxisName, N: AxisName, C: AxisName>
    Module<(
        &HbmTensor<In, m![1], m![N, W]>,
        &HbmTensor<i32, m![1], m![C]>,
    )> for Dense
{
    type Output = HbmTensor<f32, m![1], m![C, W]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<In, m![1], m![N, W]>,
            &HbmTensor<i32, m![1], m![C]>,
        ),
    ) -> Self::Output {
        todo!("NPU element conversion, with identity conversion elided")
    }
}

/// Maximum token weight scattered to each vocabulary index.
pub type Sparse<W, V> = language::Pooler<Weights<W>, ScatterMax<V>>;

/// Nonnegative sparse weight for every encoded token.
pub type Weights<W> = language::Readout<Projection<W, Single>, Relu>;

/// Produces dense, token and sparse retrieval outputs, each with its own operand.
#[derive(Clone, DeviceSend)]
pub struct RetrievalHead<Dense, Tokens, Sparse> {
    pub dense: Dense,
    pub tokens: Tokens,
    pub sparse: Sparse,
}

impl<'x, X, C, K, S, Y, Z, O, Dense, Tokens, Sparse> Module<(&X, &'x (C, K, S))>
    for RetrievalHead<Dense, Tokens, Sparse>
where
    Dense: for<'b> Module<(&'b X, &'x C), Output = Y>,
    Tokens: for<'b> Module<(&'b X, &'x K), Output = Z>,
    Sparse: for<'b> Module<(&'b X, &'x S), Output = O>,
{
    type Output = (Y, Z, O);

    fn forward(
        &self,
        device: &mut Device,
        (hidden, operands): (&X, &'x (C, K, S)),
    ) -> Self::Output {
        let dense = self.dense.forward(&mut *device, (hidden, &operands.0));
        let tokens = self.tokens.forward(&mut *device, (hidden, &operands.1));
        let sparse = self.sparse.forward(device, (hidden, &operands.2));
        (dense, tokens, sparse)
    }
}

/// Casts hidden rows to F32 and applies a linear projection.
#[derive(DeviceSend)]
pub struct Projection<W: AxisName, O: AxisName> {
    pub linear: Linear<W, O>,
}

impl<In: Scalar, Rows: AxisName, W: AxisName, O: AxisName>
    Module<&HbmTensor<In, m![1], m![Rows, W]>> for Projection<W, O>
{
    type Output = HbmTensor<f32, m![1], m![Rows, O]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<In, m![1], m![Rows, W]>) -> Self::Output {
        todo!("NPU element conversion, with identity conversion elided")
    }
}

pub type Linear<W, O> =
    linear::Linear<HbmTensor<f32, m![1], m![O, W]>, [HbmTensor<f32, m![1], m![O]>; 1]>;

/// Dense, token and sparse retrieval heads over the same hidden rows.
pub type Head<W, V> = RetrievalHead<Dense, Tokens<W>, Sparse<W, V>>;

/// ColBERT token projections normalized independently per row.
pub type Tokens<W> = language::Pooler<Projection<W, W>, L2Norm>;

/// max(x, 0) on a single-chip tensor or arbitrary DM layout.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Relu;

impl<D: Scalar, S: M, Chips: M + 'static> Module<&HbmTensor<D, Chips, S>> for Relu {
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, Chips, S>) -> Self::Output {
        todo!("NPU rectified linear unit")
    }
}

/// Max-reduce nonnegative weights into zero-initialized output bins.
/// An index of -1 excludes that row; other indices must be in 0..Bins::SIZE.
#[derive(DeviceSend)]
pub struct ScatterMax<Bins>(pub PhantomData<Bins>);

impl<Bins> Clone for ScatterMax<Bins> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Bins> Copy for ScatterMax<Bins> {}

impl<Bins: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<&(
        HbmTensor<f32, Chips, m![Rows, Single]>,
        HbmTensor<i32, Chips, m![Rows]>,
    )> for ScatterMax<Bins>
{
    type Output = HbmTensor<f32, Chips, m![Single, Bins]>;

    fn forward(
        &self,
        _: &mut Device,
        _: &(
            HbmTensor<f32, Chips, m![Rows, Single]>,
            HbmTensor<i32, Chips, m![Rows]>,
        ),
    ) -> Self::Output {
        todo!("NPU max reduction by output-bin index, excluding -1 rows")
    }
}
