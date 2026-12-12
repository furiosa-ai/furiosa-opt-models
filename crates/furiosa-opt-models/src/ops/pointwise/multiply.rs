//! Elementwise products: of two tensors, of a tensor and a scalar, and of rows and per-row scalars.

use super::{
    Batch, BatchMut, Extent, Flat, Float, Rows, Segment, Slices, SpreadPacket, SpreadTime, Width,
    Window,
};
use crate::load::Load;
use crate::ops::normalization::{Chunk, Spread};
use crate::ops::vector::Zip;
use crate::schedule::algebra::{Context, Method, Quant, Transfer, is_legal_mapping};
use crate::tensor::memory::residency::Residency;
use crate::tensor::{axis::Single, live::Live, scalar};
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;
use std::num::NonZeroUsize;

/// Multiply a single-chip tensor by an FP32 scalar; the kernel requires eight padded cells.
#[derive(DeviceSend, Load)]
pub struct Scale<Factor = HbmTensor<f32, m![1], m![1]>>(pub Factor);

impl<D: Float, S: M + 'static, Chips: M + 'static> Op<&HbmTensor<D, Chips, S>> for Scale {
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, Chips, S>) -> Self::Output {
        todo!("NPU scaling by an unpadded scalar")
    }
}

/// Elementwise product of tensors with identical chip and element mappings.
#[derive(Default, DeviceSend, Load, Residency)]
pub struct Multiply;

impl<D: Float, S: M + 'static, Chips: M> !Op<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)>
    for Multiply
{
}

impl<
    D: Float,
    S: M + 'static,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Multiply
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (left, right): (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Multiply executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Multiply on HBM requires Transfer::Noop or Transfer::Tdma"
            );
        }
        Window::<S>::combine_on::<CONTEXT, _, true, Chips>(device, left, right)
    }
}

impl<D: Float, S: M + 'static, Chips: M, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>), PlainEnvArg, &mut ()>
    for Multiply
{
    type Output = HbmTensor<D, Chips, S>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> HbmTensor<D, Chips, S> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<'x, 'y, D: Float, Chips: M, Cluster: M, Slice: M, InSlice: M + 'static>
    !Op<(
        &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
        &'y DmTensor<D, Chips, Cluster, Slice, InSlice>,
    )> for Multiply
{
}

impl<D: Float, Chips: M, Cluster: M, Slice: M, InSlice: M + 'static>
    !Op<(
        DmTensor<D, Chips, Cluster, Slice, InSlice>,
        DmTensor<D, Chips, Cluster, Slice, InSlice>,
    )> for Multiply
{
}

impl<
    'x,
    'y,
    D: Float,
    Chips: M,
    Cluster: M,
    Slice: M,
    InSlice: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'y DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Multiply
{
    type Output = DmTensor<D, Chips, Cluster, Slice, InSlice>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (lhs, rhs): (
            &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'y DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Multiply executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "Multiply on DM preserves mapping and requires Transfer::Noop"
            );
        }
        if const { matches!(CONTEXT, Context::Sub) } {
            Self::dm_on(&mut device.sub, (lhs.view(), rhs.view()))
        } else {
            Self::dm_on(&mut device.main, (lhs.view(), rhs.view()))
        }
    }
}

impl<
    D: Float,
    Chips: M,
    Cluster: M,
    Slice: M,
    InSlice: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Multiply
{
    type Output = DmTensor<D, Chips, Cluster, Slice, InSlice>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (lhs, rhs): (
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> Self::Output {
        Module::forward(self, device, method, state, (&lhs, &rhs))
    }
}

impl<
    'x,
    'y,
    D: Float,
    Chips: M,
    Cluster: M,
    Slice: M,
    InSlice: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'y DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
        PlainEnvArg,
        &mut (),
    > for Multiply
{
    type Output = DmTensor<D, Chips, Cluster, Slice, InSlice>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'y DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> DmTensor<D, Chips, Cluster, Slice, InSlice> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    D: Float,
    Chips: M,
    Cluster: M,
    Slice: M,
    InSlice: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
        PlainEnvArg,
        &mut (),
    > for Multiply
{
    type Output = DmTensor<D, Chips, Cluster, Slice, InSlice>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> DmTensor<D, Chips, Cluster, Slice, InSlice> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl Multiply {
    pub(crate) fn dm_on<
        const U: Tu,
        D: Float,
        Chips: M,
        Cluster: M,
        Slice: M,
        InSlice: M + 'static,
    >(
        tu: &mut TuContext<U>,
        (left, right): (
            DmTensorView<'_, D, Chips, Cluster, Slice, InSlice>,
            DmTensorView<'_, D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> DmTensor<D, Chips, Cluster, Slice, InSlice> {
        const {
            assert!(
                is_legal_mapping::<DmTensor<D, Chips, Cluster, Slice, InSlice>>(),
                "Multiply DM input must satisfy five-level Mapping bounds"
            );
            assert!(
                InSlice::SIZE > 0 && InSlice::SIZE.is_multiple_of(8),
                "Multiply DM input requires an eight-element-aligned InSlice"
            );
        }
        type Elem<E> = Symbol<Flat<E>>;
        // SAFETY: flattening local elements preserves cluster/slice ownership and wire order.
        let left = unsafe { left.reshape::<Chips, Cluster, Slice, m![{ Elem<InSlice> }]>() };
        let right = unsafe { right.reshape::<Chips, Cluster, Slice, m![{ Elem<InSlice> }]>() };
        let stream = tu
            .begin_interleaved::<Factors, _, _, _, _, _>(left, right)
            .fetch::<m![{ Elem<InSlice> } / 8, Factors], m![{ Elem<InSlice> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Elem<InSlice> } / 8, Factors], m![{ Elem<InSlice> } % 8]>()
            .vector_init()
            .vector_zip::<
                Factors,
                m![{ Elem<InSlice> } / 8],
                m![{ Elem<InSlice> } / 4],
                m![{ Elem<InSlice> } % 4],
            >(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_final();
        let output = D::commit_dm::<U, Chips, Cluster, Slice, Flat<InSlice>>(stream);
        // SAFETY: inverse of the local flattening above.
        unsafe { output.reshape() }
    }
}

/// Multiply the queries of a positioned query/key pair by the step's FP32 scalar; the keys,
/// and so the cache, keep their values.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct QueryScale;

impl<'s, D: Float, S: M + 'static, K, Chips: M + 'static>
    Op<(
        (HbmTensor<D, Chips, S>, K),
        &'s HbmTensor<f32, Chips, m![Single, 1 # 8]>,
    )> for QueryScale
{
    type Output = (HbmTensor<D, Chips, S>, K);

    fn forward(
        &self,
        device: &mut Device,
        ((query, key), factor): (
            (HbmTensor<D, Chips, S>, K),
            &'s HbmTensor<f32, Chips, m![Single, 1 # 8]>,
        ),
    ) -> Self::Output {
        (Scale::rows(device, &query, factor), key)
    }
}

/// The query scale `1 + beta * ln(1 + floor(position / original))` of a token, which grows
/// once per `original` positions past the context the model was trained on.
#[derive(Clone, Copy, Debug)]
pub struct Temperature {
    /// Coefficient of the logarithm.
    pub beta: f32,
    /// Positions per step: the context length before extension.
    pub original: NonZeroUsize,
}

impl Temperature {
    /// The scale at a token's sequence position (not its cache slot), computed in FP32 and
    /// rounded to the BF16 the queries are multiplied by.
    pub fn at(&self, position: usize) -> bf16 {
        let steps = (position as f32 / self.original.get() as f32).floor();
        bf16::from_f32(1.0 + self.beta * (1.0 + steps).ln())
    }
}

/// Multiply each contiguous row by its corresponding scalar.
#[derive(Default, DeviceSend)]
pub struct RowScale;

impl<D: Scalar, Rows: AxisName, Width: AxisName, Chips: M + 'static>
    Op<(
        &HbmTensor<D, Chips, m![Rows, Width]>,
        &HbmTensor<D, Chips, m![Rows]>,
    )> for RowScale
{
    type Output = HbmTensor<D, Chips, m![Rows, Width]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<D, Chips, m![Rows, Width]>,
            &HbmTensor<D, Chips, m![Rows]>,
        ),
    ) -> Self::Output {
        todo!("NPU multiplication by one scalar per row")
    }
}

impl<D: Float, S: M + 'static, Chips: M + 'static> Op<&HbmTensor<D, Chips, S>>
    for Scale<HbmTensor<f32, Chips, m![1 # 8]>>
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Self::rows(device, input, &self.0)
    }
}

/// `input` times the FP32 scalar in the first cell of `factor`, rounded to `D` once.
impl<F: M, Chips: M + 'static> Scale<HbmTensor<f32, Chips, F>> {
    pub(in crate::ops) fn rows<D: Float, S: M + 'static>(
        device: &mut Device,
        input: &HbmTensor<D, Chips, S>,
        factor: &HbmTensor<f32, Chips, F>,
    ) -> HbmTensor<D, Chips, S> {
        let mut result = HbmTensor::<D, Chips, m![{ Width<S> }]>::new();
        for index in 0..S::SIZE / Window::<S>::SIZE {
            let input: Rows<D, S, Chips> =
                unsafe { input.view().reshape::<Chips, m![{ Width<S> }]>() }
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index)
                    .to_dm(&mut device.tdma);
            let scale: DmTensor<f32, Chips, m![1 # 2], Slices<S>, m![1 # 8]> =
                factor.to_dm(&mut device.tdma);
            let scale = scalar::register(device, &scale);
            let output: Rows<f32, S, Chips> = device
            .main
            .begin(input.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Width<S> } % ({ Segment<S> }) / 4], m![{ Width<S> } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale)
            .vector_widen_concat::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ Width<S> } % 8]>()
            .commit();
            D::narrow(device, output).view().to_hbm_view(
                &mut device.tdma,
                result
                    .view_mut()
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>>(index),
            );
        }
        // SAFETY: flattening preserves the contiguous element order.
        unsafe { result.reshape() }
    }
}

// The two factors of a product, read interleaved.
axes![Factors = 2];

/// The FP32 elementwise product of one launch's rows in feature slices, rounded once to BF16, both
/// factors streamed interleaved so no row count fills the registers; it keeps their live rows.
impl<'x, 'y, W: AxisName, R: AxisName, Chips: M + 'static>
    Op<(
        &'x Live<Spread<W, R, Chips>, R>,
        &'y Live<Spread<W, R, Chips>, R>,
    )> for Multiply
{
    type Output = Live<Spread<W, R, Chips>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (
            &'x Live<Spread<W, R, Chips>, R>,
            &'y Live<Spread<W, R, Chips>, R>,
        ),
    ) -> Self::Output {
        type Time<W, R> = m![R, Factors, W % ({ Symbol<Chunk<W>> }) / 8];
        let value = device
            .main
            .begin_interleaved::<Factors, _, _, _, _, _>(left.value().view(), right.value().view())
            .fetch::<Time<W, R>, SpreadPacket<W>>()
            .fetch_cast::<f32>()
            .collect::<Time<W, R>, SpreadPacket<W>>()
            .vector_init()
            .vector_zip::<
                Factors,
                SpreadTime<W, R>,
                m![R, W % ({ Symbol<Chunk<W>> }) / 4],
                m![W % 4],
            >(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_final()
            .cast::<bf16, m![W % 8 # 16]>()
            .commit_trim::<m![W % 8]>()
            .commit();
        left.with(value)
    }
}

#[cfg(test)]
mod tests {
    use super::{Multiply, Temperature};
    use crate::Module;
    use crate::schedule::algebra::{Context, Method, Transfer};
    use furiosa_opt_std::prelude::*;
    use std::num::NonZeroUsize;

    /// The scale steps at multiples of the original context and is BF16 in between.
    #[test]
    fn steps_at_each_original_context() {
        let temperature = Temperature {
            beta: 0.1,
            original: NonZeroUsize::new(16384).unwrap(),
        };
        let scales = [0, 16383, 16384, 32767, 32768].map(|at| temperature.at(at).to_f32());
        assert_eq!(scales, [1.0, 1.0, 1.0703125, 1.0703125, 1.109375]);
    }

    /// `Multiply` honors `Method<{ Context::Main | Sub }>` over arbitrary legal DM and HBM inputs.
    #[test]
    fn multiply_honors_method_main_and_sub() {
        axes![DmSlice = 16, DmElem = 64, HbmElem = 512];
        type Dm = DmTensor<bf16, m![1], m![1 # 2], m![DmSlice # 256], m![DmElem]>;
        type Hbm = HbmTensor<bf16, m![1], m![HbmElem]>;
        let _check: fn(&mut Device, &Dm, &Dm, &Hbm, &Hbm) -> (Dm, Hbm) =
            |device, dl, dr, hl, hr| {
                let dm_main = Module::forward(
                    &Multiply,
                    device,
                    Method::<{ Context::Main }>,
                    &mut (),
                    (dl, dr),
                );
                let dm_sub = Module::forward(
                    &Multiply,
                    device,
                    Method::<{ Context::Sub }>,
                    &mut (),
                    (&dm_main, dr),
                );
                let _ = Module::forward(
                    &Multiply,
                    device,
                    Method::<{ Context::Main }, { Transfer::Tdma }>,
                    &mut (),
                    (hl, hr),
                );
                let hbm_sub = Module::forward(
                    &Multiply,
                    device,
                    Method::<{ Context::Sub }, { Transfer::Tdma }>,
                    &mut (),
                    (hl, hr),
                );
                (dm_sub, hbm_sub)
            };
    }
}
