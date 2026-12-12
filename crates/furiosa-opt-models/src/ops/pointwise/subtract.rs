//! Elementwise differences, computed in FP32 and rounded once to the source element type.

use super::sum::Windowed;
use super::{Batch, BatchMut, Extent, Flat, Float, Registers, Rows, Segment, Width, Window};
use crate::load::Load;
use crate::ops::vector::Zip;
use crate::schedule::algebra::{Context, Method, Quant, Transfer, is_legal_mapping};
use crate::tensor::memory::residency::Residency;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

axes![DiffTerms = 2];

/// `left - right` in the operands' common layout and precision.
#[derive(Clone, Default, DeviceSend, Load, Residency)]
pub struct Subtract;

impl<D: Float, S: M + 'static, Chips: M> !Op<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)>
    for Subtract
{
}

/// Each difference is narrowed before it reaches HBM or another pointwise operation.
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
    > for Subtract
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
                "Subtract executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Subtract on HBM requires Transfer::Noop or Transfer::Tdma"
            );
        }
        if const { matches!(CONTEXT, Context::Sub) } {
            let mut result = HbmTensor::<D, Chips, m![{ Width<S> }]>::new();
            for index in 0..S::SIZE / Window::<S>::SIZE {
                // SAFETY: flattening preserves contiguous element order in HBM.
                let lhs: Rows<D, S, Chips> =
                    unsafe { left.view().reshape::<Chips, m![{ Width<S> }]>() }
                        .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index)
                        .to_dm(&mut device.tdma);
                let rhs: Rows<D, S, Chips> =
                    unsafe { right.view().reshape::<Chips, m![{ Width<S> }]>() }
                        .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index)
                        .to_dm(&mut device.tdma);
                Self::dm_on(&mut device.sub, (lhs.view(), rhs.view()))
                    .view()
                    .to_hbm_view(
                        &mut device.tdma,
                        result
                            .view_mut()
                            .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>>(index),
                    );
            }
            // SAFETY: inverse of the flattening above.
            unsafe { result.reshape() }
        } else {
            Windowed::<S>::map((left, right), device, self)
        }
    }
}

impl<D: Float, S: M + 'static, Chips: M, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>), PlainEnvArg, &mut ()>
    for Subtract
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
    )> for Subtract
{
}

impl<D: Float, Chips: M, Cluster: M, Slice: M, InSlice: M + 'static>
    !Op<(
        DmTensor<D, Chips, Cluster, Slice, InSlice>,
        DmTensor<D, Chips, Cluster, Slice, InSlice>,
    )> for Subtract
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
    > for Subtract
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
                "Subtract executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "Subtract on DM preserves mapping and requires Transfer::Noop"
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
    > for Subtract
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
    > for Subtract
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
    > for Subtract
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

impl Subtract {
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
                "Subtract DM input must satisfy five-level Mapping bounds"
            );
            assert!(
                InSlice::SIZE > 0 && InSlice::SIZE.is_multiple_of(8),
                "Subtract DM input requires an eight-element-aligned InSlice"
            );
        }
        type Elem<E> = Symbol<Flat<E>>;
        // SAFETY: flattening local elements preserves cluster/slice ownership and wire order.
        let left = unsafe { left.reshape::<Chips, Cluster, Slice, m![{ Elem<InSlice> }]>() };
        let right = unsafe { right.reshape::<Chips, Cluster, Slice, m![{ Elem<InSlice> }]>() };
        let stream = tu
            .begin_interleaved::<DiffTerms, _, _, _, _, _>(left, right)
            .fetch::<m![{ Elem<InSlice> } / 8, DiffTerms], m![{ Elem<InSlice> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Elem<InSlice> } / 8, DiffTerms], m![{ Elem<InSlice> } % 8]>()
            .vector_init()
            .vector_zip::<
                DiffTerms,
                m![{ Elem<InSlice> } / 8],
                m![{ Elem<InSlice> } / 4],
                m![{ Elem<InSlice> } % 4],
            >(FpBinaryOp::SubF)
            .vector_final();
        let output = D::commit_dm::<U, Chips, Cluster, Slice, Flat<InSlice>>(stream);
        // SAFETY: inverse of the local flattening above.
        unsafe { output.reshape() }
    }
}

/// One window of each operand. The BF16 output is materialized before a following operation
/// reads it; a reduction of magnitudes must not sum unrounded FP32 differences.
impl<D: Float, S: M + 'static, Chips: M> Op<&(Rows<D, S, Chips>, Rows<D, S, Chips>)> for Subtract {
    type Output = Rows<D, S, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): &(Rows<D, S, Chips>, Rows<D, S, Chips>),
    ) -> Self::Output {
        let right: Registers<S, Chips> = device
            .sub
            .begin(right.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .to_vrf();
        let difference: Rows<f32, S, Chips> = device
            .main
            .begin(left.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Width<S> } % ({ Segment<S> }) / 4], m![{ Width<S> } % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &right)
            .vector_widen_concat::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ Width<S> } % 8]>()
            .commit();
        D::narrow(device, difference)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::Subtract;
    use crate::Module;
    use crate::schedule::algebra::{Context, Method, Transfer};
    use crate::tensor::axis::{Eight, Single};
    use crate::tensor::parallel::Shard;
    use furiosa_opt_std::{prelude::*, runtime::launch};

    // Preserve the original numerical test geometry: three windows of 224 slices x 512 elements.
    axes![Rows = 64, Features = 5_376, Tail = 520];
    pub(crate) type ReferenceRows = Rows;
    pub(crate) type ReferenceFeatures = Features;
    pub(crate) type Chips = m![{ Symbol<Shard<4>> }];
    pub(crate) type Part<R = Rows, F = Features> = HbmTensor<bf16, Chips, m![R, F]>;
    pub(crate) type Host<R = Rows, F = Features> = HostTensor<bf16, m![{ Symbol<Shard<4>> }, R, F]>;

    /// Seeded BF16 operands include controlled equal and opposite values.
    pub(crate) fn terms(elements: usize) -> (Vec<bf16>, Vec<bf16>) {
        let count = 4 * elements;
        let left = crate::ops::normalization::tests::random(count, 7);
        let step = crate::ops::normalization::tests::random(count, 11);
        let right = left
            .iter()
            .zip(&step)
            .enumerate()
            .map(|(index, (left, step))| match index % 5 {
                0 => *left,
                1 => bf16::from_f32(-left.to_f32()),
                _ => bf16::from_f32(left.to_f32() * 4.0 + step.to_f32() / 8.0),
            })
            .collect();
        let left = left.iter().map(|left| bf16::from_f32(left.to_f32() * 4.0));
        (left.collect(), right)
    }

    /// Extra short cases cover rounding ties and distinct per-chip totals independently of
    /// the original seeded workload.
    pub(crate) fn rounding_terms(elements: usize) -> (Vec<bf16>, Vec<bf16>) {
        (0..4 * elements)
            .map(|index| {
                // Powers of two keep the BF16 ties while making every chip's totals distinct.
                let scale = (1 << (index / elements)) as f32;
                let at = index % elements;
                let left = bf16::from_f32(((at * 37 % 8192) as f32 - 4096.0) / 512.0 * scale);
                let right = match index % 5 {
                    0 => left,
                    1 => bf16::from_f32(-left.to_f32()),
                    // Both signs of 1 + 1/256 round to unit magnitude before abs/sum.
                    2 => {
                        let sign = if index % 10 == 2 { 1.0 } else { -1.0 };
                        return (
                            bf16::from_f32(sign * scale),
                            bf16::from_f32(-sign * scale / 256.0),
                        );
                    }
                    3 => bf16::from_f32(left.to_f32() + scale / 512.0),
                    _ => bf16::from_f32(left.to_f32() * 0.875 - scale / 16.0),
                };
                (left, right)
            })
            .unzip()
    }

    #[device(chip = 4)]
    fn difference<R: AxisName, F: AxisName>(
        device: &mut Device,
        left: &Part<R, F>,
        right: &Part<R, F>,
    ) -> Part<R, F> {
        Module::forward(&Subtract, device, (), &mut (), (left, right))
    }

    /// `Subtract` accepts `Method<{ Context::Main | Sub }>` over arbitrary legal DM and HBM inputs.
    #[test]
    fn subtract_honors_method_main_and_sub() {
        axes![DmSlice = 16, DmElem = 64];
        type Dm = DmTensor<bf16, m![1], m![1 # 2], m![DmSlice # 256], m![DmElem]>;
        let _check: fn(
            &mut Device,
            &Dm,
            &Dm,
            &Part<Single, Eight>,
            &Part<Single, Eight>,
        ) -> (Dm, Part<Single, Eight>) = |device, dl, dr, hl, hr| {
            let dm_main = Module::forward(
                &Subtract,
                device,
                Method::<{ Context::Main }>,
                &mut (),
                (dl, dr),
            );
            let dm_sub = Module::forward(
                &Subtract,
                device,
                Method::<{ Context::Sub }>,
                &mut (),
                (&dm_main, dr),
            );
            let _ = Module::forward(
                &Subtract,
                device,
                Method::<{ Context::Main }, { Transfer::Tdma }>,
                &mut (),
                (hl, hr),
            );
            let hbm_sub = Module::forward(
                &Subtract,
                device,
                Method::<{ Context::Sub }, { Transfer::Tdma }>,
                &mut (),
                (hl, hr),
            );
            (dm_sub, hbm_sub)
        };
    }

    async fn matches<R: AxisName, F: AxisName>((left, right): (Vec<bf16>, Vec<bf16>)) {
        let mut device = crate::tests::open(difference.topology());
        let expected: Vec<u16> = left
            .iter()
            .zip(&right)
            .map(|(left, right)| bf16::from_f32(left.to_f32() - right.to_f32()).to_bits())
            .collect();
        let left: Part<R, F> = Host::<R, F>::from_vec(left)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let right: Part<R, F> = Host::<R, F>::from_vec(right)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let got = launch(difference, (&mut device, &left, &right))
            .await
            .unwrap()
            .to_host::<m![{ Symbol<Shard<4>> }, R, F]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (index, (got, expected)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                *expected,
                "{} x {} difference at element {index}",
                R::SIZE,
                F::SIZE
            );
        }
    }

    /// Every element on every chip is its FP32 difference rounded to BF16 once, including a
    /// single vector, a short window ending eight elements past 512, and three full windows.
    #[tokio::test(flavor = "current_thread")]
    async fn rounds_each_difference_once() {
        let _lease = crate::tests::DEVICE.lock().await;
        matches::<Rows, Features>(terms(Rows::SIZE * Features::SIZE)).await;
        matches::<Single, Eight>(rounding_terms(Eight::SIZE)).await;
        matches::<Single, Tail>(rounding_terms(Tail::SIZE)).await;
    }
}
