//! 4-PE single-cluster `pre_transformer` device kernels (RMSNorm, SplitHalf RoPE, sliding-window
//! causal attention, and fused 8-layer launch).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::parallel::Chip;
use crate::{Module, Op};

use super::super::{
    CausalDense1, CausalDense1Residual, CausalDense1SwiGlu, Frames, Frames32, Frames64, Latent,
    Tap1, Tile32, Tile64,
};
use super::*;

// ---------------------------------------------------------------------------

type Pe4Cluster = m![1];
type Dm<T, S, E> = DmTensor<T, Chip, Pe4Cluster, S, E>;
type Vrf<T, S, E> = VrfTensor<T, Chip, Pe4Cluster, S, E>;
type Trf<T, S, L, E> = TrfTensor<T, Chip, Pe4Cluster, S, L, E>;
type HbmV<'a, T, E> = HbmTensorView<'a, T, Chip, E>;
type RopeSlicesPe4Of<F, Step> = m![[Heads16, F / ({ Symbol<Step> })] # 256];
type AttnSlicesPe4Of<F> = m![[Attention / 64, F / 8] # 256];

#[derive(Default, Clone, Copy, DeviceSend)]
struct HeadRope16Pe4Of<F: AxisName, Step: AxisName>(PhantomData<(F, Step)>);

impl<'x, F: AxisName, Step: AxisName>
    Op<(
        &'x HbmTensor<bf16, Chip, m![F, Heads16, Head64]>,
        &'x HbmTensor<bf16, Chip, m![F, HalfHead32]>,
        &'x HbmTensor<bf16, Chip, m![F, HalfHead32]>,
    )> for HeadRope16Pe4Of<F, Step>
{
    type Output = HbmTensor<bf16, Chip, m![F, Heads16, Head64]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, cos, sin): (
            &'x HbmTensor<bf16, Chip, m![F, Heads16, Head64]>,
            &'x HbmTensor<bf16, Chip, m![F, HalfHead32]>,
            &'x HbmTensor<bf16, Chip, m![F, HalfHead32]>,
        ),
    ) -> Self::Output {
        type Sl<F, Step> = RopeSlicesPe4Of<F, Step>;
        type Rem<F, Step> = m![F % ({ Symbol<Step> })];

        let x_dm: Dm<bf16, Sl<F, Step>, m![{ Rem<F, Step> }, Head64]> = x.to_dm(&mut device.tdma);
        let x_halves: Dm<bf16, Sl<F, Step>, m![{ Rem<F, Step> }, TwoHalves, HalfHead32]> =
            unsafe { x_dm.reshape() };

        let load_trig = |dev: &mut Device, t: &HbmTensor<bf16, Chip, m![F, HalfHead32]>| {
            let dm: Dm<bf16, Sl<F, Step>, m![{ Rem<F, Step> }, HalfHead32]> =
                t.to_dm(&mut dev.tdma);
            dev.sub
                .begin(dm.view())
                .fetch::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .to_vrf::<m![{ Rem<F, Step> }, HalfHead32]>()
        };
        let cos_vrf = load_trig(device, cos);
        let sin_vrf = load_trig(device, sin);

        let mul_sin_vrf = |dev: &mut Device, half: usize| {
            let dm: Dm<f32, Sl<F, Step>, m![{ Rem<F, Step> }, HalfHead32]> =
                dev.main
                    .begin(x_halves.view().tile::<m![TwoHalves], 1, m![{ Rem<F, Step> }, TwoHalves = 1 # 2, HalfHead32]>(half))
                    .fetch::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ Rem<F, Step> }, HalfHead32 / 4], m![HalfHead32 % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sin_vrf)
                    .vector_widen_concat::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
                    .vector_final()
                    .commit_trim::<m![HalfHead32 % 8]>()
                    .commit();
            dev.sub
                .begin(dm.view())
                .fetch::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .collect::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .to_vrf::<m![{ Rem<F, Step> }, HalfHead32]>()
        };
        let hi_sin_vrf = mul_sin_vrf(device, 1);
        let lo_sin_vrf = mul_sin_vrf(device, 0);
        drop(sin_vrf);

        let mut out_dm: Dm<bf16, Sl<F, Step>, m![{ Rem<F, Step> }, TwoHalves, HalfHead32]> =
            DmTensor::new();
        let mut emit_half =
            |half: usize,
             op: FpBinaryOp,
             other: &Vrf<f32, Sl<F, Step>, m![{ Rem<F, Step> }, HalfHead32]>| {
                device
                .main
                .begin(x_halves.view().tile::<m![TwoHalves], 1, m![{ Rem<F, Step> }, TwoHalves = 1 # 2, HalfHead32]>(half))
                .fetch::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ Rem<F, Step> }, HalfHead32 / 4], m![HalfHead32 % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &cos_vrf)
                .vector_fp_binary(op, other)
                .vector_widen_concat::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .vector_final()
                .cast::<bf16, m![HalfHead32 % 8 # 16]>()
                .commit_trim::<m![HalfHead32 % 8]>()
                .commit_view(out_dm.view_mut().tile::<m![TwoHalves], 1, m![{ Rem<F, Step> }, TwoHalves = 1 #{!} 2, HalfHead32]>(half));
            };
        emit_half(0, FpBinaryOp::SubF, &hi_sin_vrf);
        drop(hi_sin_vrf);
        emit_half(1, FpBinaryOp::AddF, &lo_sin_vrf);

        let out_flat: Dm<bf16, Sl<F, Step>, m![{ Rem<F, Step> }, Head64]> =
            unsafe { out_dm.reshape() };
        out_flat.to_hbm(&mut device.tdma)
    }
}

#[derive(Default, Clone, Copy, DeviceSend)]
struct SlidingAttentionPe4Of<F: AxisName, K: AxisName>(PhantomData<(F, K)>);

impl<'x, F: AxisName, K: AxisName>
    Op<(
        &'x HbmTensor<bf16, Chip, m![F, Attention]>,
        &'x HbmTensor<bf16, Chip, m![F, Attention]>,
        &'x HbmTensor<bf16, Chip, m![F, Attention]>,
        &'x HbmTensor<bf16, Chip, m![F, K]>,
    )> for SlidingAttentionPe4Of<F, K>
{
    type Output = HbmTensor<bf16, Chip, m![F, Attention]>;

    fn forward(
        &self,
        device: &mut Device,
        (q, k, v, mask): (
            &'x HbmTensor<bf16, Chip, m![F, Attention]>,
            &'x HbmTensor<bf16, Chip, m![F, Attention]>,
            &'x HbmTensor<bf16, Chip, m![F, Attention]>,
            &'x HbmTensor<bf16, Chip, m![F, K]>,
        ),
    ) -> Self::Output {
        const { assert!(F::SIZE == K::SIZE && F::SIZE.is_multiple_of(16) && F::SIZE <= 128) }
        type Sl<F> = AttnSlicesPe4Of<F>;

        let k_keys: HbmV<'_, bf16, m![K, Attention]> = unsafe { k.view().reshape() };
        let k_dm: Dm<bf16, Sl<F>, m![K, Attention % 64]> = k_keys.to_dm(&mut device.tdma);
        let k_trf: Trf<
            bf16,
            Sl<F>,
            m![K % 8],
            m![K / 8, Attention % 64 / 16, Attention % 16 # 16],
        > = device
            .sub
            .begin(k_dm.view())
            .fetch::<m![K % 8, K / 8, Attention % 64 / 16], m![Attention % 16]>()
            .collect::<m![K % 8, K / 8, Attention % 64 / 16], m![Attention % 16 # 16]>()
            .to_trf();

        let mask_dm: Dm<bf16, Sl<F>, m![F % 8, K]> = mask.to_dm(&mut device.tdma);
        let mask_vrf: Vrf<f32, Sl<F>, m![F % 8, K]> = device
            .sub
            .begin(mask_dm.view())
            .fetch::<m![F % 8, K / 8], m![K % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![F % 8, K / 8], m![K % 8]>()
            .to_vrf();
        let q_dm: Dm<bf16, Sl<F>, m![F % 8, Attention % 64]> = q.to_dm(&mut device.tdma);

        let scores: Dm<f32, Sl<F>, m![F % 8, K]> = device
            .main
            .begin(q_dm.view())
            .fetch::<m![F % 8, K / 8, Attention % 64 / 16], m![Attention % 16]>()
            .collect::<m![F % 8, K / 8, Attention % 64 / 16], m![Attention % 16 # 16]>()
            .contract_outer::<m![F % 8, K / 8, Attention % 64 / 16], m![Attention % 16 # 16], _, _, _>(&k_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![F % 8, K / 8]>()
            .contract_lane::<m![F % 8, K / 8], m![K % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![F % 8, K / 8, K % 8 / 4], m![K % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
            .vector_widen_concat::<m![F % 8, K / 8], m![K % 8]>()
            .vector_final()
            .commit_trim::<m![K % 8]>()
            .commit();

        let row_max_dm: Dm<f32, Sl<F>, m![F % 8, 1 # 8]> = device
            .main
            .begin(scores.view())
            .fetch::<m![F % 8, K / 8], m![K % 8]>()
            .collect::<m![F % 8, K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![F % 8, K / 4], m![K % 4]>()
            .vector_intra_slice_reduce::<K, m![F % 8], m![1 # 4]>(IntraSliceReduceOpF32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let row_max: Vrf<f32, Sl<F>, m![F % 8, 1 # 8]> = device
            .sub
            .begin(row_max_dm.view())
            .fetch::<m![F % 8], m![1 # 8]>()
            .collect::<m![F % 8], m![1 # 8]>()
            .to_vrf();

        let probs: Dm<bf16, Sl<F>, m![F % 8, K]> = device
            .main
            .begin(scores.view())
            .fetch::<m![F % 8, K / 8], m![K % 8]>()
            .collect::<m![F % 8, K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![F % 8, K / 4], m![K % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &row_max)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![F % 8, K / 8], m![K % 8]>()
            .vector_final()
            .cast::<bf16, m![K % 8 # 16]>()
            .commit_trim::<m![K % 8]>()
            .commit();

        let mass_dm: Dm<f32, Sl<F>, m![F % 8, 1 # 8]> = device
            .main
            .begin(probs.view())
            .fetch::<m![F % 8, K / 8], m![K % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![F % 8, K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![F % 8, K / 4], m![K % 4]>()
            .vector_intra_slice_reduce::<K, m![F % 8], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, 1e-6f32)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mass: Vrf<f32, Sl<F>, m![F % 8, 1 # 8]> = device
            .sub
            .begin(mass_dm.view())
            .fetch::<m![F % 8], m![1 # 8]>()
            .collect::<m![F % 8], m![1 # 8]>()
            .to_vrf();
        let probs_trf: Trf<bf16, Sl<F>, m![F % 8], m![K / 16, K % 16]> = device
            .sub
            .begin(probs.view())
            .fetch::<m![F % 8, K / 16], m![K % 16]>()
            .collect::<m![F % 8, K / 16], m![K % 16]>()
            .to_trf();

        let v_keys: HbmV<'_, bf16, m![K, Attention]> = unsafe { v.view().reshape() };
        let v_dm: Dm<bf16, Sl<F>, m![K, Attention % 64]> = v_keys.to_dm(&mut device.tdma);

        let out_f32: Dm<f32, Sl<F>, m![Attention % 64 / 32, F % 8, Attention % 32]> =
            device
                .main
                .begin(v_dm.view())
                .fetch::<m![Attention % 64 / 32, K], m![Attention % 32]>()
                .collect::<m![Attention % 64 / 32, K, Attention % 32 / 16], m![Attention % 16]>()
                .contract_outer::<m![Attention % 64 / 32, K], m![Attention % 32], _, _, _>(&probs_trf)
                .contract_packet::<m![Attention % 32]>()
                .contract_time::<m![Attention % 64 / 32]>()
                .contract_lane::<m![Attention % 64 / 32, F % 8, Attention % 32 / 8], m![Attention % 8]>(LaneMode::Sequential)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Attention % 64 / 32, F % 8, Attention % 32 / 4], m![Attention % 4]>()
                .vector_fp_div(&mass)
                .vector_widen_concat::<m![Attention % 64 / 32, F % 8, Attention % 32 / 8], m![Attention % 8]>()
                .vector_final()
                .commit_trim::<m![Attention % 8]>()
                .commit();

        let out_dm: Dm<bf16, Sl<F>, m![F % 8, Attention % 64]> = device
            .main
            .begin(out_f32.view())
            .fetch::<m![F % 8, Attention % 64 / 32, Attention % 32 / 8], m![Attention % 8]>()
            .collect::<m![F % 8, Attention % 64 / 32, Attention % 32 / 8], m![Attention % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Attention % 8 # 16]>()
            .commit_trim::<m![Attention % 8]>()
            .commit();
        out_dm.to_hbm(&mut device.tdma)
    }
}

/// Generic 4-PE `pre_transformer` launch parameterized by frame/key/step/tile axes.
#[derive(DeviceSend)]
pub struct PreTransformerPe4Launch<'a, F: AxisName, K: AxisName, Step: AxisName, Tile: AxisName> {
    pub weights: &'a PreTransformerWeights,
    pub rope_cos: &'a HbmTensor<bf16, Chip, m![F, HalfHead32]>,
    pub rope_sin: &'a HbmTensor<bf16, Chip, m![F, HalfHead32]>,
    pub mask: &'a HbmTensor<bf16, Chip, m![F, K]>,
    pub marker: PhantomData<(Step, Tile)>,
}

impl<X, F: AxisName, K: AxisName, Step: AxisName, Tile: AxisName> !Op<X>
    for PreTransformerPe4Launch<'_, F, K, Step, Tile>
{
}

impl<'x, F: AxisName, K: AxisName, Step: AxisName, Tile: AxisName, E>
    Module<&'x HbmTensor<bf16, Chip, m![F, Latent]>, E, &mut ()>
    for PreTransformerPe4Launch<'_, F, K, Step, Tile>
{
    type Output = HbmTensor<bf16, Chip, m![F, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![F, Latent]>,
    ) -> Self::Output {
        run_pre_transformer_pe4_of::<F, K, Step, Tile>(
            device,
            self.weights,
            input,
            self.rope_cos,
            self.rope_sin,
            self.mask,
        )
    }
}

pub type PreTransformer32Pe4<'a> =
    PreTransformerPe4Launch<'a, Frames32, KeyFrames32, Step2, Tile32>;
pub type PreTransformer64PackedPe4<'a> =
    PreTransformerPe4Launch<'a, Frames64, KeyFrames64, Step4, Tile64>;
pub type PreTransformerPackedPe4<'a> =
    PreTransformerPe4Launch<'a, Frames, KeyFrames, Step8, Tile64>;

impl<'a> PreTransformer32Pe4<'a> {
    pub fn single(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos_32,
            rope_sin: &weights.rope_sin_32,
            mask: &weights.mask_32,
            marker: PhantomData,
        }
    }
}

impl<'a> PreTransformer64PackedPe4<'a> {
    pub fn single(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos_64,
            rope_sin: &weights.rope_sin_64,
            mask: &weights.mask_64,
            marker: PhantomData,
        }
    }

    pub fn pair_2x32(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos_2x32,
            rope_sin: &weights.rope_sin_2x32,
            mask: &weights.mask_2x32,
            marker: PhantomData,
        }
    }
}

impl<'a> PreTransformerPackedPe4<'a> {
    pub fn single(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos,
            rope_sin: &weights.rope_sin,
            mask: &weights.mask,
            marker: PhantomData,
        }
    }

    pub fn pair_2x64(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos_2x64,
            rope_sin: &weights.rope_sin_2x64,
            mask: &weights.mask_2x64,
            marker: PhantomData,
        }
    }

    pub fn quad_4x32(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos_4x32,
            rope_sin: &weights.rope_sin_4x32,
            mask: &weights.mask_4x32,
            marker: PhantomData,
        }
    }
}

fn rms_norm_pe4<F: AxisName>(
    device: &mut Device,
    norm: &Norm,
    input: &HbmTensor<bf16, Chip, m![F, Narrow]>,
) -> HbmTensor<bf16, Chip, m![F, Narrow]> {
    type RnSlices<F> = m![F # 256];
    const N_F32: f32 = Narrow::SIZE as f32;
    const EPS: f32 = 1e-5_f32;

    let w_dm: Dm<bf16, RnSlices<F>, m![Narrow]> = norm.weight().tensor().to_dm(&mut device.tdma);
    let w_vrf: Vrf<f32, RnSlices<F>, m![Narrow]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Narrow / 8], m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Narrow / 8], m![Narrow % 8]>()
        .to_vrf();
    drop(w_dm);

    let x_dm: Dm<bf16, RnSlices<F>, m![Narrow]> = input.to_dm(&mut device.tdma);
    let ms_dm: Dm<f32, RnSlices<F>, m![1 # 8]> = device
        .main
        .begin(x_dm.view())
        .fetch::<m![Narrow / 8], m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Narrow / 8], m![Narrow % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Narrow / 4], m![Narrow % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Narrow, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(N_F32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let rstd_vrf: Vrf<f32, RnSlices<F>, m![1 # 8]> = device
        .sub
        .begin(ms_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    drop(ms_dm);

    let out_dm: Dm<bf16, RnSlices<F>, m![Narrow]> = device
        .main
        .begin(x_dm.view())
        .fetch::<m![Narrow / 8], m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Narrow / 8], m![Narrow % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Narrow / 4], m![Narrow % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rstd_vrf)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &w_vrf)
        .vector_widen_concat::<m![Narrow / 8], m![Narrow % 8]>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<m![Narrow % 8]>()
        .commit();
    out_dm.to_hbm(&mut device.tdma)
}

fn run_pre_transformer_pe4_of<F: AxisName, K: AxisName, Step: AxisName, Tile: AxisName>(
    device: &mut Device,
    front: &PreTransformerWeights,
    input: &HbmTensor<bf16, Chip, m![F, Latent]>,
    rope_cos: &HbmTensor<bf16, Chip, m![F, HalfHead32]>,
    rope_sin: &HbmTensor<bf16, Chip, m![F, HalfHead32]>,
    mask: &HbmTensor<bf16, Chip, m![F, K]>,
) -> HbmTensor<bf16, Chip, m![F, Latent]> {
    macro_rules! d1 {
        ($i:ty, $o:ty, $c:expr, $x:expr) => {
            Op::forward(
                &CausalDense1::<$i, $o, Tap1, Tile, 1> {
                    conv: $c,
                    tile: PhantomData,
                },
                &mut *device,
                $x,
            )
        };
    }
    macro_rules! d1r {
        ($i:ty, $o:ty, $c:expr, $x:expr, $r:expr) => {
            Op::forward(
                &CausalDense1Residual::<$i, $o, Tap1, Tile, 1> {
                    conv: $c,
                    tile: PhantomData,
                },
                &mut *device,
                ($x, $r),
            )
        };
    }
    let mut x = d1!(Latent, Narrow, &front.input_proj, input);
    #[unroll]
    for idx in 0..LAYERS {
        let layer = &front.layers[idx];
        let normed = rms_norm_pe4::<F>(&mut *device, &layer.input_layernorm, &x);
        let q_h: HbmTensor<bf16, Chip, m![F, Heads16, Head64]> =
            unsafe { d1!(Narrow, Attention, &layer.q, &normed).reshape() };
        let k_h: HbmTensor<bf16, Chip, m![F, Heads16, Head64]> =
            unsafe { d1!(Narrow, Attention, &layer.k, &normed).reshape() };
        let v = d1!(Narrow, Attention, &layer.v, &normed);
        let q: HbmTensor<bf16, Chip, m![F, Attention]> = unsafe {
            Op::forward(
                &HeadRope16Pe4Of::<F, Step>(PhantomData),
                &mut *device,
                (&q_h, rope_cos, rope_sin),
            )
            .reshape()
        };
        let k: HbmTensor<bf16, Chip, m![F, Attention]> = unsafe {
            Op::forward(
                &HeadRope16Pe4Of::<F, Step>(PhantomData),
                &mut *device,
                (&k_h, rope_cos, rope_sin),
            )
            .reshape()
        };
        let attended = Op::forward(
            &SlidingAttentionPe4Of::<F, K>(PhantomData),
            &mut *device,
            (&q, &k, &v, mask),
        );
        let x_mid = d1r!(Attention, Narrow, &layer.o_proj, &attended, &x);
        let normed2 = rms_norm_pe4::<F>(&mut *device, &layer.post_attention_layernorm, &x_mid);
        let gated = Op::forward(
            &CausalDense1SwiGlu::<Narrow, GateUp2048, Inner, Tap1, Tile, 1> {
                conv: &layer.gate_up,
                marker: PhantomData,
            },
            &mut *device,
            &normed2,
        );
        x = d1r!(Inner, Narrow, &layer.down, &gated, &x_mid);
    }
    let normed = rms_norm_pe4::<F>(&mut *device, &front.norm, &x);
    d1!(Narrow, Latent, &front.output_proj, &normed)
}
