//! Q/K head RMSNorm + RoPE kernels (batched across 64-row blocks and hoisted single-block).

use furiosa_opt_std::prelude::*;

use crate::models::decoder::attention::Head;
use crate::ops::normalization::{Lanes, Root, Scale, Squares};
use crate::tensor::parallel::Chip;

use super::{ASR_EPSILON, AttnCluster, HalfHead, HeadNormDmView, TwoHalves};

macro_rules! head_rms_norm_dm {
    ($device:expr, $x_dm:expr, $w_dm:expr, $rows:ty, [$($pre:tt)*]) => {{
        let mean: DmTensor<f32, Chip, AttnCluster, _, m![$($pre)* 1 # 8]> = Squares::<
            Lanes<
                m![$($pre)* Head / 8],
                m![Head % 8],
                m![$($pre)* Head / 4],
                m![Head % 4],
                m![$($pre)* Head / 16],
                m![Head % 16],
            >,
            Head,
            $rows,
            m![1],
            ASR_EPSILON,
        >::of(&mut $device.main, $x_dm.view())
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
        let inv_rms_vrf: VrfTensor<f32, Chip, AttnCluster, _, m![$($pre)* 1 # 8]> =
            Root::<$rows, m![1 # 8]>::of(&mut $device.sub, mean.view(), |sq| sq).to_vrf();
        let w_vrf: VrfTensor<f32, Chip, AttnCluster, _, m![Head]> = $device
            .sub
            .begin($w_dm.clone())
            .fetch::<m![Head / 16], m![Head % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Head / 8], m![Head % 8]>()
            .to_vrf();
        let xn_dm: DmTensor<bf16, Chip, AttnCluster, _, m![$($pre)* Head]> = Scale::<
            Lanes<
                m![$($pre)* Head / 8],
                m![Head % 8],
                m![$($pre)* Head / 4],
                m![Head % 4],
                m![$($pre)* Head / 16],
                m![Head % 16],
            >,
        >::of(
            &mut $device.main,
            $x_dm.view(),
            &inv_rms_vrf,
            &w_vrf,
        )
        .commit();
        drop(inv_rms_vrf);
        drop(w_vrf);
        xn_dm
    }};
}

macro_rules! rope_half_mul_sin {
    ($device:expr, $xn_halves:expr, $sin_vrf:expr, $half:literal, [$($pre:tt)*]) => {
        $device
            .main
            .begin(
                $xn_halves
                    .view()
                    .tile::<m![TwoHalves], 1, m![$($pre)* TwoHalves = 1 # 2, HalfHead]>($half),
            )
            .fetch::<m![$($pre)* HalfHead / 8], m![HalfHead % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![$($pre)* HalfHead / 8], m![HalfHead % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($pre)* HalfHead / 4], m![HalfHead % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $sin_vrf)
            .vector_widen_concat::<m![$($pre)* HalfHead / 8], m![HalfHead % 8]>()
            .vector_final()
            .commit_trim::<m![HalfHead % 8]>()
            .commit()
    };
}

macro_rules! rope_rotate_half_into {
    ($device:expr, $xn_halves:expr, $cos_vrf:expr, $sin_term_vrf:expr, $op:expr, $half:literal, $out_dm:expr, [$($pre:tt)*]) => {
        $device
            .main
            .begin(
                $xn_halves
                    .view()
                    .tile::<m![TwoHalves], 1, m![$($pre)* TwoHalves = 1 # 2, HalfHead]>($half),
            )
            .fetch::<m![$($pre)* HalfHead / 8], m![HalfHead % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![$($pre)* HalfHead / 8], m![HalfHead % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($pre)* HalfHead / 4], m![HalfHead % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), $cos_vrf)
            .vector_fp_binary($op, $sin_term_vrf)
            .vector_widen_concat::<m![$($pre)* HalfHead / 8], m![HalfHead % 8]>()
            .vector_final()
            .cast::<bf16, m![HalfHead % 8 # 16]>()
            .commit_trim::<m![HalfHead % 8]>()
            .commit_view(
                $out_dm
                    .view_mut()
                    .tile::<m![TwoHalves], 1, m![$($pre)* TwoHalves = 1 #{!} 2, HalfHead]>($half),
            );
    };
}

pub(crate) fn load_rope_vrf_8pe<S: M>(
    device: &mut Device,
    rope_dm: &DmTensor<bf16, Chip, AttnCluster, S, m![HalfHead]>,
) -> VrfTensor<f32, Chip, AttnCluster, S, m![HalfHead]> {
    load_rope_vrf_8pe_view(device, rope_dm.view())
}

pub(crate) fn load_rope_vrf_8pe_view<S: M, E: M>(
    device: &mut Device,
    rope_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, E>,
) -> VrfTensor<f32, Chip, AttnCluster, S, m![HalfHead]> {
    device
        .sub
        .begin(rope_dm)
        .fetch::<m![HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf()
}

/// Batched Q/K head RMSNorm + RoPE over `Blocks` 64-row blocks at once (peak VRF `<= 4 KB`).
pub(crate) fn head_norm_rope_dm_batched<Blocks: M, Outer: M, S: M, CosE: M>(
    device: &mut Device,
    x_dm: DmTensor<bf16, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, Head]>,
    w_dm: &HeadNormDmView<'_, S>,
    cos_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, CosE>,
    sin_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, CosE>,
) -> DmTensor<bf16, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, Head]> {
    let xn_dm = head_rms_norm_dm!(
        device,
        x_dm,
        w_dm,
        m![{ Blocks }, { Outer }],
        [{ Blocks }, { Outer },]
    );
    drop(x_dm);
    // SAFETY: `Head == TwoHalves * HalfHead`.
    let xn_halves: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        S,
        m![{ Blocks }, { Outer }, TwoHalves, HalfHead],
    > = unsafe { xn_dm.reshape() };

    let sin_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Blocks }, HalfHead]> = device
        .sub
        .begin(sin_dm)
        .fetch::<m![{ Blocks }, HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Blocks }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();
    let hi_sin_dm: DmTensor<f32, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, HalfHead]> =
        rope_half_mul_sin!(device, xn_halves, &sin_vrf, 1, [{ Blocks }, { Outer },]);
    let lo_sin_dm: DmTensor<f32, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, HalfHead]> =
        rope_half_mul_sin!(device, xn_halves, &sin_vrf, 0, [{ Blocks }, { Outer },]);
    drop(sin_vrf);

    let cos_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Blocks }, HalfHead]> = device
        .sub
        .begin(cos_dm)
        .fetch::<m![{ Blocks }, HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Blocks }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let mut out_dm: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        S,
        m![{ Blocks }, { Outer }, TwoHalves, HalfHead],
    > = DmTensor::new();

    macro_rules! finish_half {
        ($sin_dm:expr, $op:expr, $half:literal) => {{
            let term_vrf: VrfTensor<
                f32,
                Chip,
                AttnCluster,
                S,
                m![{ Blocks }, { Outer }, HalfHead],
            > = device
                .sub
                .begin($sin_dm.view())
                .fetch::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
                .collect::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
                .to_vrf();
            rope_rotate_half_into!(
                device,
                xn_halves,
                &cos_vrf,
                &term_vrf,
                $op,
                $half,
                out_dm,
                [{ Blocks }, { Outer },]
            );
        }};
    }
    finish_half!(hi_sin_dm, FpBinaryOp::SubF, 0);
    finish_half!(lo_sin_dm, FpBinaryOp::AddF, 1);

    // SAFETY: `TwoHalves * HalfHead == Head`.
    unsafe { out_dm.reshape() }
}

pub(crate) fn head_norm_rope_dm_hoisted<Outer: M, S: M>(
    device: &mut Device,
    x_dm: DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, Head]>,
    w_dm: &HeadNormDmView<'_, S>,
    cos_vrf: &VrfTensor<f32, Chip, AttnCluster, S, m![HalfHead]>,
    sin_vrf: &VrfTensor<f32, Chip, AttnCluster, S, m![HalfHead]>,
) -> DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, Head]> {
    let xn_dm = head_rms_norm_dm!(device, x_dm, w_dm, Outer, [{ Outer },]);
    // SAFETY: `Head == TwoHalves * HalfHead`.
    let xn_halves: DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, TwoHalves, HalfHead]> =
        unsafe { xn_dm.reshape() };

    let hi_sin_dm: DmTensor<f32, Chip, AttnCluster, S, m![{ Outer }, HalfHead]> =
        rope_half_mul_sin!(device, xn_halves, sin_vrf, 1, [{ Outer },]);
    let hi_sin_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Outer }, HalfHead]> = device
        .sub
        .begin(hi_sin_dm.view())
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let lo_sin_dm: DmTensor<f32, Chip, AttnCluster, S, m![{ Outer }, HalfHead]> =
        rope_half_mul_sin!(device, xn_halves, sin_vrf, 0, [{ Outer },]);
    let lo_sin_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Outer }, HalfHead]> = device
        .sub
        .begin(lo_sin_dm.view())
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let mut out_dm: DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, TwoHalves, HalfHead]> =
        DmTensor::new();
    rope_rotate_half_into!(
        device,
        xn_halves,
        cos_vrf,
        &hi_sin_vrf,
        FpBinaryOp::SubF,
        0,
        out_dm,
        [{ Outer },]
    );
    rope_rotate_half_into!(
        device,
        xn_halves,
        cos_vrf,
        &lo_sin_vrf,
        FpBinaryOp::AddF,
        1,
        out_dm,
        [{ Outer },]
    );

    // SAFETY: `TwoHalves * HalfHead == Head`.
    unsafe { out_dm.reshape() }
}
