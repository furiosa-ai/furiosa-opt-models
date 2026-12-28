//! 4-PE Squeeze-and-Excitation, ASP frame/stat projections, FC head, and gated residual fusion.

use furiosa_opt_std::prelude::*;

use super::super::super::speaker::{Attention, Channels, Embedding, Squeezed};
use super::pool::to_vrf_16;
use super::*;
use crate::tensor::parallel::Chip;

pub(super) fn run_asp_frames<R: AxisName, T: AxisName>(
    device: &mut Device,
    weight: &HbmTensor<
        bf16,
        Chip,
        m![
            Attention / 32,
            Channels / 64,
            Attention % 32,
            Three,
            Channels % 64
        ],
    >,
    const_vec: &Hbm<f32, m![Attention]>,
    aggs: [&Hbm<bf16, m![R, Channels]>; 3],
) -> Hbm<bf16, m![R, Attention]> {
    type RwS<T> = Div<T, 8>;
    type Sl<T> = m![T / ({ RwS<T> }), Attention / 32, Channels / 64];
    type SrcSl<T> = m![T / ({ RwS<T> }), T % 4, Channels / 64];
    type Red<T> = m![T / ({ RwS<T> }), Attention / 32, 1 # 8];

    let (c_vrf, w_trf) = load_bias_and_trf!(
        device, weight, const_vec,
        sl: Sl<T>, red: Red<T>,
        w_dm: m![Attention % 32, Three, Channels % 64],
        w_fetch: m![Attention % 32 / 8, Three, Channels % 64 / 16],
        b_dm: m![Attention % 32], b_lanes: m![Attention % 32 / 8],
        in_ax: Channels, out_ax: Attention
    );
    let agg_tiled: [HbmV<'_, bf16, m![{ Tiles<R, T> }, T, Channels]>; 3] = [
        unsafe { aggs[0].view().reshape() },
        unsafe { aggs[1].view().reshape() },
        unsafe { aggs[2].view().reshape() },
    ];
    let mut out_tiled: Hbm<bf16, m![{ Tiles<R, T> }, T, Attention]> = HbmTensor::new();

    for at in 0..TilesAxis::<R, T>::SIZE {
        let mut col3_src: Dm<bf16, SrcSl<T>, m![Three, T % ({ RwS<T> }) / 4, Channels % 64]> =
            DmTensor::new();
        #[unroll]
        for s in 0..3 {
            tile_rt!(agg_tiled[s], at, R, T, Channels)
                .to_dm_view(
                    &mut device.tdma,
                    col3_src.view_mut().tile::<m![Three], 1, m![Three = 1 #{!} 3, T % ({ RwS<T> }) / 4, Channels % 64]>(s),
                );
        }
        let relu_dm: Dm<f32, Red<T>, m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32]> = broadcast1_body!(
            device, col3_src, w_trf, c_vrf,
            sl: Sl<T>, red: Red<T>, slice1: 4,
            fetch: m![T % ({ RwS<T> }) / 4, Three, Channels % 64 / 16],
            sw: m![T % ({ RwS<T> }) / 4, Three, Channels % 64 / 16, T % 4],
            outer: m![T % ({ RwS<T> }) / 4, Three, Channels % 64 / 16, T % 4, Attention % 32 / 8],
            time: m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32 / 8],
            in_ax: Channels, out_ax: Attention, mode: f32_relu
        );
        drop(col3_src);

        let tanh_dm: Dm<bf16, Red<T>, m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32]> =
            device
                .main
                .begin(relu_dm.view())
                .fetch::<m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32 / 8], m![Attention % 8]>()
                .collect::<m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32 / 8], m![Attention % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32 / 4], m![Attention % 4]>()
                .vector_fp_unary(FpUnaryOp::Tanh)
                .vector_widen_concat::<m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32 / 8], m![Attention % 8]>()
                .vector_final()
                .cast::<bf16, m![Attention % 8 # 16]>()
                .commit_trim::<m![Attention % 8]>()
                .commit();

        tanh_dm.view().to_hbm_view(
            &mut device.tdma,
            tile_rt!(mut out_tiled.view_mut(), at, R, T, Attention),
        );
    }
    unsafe { out_tiled.reshape() }
}

pub(super) fn run_squeeze(
    device: &mut Device,
    weight: &Hbm<bf16, m![Squeezed / 16, Channels / 32, Squeezed % 16, Channels % 32]>,
    bias: &Hbm<f32, m![Squeezed]>,
    mean: &Hbm<bf16, m![Channels]>,
) -> Hbm<bf16, m![Squeezed]> {
    vec_proj!(
        device, weight, bias, mean,
        sl: m![[Squeezed / 16, Channels / 32] # 256], red: m![[Squeezed / 16, 1 # 16] # 256],
        w_dm: m![Squeezed % 16, Channels % 32], x_dm: m![Channels % 32], b_dm: m![Squeezed % 16],
        b_lanes: m![Squeezed % 16 / 8], w_fetch: m![Squeezed % 16 / 8, Channels % 32 / 16],
        in_ax: Channels, out_ax: Squeezed, post: bf16_relu
    )
}

pub(super) fn run_excite(
    device: &mut Device,
    weight: &Hbm<bf16, m![Channels / 16, Squeezed / 32, Channels % 16, Squeezed % 32]>,
    bias: &Hbm<f32, m![Channels]>,
    squeezed: &Hbm<bf16, m![Squeezed]>,
) -> Hbm<f32, m![Channels]> {
    vec_proj!(
        device, weight, bias, squeezed,
        sl: m![[Channels / 16, Squeezed / 32] # 256], red: m![[Channels / 16, 1 # 4] # 256],
        w_dm: m![Channels % 16, Squeezed % 32], x_dm: m![Squeezed % 32], b_dm: m![Channels % 16],
        b_lanes: ChLanes, w_fetch: m![Channels % 16 / 8, Squeezed % 32 / 16],
        in_ax: Squeezed, out_ax: Channels, post: f32_sigmoid
    )
}

pub(super) fn run_asp_stats_const(
    device: &mut Device,
    weight: &HbmTensor<
        bf16,
        Chip,
        m![
            Attention / 16,
            Channels / 32,
            Attention % 16,
            Six,
            Channels % 32
        ],
    >,
    bias: &Hbm<f32, m![Attention]>,
    stats: &Hbm<bf16, m![Six, Channels]>,
) -> Hbm<f32, m![Attention]> {
    vec_proj!(
        device, weight, bias, stats,
        sl: m![[Attention / 16, Channels / 32] # 256], red: m![[Attention / 16, 1 # 16] # 256],
        w_dm: m![Attention % 16, Six, Channels % 32], x_dm: m![Six, Channels % 32], b_dm: m![Attention % 16],
        b_lanes: m![Attention % 16 / 8], w_fetch: m![Attention % 16 / 8, Six, Channels % 32 / 16],
        in_ax: Channels, out_ax: Attention, post: f32_bias
    )
}

pub(super) fn run_fc(
    device: &mut Device,
    weight: &HbmTensor<
        bf16,
        Chip,
        m![
            Embedding / 64,
            Channels / 64,
            Embedding % 64,
            Six,
            Channels % 64
        ],
    >,
    bias: &Hbm<f32, m![Embedding]>,
    pooled: &Hbm<bf16, m![Six, Channels]>,
) -> Hbm<bf16, m![Embedding]> {
    vec_proj!(
        device, weight, bias, pooled,
        sl: m![Embedding / 64, Channels / 64], red: m![Embedding / 64, 1 # 8],
        w_dm: m![Embedding % 64, Six, Channels % 64], x_dm: m![Six, Channels % 64], b_dm: m![Embedding % 64],
        b_lanes: m![Embedding % 64 / 8], w_fetch: m![Embedding % 64 / 8, Six, Channels % 64 / 16],
        in_ax: Channels, out_ax: Embedding, post: bf16_bias
    )
}

// ---------------------------------------------------------------------------
// SE Gate + Residual, Masked Mean, Unweighted & Attentive Statistics Pooling
// ---------------------------------------------------------------------------

/// Fused 256-slice single-tile `bf16(f32(after) * gate + f32(x_in))` with 32-row in-DM VRF chunks.
pub(super) fn run_gate_residual<R: AxisName, T: AxisName, const RW_STAT: usize>(
    device: &mut Device,
    after: &Hbm<bf16, m![R, Channels]>,
    gate: &Hbm<f32, m![Channels]>,
    x_in: &Hbm<bf16, m![R, Channels]>,
) -> Hbm<bf16, m![R, Channels]> {
    const { assert!(RW_STAT == T::SIZE / 8 && RW_STAT.is_multiple_of(32)) }
    type RwS<T> = Div<T, 8>;

    let gate_dm: ChVec<StatSl<T>> = gate.to_dm(&mut device.tdma);
    let gate_vrf = to_vrf_16(device, &gate_dm);
    let after_tiled: HbmV<'_, bf16, m![{ Tiles<R, T> }, T, Channels]> =
        unsafe { after.view().reshape() };
    let xin_tiled: HbmV<'_, bf16, m![{ Tiles<R, T> }, T, Channels]> =
        unsafe { x_in.view().reshape() };
    let mut out_tiled: Hbm<bf16, m![{ Tiles<R, T> }, T, Channels]> = HbmTensor::new();

    for at in 0..TilesAxis::<R, T>::SIZE {
        let a_dm: StatDm<T, bf16> =
            tile_rt!(after_tiled, at, R, T, Channels).to_dm(&mut device.tdma);
        let x_dm: StatDm<T, bf16> = tile_rt!(xin_tiled, at, R, T, Channels).to_dm(&mut device.tdma);
        let mut out_dm: StatDm<T, bf16> = DmTensor::new();

        #[unroll]
        for sub in 0..(RW_STAT / 32) {
            let x_vrf: Vrf<f32, StatSl<T>, m![T % 32, Channels % 16]> = device
                .sub
                .begin(x_dm.view().tile::<m![T % ({ RwS<T> }) / 32], 1, m![
                    T % ({ RwS<T> }) / 32 = 1 # ({ Div<T, 256> }),
                    T % 32,
                    Channels % 16
                ]>(sub))
                .fetch::<m![T % 32, Channels % 16 / 8], Ch8>()
                .fetch_cast::<f32>()
                .collect::<m![T % 32, Channels % 16 / 8], Ch8>()
                .to_vrf();
            device
                .main
                .begin(a_dm.view().tile::<m![T % ({ RwS<T> }) / 32], 1, m![
                    T % ({ RwS<T> }) / 32 = 1 # ({ Div<T, 256> }),
                    T % 32,
                    Channels % 16
                ]>(sub))
                .fetch::<m![T % 32, Channels % 16 / 8], Ch8>()
                .fetch_cast::<f32>()
                .collect::<m![T % 32, Channels % 16 / 8], Ch8>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![T % 32, Channels % 16 / 4], m![Channels % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gate_vrf)
                .vector_fp_binary(FpBinaryOp::AddF, &x_vrf)
                .vector_widen_concat::<m![T % 32, Channels % 16 / 8], Ch8>()
                .vector_final()
                .cast::<bf16, m![Channels % 8 # 16]>()
                .commit_trim::<Ch8>()
                .commit_view(out_dm.view_mut().tile::<m![T % ({ RwS<T> }) / 32], 1, m![
                    T % ({ RwS<T> }) / 32 = 1 #{!} ({ Div<T, 256> }),
                    T % 32,
                    Channels % 16
                ]>(sub));
        }

        out_dm.view().to_hbm_view(
            &mut device.tdma,
            tile_rt!(mut out_tiled.view_mut(), at, R, T, Channels),
        );
    }
    unsafe { out_tiled.reshape() }
}
