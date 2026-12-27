//! 4-PE Mimi SplitHalf RoPE and 256-slice single-pass full-sequence causal attention kernels.

use furiosa_opt_std::prelude::*;

use super::super::super::codec::encoder::{HalfHead32, Head64, Heads, Heads8, TwoHalves};
use super::transformer::{
    AK, AQ, AQ8, AQK, AQK4, AQK8, ASl, Chunks64Pe4, ChunksF64, RopeHalf, RopeL4, RopeL8,
    RopeSlices64, RopeTwo,
};
use super::*;

/// 256-slice `Chunk64` SplitHalf RoPE rotating `(q, k)` together per chunk.
pub(super) fn mimi_qk_rope_chunk64<F: AxisName>(
    device: &mut Device,
    q: &Hbm<bf16, m![F, Heads8, Head64]>,
    k: &Hbm<bf16, m![F, Heads8, Head64]>,
    cos: &Hbm<bf16, m![Frames256, HalfHead32]>,
    sin: &Hbm<bf16, m![Frames256, HalfHead32]>,
) -> (
    Hbm<bf16, m![F, Heads8, Head64]>,
    Hbm<bf16, m![F, Heads8, Head64]>,
) {
    let q_chunks: HbmV<'_, bf16, m![{ ChunksF64<F> }, Chunk64, Heads8, Head64]> =
        unsafe { q.view().reshape() };
    let k_chunks: HbmV<'_, bf16, m![{ ChunksF64<F> }, Chunk64, Heads8, Head64]> =
        unsafe { k.view().reshape() };
    let cos_chunks: HbmV<'_, bf16, m![MaxChunks64, Chunk64, HalfHead32]> =
        unsafe { cos.view().reshape() };
    let sin_chunks: HbmV<'_, bf16, m![MaxChunks64, Chunk64, HalfHead32]> =
        unsafe { sin.view().reshape() };
    let mut q_out: Hbm<bf16, m![{ ChunksF64<F> }, Chunk64, Heads8, Head64]> = HbmTensor::new();
    let mut k_out: Hbm<bf16, m![{ ChunksF64<F> }, Chunk64, Heads8, Head64]> = HbmTensor::new();

    let load_trig = |dev: &mut Device,
                     tbl: &HbmV<'_, bf16, m![MaxChunks64, Chunk64, HalfHead32]>,
                     chunk: usize| {
        let dm: Dm<bf16, RopeSlices64, RopeHalf> = tbl
            .tile::<m![MaxChunks64], 1, m![MaxChunks64 = 1 # 4, Chunk64, HalfHead32]>(chunk)
            .to_dm(&mut dev.tdma);
        dev.sub
            .begin(dm.view())
            .fetch::<RopeL8, m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<RopeL8, m![HalfHead32 % 8]>()
            .to_vrf()
    };

    let half_mul_vrf = |dev: &mut Device,
                        x_halves: &Dm<bf16, RopeSlices64, RopeTwo>,
                        half: usize,
                        sin_vrf: &Vrf<f32, RopeSlices64, RopeHalf>| {
        let dm: Dm<f32, RopeSlices64, RopeHalf> = dev
            .main
            .begin(
                x_halves
                    .view()
                    .tile::<m![TwoHalves], 1, m![Chunk64 % 2, TwoHalves = 1 # 2, HalfHead32]>(half),
            )
            .fetch::<RopeL8, m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<RopeL8, m![HalfHead32 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<RopeL4, m![HalfHead32 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), sin_vrf)
            .vector_widen_concat::<RopeL8, m![HalfHead32 % 8]>()
            .vector_final()
            .commit_trim::<m![HalfHead32 % 8]>()
            .commit();
        dev.sub
            .begin(dm.view())
            .fetch::<RopeL8, m![HalfHead32 % 8]>()
            .collect::<RopeL8, m![HalfHead32 % 8]>()
            .to_vrf()
    };

    let rotate_half = |dev: &mut Device,
                       x_halves: &Dm<bf16, RopeSlices64, RopeTwo>,
                       out_dm: &mut Dm<bf16, RopeSlices64, RopeTwo>,
                       half: usize,
                       cos_vrf: &Vrf<f32, RopeSlices64, RopeHalf>,
                       op: FpBinaryOp,
                       cross_vrf: &Vrf<f32, RopeSlices64, RopeHalf>| {
        dev.main
            .begin(
                x_halves
                    .view()
                    .tile::<m![TwoHalves], 1, m![Chunk64 % 2, TwoHalves = 1 # 2, HalfHead32]>(half),
            )
            .fetch::<RopeL8, m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<RopeL8, m![HalfHead32 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<RopeL4, m![HalfHead32 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), cos_vrf)
            .vector_fp_binary(op, cross_vrf)
            .vector_widen_concat::<RopeL8, m![HalfHead32 % 8]>()
            .vector_final()
            .cast::<bf16, m![HalfHead32 % 8 # 16]>()
            .commit_trim::<m![HalfHead32 % 8]>()
            .commit_view(
                out_dm
                    .view_mut()
                    .tile::<m![TwoHalves], 1, m![Chunk64 % 2, TwoHalves = 1 #{!} 2, HalfHead32]>(
                        half,
                    ),
            );
    };

    let rotate_chunk = |dev: &mut Device,
                        in_c: &HbmV<'_, bf16, m![{ ChunksF64<F> }, Chunk64, Heads8, Head64]>,
                        out_c: &mut Hbm<bf16, m![{ ChunksF64<F> }, Chunk64, Heads8, Head64]>,
                        chunk: usize,
                        cos_vrf: &Vrf<f32, RopeSlices64, RopeHalf>,
                        sin_vrf: &Vrf<f32, RopeSlices64, RopeHalf>| {
        let x_dm: Dm<bf16, RopeSlices64, m![Chunk64 % 2, Head64]> = in_c
            .tile::<m![{ ChunksF64<F> }], 1, m![{ ChunksF64<F> } = 1 # ({ ChunksF64<F> }), Chunk64, Heads8, Head64]>(chunk)
            .to_dm(&mut dev.tdma);
        let x_halves: Dm<bf16, RopeSlices64, RopeTwo> = unsafe { x_dm.reshape() };
        let hi_sin = half_mul_vrf(dev, &x_halves, 1, sin_vrf);
        let lo_sin = half_mul_vrf(dev, &x_halves, 0, sin_vrf);
        let mut out_dm: Dm<bf16, RopeSlices64, RopeTwo> = DmTensor::new();
        rotate_half(
            dev,
            &x_halves,
            &mut out_dm,
            0,
            cos_vrf,
            FpBinaryOp::SubF,
            &hi_sin,
        );
        rotate_half(
            dev,
            &x_halves,
            &mut out_dm,
            1,
            cos_vrf,
            FpBinaryOp::AddF,
            &lo_sin,
        );
        drop(x_halves);
        drop(hi_sin);
        drop(lo_sin);
        let out_flat: Dm<bf16, RopeSlices64, m![Chunk64 % 2, Head64]> = unsafe { out_dm.reshape() };
        out_flat.view().to_hbm_view(
            &mut dev.tdma,
            out_c.view_mut().tile::<m![{ ChunksF64<F> }], 1, m![{ ChunksF64<F> } = 1 #{!} ({ ChunksF64<F> }), Chunk64, Heads8, Head64]>(chunk),
        );
    };

    for chunk in 0..Chunks64Pe4::<F>::SIZE {
        let cos_vrf = load_trig(device, &cos_chunks, chunk);
        let sin_vrf = load_trig(device, &sin_chunks, chunk);
        rotate_chunk(device, &q_chunks, &mut q_out, chunk, &cos_vrf, &sin_vrf);
        rotate_chunk(device, &k_chunks, &mut k_out, chunk, &cos_vrf, &sin_vrf);
        drop(cos_vrf);
        drop(sin_vrf);
    }
    unsafe { (q_out.reshape(), k_out.reshape()) }
}

/// Single-pass 256-slice full-sequence causal attention (`8 heads x 32 query groups`).
pub(super) fn mimi_causal_attention_1pass<F: MimiChunk64Span>(
    device: &mut Device,
    q: &Hbm<bf16, m![F, Heads]>,
    k: &Hbm<bf16, m![F, Heads]>,
    v: &Hbm<bf16, m![F, Heads]>,
    causal: &Hbm<bf16, m![F, { AK<F> }]>,
) -> Hbm<bf16, m![F, Heads]> {
    let k_key: HbmV<'_, bf16, m![{ AK<F> }, Heads]> = unsafe { k.view().reshape() };
    let v_key: HbmV<'_, bf16, m![{ AK<F> }, Heads]> = unsafe { v.view().reshape() };

    let mask_dm: Dm<bf16, ASl<F>, AQK<F>> = causal.to_dm(&mut device.tdma);
    let mask_vrf: Vrf<f32, ASl<F>, AQK<F>> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<AQK8<F>, m![{ AK<F> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<AQK8<F>, m![{ AK<F> } % 8]>()
        .to_vrf();
    drop(mask_dm);

    let k_dm: Dm<bf16, ASl<F>, m![{ AK<F> }, Heads % 64]> = k_key.to_dm(&mut device.tdma);
    let k_trf: Trf<
        bf16,
        ASl<F>,
        m![{ AK<F> } % 8],
        m![{ AK<F> } / 8, Heads % 64 / 16, Heads % 16 # 16],
    > = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![{ AK<F> } % 8, { AK<F> } / 8, Heads % 64 / 16], m![Heads % 16]>()
        .collect::<m![{ AK<F> } % 8, { AK<F> } / 8, Heads % 64 / 16], m![Heads % 16 # 16]>()
        .to_trf();
    drop(k_dm);

    let q_dm: Dm<bf16, ASl<F>, m![{ AQ<F> }, Heads % 64]> = q.to_dm(&mut device.tdma);
    let scores: Dm<f32, ASl<F>, AQK<F>> = device
        .main
        .begin(q_dm.view())
        .fetch::<m![{ AQ<F> }, { AK<F> } / 8, Heads % 64 / 16], m![Heads % 16]>()
        .collect::<m![{ AQ<F> }, { AK<F> } / 8, Heads % 64 / 16], m![Heads % 16 # 16]>()
        .contract_outer::<m![{ AQ<F> }, { AK<F> } / 8, Heads % 64 / 16], m![Heads % 16 # 16], _, _, _>(&k_trf)
        .contract_packet::<m![1]>()
        .contract_time::<AQK8<F>>()
        .contract_lane::<AQK8<F>, m![{ AK<F> } % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
        .vector_final()
        .commit_trim::<m![{ AK<F> } % 8]>()
        .commit();
    drop(q_dm);
    drop(k_trf);
    drop(mask_vrf);

    let max_dm: Dm<f32, ASl<F>, m![{ AQ<F> }, 1 # 8]> = device
        .main
        .begin(scores.view())
        .fetch::<AQK8<F>, m![{ AK<F> } % 8]>()
        .collect::<AQK8<F>, m![{ AK<F> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<AQK4<F>, m![{ AK<F> } % 4]>()
        .vector_intra_slice_reduce::<F::Key, m![{ AQ<F> }], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let max_vrf: Vrf<f32, ASl<F>, m![{ AQ<F> }, 1 # 8]> = device
        .sub
        .begin(max_dm.view())
        .fetch::<m![{ AQ<F> }], m![1 # 8]>()
        .collect::<m![{ AQ<F> }], m![1 # 8]>()
        .to_vrf();
    drop(max_dm);

    let probs: Dm<bf16, ASl<F>, AQK<F>> = device
        .main
        .begin(scores.view())
        .fetch::<AQK8<F>, m![{ AK<F> } % 8]>()
        .collect::<AQK8<F>, m![{ AK<F> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<AQK4<F>, m![{ AK<F> } % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<AQK8<F>, m![{ AK<F> } % 8]>()
        .vector_final()
        .cast::<bf16, m![{ AK<F> } % 8 # 16]>()
        .commit_trim::<m![{ AK<F> } % 8]>()
        .commit();
    drop(scores);
    drop(max_vrf);

    let mass_dm: Dm<f32, ASl<F>, m![{ AQ<F> }, 1 # 8]> = device
        .main
        .begin(probs.view())
        .fetch::<AQK8<F>, m![{ AK<F> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<AQK8<F>, m![{ AK<F> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<AQK4<F>, m![{ AK<F> } % 4]>()
        .vector_intra_slice_reduce::<F::Key, m![{ AQ<F> }], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 1e-6_f32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mass_vrf: Vrf<f32, ASl<F>, m![{ AQ8<F> }, 1 # 8]> = device
        .sub
        .begin(mass_dm.view())
        .fetch::<m![{ AQ8<F> }], m![1 # 8]>()
        .collect::<m![{ AQ8<F> }], m![1 # 8]>()
        .to_vrf();
    drop(mass_dm);

    let probs_trf: Trf<bf16, ASl<F>, m![{ AQ8<F> }], m![{ AK<F> } / 16, { AK<F> } % 16]> = device
        .sub
        .begin(probs.view())
        .fetch::<m![{ AQ8<F> }, { AK<F> } / 16], m![{ AK<F> } % 16]>()
        .collect::<m![{ AQ8<F> }, { AK<F> } / 16], m![{ AK<F> } % 16]>()
        .to_trf();
    drop(probs);

    let v_dm: Dm<bf16, ASl<F>, m![{ AK<F> }, Heads % 64]> = v_key.to_dm(&mut device.tdma);
    let norm_f32: Dm<f32, ASl<F>, m![Heads % 64 / 32, { AQ8<F> }, Heads % 32]> = device
        .main
        .begin(v_dm.view())
        .fetch::<m![Heads % 64 / 32, { AK<F> }], m![Heads % 32]>()
        .collect::<m![Heads % 64 / 32, { AK<F> }, Heads % 32 / 16], m![Heads % 16]>()
        .contract_outer::<m![Heads % 64 / 32, { AK<F> }], m![Heads % 32], _, _, _>(&probs_trf)
        .contract_packet::<m![Heads % 32]>()
        .contract_time::<m![Heads % 64 / 32]>()
        .contract_lane::<m![Heads % 64 / 32, { AQ8<F> }, Heads % 32 / 8], m![Heads % 8]>(
            LaneMode::Sequential,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads % 64 / 32, { AQ8<F> }, Heads % 32 / 4], m![Heads % 4]>()
        .vector_fp_div(&mass_vrf)
        .vector_widen_concat::<m![Heads % 64 / 32, { AQ8<F> }, Heads % 32 / 8], m![Heads % 8]>()
        .vector_final()
        .commit_trim::<m![Heads % 8]>()
        .commit();
    drop(v_dm);
    drop(probs_trf);
    drop(mass_vrf);

    let out_dm: Dm<bf16, ASl<F>, m![{ AQ<F> }, Heads % 64]> = device
        .main
        .begin(norm_f32.view())
        .fetch::<m![{ AQ<F> }, Heads % 64 / 32, Heads % 32 / 8], m![Heads % 8]>()
        .collect::<m![{ AQ<F> }, Heads % 64 / 32, Heads % 32 / 8], m![Heads % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Heads % 8 # 16]>()
        .commit_trim::<m![Heads % 8]>()
        .commit();
    drop(norm_f32);
    out_dm.to_hbm(&mut device.tdma)
}
