//! 4-chip `VocabShard` (`32,768` vocab/chip = `131,072` padded) Final RMSNorm + FP8 LM Head
//! with fused online SRAM max-logit reduction (`0` `[Rows, Vocab]` HBM logits spill) and
//! 4-chip distributed global argmax reduction.

use furiosa_opt_std::prelude::*;

use crate::ops::collective::Pieces;
use crate::ops::hyper::StreamsHbm;
use crate::ops::linear::fp8::batched::Chips4 as ChipMap4;
use crate::ops::linear::fp8::{Fp8Rows, WideFp8Weight};
use crate::tensor::parallel::Shard;
use crate::tensor::scalar::Value;

axes![
    TailBlk = 128,
    TailWide = 256,
    VocabTiles = 16,
    VocabTile = 2048,
    Peers4 = 4,
    TailPref16 = 16,
    TailPref128 = 128,
    TailPref448 = 448
];

type NormCl = m![TailBlk / 64];
type NormSl<H> = m![TailBlk % 64, H / (H / 4)];
type NormRedSl = m![TailBlk % 64, 1 # 4];

type HeadCl = m![TailWide / 128];
type HeadSl<In, Out> = m![Out / (Out / 4), In / (In / 64)];
type HeadRedSl<Out> = m![
    Out / (Out / 4),
    Out % (Out / 4) / (Out / 16),
    TailWide % 128 / 8
];
type RowSl = m![1 # 16, TailWide % 128 / 8];

/// Sharded FP8 vocabulary projection weights `[VocabTiles(16), Np(4), Kp(64), 512, 64]` (`128 MiB/chip`).
pub type VocabShardWeight<Hidden, Chips = ChipMap4> =
    WideFp8Weight<VocabTiles, Hidden, VocabTile, Chips>;

/// Final RMSNorm + sharded `VocabShard` (`32,768/chip`) FP8 LM Head weights.
#[derive(DeviceSend)]
pub struct VocabShardHead<Hidden: AxisName, Chips: M + 'static = ChipMap4> {
    pub norm: HbmTensor<bf16, Chips, m![Hidden]>,
    pub weight: VocabShardWeight<Hidden, Chips>,
}

/// Runs StreamCollapse + Final RMSNorm + FP8 quantization, 4-chip tail broadcast, `32,768/chip`
/// FP8 `VocabShard` projection with fused SRAM max reduction, and 4-chip global max gather.
#[allow(clippy::too_many_arguments)]
pub fn run_vocab_shard_tail<
    Streams: AxisName,
    Hidden: AxisName,
    MaxLocal: AxisName,
    MaxTailLocal: AxisName,
>(
    device: &mut Device,
    head: &VocabShardHead<Hidden, ChipMap4>,
    streams: &StreamsHbm<ChipMap4, MaxLocal, Streams, Hidden>,
    tail_live_local: &Value<ChipMap4>,
    eps: f32,
    inv_scale: f32,
    head_scale: f32,
    tail_local_fp8: &mut Fp8Rows<MaxTailLocal, Hidden, ChipMap4>,
    tail_global_fp8: &mut HbmTensor<
        f8e4m3,
        ChipMap4,
        m![{ Symbol<Pieces<MaxTailLocal, 4>> }, Hidden],
    >,
    local_max_f32: &mut HbmTensor<f32, ChipMap4, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]>,
    gathered_max_f32: &mut HbmTensor<
        f32,
        ChipMap4,
        m![Peers4, { Symbol<Pieces<MaxTailLocal, 4>> }],
    >,
    global_max_f32: &mut HbmTensor<f32, ChipMap4, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]>,
) {
    type Chips = ChipMap4;
    const {
        assert!(Streams::SIZE == 4);
        assert!(Hidden::SIZE == 4096);
        assert!(MaxLocal::SIZE == 1024);
        assert!(MaxTailLocal::SIZE == 512);
    }
    let n_local = tail_live_local.extent::<m![MaxTailLocal]>();
    if n_local == 0 {
        return;
    }

    let inv_s = const { 1.0_f32 / Streams::SIZE as f32 };
    let inv_h = const { 1.0_f32 / Hidden::SIZE as f32 };
    let norm_blocks = (n_local + TailBlk::SIZE - 1) / TailBlk::SIZE;

    let norm_dm: DmTensor<bf16, Chips, NormCl, NormSl<Hidden>, m![Hidden % (Hidden / 4)]> =
        head.norm.view().to_dm(&mut device.tdma);
    let gain_vrf: VrfTensor<f32, Chips, NormCl, NormSl<Hidden>, m![Hidden % (Hidden / 4)]> = device
        .sub
        .begin(norm_dm.view())
        .fetch::<m![Hidden % (Hidden / 4) / 16], m![Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
        .to_vrf();
    drop(norm_dm);

    let s_blk = unsafe {
        streams
            .view()
            .reshape::<Chips, m![MaxLocal / 128, TailBlk, Streams, Hidden]>()
    };

    for blk in 0..norm_blocks {
        let x_dm: DmTensor<bf16, Chips, NormCl, NormSl<Hidden>, m![Streams, Hidden % (Hidden / 4)]> =
            s_blk
                .clone()
                .tile::<
                    m![MaxLocal / 128],
                    1,
                    m![MaxLocal / 128 = 1 # (MaxLocal / 128), TailBlk, Streams, Hidden],
                >(blk)
                .to_dm(&mut device.tdma);

        let collapsed: DmTensor<f32, Chips, NormCl, NormSl<Hidden>, m![Hidden % (Hidden / 4)]> =
            device
                .main
                .begin(x_dm.view())
                .fetch::<m![Hidden % (Hidden / 4) / 16, Streams], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % (Hidden / 4) / 16, Streams, Hidden % 16 / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Hidden % (Hidden / 4) / 16, Streams, Hidden % 16 / 4],
                    m![Hidden % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_s)
                .vector_intra_slice_reduce::<
                    Streams,
                    m![Hidden % (Hidden / 4) / 16, Hidden % 16 / 4],
                    m![Hidden % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                .vector_final()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
        drop(x_dm);

        let mean_sq: DmTensor<f32, Chips, NormCl, NormRedSl, m![1 # 8]> = device
            .main
            .begin(collapsed.view())
            .fetch::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
            .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % (Hidden / 4) / 4], m![Hidden % 4]>()
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode00,
                0.0_f32,
            )
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
            .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, eps / 4.0_f32)
            .vector_inter_slice_reduce::<NormRedSl, m![1]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        let mean_sq_bc: DmTensor<f32, Chips, NormCl, NormSl<Hidden>, m![1 # 8]> =
            unsafe { mean_sq.reshape() };
        let inv_rms: VrfTensor<f32, Chips, NormCl, NormSl<Hidden>, m![1 # 8]> = device
            .sub
            .begin(mean_sq_bc.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_scale)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();

        let q_dm: DmTensor<f8e4m3, Chips, NormCl, NormSl<Hidden>, m![Hidden % (Hidden / 4)]> =
            device
                .main
                .begin(collapsed.view())
                .fetch::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Hidden % (Hidden / 4) / 4], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &gain_vrf)
                .vector_widen_concat::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -448.0_f32)
                .vector_clip(ClipBinaryOpF32::Min, 448.0_f32)
                .vector_final()
                .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();

        q_dm.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                tail_local_fp8
                    .view_mut()
                    .reshape::<Chips, m![MaxTailLocal / 128, TailBlk, Hidden]>()
            }
            .tile::<
                m![MaxTailLocal / 128],
                1,
                m![MaxTailLocal / 128 = 1 #{!} (MaxTailLocal / 128), TailBlk, Hidden],
            >(blk),
        );
    }
    drop(gain_vrf);

    if n_local <= TailPref16::SIZE {
        let p: HbmTensor<f8e4m3, Chips, m![TailPref16 # MaxTailLocal, Hidden]> =
            unsafe { tail_local_fp8.view().alias() };
        let c: HbmTensor<f8e4m3, Chips, m![TailPref16, Hidden]> = unsafe { p.view().alias() };
        let dst = unsafe {
            tail_global_fp8
                .view_mut()
                .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, TailPref16 # MaxTailLocal, Hidden]>()
        };
        c.view().to_hbm_view(&mut device.tdma, dst);
    } else if n_local <= TailPref128::SIZE {
        let p: HbmTensor<f8e4m3, Chips, m![TailPref128 # MaxTailLocal, Hidden]> =
            unsafe { tail_local_fp8.view().alias() };
        let c: HbmTensor<f8e4m3, Chips, m![TailPref128, Hidden]> = unsafe { p.view().alias() };
        let dst = unsafe {
            tail_global_fp8
                .view_mut()
                .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, TailPref128 # MaxTailLocal, Hidden]>()
        };
        c.view().to_hbm_view(&mut device.tdma, dst);
    } else if n_local <= TailPref448::SIZE {
        let p: HbmTensor<f8e4m3, Chips, m![TailPref448 # MaxTailLocal, Hidden]> =
            unsafe { tail_local_fp8.view().alias() };
        let c: HbmTensor<f8e4m3, Chips, m![TailPref448, Hidden]> = unsafe { p.view().alias() };
        let dst = unsafe {
            tail_global_fp8
                .view_mut()
                .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, TailPref448 # MaxTailLocal, Hidden]>()
        };
        c.view().to_hbm_view(&mut device.tdma, dst);
    } else {
        let dst = unsafe {
            tail_global_fp8
                .view_mut()
                .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, MaxTailLocal, Hidden]>()
        };
        tail_local_fp8.view().to_hbm_view(&mut device.tdma, dst);
    }

    let n_global = n_local * 4;
    let waves = (n_global + TailWide::SIZE - 1) / TailWide::SIZE;
    let x_waves = unsafe {
        tail_global_fp8
            .view()
            .reshape::<Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> } / 256, TailWide, Hidden]>()
    };

    let load_w = |dev: &mut Device,
                  tile: usize,
                  dst: &mut DmTensor<
        f8e4m3,
        Chips,
        HeadCl,
        HeadSl<Hidden, VocabTile>,
        m![VocabTile % (VocabTile / 4), Hidden % (Hidden / 64)],
    >| {
        head.weight
            .view()
            .tile::<m![VocabTiles], 1, m![
                VocabTiles = 1 # VocabTiles,
                VocabTile / (VocabTile / 4),
                Hidden / (Hidden / 64),
                VocabTile % (VocabTile / 4),
                Hidden % (Hidden / 64)
            ]>(tile)
            .to_dm_view(&mut dev.tdma, dst.view_mut());
    };

    let mut w_a: DmTensor<
        f8e4m3,
        Chips,
        HeadCl,
        HeadSl<Hidden, VocabTile>,
        m![VocabTile % (VocabTile / 4), Hidden % (Hidden / 64)],
    > = DmTensor::new();
    let mut w_b: DmTensor<
        f8e4m3,
        Chips,
        HeadCl,
        HeadSl<Hidden, VocabTile>,
        m![VocabTile % (VocabTile / 4), Hidden % (Hidden / 64)],
    > = DmTensor::new();

    for wave in 0..waves {
        let x_dm: DmTensor<
            f8e4m3,
            Chips,
            HeadCl,
            HeadSl<Hidden, VocabTile>,
            m![TailWide % 128, Hidden % (Hidden / 64)],
        > = x_waves
            .clone()
            .tile::<m![{ Symbol<Pieces<MaxTailLocal, 4>> } / 256], 1, m![
                { Symbol<Pieces<MaxTailLocal, 4>> } / 256 = 1
                    # ({ Symbol<Pieces<MaxTailLocal, 4>> } / 256),
                TailWide,
                Hidden
            ]>(wave)
            .to_dm(&mut device.tdma);

        let x_trf: TrfTensor<
            f8e4m3,
            Chips,
            HeadCl,
            HeadSl<Hidden, VocabTile>,
            m![TailWide % 8],
            m![TailWide % 128 / 8, Hidden % (Hidden / 64)],
        > = device
            .sub
            .begin(x_dm.view())
            .fetch::<m![
                TailWide % 8,
                TailWide % 128 / 8,
                Hidden % (Hidden / 64) / 32
            ], m![Hidden % 32]>()
            .collect::<m![
                TailWide % 8,
                TailWide % 128 / 8,
                Hidden % (Hidden / 64) / 32
            ], m![Hidden % 32]>()
            .to_trf();
        drop(x_dm);

        load_w(device, 0, &mut w_a);

        let score_tile = |dev: &mut Device,
                          w_cur: &DmTensor<
            f8e4m3,
            Chips,
            HeadCl,
            HeadSl<Hidden, VocabTile>,
            m![VocabTile % (VocabTile / 4), Hidden % (Hidden / 64)],
        >|
         -> DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]> {
            let part_max: DmTensor<f32, Chips, HeadCl, HeadRedSl<VocabTile>, m![TailWide % 8]> =
                dev.main
                    .begin(w_cur.view())
                    .fetch::<
                        m![VocabTile % (VocabTile / 4), Hidden % (Hidden / 64) / 32],
                        m![Hidden % 32],
                    >()
                    .collect::<
                        m![VocabTile % (VocabTile / 4), Hidden % (Hidden / 64) / 32],
                        m![Hidden % 32],
                    >()
                    .contract_outer::<
                        m![
                            VocabTile % (VocabTile / 4),
                            Hidden % (Hidden / 64) / 64,
                            TailWide % 128 / 8
                        ],
                        m![Hidden % 64],
                        _,
                        _,
                        _,
                    >(&x_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![VocabTile % (VocabTile / 4), TailWide % 128 / 8]>()
                    .contract_lane::<
                        m![VocabTile % (VocabTile / 4), TailWide % 128 / 8],
                        m![TailWide % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        HeadRedSl<VocabTile>,
                        m![VocabTile % (VocabTile / 16)],
                    >(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![VocabTile % (VocabTile / 16), TailWide % 8 / 4],
                        m![TailWide % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), head_scale)
                    .vector_intra_slice_reduce::<
                        VocabTile,
                        m![TailWide % 8 / 4],
                        m![TailWide % 4],
                    >(IntraSliceReduceOpF32::Max)
                    .vector_widen_concat::<m![1], m![TailWide % 8]>()
                    .vector_final()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();

            let gathered_parts: DmTensor<
                f32,
                Chips,
                HeadCl,
                RowSl,
                m![VocabTile / 128, TailWide % 8],
            > = dev
                .sub
                .begin(part_max.view())
                .fetch::<m![1], m![TailWide % 8]>()
                .switch::<RowSl, m![VocabTile / 128]>(SwitchConfig::Broadcast1 {
                    slice1: 16,
                    slice0: 16,
                })
                .collect::<m![VocabTile / 128], m![TailWide % 8]>()
                .commit_trim::<m![TailWide % 8]>()
                .commit();

            dev.main
                .begin(gathered_parts.view())
                .fetch::<m![VocabTile / 128], m![TailWide % 8]>()
                .collect::<m![VocabTile / 128], m![TailWide % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![VocabTile / 128, TailWide % 8 / 4], m![TailWide % 4]>()
                .vector_intra_slice_reduce::<VocabTile, m![TailWide % 8 / 4], m![TailWide % 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_widen_concat::<m![1], m![TailWide % 8]>()
                .vector_final()
                .commit_trim::<m![TailWide % 8]>()
                .commit()
        };

        let merge_max = |dev: &mut Device,
                         a: &DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]>,
                         b: &DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]>|
         -> DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]> {
            let b_vrf: VrfTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                .sub
                .begin(b.view())
                .fetch::<m![1], m![TailWide % 8]>()
                .collect::<m![1], m![TailWide % 8]>()
                .to_vrf();
            dev.main
                .begin(a.view())
                .fetch::<m![1], m![TailWide % 8]>()
                .collect::<m![1], m![TailWide % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Max, &b_vrf)
                .vector_final()
                .commit_trim::<m![TailWide % 8]>()
                .commit()
        };

        load_w(device, 1, &mut w_b);
        let mut best_a = score_tile(device, &w_a);
        let mut best_b: DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]>;
        #[unroll]
        for pair in 0..7usize {
            let t1 = pair * 2 + 1;
            let t2 = t1 + 1;
            load_w(device, t2, &mut w_a);
            let cur1 = score_tile(device, &w_b);
            best_b = merge_max(device, &best_a, &cur1);
            load_w(device, t2 + 1, &mut w_b);
            let cur2 = score_tile(device, &w_a);
            best_a = merge_max(device, &best_b, &cur2);
        }
        let last_tile = score_tile(device, &w_b);
        let wave_best = merge_max(device, &best_a, &last_tile);

        wave_best.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                local_max_f32
                    .view_mut()
                    .reshape::<Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> } / 256, TailWide]>()
            }
            .tile::<m![{ Symbol<Pieces<MaxTailLocal, 4>> } / 256], 1, m![
                { Symbol<Pieces<MaxTailLocal, 4>> } / 256 = 1
                    #{!} ({ Symbol<Pieces<MaxTailLocal, 4>> } / 256),
                TailWide
            ]>(wave),
        );
        drop(x_trf);
    }

    let g_dst = unsafe {
        gathered_max_f32
            .view_mut()
            .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, { Symbol<Pieces<MaxTailLocal, 4>> }]>(
            )
    };
    local_max_f32.view().to_hbm_view(&mut device.tdma, g_dst);

    let g_waves = unsafe {
        gathered_max_f32
            .view()
            .reshape::<Chips, m![Peers4, { Symbol<Pieces<MaxTailLocal, 4>> } / 256, TailWide]>()
    };
    for wave in 0..waves {
        let p_dm: DmTensor<f32, Chips, HeadCl, RowSl, m![Peers4, TailWide % 8]> = g_waves
            .clone()
            .tile::<m![{ Symbol<Pieces<MaxTailLocal, 4>> } / 256], 1, m![
                Peers4,
                { Symbol<Pieces<MaxTailLocal, 4>> } / 256 = 1
                    # ({ Symbol<Pieces<MaxTailLocal, 4>> } / 256),
                TailWide
            ]>(wave)
            .to_dm(&mut device.tdma);

        let g_max: DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]> = device
            .main
            .begin(p_dm.view())
            .fetch::<m![Peers4], m![TailWide % 8]>()
            .collect::<m![Peers4], m![TailWide % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Peers4, TailWide % 8 / 4], m![TailWide % 4]>()
            .vector_intra_slice_reduce::<Peers4, m![TailWide % 8 / 4], m![TailWide % 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_concat::<m![1], m![TailWide % 8]>()
            .vector_final()
            .commit_trim::<m![TailWide % 8]>()
            .commit();

        g_max.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                global_max_f32
                    .view_mut()
                    .reshape::<Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> } / 256, TailWide]>()
            }
            .tile::<m![{ Symbol<Pieces<MaxTailLocal, 4>> } / 256], 1, m![
                { Symbol<Pieces<MaxTailLocal, 4>> } / 256 = 1
                    #{!} ({ Symbol<Pieces<MaxTailLocal, 4>> } / 256),
                TailWide
            ]>(wave),
        );
    }
}
