//! 4-chip `VocabShard` (`32,768` vocab/chip = `131,072` padded) Final RMSNorm + FP8 LM Head
//! with fused online SRAM max-logit reduction (`0` `[Rows, Vocab]` HBM logits spill) and
//! 4-chip distributed global argmax reduction.

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use crate::ops::collective::Pieces;
use crate::ops::hyper::StreamsHbm;
use crate::ops::linear::fp8::batched::Chips4 as ChipMap4;
use crate::ops::linear::fp8::{Fp8Rows, WideFp8Weight};
use crate::tensor::parallel::Shard;
use crate::tensor::scalar::Value;

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const UNMATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

axes![
    TailBlk = 128,
    TailWide = 256,
    TailLane = 8,
    VocabTiles = 16,
    VocabTile = 2048,
    VocabGroups = 16,
    Peers4 = 4,
    TailPref16 = 16,
    TailPref64 = 64,
    TailPref128 = 128,
    TailPref448 = 448
];

const MAX_PADDED_VOCAB_ID: i32 = 131_071;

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

#[derive(DeviceSend)]
pub struct VocabShardHead<Hidden: AxisName, Chips: M + 'static = ChipMap4> {
    pub norm: HbmTensor<bf16, Chips, m![Hidden]>,
    pub weight: VocabShardWeight<Hidden, Chips>,
    pub mask: HbmTensor<f32, Chips, m![VocabTiles, VocabTile, TailLane]>,
    pub rev_id: HbmTensor<i32, Chips, m![VocabTiles, VocabTile, TailLane]>,
    pub group_ranks: HbmTensor<i32, Chips, m![VocabGroups, TailLane]>,
    pub peer_ranks: HbmTensor<i32, Chips, m![Peers4, TailLane]>,
}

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
    local_argmax_i32: &mut HbmTensor<i32, ChipMap4, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]>,
    gathered_max_f32: &mut HbmTensor<
        f32,
        ChipMap4,
        m![Peers4, { Symbol<Pieces<MaxTailLocal, 4>> }],
    >,
    gathered_argmax_i32: &mut HbmTensor<
        i32,
        ChipMap4,
        m![Peers4, { Symbol<Pieces<MaxTailLocal, 4>> }],
    >,
    global_max_f32: &mut HbmTensor<f32, ChipMap4, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]>,
    global_argmax_i32: &mut HbmTensor<i32, ChipMap4, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]>,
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

    let compact = n_local <= TailPref64::SIZE;
    if n_local <= TailPref16::SIZE {
        let p: HbmTensor<f8e4m3, Chips, m![TailPref16 # MaxTailLocal, Hidden]> =
            unsafe { tail_local_fp8.view().alias() };
        let c: HbmTensor<f8e4m3, Chips, m![TailPref16, Hidden]> = unsafe { p.view().alias() };
        let dst = unsafe {
            tail_global_fp8
                .view_mut()
                .reshape::<
                    Broadcast<4>,
                    m![1 # 8, { Symbol<Shard<4>> }, TailPref16 # TailPref64, Hidden],
                >()
        };
        unsafe { c.view().reshape::<Chips, m![1, TailPref16, Hidden]>() }
            .to_hbm_view(&mut device.tdma, dst);
    } else if compact {
        let p: HbmTensor<f8e4m3, Chips, m![TailPref64 # MaxTailLocal, Hidden]> =
            unsafe { tail_local_fp8.view().alias() };
        let c: HbmTensor<f8e4m3, Chips, m![TailPref64, Hidden]> = unsafe { p.view().alias() };
        let dst = unsafe {
            tail_global_fp8
                .view_mut()
                .reshape::<Broadcast<4>, m![1 # 8, { Symbol<Shard<4>> }, TailPref64, Hidden]>()
        };
        unsafe { c.view().reshape::<Chips, m![1, TailPref64, Hidden]>() }
            .to_hbm_view(&mut device.tdma, dst);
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

    let active_peers = if compact { 1 } else { Peers4::SIZE };
    let local_waves = (n_local + TailWide::SIZE - 1) / TailWide::SIZE;
    let peer_waves = MaxTailLocal::SIZE / TailWide::SIZE;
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

    let group_ranks_raw: DmTensor<i32, Chips, HeadCl, RowSl, m![VocabGroups, TailLane]> =
        head.group_ranks.view().to_dm(&mut device.tdma);
    let group_ranks_dm: DmTensor<i32, Chips, HeadCl, RowSl, m![VocabTile / 128, TailWide % 8]> =
        unsafe { group_ranks_raw.reshape() };
    let group_ranks_vrf: VrfTensor<i32, Chips, HeadCl, RowSl, m![VocabTile / 128, TailWide % 8]> =
        device
            .sub
            .begin(group_ranks_dm.view())
            .fetch::<m![VocabTile / 128], m![TailWide % 8]>()
            .collect::<m![VocabTile / 128], m![TailWide % 8]>()
            .to_vrf();

    for peer in 0..active_peers {
        for lw in 0..local_waves {
            let wave = peer * peer_waves + lw;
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
                              tile: usize,
                              w_cur: &DmTensor<
                f8e4m3,
                Chips,
                HeadCl,
                HeadSl<Hidden, VocabTile>,
                m![VocabTile % (VocabTile / 4), Hidden % (Hidden / 64)],
            >|
             -> (
                DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]>,
                DmTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]>,
            ) {
                let mask_raw: DmTensor<
                f32,
                Chips,
                HeadCl,
                HeadRedSl<VocabTile>,
                m![VocabTile % (VocabTile / 16), TailLane],
            > = head
                .mask
                .view()
                .tile::<m![VocabTiles], 1, m![VocabTiles = 1 # VocabTiles, VocabTile, TailLane]>(
                    tile,
                )
                .to_dm(&mut dev.tdma);
                let mask_dm: DmTensor<
                    f32,
                    Chips,
                    HeadCl,
                    HeadRedSl<VocabTile>,
                    m![VocabTile % (VocabTile / 16), TailWide % 8],
                > = unsafe { mask_raw.reshape() };
                let mask_vrf: VrfTensor<
                    f32,
                    Chips,
                    HeadCl,
                    HeadRedSl<VocabTile>,
                    m![VocabTile % (VocabTile / 16), TailWide % 8],
                > = dev
                    .sub
                    .begin(mask_dm.view())
                    .fetch::<m![VocabTile % (VocabTile / 16)], m![TailWide % 8]>()
                    .collect::<m![VocabTile % (VocabTile / 16)], m![TailWide % 8]>()
                    .to_vrf();
                drop(mask_dm);

                let logits_dm: DmTensor<
                f32,
                Chips,
                HeadCl,
                HeadRedSl<VocabTile>,
                m![VocabTile % (VocabTile / 16), TailWide % 8],
            > = dev
                .main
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
                .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
                .vector_widen_concat::<m![VocabTile % (VocabTile / 16)], m![TailWide % 8]>()
                .vector_final()
                .commit_trim::<m![TailWide % 8]>()
                .commit();
                drop(mask_vrf);

                let part_max: DmTensor<f32, Chips, HeadCl, HeadRedSl<VocabTile>, m![TailWide % 8]> =
                dev.main
                    .begin(logits_dm.view())
                    .fetch::<m![VocabTile % (VocabTile / 16)], m![TailWide % 8]>()
                    .collect::<m![VocabTile % (VocabTile / 16)], m![TailWide % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![VocabTile % (VocabTile / 16), TailWide % 8 / 4],
                        m![TailWide % 4],
                    >()
                    .vector_intra_slice_reduce::<
                        VocabTile,
                        m![TailWide % 8 / 4],
                        m![TailWide % 4],
                    >(IntraSliceReduceOpF32::Max)
                    .vector_widen_concat::<m![1], m![TailWide % 8]>()
                    .vector_final()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();

                let part_max_vrf: VrfTensor<
                    f32,
                    Chips,
                    HeadCl,
                    HeadRedSl<VocabTile>,
                    m![TailWide % 8],
                > = dev
                    .sub
                    .begin(part_max.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .collect::<m![1], m![TailWide % 8]>()
                    .to_vrf();

                let diff_dm: DmTensor<
                f32,
                Chips,
                HeadCl,
                HeadRedSl<VocabTile>,
                m![VocabTile % (VocabTile / 16), TailWide % 8],
            > = dev
                .main
                .begin(logits_dm.view())
                .fetch::<m![VocabTile % (VocabTile / 16)], m![TailWide % 8]>()
                .collect::<m![VocabTile % (VocabTile / 16)], m![TailWide % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![VocabTile % (VocabTile / 16), TailWide % 8 / 4],
                    m![TailWide % 4],
                >()
                .vector_fp_binary(FpBinaryOp::SubF, &part_max_vrf)
                .vector_widen_concat::<m![VocabTile % (VocabTile / 16)], m![TailWide % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, 0.0_f32)
                .vector_final()
                .commit_trim::<m![TailWide % 8]>()
                .commit();
                drop(logits_dm);
                drop(part_max_vrf);

                let rev_id_raw: DmTensor<
                i32,
                Chips,
                HeadCl,
                HeadRedSl<VocabTile>,
                m![VocabTile % (VocabTile / 16), TailLane],
            > = head
                .rev_id
                .view()
                .tile::<m![VocabTiles], 1, m![VocabTiles = 1 # VocabTiles, VocabTile, TailLane]>(
                    tile,
                )
                .to_dm(&mut dev.tdma);
                let rev_id_dm: DmTensor<
                    i32,
                    Chips,
                    HeadCl,
                    HeadRedSl<VocabTile>,
                    m![VocabTile % (VocabTile / 16), TailWide % 8],
                > = unsafe { rev_id_raw.reshape() };
                let rev_id_vrf: VrfTensor<
                    i32,
                    Chips,
                    HeadCl,
                    HeadRedSl<VocabTile>,
                    m![VocabTile % (VocabTile / 16), TailWide % 8],
                > = dev
                    .sub
                    .begin(rev_id_dm.view())
                    .fetch::<m![VocabTile % (VocabTile / 16)], m![TailWide % 8]>()
                    .collect::<m![VocabTile % (VocabTile / 16)], m![TailWide % 8]>()
                    .to_vrf();
                drop(rev_id_dm);

                let best_rev: DmTensor<i32, Chips, HeadCl, HeadRedSl<VocabTile>, m![TailWide % 8]> =
                dev.main
                    .begin(diff_dm.view())
                    .fetch::<m![VocabTile % (VocabTile / 16)], m![TailWide % 8]>()
                    .collect::<m![VocabTile % (VocabTile / 16)], m![TailWide % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Equal(0.0_f32),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_reinterpret::<i32>()
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(
                        LogicBinaryOpI32::BitOr,
                        Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &rev_id_vrf),
                    )
                    .vector_narrow_split::<
                        m![VocabTile % (VocabTile / 16), TailWide % 8 / 4],
                        m![TailWide % 4],
                    >()
                    .vector_intra_slice_reduce::<
                        VocabTile,
                        m![TailWide % 8 / 4],
                        m![TailWide % 4],
                    >(IntraSliceReduceOpI32::Max)
                    .vector_widen_concat::<m![1], m![TailWide % 8]>()
                    .vector_final()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();
                drop(diff_dm);
                drop(rev_id_vrf);

                let part_id: DmTensor<i32, Chips, HeadCl, HeadRedSl<VocabTile>, m![TailWide % 8]> =
                    dev.main
                        .begin(best_rev.view())
                        .fetch::<m![1], m![TailWide % 8]>()
                        .collect::<m![1], m![TailWide % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp_with_mode(
                            FxpBinaryOp::SubFxp,
                            BinaryArgMode::Mode10,
                            MAX_PADDED_VOCAB_ID,
                        )
                        .vector_final()
                        .commit_trim::<m![TailWide % 8]>()
                        .commit();
                drop(best_rev);

                let gathered_max: DmTensor<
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
                drop(part_max);

                let gathered_id: DmTensor<
                    i32,
                    Chips,
                    HeadCl,
                    RowSl,
                    m![VocabTile / 128, TailWide % 8],
                > = dev
                    .sub
                    .begin(part_id.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .switch::<RowSl, m![VocabTile / 128]>(SwitchConfig::Broadcast1 {
                        slice1: 16,
                        slice0: 16,
                    })
                    .collect::<m![VocabTile / 128], m![TailWide % 8]>()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();
                drop(part_id);

                let tile_max: DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .main
                    .begin(gathered_max.view())
                    .fetch::<m![VocabTile / 128], m![TailWide % 8]>()
                    .collect::<m![VocabTile / 128], m![TailWide % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![VocabTile / 128, TailWide % 8 / 4], m![TailWide % 4]>(
                    )
                    .vector_intra_slice_reduce::<VocabTile, m![TailWide % 8 / 4], m![TailWide % 4]>(
                        IntraSliceReduceOpF32::Max,
                    )
                    .vector_widen_concat::<m![1], m![TailWide % 8]>()
                    .vector_final()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();

                let tile_max_vrf: VrfTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .sub
                    .begin(tile_max.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .collect::<m![1], m![TailWide % 8]>()
                    .to_vrf();

                let g_diff: DmTensor<f32, Chips, HeadCl, RowSl, m![VocabTile / 128, TailWide % 8]> =
                dev.main
                    .begin(gathered_max.view())
                    .fetch::<m![VocabTile / 128], m![TailWide % 8]>()
                    .collect::<m![VocabTile / 128], m![TailWide % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![VocabTile / 128, TailWide % 8 / 4], m![TailWide % 4]>(
                    )
                    .vector_fp_binary(FpBinaryOp::SubF, &tile_max_vrf)
                    .vector_widen_concat::<m![VocabTile / 128], m![TailWide % 8]>()
                    .vector_clip(ClipBinaryOpF32::Add, 0.0_f32)
                    .vector_final()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();
                drop(gathered_max);
                drop(tile_max_vrf);

                let best_grp_rank: DmTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .main
                    .begin(g_diff.view())
                    .fetch::<m![VocabTile / 128], m![TailWide % 8]>()
                    .collect::<m![VocabTile / 128], m![TailWide % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Equal(0.0_f32),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_reinterpret::<i32>()
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(
                        LogicBinaryOpI32::BitOr,
                        Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &group_ranks_vrf),
                    )
                    .vector_narrow_split::<m![VocabTile / 128, TailWide % 8 / 4], m![TailWide % 4]>(
                    )
                    .vector_intra_slice_reduce::<VocabTile, m![TailWide % 8 / 4], m![TailWide % 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_concat::<m![1], m![TailWide % 8]>()
                    .vector_final()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();
                drop(g_diff);

                let best_grp_vrf: VrfTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .sub
                    .begin(best_grp_rank.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .collect::<m![1], m![TailWide % 8]>()
                    .to_vrf();
                drop(best_grp_rank);

                let grp_rank_diff: DmTensor<
                    i32,
                    Chips,
                    HeadCl,
                    RowSl,
                    m![VocabTile / 128, TailWide % 8],
                > = dev
                    .main
                    .begin(group_ranks_dm.view())
                    .fetch::<m![VocabTile / 128], m![TailWide % 8]>()
                    .collect::<m![VocabTile / 128], m![TailWide % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, &best_grp_vrf)
                    .vector_final()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();
                drop(best_grp_vrf);

                let gathered_id_vrf: VrfTensor<
                    i32,
                    Chips,
                    HeadCl,
                    RowSl,
                    m![VocabTile / 128, TailWide % 8],
                > = dev
                    .sub
                    .begin(gathered_id.view())
                    .fetch::<m![VocabTile / 128], m![TailWide % 8]>()
                    .collect::<m![VocabTile / 128], m![TailWide % 8]>()
                    .to_vrf();
                drop(gathered_id);

                let tile_id: DmTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .main
                    .begin(grp_rank_diff.view())
                    .fetch::<m![VocabTile / 128], m![TailWide % 8]>()
                    .collect::<m![VocabTile / 128], m![TailWide % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Equal(0),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(
                        LogicBinaryOpI32::BitOr,
                        Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &gathered_id_vrf),
                    )
                    .vector_narrow_split::<m![VocabTile / 128, TailWide % 8 / 4], m![TailWide % 4]>(
                    )
                    .vector_intra_slice_reduce::<VocabTile, m![TailWide % 8 / 4], m![TailWide % 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_concat::<m![1], m![TailWide % 8]>()
                    .vector_final()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();
                drop(grp_rank_diff);
                drop(gathered_id_vrf);

                (tile_max, tile_id)
            };

            let merge_pair = |dev: &mut Device,
                              a_max: &DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]>,
                              a_id: &DmTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]>,
                              b_max: &DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]>,
                              b_id: &DmTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]>|
             -> (
                DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]>,
                DmTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]>,
            ) {
                let a_max_vrf: VrfTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .sub
                    .begin(a_max.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .collect::<m![1], m![TailWide % 8]>()
                    .to_vrf();
                let b_max_vrf: VrfTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .sub
                    .begin(b_max.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .collect::<m![1], m![TailWide % 8]>()
                    .to_vrf();
                let next_max: DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .main
                    .begin(a_max.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .collect::<m![1], m![TailWide % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Max, &b_max_vrf)
                    .vector_final()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();
                drop(b_max_vrf);

                let diff: DmTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .main
                    .begin(b_max.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .collect::<m![1], m![TailWide % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![TailWide % 8 / 4], m![TailWide % 4]>()
                    .vector_fp_binary(FpBinaryOp::SubF, &a_max_vrf)
                    .vector_widen_concat::<m![1], m![TailWide % 8]>()
                    .vector_final()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();
                drop(a_max_vrf);

                let a_id_vrf: VrfTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .sub
                    .begin(a_id.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .collect::<m![1], m![TailWide % 8]>()
                    .to_vrf();
                let b_id_vrf: VrfTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .sub
                    .begin(b_id.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .collect::<m![1], m![TailWide % 8]>()
                    .to_vrf();
                let a_part: DmTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .main
                    .begin(diff.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .collect::<m![1], m![TailWide % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Greater(0.0_f32),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_reinterpret::<i32>()
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(UNMATCHED, &a_id_vrf))
                    .vector_final()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();
                let a_part_vrf: VrfTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .sub
                    .begin(a_part.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .collect::<m![1], m![TailWide % 8]>()
                    .to_vrf();
                drop(a_part);
                let next_id: DmTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]> = dev
                    .main
                    .begin(diff.view())
                    .fetch::<m![1], m![TailWide % 8]>()
                    .collect::<m![1], m![TailWide % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Greater(0.0_f32),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_reinterpret::<i32>()
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(MATCHED, &b_id_vrf))
                    .vector_fxp(FxpBinaryOp::AddFxp, &a_part_vrf)
                    .vector_final()
                    .commit_trim::<m![TailWide % 8]>()
                    .commit();
                drop(a_part_vrf);
                (next_max, next_id)
            };

            load_w(device, 1, &mut w_b);
            let (mut best_a_max, mut best_a_id) = score_tile(device, 0, &w_a);
            for pair in 0..7usize {
                let t1 = pair * 2 + 1;
                let t2 = t1 + 1;
                load_w(device, t2, &mut w_a);
                let (cur1_max, cur1_id) = score_tile(device, t1, &w_b);
                let (best_b_max, best_b_id) =
                    merge_pair(device, &best_a_max, &best_a_id, &cur1_max, &cur1_id);
                load_w(device, t2 + 1, &mut w_b);
                let (cur2_max, cur2_id) = score_tile(device, t2, &w_a);
                (best_a_max, best_a_id) =
                    merge_pair(device, &best_b_max, &best_b_id, &cur2_max, &cur2_id);
            }
            let (last_max, last_id) = score_tile(device, 15, &w_b);
            let (wave_max, wave_id) =
                merge_pair(device, &best_a_max, &best_a_id, &last_max, &last_id);

            wave_max.view().to_hbm_view(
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
            wave_id.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    local_argmax_i32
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
    }
    drop(group_ranks_vrf);
    drop(group_ranks_dm);

    let g_max_dst = unsafe {
        gathered_max_f32
            .view_mut()
            .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, { Symbol<Pieces<MaxTailLocal, 4>> }]>(
            )
    };
    local_max_f32
        .view()
        .to_hbm_view(&mut device.tdma, g_max_dst);

    let g_id_dst = unsafe {
        gathered_argmax_i32
            .view_mut()
            .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, { Symbol<Pieces<MaxTailLocal, 4>> }]>(
            )
    };
    local_argmax_i32
        .view()
        .to_hbm_view(&mut device.tdma, g_id_dst);

    let peer_ranks_raw: DmTensor<i32, Chips, HeadCl, RowSl, m![Peers4, TailLane]> =
        head.peer_ranks.view().to_dm(&mut device.tdma);
    let peer_ranks_dm: DmTensor<i32, Chips, HeadCl, RowSl, m![Peers4, TailWide % 8]> =
        unsafe { peer_ranks_raw.reshape() };
    let peer_ranks_vrf: VrfTensor<i32, Chips, HeadCl, RowSl, m![Peers4, TailWide % 8]> = device
        .sub
        .begin(peer_ranks_dm.view())
        .fetch::<m![Peers4], m![TailWide % 8]>()
        .collect::<m![Peers4], m![TailWide % 8]>()
        .to_vrf();

    let g_max_waves = unsafe {
        gathered_max_f32
            .view()
            .reshape::<Chips, m![Peers4, { Symbol<Pieces<MaxTailLocal, 4>> } / 256, TailWide]>()
    };
    let g_id_waves = unsafe {
        gathered_argmax_i32
            .view()
            .reshape::<Chips, m![Peers4, { Symbol<Pieces<MaxTailLocal, 4>> } / 256, TailWide]>()
    };
    for peer in 0..active_peers {
        for lw in 0..local_waves {
            let wave = peer * peer_waves + lw;
            let p_max: DmTensor<f32, Chips, HeadCl, RowSl, m![Peers4, TailWide % 8]> = g_max_waves
                .clone()
                .tile::<m![{ Symbol<Pieces<MaxTailLocal, 4>> } / 256], 1, m![
                    Peers4,
                    { Symbol<Pieces<MaxTailLocal, 4>> } / 256 = 1
                        # ({ Symbol<Pieces<MaxTailLocal, 4>> } / 256),
                    TailWide
                ]>(wave)
                .to_dm(&mut device.tdma);
            let p_id: DmTensor<i32, Chips, HeadCl, RowSl, m![Peers4, TailWide % 8]> = g_id_waves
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
                .begin(p_max.view())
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

            let g_max_vrf: VrfTensor<f32, Chips, HeadCl, RowSl, m![TailWide % 8]> = device
                .sub
                .begin(g_max.view())
                .fetch::<m![1], m![TailWide % 8]>()
                .collect::<m![1], m![TailWide % 8]>()
                .to_vrf();

            let p_diff: DmTensor<f32, Chips, HeadCl, RowSl, m![Peers4, TailWide % 8]> = device
                .main
                .begin(p_max.view())
                .fetch::<m![Peers4], m![TailWide % 8]>()
                .collect::<m![Peers4], m![TailWide % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Peers4, TailWide % 8 / 4], m![TailWide % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &g_max_vrf)
                .vector_widen_concat::<m![Peers4], m![TailWide % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, 0.0_f32)
                .vector_final()
                .commit_trim::<m![TailWide % 8]>()
                .commit();
            drop(p_max);
            drop(g_max_vrf);

            let best_peer: DmTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]> = device
                .main
                .begin(p_diff.view())
                .fetch::<m![Peers4], m![TailWide % 8]>()
                .collect::<m![Peers4], m![TailWide % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0.0_f32),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_reinterpret::<i32>()
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &peer_ranks_vrf),
                )
                .vector_narrow_split::<m![Peers4, TailWide % 8 / 4], m![TailWide % 4]>()
                .vector_intra_slice_reduce::<Peers4, m![TailWide % 8 / 4], m![TailWide % 4]>(
                    IntraSliceReduceOpI32::Max,
                )
                .vector_widen_concat::<m![1], m![TailWide % 8]>()
                .vector_final()
                .commit_trim::<m![TailWide % 8]>()
                .commit();
            drop(p_diff);

            let best_peer_vrf: VrfTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]> = device
                .sub
                .begin(best_peer.view())
                .fetch::<m![1], m![TailWide % 8]>()
                .collect::<m![1], m![TailWide % 8]>()
                .to_vrf();
            drop(best_peer);

            let pr_diff: DmTensor<i32, Chips, HeadCl, RowSl, m![Peers4, TailWide % 8]> = device
                .main
                .begin(peer_ranks_dm.view())
                .fetch::<m![Peers4], m![TailWide % 8]>()
                .collect::<m![Peers4], m![TailWide % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &best_peer_vrf)
                .vector_final()
                .commit_trim::<m![TailWide % 8]>()
                .commit();
            drop(best_peer_vrf);

            let p_id_vrf: VrfTensor<i32, Chips, HeadCl, RowSl, m![Peers4, TailWide % 8]> = device
                .sub
                .begin(p_id.view())
                .fetch::<m![Peers4], m![TailWide % 8]>()
                .collect::<m![Peers4], m![TailWide % 8]>()
                .to_vrf();
            drop(p_id);

            let g_id: DmTensor<i32, Chips, HeadCl, RowSl, m![TailWide % 8]> = device
                .main
                .begin(pr_diff.view())
                .fetch::<m![Peers4], m![TailWide % 8]>()
                .collect::<m![Peers4], m![TailWide % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &p_id_vrf),
                )
                .vector_narrow_split::<m![Peers4, TailWide % 8 / 4], m![TailWide % 4]>()
                .vector_intra_slice_reduce::<Peers4, m![TailWide % 8 / 4], m![TailWide % 4]>(
                    IntraSliceReduceOpI32::Max,
                )
                .vector_widen_concat::<m![1], m![TailWide % 8]>()
                .vector_final()
                .commit_trim::<m![TailWide % 8]>()
                .commit();
            drop(pr_diff);
            drop(p_id_vrf);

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
            g_id.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    global_argmax_i32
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
    drop(peer_ranks_vrf);
    drop(peer_ranks_dm);
}
