//! Tail weights, chunked PDMA FP8 `Broadcast<4>`, and 4-chip global exact argmax.

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use super::super::Chips;
use super::tail_hc::run_hc_collapse;
use super::tail_head::{WTileDm, load_tile, run_vocab_shard};
use super::types::{C4Hidden, C4LocalRows, C4Streams, Exact43State, HeadPeer4, StrictLive};
use crate::ops::collective::Pieces;
use crate::tensor::parallel::Shard;

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const UNMATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
pub(super) const MAX_PADDED_VOCAB_ID: i32 = 131_071;

axes![
    VocabTiles = 16,
    VocabTile = 2048,
    TailLane = 8,
    TailTile = 64,
    TailChunk = 128,
    Jn = 16384,
    GlobalWave = 256
];

pub type HeadWeightFp8 = HbmTensor<
    f8e4m3,
    Chips,
    m![
        VocabTiles,
        VocabTile / 512,
        C4Hidden / 64,
        VocabTile % 512,
        C4Hidden % 64
    ],
>;
pub type HeadScale = HbmTensor<f32, Chips, m![1 # 8]>;
pub type HeadMask = HbmTensor<f32, Chips, m![VocabTile, TailLane]>;
pub type HeadRevId = HbmTensor<i32, Chips, m![VocabTile, TailLane]>;

#[derive(DeviceSend)]
pub struct Exact43TailWeights {
    pub hc_head_fn: HbmTensor<f32, Chips, m![Jn / 64, C4Streams, Jn % 64]>,
    pub hc_head_scale: HbmTensor<f32, Chips, m![C4Streams]>,
    pub hc_head_base: HbmTensor<f32, Chips, m![C4Streams]>,
    pub norm: HbmTensor<bf16, Chips, m![C4Hidden]>,
    pub head_w: HeadWeightFp8,
    pub head_scale: HeadScale,
    pub head_mask: HeadMask,
    pub head_rev_id: HeadRevId,
}

pub fn run_tail(
    device: &mut Device,
    tail: &Exact43TailWeights,
    state: &mut Exact43State,
    live_local: &StrictLive,
    mut on_tail_pcie: impl FnMut(&mut Device, &mut super::types::Exact43CompState),
) {
    let n_local = live_local.extent::<m![C4LocalRows]>();
    if n_local == 0 {
        return;
    }
    let eps = f32::from_bits(super::super::EPSILON as u32);
    run_hc_collapse(
        device,
        tail,
        &state.streams,
        n_local,
        eps,
        &mut state.tail_pre,
        &mut state.tail_local_bf16,
        &mut state.tail_local_fp8,
    );

    let chunks = (n_local + TailChunk::SIZE - 1) / TailChunk::SIZE;
    let src_g = unsafe {
        state
            .tail_local_fp8
            .view()
            .reshape::<Chips, m![C4LocalRows / 128, TailChunk, C4Hidden]>()
    };
    for c in 0..chunks {
        let s = src_g.clone().tile::<
            m![C4LocalRows / 128],
            1,
            m![C4LocalRows / 128 = 1 # (C4LocalRows / 128), TailChunk, C4Hidden],
        >(c);
        let d = unsafe {
            state.tail_global_fp8.view_mut().reshape::<
                Broadcast<4>,
                m![{ Symbol<Shard<4>> }, C4LocalRows / 128, TailChunk, C4Hidden],
            >()
        }
        .tile::<m![C4LocalRows / 128], 1, m![
            { Symbol<Shard<4>> },
            C4LocalRows / 128 = 1 #{!} (C4LocalRows / 128),
            TailChunk,
            C4Hidden
        ]>(c);
        s.to_hbm_view(&mut device.pdma, d);
    }

    let mut w0 = WTileDm::new();
    load_tile(device, tail, 0, &mut w0);
    on_tail_pcie(device, &mut state.comp);

    run_vocab_shard(
        device,
        tail,
        w0,
        &state.tail_global_fp8,
        n_local,
        &mut state.local_max_f32,
        &mut state.local_argmax_i32,
    );

    state
        .local_max_f32
        .view()
        .to_hbm_view(&mut device.tdma, unsafe {
            state.gathered_max_f32.view_mut().reshape::<
                Broadcast<4>,
                m![{ Symbol<Shard<4>> }, { Symbol<Pieces<C4LocalRows, 4>> }],
            >()
        });
    state
        .local_argmax_i32
        .view()
        .to_hbm_view(&mut device.tdma, unsafe {
            state.gathered_argmax_i32.view_mut().reshape::<
                Broadcast<4>,
                m![{ Symbol<Shard<4>> }, { Symbol<Pieces<C4LocalRows, 4>> }],
            >()
        });

    reduce_peers(device, state, n_local);
}

fn reduce_peers(device: &mut Device, state: &mut Exact43State, n_local: usize) {
    type GCl = m![GlobalWave / 128];
    type GSl = m![1 # 16, GlobalWave % 128 / 8];
    let local_waves = (n_local + GlobalWave::SIZE - 1) / GlobalWave::SIZE;
    let peer_waves = C4LocalRows::SIZE / GlobalWave::SIZE;
    let gm_v = unsafe {
        state
            .gathered_max_f32
            .view()
            .reshape::<Chips, m![HeadPeer4, { Symbol<Pieces<C4LocalRows, 4>> } / 256, GlobalWave]>()
    };
    let gr_v = unsafe {
        state
            .gathered_argmax_i32
            .view()
            .reshape::<Chips, m![HeadPeer4, { Symbol<Pieces<C4LocalRows, 4>> } / 256, GlobalWave]>()
    };
    for peer in 0..HeadPeer4::SIZE {
        for lw in 0..local_waves {
            let wave = peer * peer_waves + lw;
            let mut m_dm: DmTensor<f32, Chips, GCl, GSl, m![HeadPeer4, GlobalWave % 8]> =
                DmTensor::new();
            let mut r_dm: DmTensor<i32, Chips, GCl, GSl, m![HeadPeer4, GlobalWave % 8]> =
                DmTensor::new();
            #[unroll]
            for p in 0..4 {
                gm_v.clone()
                    .tile::<m![HeadPeer4], 1, m![HeadPeer4 = 1 # 4, { Symbol<Pieces<C4LocalRows, 4>> } / 256, GlobalWave]>(p)
                    .tile::<m![{ Symbol<Pieces<C4LocalRows, 4>> } / 256], 1, m![HeadPeer4 = 1 # 4, { Symbol<Pieces<C4LocalRows, 4>> } / 256 = 1 # ({ Symbol<Pieces<C4LocalRows, 4>> } / 256), GlobalWave]>(wave)
                    .to_dm_view(&mut device.tdma, m_dm.view_mut().tile::<m![HeadPeer4], 1, m![HeadPeer4 = 1 #{!} 4, GlobalWave % 8]>(p));
                gr_v.clone()
                    .tile::<m![HeadPeer4], 1, m![HeadPeer4 = 1 # 4, { Symbol<Pieces<C4LocalRows, 4>> } / 256, GlobalWave]>(p)
                    .tile::<m![{ Symbol<Pieces<C4LocalRows, 4>> } / 256], 1, m![HeadPeer4 = 1 # 4, { Symbol<Pieces<C4LocalRows, 4>> } / 256 = 1 # ({ Symbol<Pieces<C4LocalRows, 4>> } / 256), GlobalWave]>(wave)
                    .to_dm_view(&mut device.tdma, r_dm.view_mut().tile::<m![HeadPeer4], 1, m![HeadPeer4 = 1 #{!} 4, GlobalWave % 8]>(p));
            }
            let g_max: DmTensor<f32, Chips, GCl, GSl, m![GlobalWave % 8]> = device
                .main
                .begin(m_dm.view())
                .fetch::<m![HeadPeer4], m![GlobalWave % 8]>()
                .collect::<m![HeadPeer4], m![GlobalWave % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![HeadPeer4, GlobalWave % 8 / 4], m![GlobalWave % 4]>()
                .vector_intra_slice_reduce::<HeadPeer4, m![GlobalWave % 8 / 4], m![GlobalWave % 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_widen_concat::<m![1], m![GlobalWave % 8]>()
                .vector_final()
                .commit_trim::<m![GlobalWave % 8]>()
                .commit();
            let g_max_vrf: VrfTensor<f32, Chips, GCl, GSl, m![GlobalWave % 8]> = device
                .sub
                .begin(g_max.view())
                .fetch::<m![1], m![GlobalWave % 8]>()
                .collect::<m![1], m![GlobalWave % 8]>()
                .to_vrf();
            let r_vrf: VrfTensor<i32, Chips, GCl, GSl, m![HeadPeer4, GlobalWave % 8]> = device
                .sub
                .begin(r_dm.view())
                .fetch::<m![HeadPeer4], m![GlobalWave % 8]>()
                .collect::<m![HeadPeer4], m![GlobalWave % 8]>()
                .to_vrf();
            drop(r_dm);
            let diff: DmTensor<f32, Chips, GCl, GSl, m![HeadPeer4, GlobalWave % 8]> = device
                .main
                .begin(m_dm.view())
                .fetch::<m![HeadPeer4], m![GlobalWave % 8]>()
                .collect::<m![HeadPeer4], m![GlobalWave % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![HeadPeer4, GlobalWave % 8 / 4], m![GlobalWave % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &g_max_vrf)
                .vector_widen_concat::<m![HeadPeer4], m![GlobalWave % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, 0.0_f32)
                .vector_final()
                .commit_trim::<m![GlobalWave % 8]>()
                .commit();
            drop(m_dm);
            drop(g_max_vrf);
            let g_rev: DmTensor<i32, Chips, GCl, GSl, m![GlobalWave % 8]> = device
                .main
                .begin(diff.view())
                .fetch::<m![HeadPeer4], m![GlobalWave % 8]>()
                .collect::<m![HeadPeer4], m![GlobalWave % 8]>()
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
                    Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &r_vrf),
                )
                .vector_narrow_split::<m![HeadPeer4, GlobalWave % 8 / 4], m![GlobalWave % 4]>()
                .vector_intra_slice_reduce::<HeadPeer4, m![GlobalWave % 8 / 4], m![GlobalWave % 4]>(
                    IntraSliceReduceOpI32::Max,
                )
                .vector_widen_concat::<m![1], m![GlobalWave % 8]>()
                .vector_final()
                .commit_trim::<m![GlobalWave % 8]>()
                .commit();
            drop(diff);
            drop(r_vrf);
            let g_id: DmTensor<i32, Chips, GCl, GSl, m![GlobalWave % 8]> = device
                .main
                .begin(g_rev.view())
                .fetch::<m![1], m![GlobalWave % 8]>()
                .collect::<m![1], m![GlobalWave % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp_with_mode(
                    FxpBinaryOp::SubFxp,
                    BinaryArgMode::Mode10,
                    MAX_PADDED_VOCAB_ID,
                )
                .vector_final()
                .commit_trim::<m![GlobalWave % 8]>()
                .commit();
            drop(g_rev);
            g_max.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    state
                        .global_max_f32
                        .view_mut()
                        .reshape::<Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> } / 256, GlobalWave]>(
                        )
                }
                .tile::<m![{ Symbol<Pieces<C4LocalRows, 4>> } / 256], 1, m![
                    { Symbol<Pieces<C4LocalRows, 4>> } / 256 = 1
                        #{!} ({ Symbol<Pieces<C4LocalRows, 4>> } / 256),
                    GlobalWave
                ]>(wave),
            );
            g_id.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    state
                        .global_argmax_i32
                        .view_mut()
                        .reshape::<Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> } / 256, GlobalWave]>(
                        )
                }
                .tile::<m![{ Symbol<Pieces<C4LocalRows, 4>> } / 256], 1, m![
                    { Symbol<Pieces<C4LocalRows, 4>> } / 256 = 1
                        #{!} ({ Symbol<Pieces<C4LocalRows, 4>> } / 256),
                    GlobalWave
                ]>(wave),
            );
            drop(g_max);
            drop(g_id);
        }
    }
}
