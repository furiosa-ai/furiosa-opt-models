//! 4-PE half-chip (`m![1]`, 256 slices) single-launch ECAPA-TDNN speaker encoder.
//!
//! All 20+ stages (Conv1d(k=5) -> 3x SE-Res2Net(d=2,3,4) -> MFA -> ASP -> FC) execute inside ONE
//! `SpeakerLaunchPe4` device launch with zero host round-trips, zero HBM weight padding, hoisted
//! TRF weights, and `Broadcast1` GEMMs across 256 slices.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::speaker::{Channels, Embedding, Mel};
use crate::tensor::axis;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

pub use weights::{BlockPe4, SpeakerEncoderPe4};

use pool::{fused_asp_scores_and_stats, unweighted_mean_std};
use se::{run_asp_frames, run_asp_stats_const, run_fc};
use tdnn::{run_first, run_mfa_group, run_se_res2net_block};

axes![
    ChannelsOut = 512,
    Parts8 = 8,
    Width64 = 64,
    Width64Out = 64,
    Tap5 = 5,
    Tap3 = 3,
    Three = 3,
    Six = 6,
    Eight = 8,
    Groups66 = 66,
    StatGroups8 = 8
];

type Pe4 = m![1];
type Dm<T, S, E> = DmTensor<T, Chip, Pe4, S, E>;
type Vrf<T, S, E> = VrfTensor<T, Chip, Pe4, S, E>;
type Trf<T, S, L, E> = TrfTensor<T, Chip, Pe4, S, L, E>;
type Hbm<T, E> = HbmTensor<T, Chip, E>;
type HbmV<'a, T, E> = HbmTensorView<'a, T, Chip, E>;
type HbmVMut<'a, T, E> = HbmTensorViewMut<'a, T, Chip, E>;

/// Launch span of mel frames on 4-PE (`512`, `768`, `1024`, or `2048`).
/// `TinyPe4`, `MidPe4`, and `ShortPe4` run in a single tile (`Tiles = 1`); `LongPe4` uses two
/// `1024`-frame tiles for large convolutions and one tile for Res2Net.
pub trait SpanPe4: Send + Sync + 'static {
    type Frames: AxisName + Send + Sync;
    type Tile: AxisName + Send + Sync;
    type ExtFirst: AxisName + Send + Sync;
    type FramedRes: AxisName + Send + Sync;
    type ExtRes: AxisName + Send + Sync;
}

pub struct TinyPe4;
pub struct MidPe4;
pub struct ShortPe4;
pub struct LongPe4;

macro_rules! impl_span_pe4 {
    ($name:ident, $frames:literal, $tile:literal, $ext_f:literal, $fres:literal, $eres:literal) => {
        impl SpanPe4 for $name {
            type Frames = axis::Rows<$frames>;
            type Tile = axis::Rows<$tile>;
            type ExtFirst = axis::Rows<$ext_f>;
            type FramedRes = axis::Rows<$fres>;
            type ExtRes = axis::Rows<$eres>;
        }
    };
}

impl_span_pe4!(TinyPe4, 512, 512, 36, 528, 16);
impl_span_pe4!(MidPe4, 768, 768, 52, 792, 20);
impl_span_pe4!(ShortPe4, 1024, 1024, 68, 1056, 24);
impl_span_pe4!(LongPe4, 2048, 1024, 68, 2112, 40);

#[derive(Clone, Debug)]
struct TilesAxis<R, T>(PhantomData<(R, T)>);
impl<R: AxisName, T: AxisName> AxisName for TilesAxis<R, T> {
    const NAME: Ident = Ident::new("TilesAxis");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(T::SIZE));
        R::SIZE / T::SIZE
    };
}
type Tiles<R, T> = Symbol<TilesAxis<R, T>>;

#[derive(Clone, Debug)]
struct DivAxis<A, const D: usize>(PhantomData<A>);
impl<A: AxisName, const D: usize> AxisName for DivAxis<A, D> {
    const NAME: Ident = Ident::new("DivAxis");
    const SIZE: usize = {
        assert!(A::SIZE.is_multiple_of(D));
        A::SIZE / D
    };
}
type Div<A, const D: usize> = Symbol<DivAxis<A, D>>;

type StatSl<T> = m![Channels / 16, T / ({ Div<T, 8> })];
type StatAll = m![Channels / 16, StatGroups8];
type StatRed = m![Channels / 16, 1 # 8];
type ChVec<S> = Dm<f32, S, m![Channels % 16]>;
type ChVrf<S> = Vrf<f32, S, m![Channels % 16]>;
type StatDm<T, D> = Dm<D, StatSl<T>, m![T % ({ Div<T, 8> }), Channels % 16]>;
type MaskDm<T> = Dm<f32, StatSl<T>, m![T % ({ Div<T, 8> }), 1 # 8]>;
type MaskVrf<T> = Vrf<f32, StatSl<T>, m![T % ({ Div<T, 8> }), 1 # 8]>;
type ChLanes = m![Channels % 16 / 8];
type Ch8 = m![Channels % 8];

/// Host-prepared inputs for [`SpeakerLaunchPe4`], aliased from one single PDMA upload buffer.
#[derive(DeviceSend)]
pub struct SpeakerInputsPe4<'a, S: SpanPe4> {
    pub mels_body: &'a HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Mel]>,
    pub mels_halo: &'a HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Mel]>,
    pub mean_mask: &'a HbmTensor<f32, Chip, m![{ Symbol<S::Frames> }, 1 # 8]>,
    pub live_mask: &'a HbmTensor<f32, Chip, m![{ Symbol<S::Frames> }, 1 # 8]>,
    pub score_mask: &'a HbmTensor<f32, Chip, m![{ Symbol<S::Frames> }, 1 # 8]>,
    /// 8 source byte offsets (`4` left reflect + `4` right reflect) inside a framed Res2Net part.
    pub reflect_src: &'a HbmTensor<i32, Chip, m![Eight]>,
    /// 8 destination byte offsets (`0..4` + `4+live..4+live+4`) inside a framed Res2Net part.
    pub reflect_dst: &'a HbmTensor<i32, Chip, m![Eight]>,
}

/// Single-launch 4-PE ECAPA-TDNN module: returns `[2048]` BF16 speaker embedding directly in HBM.
#[derive(DeviceSend)]
pub struct SpeakerLaunchPe4<'a, S: SpanPe4> {
    pub encoder: &'a SpeakerEncoderPe4,
    pub marker: PhantomData<S>,
}

impl<X, S: SpanPe4> !Op<X> for SpeakerLaunchPe4<'_, S> {}

macro_rules! impl_speaker_launch {
    ($span:ty, $frames:literal, $rw_first:literal, $rw_res:literal, $rw_stat:literal) => {
        impl<'x, E> Module<SpeakerInputsPe4<'x, $span>, E, &mut ()>
            for SpeakerLaunchPe4<'_, $span>
        {
            type Output = Hbm<bf16, m![Embedding]>;
            fn forward(
                &self,
                device: &mut Device,
                _: E,
                _: &mut (),
                inputs: SpeakerInputsPe4<'x, $span>,
            ) -> Self::Output {
                run_speaker_pe4::<$span, $frames, $rw_first, $rw_res, $rw_stat>(
                    self.encoder,
                    device,
                    inputs,
                )
            }
        }
    };
}

impl_speaker_launch!(TinyPe4, 512, 32, 8, 64);
impl_speaker_launch!(MidPe4, 768, 48, 12, 96);
impl_speaker_launch!(ShortPe4, 1024, 64, 16, 128);
impl_speaker_launch!(LongPe4, 2048, 64, 32, 128);

// ---------------------------------------------------------------------------
// Internal DRY macros & stat helpers
// ---------------------------------------------------------------------------

macro_rules! tile_rt {
    ($v:expr, $at:expr, $r:ident, $t:ident, $($ch:tt)+) => {
        ($v).tile::<m![{ Tiles<$r, $t> }], 1, m![{ Tiles<$r, $t> } = 1 # ({ Tiles<$r, $t> }), $t, $($ch)+]>($at)
    };
    (mut $v:expr, $at:expr, $r:ident, $t:ident, $($ch:tt)+) => {
        ($v).tile::<m![{ Tiles<$r, $t> }], 1, m![{ Tiles<$r, $t> } = 1 #{!} ({ Tiles<$r, $t> }), $t, $($ch)+]>($at)
    };
}

macro_rules! dm_copy_bf16 {
    ($dev:expr, $src:expr, $dst:expr, $outer:ty, $flit:ty) => {
        $dev.main
            .begin($src)
            .fetch::<$outer, $flit>()
            .collect::<$outer, $flit>()
            .commit_trim::<$flit>()
            .commit_view($dst);
    };
}

// ---------------------------------------------------------------------------
// Broadcast1 Projections (tdnn1, tdnn2, mfa_group, asp_frames)
// ---------------------------------------------------------------------------

macro_rules! load_bias_and_trf {
    (
        $dev:expr, $weight:expr, $bias:expr,
        sl: $sl:ty, red: $red:ty,
        w_dm: $w_dm:ty, w_fetch: $w_fetch:ty, b_dm: $b_dm:ty, b_lanes: $b_lanes:ty,
        in_ax: $in_ax:ident, out_ax: $out_ax:ident
    ) => {{
        let bias_dm: Dm<f32, $red, $b_dm> = ($bias).to_dm(&mut $dev.tdma);
        let bias_vrf: Vrf<f32, $red, $b_dm> = $dev
            .sub
            .begin(bias_dm.view())
            .fetch::<$b_lanes, m![$out_ax % 8]>()
            .collect::<$b_lanes, m![$out_ax % 8]>()
            .to_vrf();
        let w_dm: Dm<bf16, $sl, $w_dm> = ($weight).to_dm(&mut $dev.tdma);
        let w_trf: Trf<bf16, $sl, m![$out_ax % 8], m![{ $w_fetch }, $in_ax % 16 # 16]> =
            $dev.sub
                .begin(w_dm.view())
                .fetch::<m![$out_ax % 8, { $w_fetch }], m![$in_ax % 16]>()
                .collect::<m![$out_ax % 8, { $w_fetch }], m![$in_ax % 16 # 16]>()
                .to_trf();
        drop(w_dm);
        (bias_vrf, w_trf)
    }};
}

macro_rules! broadcast1_body {
    (@ve $dev:expr, $src:expr, $w_trf:expr, $bias_vrf:expr, $sl:ty, $red:ty, $s1:literal, $fetch:ty, $sw:ty, $outer:ty, $time:ty, $in_ax:ident, $out_ax:ident) => {
        $dev.main
            .begin($src.view())
            .fetch::<$fetch, m![$in_ax % 16]>()
            .switch::<$sl, $sw>(SwitchConfig::Broadcast1 { slice1: $s1, slice0: 8 })
            .collect::<$sw, m![$in_ax % 16 # 16]>()
            .contract_outer::<$outer, m![$in_ax % 16 # 16], _, _, _>(&$w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<$time>()
            .contract_lane::<$time, m![$out_ax % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<$red, $time>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &$bias_vrf)
            .vector_clip(ClipBinaryOpF32::Max, 0.0_f32)
            .vector_final()
    };
    ($dev:expr, $src:expr, $w_trf:expr, $bias_vrf:expr, sl: $sl:ty, red: $red:ty, slice1: $s1:literal, fetch: $fetch:ty, sw: $sw:ty, outer: $outer:ty, time: $time:ty, in_ax: $in_ax:ident, out_ax: $out_ax:ident, mode: bf16_relu) => {
        broadcast1_body!(@ve $dev, $src, $w_trf, $bias_vrf, $sl, $red, $s1, $fetch, $sw, $outer, $time, $in_ax, $out_ax)
            .cast::<bf16, m![$out_ax % 8 # 16]>()
            .commit_trim::<m![$out_ax % 8]>()
            .commit()
    };
    ($dev:expr, $src:expr, $w_trf:expr, $bias_vrf:expr, sl: $sl:ty, red: $red:ty, slice1: $s1:literal, fetch: $fetch:ty, sw: $sw:ty, outer: $outer:ty, time: $time:ty, in_ax: $in_ax:ident, out_ax: $out_ax:ident, mode: f32_relu) => {
        broadcast1_body!(@ve $dev, $src, $w_trf, $bias_vrf, $sl, $red, $s1, $fetch, $sw, $outer, $time, $in_ax, $out_ax)
            .commit_trim::<m![$out_ax % 8]>()
            .commit()
    };
}

// ---------------------------------------------------------------------------
// 1-Row Vector Projections (squeeze, excite, asp_stats_const, fc)
// ---------------------------------------------------------------------------

macro_rules! vec_proj {
    (
        $dev:expr, $w:expr, $b:expr, $x:expr,
        sl: $sl:ty, red: $red:ty,
        w_dm: $w_dm:ty, x_dm: $x_dm:ty, b_dm: $b_dm:ty,
        b_lanes: $b_lanes:ty, w_fetch: $w_fetch:ty,
        in_ax: $in_ax:ident, out_ax: $out_ax:ident,
        post: $post:ident
    ) => {{
        let (bias_vrf, w_trf) = load_bias_and_trf!(
            $dev, $w, $b,
            sl: $sl, red: $red,
            w_dm: $w_dm, w_fetch: $w_fetch,
            b_dm: $b_dm, b_lanes: $b_lanes,
            in_ax: $in_ax, out_ax: $out_ax
        );
        let x_dm: Dm<bf16, $sl, $x_dm> = ($x).to_dm(&mut $dev.tdma);
        let ve = $dev
            .main
            .begin(x_dm.view())
            .fetch::<$w_fetch, m![$in_ax % 16]>()
            .collect::<$w_fetch, m![$in_ax % 16 # 16]>()
            .contract_outer::<$w_fetch, m![$in_ax % 16 # 16], _, _, _>(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<$b_lanes>()
            .contract_lane::<$b_lanes, m![$out_ax % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<$red, $b_lanes>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero);
        vec_proj!(@finish ve, bias_vrf, $red, $b_dm, $b_lanes, $out_ax, $post).to_hbm(&mut $dev.tdma)
    }};
    (@finish $ve:ident, $b:ident, $red:ty, $b_dm:ty, $b_lanes:ty, $out_ax:ident, bf16_relu) => {{
        let out: Dm<bf16, $red, $b_dm> = $ve
            .vector_clip(ClipBinaryOpF32::Add, &$b)
            .vector_clip(ClipBinaryOpF32::Max, 0.0_f32)
            .vector_final()
            .cast::<bf16, m![$out_ax % 8 # 16]>()
            .commit_trim::<m![$out_ax % 8]>()
            .commit();
        out
    }};
    (@finish $ve:ident, $b:ident, $red:ty, $b_dm:ty, $b_lanes:ty, $out_ax:ident, bf16_bias) => {{
        let out: Dm<bf16, $red, $b_dm> = $ve
            .vector_clip(ClipBinaryOpF32::Add, &$b)
            .vector_final()
            .cast::<bf16, m![$out_ax % 8 # 16]>()
            .commit_trim::<m![$out_ax % 8]>()
            .commit();
        out
    }};
    (@finish $ve:ident, $b:ident, $red:ty, $b_dm:ty, $b_lanes:ty, $out_ax:ident, f32_bias) => {{
        let out: Dm<f32, $red, $b_dm> = $ve
            .vector_clip(ClipBinaryOpF32::Add, &$b)
            .vector_final()
            .commit_trim::<m![$out_ax % 8]>()
            .commit();
        out
    }};
    (@finish $ve:ident, $b:ident, $red:ty, $b_dm:ty, $b_lanes:ty, $out_ax:ident, f32_sigmoid) => {{
        let out: Dm<f32, $red, $b_dm> = $ve
            .vector_narrow_split::<m![$out_ax % 16 / 4], m![$out_ax % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &$b)
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_widen_concat::<$b_lanes, m![$out_ax % 8]>()
            .vector_final()
            .commit_trim::<m![$out_ax % 8]>()
            .commit();
        out
    }};
}

mod pool;
mod se;
mod tdnn;
mod weights;

fn run_speaker_pe4<
    S: SpanPe4,
    const FRAMES: usize,
    const RW_FIRST: usize,
    const RW_RES: usize,
    const RW_STAT: usize,
>(
    enc: &SpeakerEncoderPe4,
    device: &mut Device,
    inputs: SpeakerInputsPe4<'_, S>,
) -> Hbm<bf16, m![Embedding]> {
    let x0 = run_first::<S::Frames, S::Tile, S::ExtFirst, RW_FIRST>(
        device,
        &enc.first_w,
        &enc.first_b,
        inputs.mels_body,
        inputs.mels_halo,
    );
    let b1 = run_se_res2net_block::<
        S::Frames,
        S::Tile,
        S::FramedRes,
        S::ExtRes,
        FRAMES,
        RW_RES,
        RW_STAT,
        2,
    >(
        device,
        &enc.blocks[0],
        &x0,
        inputs.mean_mask,
        inputs.reflect_src,
        inputs.reflect_dst,
    );
    drop(x0);
    let b2 = run_se_res2net_block::<
        S::Frames,
        S::Tile,
        S::FramedRes,
        S::ExtRes,
        FRAMES,
        RW_RES,
        RW_STAT,
        3,
    >(
        device,
        &enc.blocks[1],
        &b1,
        inputs.mean_mask,
        inputs.reflect_src,
        inputs.reflect_dst,
    );
    let b3 = run_se_res2net_block::<
        S::Frames,
        S::Tile,
        S::FramedRes,
        S::ExtRes,
        FRAMES,
        RW_RES,
        RW_STAT,
        4,
    >(
        device,
        &enc.blocks[2],
        &b2,
        inputs.mean_mask,
        inputs.reflect_src,
        inputs.reflect_dst,
    );

    let agg0 =
        run_mfa_group::<S::Frames, S::Tile>(device, &enc.mfa_w[0], &enc.mfa_b[0], [&b1, &b2, &b3]);
    let agg1 =
        run_mfa_group::<S::Frames, S::Tile>(device, &enc.mfa_w[1], &enc.mfa_b[1], [&b1, &b2, &b3]);
    let agg2 =
        run_mfa_group::<S::Frames, S::Tile>(device, &enc.mfa_w[2], &enc.mfa_b[2], [&b1, &b2, &b3]);
    drop(b1);
    drop(b2);
    drop(b3);

    let mut unwt_stats: Hbm<bf16, m![Six, Channels]> = HbmTensor::new();
    let aggs = [&agg0, &agg1, &agg2];
    #[unroll]
    for k in 0..3 {
        let (m_k, s_k) =
            unweighted_mean_std::<S::Frames, S::Tile>(device, aggs[k], inputs.mean_mask);
        m_k.view().to_hbm_view(
            &mut device.tdma,
            unwt_stats
                .view_mut()
                .tile::<m![Six], 1, m![Six = 1 #{!} 6, Channels]>(k),
        );
        s_k.view().to_hbm_view(
            &mut device.tdma,
            unwt_stats
                .view_mut()
                .tile::<m![Six], 1, m![Six = 1 #{!} 6, Channels]>(3 + k),
        );
    }

    let const_vec = run_asp_stats_const(device, &enc.asp_stats_w, &enc.asp_tdnn_b, &unwt_stats);
    drop(unwt_stats);
    let attn_hidden =
        run_asp_frames::<S::Frames, S::Tile>(device, &enc.asp_frames_w, &const_vec, aggs);
    drop(const_vec);

    let mut pooled: Hbm<bf16, m![Six, Channels]> = HbmTensor::new();
    #[unroll]
    for k in 0..3 {
        let (wm_k, ws_k) = fused_asp_scores_and_stats::<S::Frames, S::Tile, RW_STAT>(
            device,
            &enc.asp_scores_w[k],
            &enc.asp_scores_b[k],
            &attn_hidden,
            aggs[k],
            inputs.score_mask,
            inputs.live_mask,
        );
        wm_k.view().to_hbm_view(
            &mut device.tdma,
            pooled
                .view_mut()
                .tile::<m![Six], 1, m![Six = 1 #{!} 6, Channels]>(k),
        );
        ws_k.view().to_hbm_view(
            &mut device.tdma,
            pooled
                .view_mut()
                .tile::<m![Six], 1, m![Six = 1 #{!} 6, Channels]>(3 + k),
        );
    }
    drop(attn_hidden);
    drop(agg0);
    drop(agg1);
    drop(agg2);

    run_fc(device, &enc.fc_w, &enc.fc_b, &pooled)
}
