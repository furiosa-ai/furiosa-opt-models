//! Single-launch 28-layer Qwen3-TTS 1.7B Talker schedule for 4-PE half-chip
//! (`#[device(chip = 1, pe = 4)]`, 1 cluster = 256 slices, `B = 32` streams, `Tile32 = 32` prefill
//! blocks, `cap = 2304`, `8.45 GiB` dense chunked KV cache per replica).
//!
//! Uses 1-cluster `Broadcast1` BF16 GEMMs (`InnerTime = 64`), single-pass `8 KB` VRF fused
//! residual (`SingleDenseHalfResidual`) and SwiGLU (`SingleDenseSwiGlu`), block-contiguous
//! `Blk64`/`Blk128` activations (`4 KB`/`8 KB` linear stores), zero-HBM-roundtrip 32-way in-DM
//! `rms_norm_blk32`, hoisted attention constants, and cross-layer weight DMA prefetch.

use super::common::*;
use crate::models::decoder::attention::Head;
use crate::models::decoder::attention::qwen3_tts::Talked;
use crate::models::decoder::attention::qwen3_tts::pe4::ops::{Tile32, Tiles32};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Active wave counts for the leading (`tile0`) and trailing (`last`) 32-row tiles.
#[derive(Clone, Copy)]
pub(super) struct WaveBounds {
    pub(super) tile0: usize,
    pub(super) last: usize,
}

axes![
    TalkBatch32 = 32,
    PrefillQBatch32 = 32,
    Waves4 = 4,
    Wave8 = 8,
    PrefillRows64 = 64,
    PrefillRows96 = 96,
    PrefillRows128 = 128,
    PrefillRows160 = 160,
    PrefillRows192 = 192,
    NormGroups32 = 32,
    TalkHidden = 2048,
    TalkHalfHidden = 1024,
    OutHalves = 2,
    TalkMlpThird = 2048,
    MlpThirds = 3,
    TalkQueries = 2048,
    TalkKvWidth = 1024,
    TalkQkv = 4096,
    QkvHalves = 2,
    QkvQuarters = 4,
    GateUpSplit = 2,
    TalkInter = 6144,
    TalkKvHeads = 8,
    TalkGroups = 2,
    HalfHead = 64,
    TwoHalves = 2,
    TalkLayers = 28,
    KvChunk = 64,
    MaxKvChunks = 36,
    TalkKvCap = 2304,
    TalkKvSlots32 = 589_824
];

pub type TalkedPad = Talked;

const _: () = assert!(TalkKvCap::SIZE == MaxKvChunks::SIZE * KvChunk::SIZE);
const _: () =
    assert!(TalkKvSlots32::SIZE == TalkKvHeads::SIZE * TalkBatch32::SIZE * TalkKvCap::SIZE);

const _: () = assert!(TalkInter::SIZE == MlpThirds::SIZE * TalkMlpThird::SIZE);
const _: () = assert!(TalkHidden::SIZE == OutHalves::SIZE * TalkHalfHidden::SIZE);
const _: () = assert!(TalkQkv::SIZE == QkvHalves::SIZE * TalkQueries::SIZE);
const _: () = assert!(Talked::SIZE == 3072 && TalkedPad::SIZE == Talked::SIZE);
const _: () = assert!(TalkBatch32::SIZE == Tile32::SIZE);
const _: () = assert!(PrefillQBatch32::SIZE == Tile32::SIZE);
const _: () = assert!(Tile32::SIZE == Waves4::SIZE * Wave8::SIZE);
const _: () = assert!(TalkBatch32::SIZE == Waves4::SIZE * Wave8::SIZE);
pub(super) const ROPE_THETA: f64 = 1_000_000.0;
pub(super) const ATTN_SCALE: f32 = 0.088_388_346; // 1.0 / sqrt(128.0)

pub(super) const MASKED_ATTN: f32 = -1e4;

/// 1/8th of an input width (`OutBlocks=32 x InParts=8 = 256` slices on 1 cluster).
#[derive(Clone, Debug)]
pub struct EighthAxis<A>(PhantomData<A>);

impl<A: AxisName> AxisName for EighthAxis<A> {
    const NAME: Ident = Ident::new("EighthAxis");
    const SIZE: usize = {
        assert!(A::SIZE.is_multiple_of(8));
        A::SIZE / 8
    };
}

pub(super) type EighthOf<A> = Symbol<EighthAxis<A>>;

/// Block-contiguous 64-wide activation `[Tiles32<R>, A / 64, Tile32, A % 64]` (`4 KB` bursts).
pub(super) type Blk64<R, A> = m![{ Tiles32<R> }, A / 64, Tile32, A % 64];

/// Block-contiguous 128-wide activation `[Tiles32<R>, A / 128, Tile32, A % 128]` (`8 KB` bursts,
/// head-aligned for QKV and logits).
pub(super) type Blk128<R, A> = m![{ Tiles32<R> }, A / 128, Tile32, A % 128];

/// Compile-time tile iterator separating prefix (`0..LAST_TILE`), middle (`1..LAST_TILE`),
/// tail (`1..NUM_TILES`), and final (`LAST_TILE`) tiles without emitting empty VISA loops.
pub trait RowTiles32: AxisName {
    const LAST_TILE: usize;
    const NUM_TILES: usize = Self::LAST_TILE + 1;
    fn for_each_prefix_tile(f: impl FnMut(usize));
    fn for_each_tail_tile(f: impl FnMut(usize));
    fn for_each_middle_tile(f: impl FnMut(usize));
}

pub(super) type KvLayerHbm = Hbm1<bf16, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>;
pub(super) type QkvQView<'a, R> =
    HbmV1<'a, bf16, m![{ Tiles32<R> }, QkvHalves, TalkKvHeads, TalkGroups, Waves4, Wave8, Head]>;
pub(super) type QkvKvView<'a, R> =
    HbmV1<'a, bf16, m![{ Tiles32<R> }, QkvQuarters, TalkKvHeads, Waves4, Wave8, Head]>;
pub(super) type AttnAllHbm<R> =
    Hbm1<bf16, m![{ Tiles32<R> }, TalkKvHeads, TalkGroups, TwoHalves, Waves4, Wave8, HalfHead]>;

macro_rules! impl_row_tiles_32 {
    ($ty:ty, $last:expr, prefix: [$($p:expr),*], tail: [$($t:expr),*], mid: [$($m:expr),*]) => {
        impl RowTiles32 for $ty {
            const LAST_TILE: usize = $last;
            fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
                $(f($p);)*
                let _ = &mut f;
            }
            fn for_each_tail_tile(mut f: impl FnMut(usize)) {
                $(f($t);)*
                let _ = &mut f;
            }
            fn for_each_middle_tile(mut f: impl FnMut(usize)) {
                $(f($m);)*
                let _ = &mut f;
            }
        }
    };
}

impl_row_tiles_32!(TalkBatch32, 0, prefix: [], tail: [], mid: []);

impl_row_tiles_32!(PrefillQBatch32, 0, prefix: [], tail: [], mid: []);

impl_row_tiles_32!(PrefillRows64, 1, prefix: [0], tail: [1], mid: []);

impl_row_tiles_32!(PrefillRows96, 2, prefix: [0, 1], tail: [1, 2], mid: [1]);

impl_row_tiles_32!(PrefillRows128, 3, prefix: [0, 1, 2], tail: [1, 2, 3], mid: [1, 2]);

impl_row_tiles_32!(PrefillRows160, 4, prefix: [0, 1, 2, 3], tail: [1, 2, 3, 4], mid: [1, 2, 3]);

impl_row_tiles_32!(PrefillRows192, 5, prefix: [0, 1, 2, 3, 4], tail: [1, 2, 3, 4, 5], mid: [1, 2, 3, 4]);

/// Multi-tile row axis usable with [`FastTalkerPe4MixedLaunch`]: tile `0` carries decode slots
/// (`<= 32` rows) and tiles `1..NUM_TILES` carry prefill blocks (`32..=160` rows).
pub trait MixedRowTiles32: RowTiles32 {
    /// Invoke `f(tile)` for each full prefill tile (`1..LAST_TILE`).
    fn for_each_prefill_block(f: impl FnMut(usize));
}

macro_rules! impl_mixed_row_tiles_32 {
    ($($ty:ty => [$($b:expr),*]),+ $(,)?) => {$(
        impl MixedRowTiles32 for $ty {
            fn for_each_prefill_block(mut f: impl FnMut(usize)) {
                $(f($b);)*
                let _ = &mut f;
            }
        }
    )+};
}

impl_mixed_row_tiles_32!(
    PrefillRows64 => [],
    PrefillRows96 => [1],
    PrefillRows128 => [1, 2],
    PrefillRows160 => [1, 2, 3],
    PrefillRows192 => [1, 2, 3, 4],
);

macro_rules! dispatch_row_tiles {
    ($R:ty, $TILE0_DYNAMIC:expr, $LAST_DYNAMIC:expr, $tile0_waves:expr, $last_waves:expr, $run_full:expr, $run_waves:expr) => {
        if $TILE0_DYNAMIC && $LAST_DYNAMIC {
            $run_waves(0, $tile0_waves);
            <$R>::for_each_middle_tile(|tile| $run_full(tile));
            $run_waves(<$R>::LAST_TILE, $last_waves);
        } else if $TILE0_DYNAMIC {
            $run_waves(0, $tile0_waves);
            <$R>::for_each_tail_tile(|tile| $run_full(tile));
        } else if $LAST_DYNAMIC {
            <$R>::for_each_prefix_tile(|tile| $run_full(tile));
            $run_waves(<$R>::LAST_TILE, $last_waves);
        } else {
            $run_full(0);
            <$R>::for_each_tail_tile(|tile| $run_full(tile));
        }
    };
}

/// Wave-sliced single-tile HBM -> DM load for tile 0 when `TILE0_DYNAMIC && !LAST_DYNAMIC`,
/// or full bulk contiguous HBM -> DM load otherwise.
macro_rules! tile32 {
    (ro $v:expr, $R:ident, $t:expr, $($rest:tt)+) => {
        $v.tile::<m![{ Tiles32<$R> }], 1, m![{ Tiles32<$R> } = 1 # ({ Tiles32<$R> }), $($rest)+]>($t)
    };
    (mut $v:expr, $R:ident, $t:expr, $($rest:tt)+) => {
        $v.tile::<m![{ Tiles32<$R> }], 1, m![{ Tiles32<$R> } = 1 #{!} ({ Tiles32<$R> }), $($rest)+]>($t)
    };
}

macro_rules! tile32_w {
    (ro $v:expr, $R:ident, $t:expr, $w:tt, [$($pre:tt)*], [$($post:tt)+]) => {
        tile32!(ro $v, $R, $t, $($pre)* Waves4, $($post)+)
            .tile::<m![Waves4], $w, m![{ Tiles32<$R> } = 1 # ({ Tiles32<$R> }), $($pre)* Waves4 = $w # 4, $($post)+]>(0)
    };
    (mut $v:expr, $R:ident, $t:expr, $w:tt, [$($pre:tt)*], [$($post:tt)+]) => {
        tile32!(mut $v, $R, $t, $($pre)* Waves4, $($post)+)
            .tile::<m![Waves4], $w, m![{ Tiles32<$R> } = 1 #{!} ({ Tiles32<$R> }), $($pre)* Waves4 = $w #{!} 4, $($post)+]>(0)
    };
}

macro_rules! talk_load_tile0_or_all {
    (
        $device:expr, $src:expr, $tile0_waves:expr, $R:ident, $TILE0_DYNAMIC:expr, $LAST_DYNAMIC:expr,
        dm_sl: $dm_sl:ty,
        src_pre: [$($sp:tt)+], src_post: [$($sq:tt)+],
        dst_pre: [$($dp:tt)*], dst_post: [$($dq:tt)+]
    ) => {
        if const { $TILE0_DYNAMIC && !$LAST_DYNAMIC } {
            let mut dst_all: Dm1<bf16, $dm_sl, m![{ Tiles32<$R> }, $($dp)* Waves4, $($dq)+]> = DmTensor::new();
            macro_rules! load_w {
                ($w:tt) => {
                    tile32_w!(ro $src, $R, 0, $w, [$($sp)+,], [$($sq)+]).to_dm_view(
                        &mut $device.tdma,
                        tile32_w!(mut dst_all.view_mut(), $R, 0, $w, [$($dp)*], [$($dq)+]),
                    )
                };
            }
            waves_1234!(
                @call $tile0_waves, load_w,
                tile32!(ro $src, $R, 0, $($sp)+, Waves4, $($sq)+)
                    .to_dm_view(&mut $device.tdma, tile32!(mut dst_all.view_mut(), $R, 0, $($dp)* Waves4, $($dq)+))
            );
            dst_all
        } else {
            $src.to_dm(&mut $device.tdma)
        }
    };
}

mod attention;
mod decode;
mod fused;
mod mixed;
mod norm;
mod prefill;
mod proj;
mod weights;

pub use decode::FastTalkerPe4DecodeLaunch;
pub use fused::{SingleDenseHalfResidual, SingleDenseSwiGlu};
pub use mixed::FastTalkerPe4MixedLaunch;
pub use prefill::{FastTalkerPe4PrefillHeadLaunch, FastTalkerPe4PrefillLaunch};
pub use proj::{SingleDenseCodecHead, SingleDenseQkv};
pub use weights::{FastTalkerPe4, FastTalkerPe4Layer, TalkKvPe4, ZeroTalkKvPe4Layer};
