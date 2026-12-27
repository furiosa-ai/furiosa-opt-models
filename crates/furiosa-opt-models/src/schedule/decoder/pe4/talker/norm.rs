//! Block-contiguous activation layout conversion, in-DM RMSNorm, RoPE hoisting,
//! head norm + RoPE, and post-attention MLP helpers for the 4-PE Talker.

use super::super::common::*;
use super::fused::{HalfResWeightDm32, SingleDenseSwiGlu};
use super::weights::{
    BlkNormLanesW, BlkNormReducedW, BlkNormSlices32, BlkNormSlicesW, FastTalkerPe4,
    FastTalkerPe4Layer, PrefillAttnSlices32,
};
use super::{
    Blk64, Blk128, HalfHead, PrefillQBatch32, QkvKvView, QkvQView, RowTiles32, TalkBatch32,
    TalkHidden, TalkLayers, TalkQkv, TalkQueries, Tile32, TwoHalves, Wave8, WaveBounds, Waves4,
};
use crate::Op;
use crate::models::decoder::attention::Head;
use crate::models::decoder::attention::qwen3_tts::pe4::ops::{GatherPe4, RowTiles32Axis, Tiles32};
use crate::ops::normalization::{Lanes, Root, Scale, Squares};
use furiosa_opt_std::prelude::*;

pub(super) type RopeBlocks<'a, R> = HbmV1<'a, bf16, m![{ Tiles32<R> }, PrefillQBatch32, HalfHead]>;
pub(super) type PosBlocks<'a, R> = HbmV1<'a, i32, m![{ Tiles32<R> }, PrefillQBatch32]>;

pub(super) fn hoist_rope_pos_dm<R: AxisName>(
    model: &FastTalkerPe4,
    device: &mut Device,
    rope_offsets: &Hbm1<i32, m![R]>,
    positions: &Hbm1<i32, m![R]>,
) -> (
    Hbm1<bf16, m![R, HalfHead]>,
    Hbm1<bf16, m![R, HalfHead]>,
    Dm1<bf16, PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    Dm1<bf16, PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    Dm1<i32, PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]>,
) {
    let cos_all: Hbm1<bf16, m![R, HalfHead]> =
        Op::forward(&GatherPe4, &mut *device, (&model.rope_cos, rope_offsets));
    let sin_all: Hbm1<bf16, m![R, HalfHead]> =
        Op::forward(&GatherPe4, &mut *device, (&model.rope_sin, rope_offsets));
    // SAFETY: `R == Tiles32<R> * PrefillQBatch32`.
    let cos_blocks: RopeBlocks<'_, R> = unsafe { cos_all.view().reshape() };
    let sin_blocks: RopeBlocks<'_, R> = unsafe { sin_all.view().reshape() };
    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
    let pos_blocks: PosBlocks<'_, R> = unsafe { positions.view().reshape() };
    let cos_all_dm = cos_blocks.to_dm(&mut device.tdma);
    let sin_all_dm = sin_blocks.to_dm(&mut device.tdma);
    let pos_all_dm = hoist_pos_blocks::<R>(device, &pos_blocks);
    (cos_all, sin_all, cos_all_dm, sin_all_dm, pos_all_dm)
}

pub(super) fn rowmajor_to_blk32_impl<
    R: RowTiles32,
    const TILE0_DYNAMIC: bool,
    const LAST_DYNAMIC: bool,
>(
    device: &mut Device,
    input: &Hbm1<bf16, m![R, TalkHidden]>,
    tile0_waves: usize,
    last_waves: usize,
) -> Hbm1<bf16, Blk64<R, TalkHidden>> {
    // SAFETY: `R == Tiles32<R> * Waves4 * Wave8`.
    let x_w: HbmV1<'_, bf16, m![{ Tiles32<R> }, Waves4, Wave8, TalkHidden]> =
        unsafe { input.view().reshape() };
    let mut out_w: Hbm1<bf16, m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64]> =
        HbmTensor::new();

    macro_rules! copy_full {
        ($tile:expr) => {{
            let dm: Dm1<bf16, BlkNormSlicesW, m![Wave8 % 4, TalkHidden % 64]> = tile32!(ro x_w, R, $tile, Waves4, Wave8, TalkHidden)
                .to_dm(&mut device.tdma);
            dm.view().to_hbm_view(
                &mut device.tdma,
                tile32!(mut out_w.view_mut(), R, $tile, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64),
            );
        }};
    }
    macro_rules! copy_partial_w {
        ($tile:expr, $w:tt) => {{
            let mut dm: Dm1<bf16, BlkNormSlicesW, m![Wave8 % 4, TalkHidden % 64]> = DmTensor::new();
            tile32_w!(ro x_w, R, $tile, $w, [], [Wave8, TalkHidden]).to_dm_view(
                &mut device.tdma,
                dm.view_mut().slice_tile::<m![Waves4], $w, m![Waves4 = $w #{!} 4, Wave8 / 4, TalkHidden / 64]>(0),
            );
            dm.view()
                .slice_tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8 / 4, TalkHidden / 64]>(0)
                .to_hbm_view(&mut device.tdma, tile32_w!(mut out_w.view_mut(), R, $tile, $w, [TalkHidden / 64,], [Wave8, TalkHidden % 64]));
        }};
    }

    dispatch_row_tiles!(
        R,
        TILE0_DYNAMIC,
        LAST_DYNAMIC,
        tile0_waves,
        last_waves,
        (|tile| copy_full!(tile)),
        (|tile, waves| waves_1234!(
            waves,
            copy_partial_w!(tile, 1),
            copy_partial_w!(tile, 2),
            copy_partial_w!(tile, 3),
            copy_full!(tile)
        ))
    );
    // SAFETY: `Waves4 * Wave8 == Tile32`.
    unsafe { out_w.reshape() }
}

pub(super) fn blk64_to_rowmajor_hidden_r<R: AxisName>(
    device: &mut Device,
    input: &Hbm1<bf16, Blk64<R, TalkHidden>>,
) -> Hbm1<bf16, m![R, TalkHidden]> {
    let mut out_tiled: Hbm1<bf16, m![{ Tiles32<R> }, Tile32, TalkHidden]> = HbmTensor::new();
    #[unroll]
    for tile in 0..RowTiles32Axis::<R>::SIZE {
        let dm: Dm1<bf16, BlkNormSlices32, m![Tile32 % 4, TalkHidden % 64]> = input
            .view()
            .tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 # ({ Tiles32<R> }),
                TalkHidden / 64,
                Tile32,
                TalkHidden % 64
            ]>(tile)
            .to_dm(&mut device.tdma);
        dm.view().to_hbm_view(
            &mut device.tdma,
            tile32!(mut out_tiled.view_mut(), R, tile, Tile32, TalkHidden),
        );
    }
    // SAFETY: `Tiles32<R> * Tile32 == R`.
    unsafe { out_tiled.reshape() }
}

pub(super) fn blk64_to_rowmajor_hidden_waves(
    device: &mut Device,
    input: &Hbm1<bf16, Blk64<TalkBatch32, TalkHidden>>,
    active_waves: usize,
) -> Hbm1<bf16, m![TalkBatch32, TalkHidden]> {
    // SAFETY: `Tiles32<TalkBatch32> == 1`, `Tile32 == Waves4 * Wave8`.
    let in_w: HbmV1<'_, bf16, m![TalkHidden / 64, Waves4, Wave8, TalkHidden % 64]> =
        unsafe { input.view().reshape() };
    let mut dm: Dm1<bf16, BlkNormSlicesW, m![Wave8 % 4, TalkHidden % 64]> = DmTensor::new();
    let mut out_w: Hbm1<bf16, m![Waves4, Wave8, TalkHidden]> = HbmTensor::new();
    macro_rules! copy_rm_w {
        ($w:literal) => {{
            in_w.tile::<m![Waves4], $w, m![TalkHidden / 64, Waves4 = $w # 4, Wave8, TalkHidden % 64]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    dm.view_mut().slice_tile::<m![Waves4], $w, m![Waves4 = $w #{!} 4, Wave8 / 4, TalkHidden / 64]>(0),
                );
            dm.view()
                .slice_tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8 / 4, TalkHidden / 64]>(0)
                .to_hbm_view(
                    &mut device.tdma,
                    out_w.view_mut().tile::<m![Waves4], $w, m![Waves4 = $w #{!} 4, Wave8, TalkHidden]>(0),
                );
        }};
    }
    waves_1234!(@call active_waves, copy_rm_w, {
        in_w.to_dm_view(&mut device.tdma, dm.view_mut());
        dm.view().to_hbm_view(&mut device.tdma, out_w.view_mut());
    });
    // SAFETY: `Waves4 * Wave8 == TalkBatch32`.
    unsafe { out_w.reshape() }
}

pub(super) fn load_blk_norm_vrf_layer(
    device: &mut Device,
    norm_all_dm: &Dm1<bf16, BlkNormSlicesW, m![TalkLayers, TalkHidden % 64]>,
    l: usize,
) -> Vrf1<f32, BlkNormSlicesW, m![TalkHidden % 64]> {
    sub_vrf!(cast device, norm_all_dm .view() .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, TalkHidden % 64]>(l), m![TalkHidden % 64 / 16], m![TalkHidden % 16] => m![TalkHidden % 64 / 8], m![TalkHidden % 8])
}

pub(super) fn load_blk_norm_vrf_hbm(
    device: &mut Device,
    weight: &Hbm1<bf16, m![TalkHidden]>,
) -> Vrf1<f32, BlkNormSlicesW, m![TalkHidden % 64]> {
    let w_dm: Dm1<bf16, BlkNormSlicesW, m![TalkHidden % 64]> = weight.to_dm(&mut device.tdma);
    sub_vrf!(cast device, w_dm.view(), m![TalkHidden % 64 / 16], m![TalkHidden % 16] => m![TalkHidden % 64 / 8], m![TalkHidden % 8])
}

pub(super) fn rms_norm_blk32_core(
    device: &mut Device,
    x_t: DmV1<'_, bf16, BlkNormSlicesW, m![Wave8 % 4, TalkHidden % 64]>,
    w_vrf: &Vrf1<f32, BlkNormSlicesW, m![TalkHidden % 64]>,
) -> Dm1<bf16, BlkNormSlicesW, m![Wave8 % 4, TalkHidden % 64]> {
    let mean: Dm1<f32, BlkNormReducedW, m![Wave8 % 4, 1 # 8]> =
        Squares::<BlkNormLanesW, TalkHidden, m![Wave8 % 4], m![TalkHidden / 64], EPSILON>::of(
            &mut device.main,
            x_t.clone(),
        )
        .vector_inter_slice_reduce::<BlkNormReducedW, m![Wave8 % 4]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: Every slice of a row holds the same all-reduced row mean square.
    let mean: Dm1<f32, BlkNormSlicesW, m![Wave8 % 4, 1 # 8]> = unsafe { mean.reshape() };
    let inv_rms_vrf: Vrf1<f32, BlkNormSlicesW, m![Wave8 % 4, 1 # 8]> =
        Root::<m![Wave8 % 4], m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
    Scale::<BlkNormLanesW>::of(&mut device.main, x_t, &inv_rms_vrf, w_vrf).commit()
}

pub(super) fn rms_norm_blk32_impl<
    R: RowTiles32,
    const TILE0_DYNAMIC: bool,
    const LAST_DYNAMIC: bool,
    N,
>(
    device: &mut Device,
    input: HbmV1<'_, bf16, Blk64<R, TalkHidden>>,
    w_vrf: &Vrf1<f32, BlkNormSlicesW, m![TalkHidden % 64]>,
    tile0_waves: usize,
    last_waves: usize,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Hbm1<bf16, Blk64<R, TalkHidden>>, N) {
    // SAFETY: `Tile32 == Waves4 * Wave8`.
    let x_w: HbmV1<'_, bf16, m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64]> =
        unsafe { input.reshape() };
    let mut x_all: Dm1<bf16, BlkNormSlicesW, m![{ Tiles32<R> }, Wave8 % 4, TalkHidden % 64]> =
        DmTensor::new();
    let mut out_w: Hbm1<bf16, m![{ Tiles32<R> }, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64]> =
        HbmTensor::new();

    macro_rules! load_full {
        ($tile:expr) => {{
            tile32!(ro x_w, R, $tile, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64)
            .to_dm_view(
                &mut device.tdma,
                tile32!(mut x_all.view_mut(), R, $tile, Wave8 % 4, TalkHidden % 64),
            );
        }};
    }
    macro_rules! load_partial_w {
        ($tile:expr, $w:tt) => {{
            tile32_w!(ro x_w, R, $tile, $w, [TalkHidden / 64,], [Wave8, TalkHidden % 64]).to_dm_view(
                &mut device.tdma,
                tile32!(mut x_all.view_mut(), R, $tile, Wave8 % 4, TalkHidden % 64)
                    .slice_tile::<m![Waves4], $w, m![Waves4 = $w #{!} 4, Wave8 / 4, TalkHidden / 64]>(0),
            );
        }};
    }
    dispatch_row_tiles!(
        R,
        TILE0_DYNAMIC,
        LAST_DYNAMIC,
        tile0_waves,
        last_waves,
        (|tile| load_full!(tile)),
        (|tile, waves| waves_1234!(
            waves,
            load_partial_w!(tile, 1),
            load_partial_w!(tile, 2),
            load_partial_w!(tile, 3),
            load_full!(tile)
        ))
    );

    // All inputs are now in DM (`0.5..3 KiB/slice`), so launch the overlapped weight prefetch
    // before running the TU/VE normalization passes across all tiles.
    let prefetched = prefetch(device);

    macro_rules! norm_tile {
        ($tile:expr) => {{
            let x_t = tile32!(ro x_all.view(), R, $tile, Wave8 % 4, TalkHidden % 64);
            // SAFETY: tiling outermost `Tiles32<R>` to 1 leaves contiguous `[Wave8 % 4, TalkHidden % 64]`.
            let x_t_2d: DmV1<'_, bf16, BlkNormSlicesW, m![Wave8 % 4, TalkHidden % 64]> =
                unsafe { x_t.reshape() };
            rms_norm_blk32_core(device, x_t_2d, w_vrf)
        }};
    }
    macro_rules! store_full {
        ($tile:expr, $y_dm:expr) => {{
            $y_dm.view().to_hbm_view(
                &mut device.tdma,
                tile32!(mut out_w.view_mut(), R, $tile, TalkHidden / 64, Waves4, Wave8, TalkHidden % 64),
            );
        }};
    }
    macro_rules! store_partial_w {
        ($tile:expr, $y_dm:expr, $w:tt) => {{
            $y_dm.view().slice_tile::<m![Waves4], $w, m![Waves4 = $w # 4, Wave8 / 4, TalkHidden / 64]>(0)
                .to_hbm_view(&mut device.tdma, tile32_w!(mut out_w.view_mut(), R, $tile, $w, [TalkHidden / 64,], [Wave8, TalkHidden % 64]));
        }};
    }
    dispatch_row_tiles!(
        R,
        TILE0_DYNAMIC,
        LAST_DYNAMIC,
        tile0_waves,
        last_waves,
        (|tile| {
            let y_dm = norm_tile!(tile);
            store_full!(tile, y_dm);
        }),
        (|tile, waves| {
            let y_dm = norm_tile!(tile);
            waves_1234!(
                waves,
                store_partial_w!(tile, y_dm, 1),
                store_partial_w!(tile, y_dm, 2),
                store_partial_w!(tile, y_dm, 3),
                store_full!(tile, y_dm)
            );
        })
    );
    // SAFETY: `Waves4 * Wave8 == Tile32`.
    (unsafe { out_w.reshape() }, prefetched)
}

pub(super) fn rms_norm_blk32_tile0_waves<R: RowTiles32>(
    device: &mut Device,
    input: &Hbm1<bf16, Blk64<R, TalkHidden>>,
    norm: &Hbm1<bf16, m![TalkHidden]>,
    active_waves: usize,
) -> Hbm1<bf16, Blk64<TalkBatch32, TalkHidden>> {
    let w_vrf = load_blk_norm_vrf_hbm(device, norm);
    // SAFETY: tiling outermost `Tiles32<R>` to 1 leaves `Blk64<TalkBatch32, TalkHidden>`.
    let tile0: HbmV1<'_, bf16, Blk64<TalkBatch32, TalkHidden>> = unsafe {
        input
            .view()
            .tile::<m![{ Tiles32<R> }], 1, m![{ Tiles32<R> } = 1 # ({ Tiles32<R> }), TalkHidden / 64, Tile32, TalkHidden % 64]>(0)
            .reshape()
    };
    rms_norm_blk32_impl::<TalkBatch32, true, false, _>(
        device,
        tile0,
        &w_vrf,
        active_waves,
        Waves4::SIZE,
        |_| (),
    )
    .0
}

pub(super) fn load_rope_vrf<S: M>(
    device: &mut Device,
    rope_dm: &Dm1<bf16, S, m![HalfHead]>,
) -> Vrf1<f32, S, m![HalfHead]> {
    sub_vrf!(cast device, rope_dm.view(), m![HalfHead / 16], m![HalfHead % 16] => m![HalfHead / 8], m![HalfHead % 8])
}

pub(super) fn load_rope_vrf_tile<R: AxisName>(
    device: &mut Device,
    rope_all_dm: &Dm1<bf16, PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    b: usize,
) -> Vrf1<f32, PrefillAttnSlices32, m![HalfHead]> {
    device
        .sub
        .begin(rope_all_dm.view().tile::<m![{ Tiles32<R> }], 1, m![
            { Tiles32<R> } = 1 # ({ Tiles32<R> }),
            HalfHead
        ]>(b))
        .fetch::<m![HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf()
}

pub(super) fn hoist_pos_blocks<R: AxisName>(
    device: &mut Device,
    pos_blocks: &HbmV1<'_, i32, m![{ Tiles32<R> }, PrefillQBatch32]>,
) -> Dm1<i32, PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]> {
    let mut pos_all_dm: Dm1<i32, PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]> = DmTensor::new();
    #[unroll]
    for b in 0..RowTiles32Axis::<R>::SIZE {
        let p_b: Dm1<i32, PrefillAttnSlices32, m![1 # 8]> =
            tile32!(ro pos_blocks, R, b, PrefillQBatch32).to_dm(&mut device.tdma);
        vec_main!(device, p_b.view(), m![1], m![1 # 8], TagMode::Zero)
            .commit_trim::<m![1 # 8]>()
            .commit_view(pos_all_dm.view_mut().tile::<m![{ Tiles32<R> }], 1, m![
                { Tiles32<R> } = 1 #{!} ({ Tiles32<R> }),
                1 # 8
            ]>(b));
    }
    pos_all_dm
}

pub(super) fn extract_pos_tile<R: AxisName>(
    device: &mut Device,
    pos_all_dm: &Dm1<i32, PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]>,
    b: usize,
) -> Dm1<i32, PrefillAttnSlices32, m![1 # 8]> {
    vec_main!(
        device,
        pos_all_dm
            .view()
            .tile::<m![{ Tiles32<R> }], 1, m![ { Tiles32<R> } = 1 # ({ Tiles32<R> }), 1 # 8 ]>(b),
        m![1],
        m![1 # 8],
        TagMode::Zero
    )
    .commit_trim::<m![1 # 8]>()
    .commit()
}

pub(super) fn head_norm_rope_dm<Outer: M, S: M>(
    device: &mut Device,
    x_dm: Dm1<bf16, S, m![{ Outer }, Head]>,
    w_dm: &DmV1<'_, bf16, S, m![TalkLayers = 1 # 28, Head]>,
    cos_vrf: &Vrf1<f32, S, m![HalfHead]>,
    sin_vrf: &Vrf1<f32, S, m![HalfHead]>,
) -> Dm1<bf16, S, m![{ Outer }, Head]> {
    type HeadNormLanes<O> = Lanes<
        m![{ O }, Head / 8],
        m![Head % 8],
        m![{ O }, Head / 4],
        m![Head % 4],
        m![{ O }, Head / 16],
        m![Head % 16],
    >;
    let mean: Dm1<f32, S, m![{ Outer }, 1 # 8]> =
        Squares::<HeadNormLanes<Outer>, Head, Outer, m![1], EPSILON>::of(
            &mut device.main,
            x_dm.view(),
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inv_rms_vrf: Vrf1<f32, S, m![{ Outer }, 1 # 8]> =
        Root::<Outer, m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square).to_vrf();
    let w_vrf: Vrf1<f32, S, m![Head]> = sub_vrf!(cast device, w_dm.clone(), m![Head / 16], m![Head % 16] => m![Head / 8], m![Head % 8]);
    let xn_dm: Dm1<bf16, S, m![{ Outer }, Head]> =
        Scale::<HeadNormLanes<Outer>>::of(&mut device.main, x_dm.view(), &inv_rms_vrf, &w_vrf)
            .commit();
    // SAFETY: `Head == TwoHalves * HalfHead` (`128 == 2 * 64`).
    let xn_halves: Dm1<bf16, S, m![{ Outer }, TwoHalves, HalfHead]> = unsafe { xn_dm.reshape() };

    macro_rules! mul_half_sin {
        ($idx:literal) => {{
            let dm: Dm1<f32, S, m![{ Outer }, HalfHead]> = vec_main!(cast device, xn_halves .view() .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>($idx), m![{ Outer }, HalfHead / 16], m![HalfHead % 16] => m![{ Outer }, HalfHead / 8], m![HalfHead % 8], TagMode::Zero, .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>(), .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), sin_vrf), .vector_widen_concat::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>())
                .commit_trim::<m![HalfHead % 8]>()
                .commit();
            let vrf: Vrf1<f32, S, m![{ Outer }, HalfHead]> = sub_vrf!(device, dm.view(), m![{ Outer }, HalfHead / 8], m![HalfHead % 8]);
            vrf
        }};
    }
    let hi_sin_vrf = mul_half_sin!(1);
    let lo_sin_vrf = mul_half_sin!(0);

    let mut out_dm: Dm1<bf16, S, m![{ Outer }, TwoHalves, HalfHead]> = DmTensor::new();
    macro_rules! finish_half {
        ($idx:literal, $op:expr, $vrf:expr) => {
            vec_main!(cast device, xn_halves .view() .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>($idx), m![{ Outer }, HalfHead / 16], m![HalfHead % 16] => m![{ Outer }, HalfHead / 8], m![HalfHead % 8], TagMode::Zero, .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>(), .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), cos_vrf), .vector_fp_binary($op, &$vrf), .vector_widen_concat::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>())
                .cast::<bf16, m![HalfHead % 8 # 16]>()
                .commit_trim::<m![HalfHead % 8]>()
                .commit_view(out_dm.view_mut().tile::<m![TwoHalves], 1, m![
                    { Outer }, TwoHalves = 1 #{!} 2, HalfHead
                ]>($idx));
        };
    }
    finish_half!(0, FpBinaryOp::SubF, hi_sin_vrf);
    finish_half!(1, FpBinaryOp::AddF, lo_sin_vrf);

    // SAFETY: `TwoHalves * HalfHead == Head`.
    unsafe { out_dm.reshape() }
}

pub(super) fn run_post_attn_mlp<
    R: RowTiles32,
    const TILE0_DYNAMIC: bool,
    const LAST_DYNAMIC: bool,
    N,
>(
    layer: &FastTalkerPe4Layer,
    device: &mut Device,
    o_w0: HalfResWeightDm32<TalkQueries>,
    (attn_out, h): (
        &Hbm1<bf16, Blk64<R, TalkQueries>>,
        &Hbm1<bf16, Blk64<R, TalkHidden>>,
    ),
    post_norm_all_dm: &Dm1<bf16, BlkNormSlicesW, m![TalkLayers, TalkHidden % 64]>,
    (l, waves): (usize, WaveBounds),
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (Hbm1<bf16, Blk64<R, TalkHidden>>, N) {
    let (h_mid, (), g0_w) = layer
        .o_proj
        .run_halves_impl::<R, TILE0_DYNAMIC, LAST_DYNAMIC, false, (), _>(
            device,
            o_w0,
            (attn_out, h),
            waves,
            |d| (layer.o_proj.stage_weight1(d), ()),
            |d| layer.gate_up[0].stage_weight(d),
        );
    let post_w_vrf = load_blk_norm_vrf_layer(device, post_norm_all_dm, l);
    let (normed2, ()) = rms_norm_blk32_impl::<R, TILE0_DYNAMIC, LAST_DYNAMIC, ()>(
        device,
        h_mid.view(),
        &post_w_vrf,
        waves.tile0,
        waves.last,
        |_| (),
    );
    drop(post_w_vrf);
    let (act, (), (), down_w0) =
        SingleDenseSwiGlu::run_thirds_impl::<R, TILE0_DYNAMIC, LAST_DYNAMIC, (), (), _>(
            device,
            g0_w,
            &normed2,
            waves,
            |d| (layer.gate_up[1].stage_weight(d), ()),
            |d| (layer.gate_up[2].stage_weight(d), ()),
            |d| layer.down_proj.stage_weight0(d),
        );
    let (out, (), next) = layer
        .down_proj
        .run_halves_impl::<R, TILE0_DYNAMIC, LAST_DYNAMIC, false, (), N>(
            device,
            down_w0,
            (&act, &h_mid),
            waves,
            |d| (layer.down_proj.stage_weight1(d), ()),
            prefetch_next,
        );
    (out, next)
}

pub(super) fn qkv_views<R: AxisName>(
    qkv: &Hbm1<bf16, Blk128<R, TalkQkv>>,
) -> (QkvQView<'_, R>, QkvKvView<'_, R>) {
    // SAFETY: `Blk128<R, TalkQkv> == [Tiles32<R>, 32, 32, 128]`, `Tile32 == Waves4 * Wave8`.
    unsafe { (qkv.view().reshape(), qkv.view().reshape()) }
}
