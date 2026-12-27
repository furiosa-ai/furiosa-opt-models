//! RMSNorm kernels for `Blk` (`64`-feat), `Blk32` (`32`-feat), `BlkW32` (wave-sliced), and
//! in-DM `Sl = [4, 64]` activations.

use furiosa_opt_std::prelude::*;

use crate::ops::normalization::{Lanes, Root, Scale, Squares};
use crate::tensor::parallel::Chip;

use super::{
    ASR_EPSILON, AsrBatch, AsrBlkNorm32Red, AsrWave8, AsrWaves8, AttnG4, Blk, Blk32,
    BlkNorm32Slices, BlkNormCluster, BlkNormLanes, BlkNormReduced, BlkNormSlices, BlkW32,
    FiveBlocks, MlpThirds, Norm32Cl1, Norm32Cl2, Norm32Cl4, Norm32Red1, Norm32Red2, Norm32Red4,
    Norm32Sl1, Norm32Sl2, Norm32Sl4, NormGroups32Asr, PrefillShape, RowTiles64, Sl464Cl,
    Sl464NormDmView, Sl464Red, Sl464Sl, TalkHidden, TalkLayers, Tile64, Tiles64, TwoHalves,
};

macro_rules! load_norm_w_vrf {
    ($device:expr, $w_view:expr, $cl:ty, $sl:ty, $feat:literal) => {{
        let w_vrf: VrfTensor<f32, Chip, $cl, $sl, m![TalkHidden % $feat]> = $device
            .sub
            .begin($w_view)
            .fetch::<m![TalkHidden % $feat / 16], m![TalkHidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![TalkHidden % $feat / 8], m![TalkHidden % 8]>()
            .to_vrf();
        w_vrf
    }};
}

macro_rules! rms_norm_dm_apply {
    ($device:expr, $x_view:expr, $w_vrf:expr, $cl:ty, $sl:ty, $red:ty, $rows:ty, $lanes:ty, $feat:literal, [$($r:tt)*]) => {{
        let mean: DmTensor<f32, Chip, $cl, $red, m![$($r)* 1 # 8]> =
            Squares::<$lanes, TalkHidden, $rows, m![TalkHidden / $feat], ASR_EPSILON>::of(
                &mut $device.main,
                $x_view,
            )
            .vector_inter_slice_reduce::<$red, $rows>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: Every slice of a row holds the same all-reduced row mean square.
        let mean: DmTensor<f32, Chip, $cl, $sl, m![$($r)* 1 # 8]> = unsafe { mean.reshape() };
        let inv_rms_vrf: VrfTensor<f32, Chip, $cl, $sl, m![$($r)* 1 # 8]> =
            Root::<$rows, m![1 # 8]>::of(&mut $device.sub, mean.view(), |s| s).to_vrf();
        let y_dm: DmTensor<bf16, Chip, $cl, $sl, m![$($r)* TalkHidden % $feat]> =
            Scale::<$lanes>::of(&mut $device.main, $x_view, &inv_rms_vrf, $w_vrf).commit();
        y_dm
    }};
}

pub(crate) fn rms_norm_blk<R: AxisName>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk<R, TalkHidden>>,
    weight: &HbmTensor<bf16, Chip, m![TalkHidden]>,
) -> HbmTensor<bf16, Chip, Blk<R, TalkHidden>> {
    let w_dm: DmTensor<bf16, Chip, BlkNormCluster, BlkNormSlices, m![TalkHidden % 64]> =
        weight.to_dm(&mut device.tdma);
    let w_vrf = load_norm_w_vrf!(device, w_dm.view(), BlkNormCluster, BlkNormSlices, 64);
    let mut out: HbmTensor<bf16, Chip, Blk<R, TalkHidden>> = HbmTensor::new();
    #[unroll]
    for tile in 0..RowTiles64::<R>::SIZE {
        let x_dm: DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNormSlices,
            m![Tile64 % 4, TalkHidden % 64],
        > = input
            .view()
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                TalkHidden / 64,
                Tile64,
                TalkHidden % 64
            ]>(tile)
            .to_dm(&mut device.tdma);
        let y_dm = rms_norm_dm_apply!(
            device,
            x_dm.view(),
            &w_vrf,
            BlkNormCluster,
            BlkNormSlices,
            BlkNormReduced,
            m![Tile64 % 4],
            BlkNormLanes,
            64,
            [Tile64 % 4,]
        );
        y_dm.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                TalkHidden / 64,
                Tile64,
                TalkHidden % 64
            ]>(tile),
        );
    }
    out
}

/// 256-slice wave-sliced RMSNorm over `Blk<AsrBatch, TalkHidden>` (`WAVES in {1, 2, 4, 8}`).
pub(crate) fn rms_norm_blk_waves<const WAVES: usize>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk<AsrBatch, TalkHidden>>,
    weight: &HbmTensor<bf16, Chip, m![TalkHidden]>,
) -> HbmTensor<bf16, Chip, Blk<AsrBatch, TalkHidden>> {
    if const { WAVES > 4 } {
        return rms_norm_blk(device, input, weight);
    }
    // SAFETY: `Tiles64<AsrBatch> == 1` and `Tile64 == AsrWaves8 * AsrWave8`.
    let x_w: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![TalkHidden / 64, AsrWaves8, AsrWave8, TalkHidden % 64],
    > = unsafe { input.view().reshape() };
    let mut out_w: HbmTensor<
        bf16,
        Chip,
        m![TalkHidden / 64, AsrWaves8, AsrWave8, TalkHidden % 64],
    > = HbmTensor::new();

    macro_rules! run_blk_norm {
        ($w:literal, $cl:ty, $sl:ty, $red:ty, $rows:ty, [$($r:tt)*]) => {{
            type L = Lanes<
                m![$($r)* TalkHidden % 64 / 8],
                m![TalkHidden % 8],
                m![$($r)* TalkHidden % 64 / 4],
                m![TalkHidden % 4],
                m![$($r)* TalkHidden % 64 / 16],
                m![TalkHidden % 16],
            >;
            let w_dm: DmTensor<bf16, Chip, $cl, $sl, m![TalkHidden % 64]> =
                weight.to_dm(&mut device.tdma);
            let w_vrf = load_norm_w_vrf!(device, w_dm.view(), $cl, $sl, 64);
            let x_dm: DmTensor<bf16, Chip, $cl, $sl, m![$($r)* TalkHidden % 64]> = x_w
                .tile::<m![AsrWaves8], $w, m![
                    TalkHidden / 64,
                    AsrWaves8 = $w # 8,
                    AsrWave8,
                    TalkHidden % 64
                ]>(0)
                .to_dm(&mut device.tdma);
            let y_dm = rms_norm_dm_apply!(
                device, x_dm.view(), &w_vrf, $cl, $sl, $red, $rows, L, 64, [$($r)*]
            );
            y_dm.view().to_hbm_view(
                &mut device.tdma,
                out_w.view_mut().tile::<m![AsrWaves8], $w, m![
                    TalkHidden / 64,
                    AsrWaves8 = $w #{!} 8,
                    AsrWave8,
                    TalkHidden % 64
                ]>(0),
            );
        }};
    }

    if const { WAVES <= 1 } {
        run_blk_norm!(
            1,
            m![AsrWave8 / 4],
            m![[AsrWave8 % 4, TalkHidden / 64] # 256],
            m![[AsrWave8 % 4, NormGroups32Asr] # 256],
            m![1],
            []
        );
    } else if const { WAVES <= 2 } {
        run_blk_norm!(
            2,
            m![AsrWaves8 = 2],
            m![[AsrWave8, TalkHidden / 64] # 256],
            m![[AsrWave8, NormGroups32Asr] # 256],
            m![1],
            []
        );
    } else {
        run_blk_norm!(
            4,
            m![AsrWaves8 = 4 / 2],
            m![[AsrWaves8 = 4 % 2, AsrWave8 / 2, TalkHidden / 64] # 256],
            m![[AsrWaves8 = 4 % 2, AsrWave8 / 2, NormGroups32Asr] # 256],
            m![AsrWave8 % 2],
            [AsrWave8 % 2,]
        );
    }
    // SAFETY: `AsrWaves8 * AsrWave8 == Tile64` and `Tiles64<AsrBatch> == 1`.
    unsafe { out_w.reshape() }
}

/// 512-slice RMSNorm over all `R` rows (`Blk32<R, TalkHidden>` -> `Blk32<R, TalkHidden>`).
#[inline(always)]
pub(crate) fn rms_norm_prefill_blk32_hoisted<R: PrefillShape, Out: AxisName>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
    w_dm: &Sl464NormDmView<'_, Out>,
) -> HbmTensor<bf16, Chip, Blk32<R, TalkHidden>> {
    // SAFETY: Both `Sl464Cl/Sl` and `BlkNormCluster/BlkNorm32Slices` map 2 clusters x 4 x 64 slices.
    let w_blk: DmTensorView<
        '_,
        bf16,
        Chip,
        BlkNormCluster,
        BlkNorm32Slices,
        m![TalkLayers = 1 # 28, TalkHidden % 32],
    > = unsafe { w_dm.clone().reshape() };
    let w_vrf = load_norm_w_vrf!(device, w_blk, BlkNormCluster, BlkNorm32Slices, 32);

    macro_rules! norm_blk32_dm {
        ([$($sub:tt)*], $x_dm:expr) => {{
            rms_norm_dm_apply!(
                device,
                $x_dm.view(),
                &w_vrf,
                BlkNormCluster,
                BlkNorm32Slices,
                AsrBlkNorm32Red,
                m![$($sub)*, Tile64 % 8],
                Lanes<
                    m![$($sub)*, Tile64 % 8, TalkHidden % 32 / 8],
                    m![TalkHidden % 8],
                    m![$($sub)*, Tile64 % 8, TalkHidden % 32 / 4],
                    m![TalkHidden % 4],
                    m![$($sub)*, Tile64 % 8, TalkHidden % 32 / 16],
                    m![TalkHidden % 16],
                >,
                32,
                [$($sub)*, Tile64 % 8,]
            )
        }};
    }

    macro_rules! norm_two_halves {
        ($sub:ty) => {{
            // SAFETY: `Tiles64<R> == TwoHalves * $sub`.
            let in_2h: HbmTensorView<'_, bf16, Chip, m![TwoHalves, $sub, TalkHidden / 32, Tile64, TalkHidden % 32]> =
                unsafe { input.view().reshape() };
            let mut out_2h: HbmTensor<bf16, Chip, m![TwoHalves, $sub, TalkHidden / 32, Tile64, TalkHidden % 32]> =
                HbmTensor::new();
            let load_h = |dev: &mut Device, idx: usize| -> DmTensor<bf16, Chip, BlkNormCluster, BlkNorm32Slices, m![$sub, Tile64 % 8, TalkHidden % 32]> {
                in_2h
                    .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, $sub, TalkHidden / 32, Tile64, TalkHidden % 32]>(idx)
                    .to_dm(&mut dev.tdma)
            };
            let x_dm0 = load_h(device, 0);
            let x_dm1 = load_h(device, 1);
            let y_dm0 = norm_blk32_dm!([$sub], x_dm0);
            drop(x_dm0);
            y_dm0.view().to_hbm_view(
                &mut device.tdma,
                out_2h.view_mut().tile::<m![TwoHalves], 1, m![TwoHalves = 1 #{!} 2, $sub, TalkHidden / 32, Tile64, TalkHidden % 32]>(0),
            );
            let y_dm1 = norm_blk32_dm!([$sub], x_dm1);
            drop(x_dm1);
            drop(y_dm0);
            y_dm1.view().to_hbm_view(
                &mut device.tdma,
                out_2h.view_mut().tile::<m![TwoHalves], 1, m![TwoHalves = 1 #{!} 2, $sub, TalkHidden / 32, Tile64, TalkHidden % 32]>(1),
            );
            // SAFETY: `TwoHalves * $sub == Tiles64<R>`.
            unsafe { out_2h.reshape() }
        }};
    }

    if const { R::BLOCKS <= 4 } {
        let x_dm: DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNorm32Slices,
            m![{ Tiles64<R> }, Tile64 % 8, TalkHidden % 32],
        > = input.to_dm(&mut device.tdma);
        norm_blk32_dm!([{ Tiles64<R> }], x_dm).to_hbm(&mut device.tdma)
    } else if const { R::BLOCKS == 6 } {
        norm_two_halves!(MlpThirds)
    } else if const { R::BLOCKS == 8 } {
        norm_two_halves!(AttnG4)
    } else if const { R::BLOCKS == 10 } {
        norm_two_halves!(FiveBlocks)
    } else {
        // SAFETY: `R::BLOCKS == 12 == MlpThirds * AttnG4`.
        let in_3t: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![MlpThirds, AttnG4, TalkHidden / 32, Tile64, TalkHidden % 32],
        > = unsafe { input.view().reshape() };
        let mut out_3t: HbmTensor<
            bf16,
            Chip,
            m![MlpThirds, AttnG4, TalkHidden / 32, Tile64, TalkHidden % 32],
        > = HbmTensor::new();
        let load_t = |dev: &mut Device,
                      t: usize|
         -> DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNorm32Slices,
            m![AttnG4, Tile64 % 8, TalkHidden % 32],
        > {
            in_3t
                .tile::<m![MlpThirds], 1, m![MlpThirds = 1 # 3, AttnG4, TalkHidden / 32, Tile64, TalkHidden % 32]>(t)
                .to_dm(&mut dev.tdma)
        };
        let store_t = |dev: &mut Device,
                       y: &DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNorm32Slices,
            m![AttnG4, Tile64 % 8, TalkHidden % 32],
        >,
                       out: &mut HbmTensor<
            bf16,
            Chip,
            m![MlpThirds, AttnG4, TalkHidden / 32, Tile64, TalkHidden % 32],
        >,
                       t: usize| {
            y.view().to_hbm_view(
                &mut dev.tdma,
                out.view_mut().tile::<m![MlpThirds], 1, m![MlpThirds = 1 #{!} 3, AttnG4, TalkHidden / 32, Tile64, TalkHidden % 32]>(t),
            );
        };
        let x0 = load_t(device, 0);
        let x1 = load_t(device, 1);
        let y0 = norm_blk32_dm!([AttnG4], x0);
        drop(x0);
        store_t(device, &y0, &mut out_3t, 0);
        let x2 = load_t(device, 2);
        let y1 = norm_blk32_dm!([AttnG4], x1);
        drop(x1);
        drop(y0);
        store_t(device, &y1, &mut out_3t, 1);
        let y2 = norm_blk32_dm!([AttnG4], x2);
        drop(x2);
        drop(y1);
        store_t(device, &y2, &mut out_3t, 2);
        // SAFETY: `MlpThirds * AttnG4 == Tiles64<R>`.
        unsafe { out_3t.reshape() }
    }
}

/// Fused in-DM RMSNorm directly on `Sl = [4, 64]` (`[Out % Half / Eighth, TalkHidden / 32]`).
#[inline(always)]
pub(crate) fn rms_norm_sl464_dm<Out: AxisName, Rows: M, E: M>(
    device: &mut Device,
    x_dm: DmTensorView<'_, bf16, Chip, Sl464Cl<Out>, Sl464Sl<Out>, E>,
    w_dm: &Sl464NormDmView<'_, Out>,
) -> DmTensor<bf16, Chip, Sl464Cl<Out>, Sl464Sl<Out>, E> {
    type L<Rows> = Lanes<
        m![{ Rows }, TalkHidden % 32 / 8],
        m![TalkHidden % 8],
        m![{ Rows }, TalkHidden % 32 / 4],
        m![TalkHidden % 4],
        m![{ Rows }, TalkHidden % 32 / 16],
        m![TalkHidden % 16],
    >;
    let w_vrf = load_norm_w_vrf!(device, w_dm.clone(), Sl464Cl<Out>, Sl464Sl<Out>, 32);
    let mean: DmTensor<f32, Chip, Sl464Cl<Out>, Sl464Red<Out>, m![{ Rows }, 1 # 8]> =
        Squares::<L<Rows>, TalkHidden, Rows, m![TalkHidden / 32], ASR_EPSILON>::of(
            &mut device.main,
            x_dm.clone(),
        )
        .vector_inter_slice_reduce::<Sl464Red<Out>, Rows>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: Broadcast all-reduced row mean square across feature slices.
    let mean: DmTensor<f32, Chip, Sl464Cl<Out>, Sl464Sl<Out>, m![{ Rows }, 1 # 8]> =
        unsafe { mean.reshape() };
    let inv_rms_vrf: VrfTensor<f32, Chip, Sl464Cl<Out>, Sl464Sl<Out>, m![{ Rows }, 1 # 8]> =
        Root::<Rows, m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
    Scale::<L<Rows>>::of(&mut device.main, x_dm, &inv_rms_vrf, &w_vrf).commit()
}

/// Final RMSNorm reading contiguous `BlkW32<W, TalkHidden>` and writing `Blk<AsrBatch, TalkHidden>`
/// for `DualDenseLmHeadArgmax::run_waves_staged`.
pub(crate) fn rms_norm_blkw32_to_blk<W: AxisName, const WAVES: usize>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
    weight: &HbmTensor<bf16, Chip, m![TalkHidden]>,
) -> HbmTensor<bf16, Chip, Blk<AsrBatch, TalkHidden>> {
    let mut out_w: HbmTensor<
        bf16,
        Chip,
        m![
            TalkHidden / 64,
            AsrWaves8,
            AsrWave8,
            TalkHidden % 64 / 32,
            TalkHidden % 32
        ],
    > = HbmTensor::new();

    macro_rules! run_blkw32_norm {
        ($cl:ty, $sl:ty, $red:ty, $x_hbm:ty, $rows:ty, [$($r:tt)*], $w_tile:tt) => {{
            type L = Lanes<
                m![$($r)* TalkHidden % 32 / 8],
                m![TalkHidden % 8],
                m![$($r)* TalkHidden % 32 / 4],
                m![TalkHidden % 4],
                m![$($r)* TalkHidden % 32 / 16],
                m![TalkHidden % 16],
            >;
            let w_dm: DmTensor<bf16, Chip, $cl, $sl, m![TalkHidden % 32]> =
                weight.to_dm(&mut device.tdma);
            let w_vrf = load_norm_w_vrf!(device, w_dm.view(), $cl, $sl, 32);
            // SAFETY: `W::SIZE == WAVES` matches `$x_hbm`.
            let x_v: HbmTensorView<'_, bf16, Chip, $x_hbm> = unsafe { input.view().reshape() };
            let x_dm: DmTensor<bf16, Chip, $cl, $sl, m![$($r)* TalkHidden % 32]> =
                x_v.to_dm(&mut device.tdma);
            let y_dm = rms_norm_dm_apply!(
                device, x_dm.view(), &w_vrf, $cl, $sl, $red, $rows, L, 32, [$($r)*]
            );
            run_blkw32_norm!(@store $w_tile, y_dm);
        }};
        (@store all, $y_dm:expr) => {{
            // SAFETY: `AsrWaves8 * AsrWave8 == Tile64`.
            let out_t: HbmTensorViewMut<'_, bf16, Chip, m![TalkHidden / 64, Tile64, TalkHidden % 64 / 32, TalkHidden % 32]> =
                unsafe { out_w.view_mut().reshape() };
            $y_dm.view().to_hbm_view(&mut device.tdma, out_t);
        }};
        (@store $w:literal, $y_dm:expr) => {{
            $y_dm.view().to_hbm_view(
                &mut device.tdma,
                out_w.view_mut().tile::<m![AsrWaves8], $w, m![
                    TalkHidden / 64,
                    AsrWaves8 = $w #{!} 8,
                    AsrWave8,
                    TalkHidden % 64 / 32,
                    TalkHidden % 32
                ]>(0),
            );
        }};
    }

    if const { WAVES <= 1 } {
        run_blkw32_norm!(
            Norm32Cl1,
            Norm32Sl1,
            Norm32Red1,
            m![TalkHidden / 32, AsrWave8, TalkHidden % 32],
            m![1],
            [],
            1
        );
    } else if const { WAVES <= 2 } {
        run_blkw32_norm!(
            Norm32Cl2,
            Norm32Sl2,
            Norm32Red2,
            m![TalkHidden / 32, AsrWaves8 = 2, AsrWave8, TalkHidden % 32],
            m![AsrWave8 % 2],
            [AsrWave8 % 2,],
            2
        );
    } else if const { WAVES <= 4 } {
        run_blkw32_norm!(
            Norm32Cl4,
            Norm32Sl4,
            Norm32Red4,
            m![TalkHidden / 32, AsrWaves8 = 4, AsrWave8, TalkHidden % 32],
            m![AsrWave8 % 4],
            [AsrWave8 % 4,],
            4
        );
    } else {
        run_blkw32_norm!(
            BlkNormCluster,
            BlkNorm32Slices,
            AsrBlkNorm32Red,
            m![TalkHidden / 32, Tile64, TalkHidden % 32],
            m![Tile64 % 8],
            [Tile64 % 8,],
            all
        );
    }
    // SAFETY: `AsrWaves8 * AsrWave8 == Tile64`, `(TalkHidden % 64 / 32) * 32 == TalkHidden % 64`.
    unsafe { out_w.reshape() }
}
