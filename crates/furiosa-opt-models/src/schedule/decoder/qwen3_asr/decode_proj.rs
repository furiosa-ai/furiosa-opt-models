//! Wave-sliced (`WAVES in {1, 2, 4, 8}`) dual-cluster decode linear/QKV/residual/SwiGLU kernels.

use furiosa_opt_std::prelude::*;

use crate::models::decoder::attention::Head;
use crate::ops::vector::Silu as _;
use crate::tensor::parallel::Chip;

use super::norm::rms_norm_sl464_dm;
use super::weights::AsrDenseOut4In64;
use super::{
    AsrDenseOut4In64WeightDm, AsrQkvWeightDm, AsrSwiGluWeightDm, AsrWave8, AsrWaves8, AttnCluster,
    AttnSlices, AttnSlicesW, BlkW32, DecodeResDm, DecodeWaveLayout, EighthOf, GateUpSplit,
    HalfHead, HalfOf, MlpThirds, QkvHalves, QkvQuarters, SixtyFourthOf, Sl464Cl, Sl464NormDmView,
    Sl464Sl, TalkGroups, TalkHidden, TalkInter, TalkKvHeads, TalkMlpThird, TalkQkv, TwoHalves,
};

macro_rules! dispatch_waves4 {
    ([$($out_pre:tt)+], $p1:ident, $p8:ident) => {
        if const { WAVES <= 1 } {
            $p1!(m![$($out_pre)+, 1 # 8], [], [])
        } else if const { WAVES <= 2 } {
            $p1!(m![$($out_pre)+, 1 # 4, AsrWaves8 = 2], [AsrWaves8 = 2,], [, AsrWaves8 = 2])
        } else if const { WAVES <= 4 } {
            $p8!(m![$($out_pre)+, 1 # 2, AsrWaves8 = 4], [AsrWaves8 = 4], [AsrWaves8 = 4], [], [AsrWaves8 = 4])
        } else {
            $p8!(m![$($out_pre)+, AsrWaves8 / 4, AsrWaves8 % 4], [AsrWaves8], [AsrWaves8 / 4, AsrWaves8 % 4], [, AsrWaves8 / 4], [AsrWaves8 % 4])
        }
    };
}

macro_rules! decode_stage_norm_trf_p1 {
    ($device:expr, $input:expr, $norm_w:expr, $out:ty, $prefetch:expr, [$($wv:tt)*], [$($wvc:tt)*]) => {{
        type Cl = Sl464Cl<$out>;
        type Sl = Sl464Sl<$out>;
        // SAFETY: `W::SIZE == WAVES` matches `$wv`.
        let x_v: HbmTensorView<'_, bf16, Chip, m![TalkHidden / 32, $($wv)* AsrWave8, TalkHidden % 32]> =
            unsafe { $input.view().reshape() };
        let x_dm: DmTensor<bf16, Chip, Cl, Sl, m![$($wv)* AsrWave8, TalkHidden % 32]> =
            x_v.to_dm(&mut $device.tdma);
        let next = $prefetch($device);
        let y_dm = rms_norm_sl464_dm::<$out, m![$($wv)* AsrWave8], _>($device, x_dm.view(), $norm_w);
        drop(x_dm);
        let x_trf: TrfTensor<bf16, Chip, Cl, Sl, m![AsrWave8], m![TalkHidden % 32 / 16, $($wv)* TalkHidden % 16 # 16]> =
            $device
                .sub
                .begin(y_dm.view())
                .fetch::<m![AsrWave8, TalkHidden % 32 / 16 $($wvc)*], m![TalkHidden % 16]>()
                .collect::<m![AsrWave8, TalkHidden % 32 / 16 $($wvc)*], m![TalkHidden % 16 # 16]>()
                .to_trf();
        drop(y_dm);
        (x_trf, next)
    }};
}

macro_rules! decode_stage_norm_trf_p8 {
    ($device:expr, $input:expr, $norm_w:expr, $out:ty, $prefetch:expr, [$($w_ax:tt)*], [$($w_outer:tt)*], [$($w_fetch:tt)*], [$($w_inner:tt)*]) => {{
        type Cl = Sl464Cl<$out>;
        type Sl = Sl464Sl<$out>;
        // SAFETY: `W::SIZE == WAVES` matches `$w_ax`.
        let x_v: HbmTensorView<'_, bf16, Chip, m![TalkHidden / 32, $($w_ax)*, AsrWave8, TalkHidden % 32]> =
            unsafe { $input.view().reshape() };
        let x_dm: DmTensor<bf16, Chip, Cl, Sl, m![$($w_ax)*, AsrWave8, TalkHidden % 32]> =
            x_v.to_dm(&mut $device.tdma);
        let next = $prefetch($device);
        let y_dm = rms_norm_sl464_dm::<$out, m![$($w_ax)*, AsrWave8], _>($device, x_dm.view(), $norm_w);
        drop(x_dm);
        let x_trf: TrfTensor<bf16, Chip, Cl, Sl, m![AsrWave8], m![TalkHidden % 32 / 4, $($w_outer)*, TalkHidden % 4]> =
            $device
                .sub
                .begin(y_dm.view())
                .fetch::<m![AsrWave8, TalkHidden % 32 / 4 $($w_fetch)*], m![$($w_inner)*, TalkHidden % 4]>()
                .collect::<m![AsrWave8, TalkHidden % 32 / 4 $($w_fetch)*], m![$($w_inner)*, TalkHidden % 4]>()
                .to_trf();
        drop(y_dm);
        (x_trf, next)
    }};
}

/// Zero-switch `Sl = [4, 64]` wave-sliced QKV projection (`W`-in-DM / `X`-in-TRF) over
/// `BlkW32<W, TalkHidden>` with fused in-DM RMSNorm and 100% local-DM Q/K/V output.
pub(crate) fn qkv_run_staged_waves<W: AxisName, const WAVES: usize, N>(
    _qkv: &AsrDenseOut4In64<TalkHidden, TalkQkv>,
    device: &mut Device,
    w_dm: AsrQkvWeightDm,
    input: &HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
    norm_w_dm: &Sl464NormDmView<'_, TalkQkv>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (
    DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![TalkGroups, Head]>,
    DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    N,
) {
    type Cl = Sl464Cl<TalkQkv>;

    let mut q_w: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlicesW,
        m![TalkGroups, TwoHalves, HalfHead],
    > = DmTensor::new();
    let mut k_w: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TwoHalves, HalfHead]> =
        DmTensor::new();
    let mut v_w: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TwoHalves, HalfHead]> =
        DmTensor::new();

    macro_rules! extract_qkv_dm_sub {
        ($w:literal, $out_dm:expr) => {{
            // SAFETY: Cluster-interleaved `TalkQkv % Half / 64 == 32 == QkvHalves * 4 * 2 * 2`.
            let out_q: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                m![QkvHalves, TalkKvHeads % 4, TalkGroups, TwoHalves, 1 # (8 / $w), AsrWaves8 = $w],
                m![AsrWave8, HalfHead],
            > = unsafe { $out_dm.view().reshape() };
            out_q
                .slice_tile::<
                    m![QkvHalves],
                    1,
                    m![QkvHalves = 1 # 2, TalkKvHeads % 4, TalkGroups, TwoHalves, 1 # (8 / $w), AsrWaves8 = $w],
                >(0)
                .to_dm_view(
                    &mut device.tdma,
                    q_w.view_mut().slice_tile::<
                        m![AsrWaves8],
                        $w,
                        m![TalkKvHeads % 4, AsrWaves8 = $w #{!} 8, AsrWave8],
                    >(0),
                );
            let out_kv: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                m![QkvQuarters, TalkKvHeads % 4, TwoHalves, 1 # (8 / $w), AsrWaves8 = $w],
                m![AsrWave8, HalfHead],
            > = unsafe { $out_dm.view().reshape() };
            out_kv
                .clone()
                .slice_tile::<
                    m![QkvQuarters],
                    1,
                    m![QkvQuarters = 1 # 4, TalkKvHeads % 4, TwoHalves, 1 # (8 / $w), AsrWaves8 = $w],
                >(2)
                .to_dm_view(
                    &mut device.tdma,
                    k_w.view_mut().slice_tile::<
                        m![AsrWaves8],
                        $w,
                        m![TalkKvHeads % 4, AsrWaves8 = $w #{!} 8, AsrWave8],
                    >(0),
                );
            out_kv
                .slice_tile::<
                    m![QkvQuarters],
                    1,
                    m![QkvQuarters = 1 # 4, TalkKvHeads % 4, TwoHalves, 1 # (8 / $w), AsrWaves8 = $w],
                >(3)
                .to_dm_view(
                    &mut device.tdma,
                    v_w.view_mut().slice_tile::<
                        m![AsrWaves8],
                        $w,
                        m![TalkKvHeads % 4, AsrWaves8 = $w #{!} 8, AsrWave8],
                    >(0),
                );
            drop($out_dm);
        }};
    }

    macro_rules! run_qkv_p1 {
        ($w:literal, $kept:ty, [$($wv:tt)*], [$($wvc:tt)*]) => {{
            type Kept = $kept;
            let (x_trf, next) = decode_stage_norm_trf_p1!(
                device, input, norm_w_dm, TalkQkv, prefetch, [$($wv)*], [$($wvc)*]
            );
            let out_dm: DmTensor<bf16, Chip, Cl, Kept, m![AsrWave8, TalkQkv % 64]> = device
                .main
                .begin(w_dm.view())
                .fetch::<m![TalkQkv % 512 / 64, TalkQkv % 64, TalkHidden % 32 / 16], m![TalkHidden % 16]>()
                .collect::<m![TalkQkv % 512 / 64, TalkQkv % 64, TalkHidden % 32 / 16], m![TalkHidden % 16 # 16]>()
                .contract_outer::<m![TalkQkv % 512 / 64, TalkQkv % 64, TalkHidden % 32 / 16 $($wvc)*], m![TalkHidden % 16 # 16], _, _, _>(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![TalkQkv % 512 / 64, TalkQkv % 64 $($wvc)*]>()
                .contract_lane::<m![TalkQkv % 512 / 64, TalkQkv % 64 $($wvc)*], m![AsrWave8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<Kept, m![TalkQkv % 64]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .cast::<bf16, m![AsrWave8 # 16]>()
                .transpose::<m![TalkQkv % 64 / 4, AsrWave8], m![TalkQkv % 4 # 16]>()
                .commit_trim::<m![TalkQkv % 4]>()
                .commit();
            drop(w_dm);
            extract_qkv_dm_sub!($w, out_dm);
            next
        }};
    }

    macro_rules! run_qkv_p8 {
        ($kept:ty, [$($w_ax:tt)*], [$($w_outer:tt)*], [$($w_fetch:tt)*], [$($w_inner:tt)*], $w_mode:tt) => {{
            type Kept = $kept;
            let (x_trf, next) = decode_stage_norm_trf_p8!(
                device, input, norm_w_dm, TalkQkv, prefetch,
                [$($w_ax)*], [$($w_outer)*], [$($w_fetch)*], [$($w_inner)*]
            );
            let out_dm: DmTensor<bf16, Chip, Cl, Kept, m![AsrWave8, TalkQkv % 64]> = device
                .main
                .begin(w_dm.view())
                .fetch::<m![TalkQkv % 512 / 64, TalkQkv % 64 / 8, TalkHidden % 32 / 4], m![TalkQkv % 8, TalkHidden % 4]>()
                .collect::<m![(TalkQkv % 512 / 64, TalkQkv % 64 / 8, TalkHidden % 32 / 4), TalkQkv % 8 / 4], m![TalkQkv % 4, TalkHidden % 4]>()
                .contract_outer::<m![TalkQkv % 512 / 64, TalkQkv % 64 / 8, TalkHidden % 32 / 4, $($w_outer)*], m![TalkQkv % 8, TalkHidden % 4], _, _, _>(&x_trf)
                .contract_packet::<m![TalkQkv % 8]>()
                .contract_time::<m![TalkQkv % 512 / 64, TalkQkv % 64 / 8, $($w_outer)*]>()
                .contract_lane::<m![TalkQkv % 512 / 64, TalkQkv % 64 / 8, $($w_outer)*, TalkQkv % 8], m![AsrWave8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<Kept, m![TalkQkv % 64 / 8, TalkQkv % 8]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .cast::<bf16, m![AsrWave8 # 16]>()
                .transpose::<m![TalkQkv % 64 / 4, AsrWave8], m![TalkQkv % 4 # 16]>()
                .commit_trim::<m![TalkQkv % 4]>()
                .commit();
            drop(w_dm);
            run_qkv_p8!(@extract $w_mode, out_dm);
            next
        }};
        (@extract 4, $out_dm:expr) => { extract_qkv_dm_sub!(4, $out_dm); };
        (@extract 8, $out_dm:expr) => {{
            // SAFETY: Full 8-wave cluster-interleaved QKV layout.
            let out_q: DmTensorView<'_, bf16, Chip, AttnCluster, m![QkvHalves, TalkKvHeads % 4, TalkGroups, TwoHalves, AsrWaves8], m![AsrWave8, HalfHead]> =
                unsafe { $out_dm.view().reshape() };
            out_q
                .slice_tile::<m![QkvHalves], 1, m![QkvHalves = 1 # 2, TalkKvHeads % 4, TalkGroups, TwoHalves, AsrWaves8]>(0)
                .to_dm_view(&mut device.tdma, q_w.view_mut());
            let out_kv: DmTensorView<'_, bf16, Chip, AttnCluster, m![QkvQuarters, TalkKvHeads % 4, TwoHalves, AsrWaves8], m![AsrWave8, HalfHead]> =
                unsafe { $out_dm.view().reshape() };
            out_kv
                .clone()
                .slice_tile::<m![QkvQuarters], 1, m![QkvQuarters = 1 # 4, TalkKvHeads % 4, TwoHalves, AsrWaves8]>(2)
                .to_dm_view(&mut device.tdma, k_w.view_mut());
            out_kv
                .slice_tile::<m![QkvQuarters], 1, m![QkvQuarters = 1 # 4, TalkKvHeads % 4, TwoHalves, AsrWaves8]>(3)
                .to_dm_view(&mut device.tdma, v_w.view_mut());
            drop($out_dm);
        }};
    }

    let next = if const { WAVES <= 1 } {
        run_qkv_p1!(1, m![TalkQkv % ({ HalfOf<TalkQkv> }) / 64, 1 # 8], [], [])
    } else if const { WAVES <= 2 } {
        run_qkv_p1!(
            2,
            m![TalkQkv % ({ HalfOf<TalkQkv> }) / 64, 1 # 4, AsrWaves8 = 2],
            [AsrWaves8 = 2,],
            [, AsrWaves8 = 2]
        )
    } else if const { WAVES <= 4 } {
        run_qkv_p8!(
            m![TalkQkv % ({ HalfOf<TalkQkv> }) / 64, 1 # 2, AsrWaves8 = 4],
            [AsrWaves8 = 4],
            [AsrWaves8 = 4],
            [],
            [AsrWaves8 = 4],
            4
        )
    } else {
        run_qkv_p8!(
            m![TalkQkv % ({ HalfOf<TalkQkv> }) / 64, AsrWaves8 / 4, AsrWaves8 % 4],
            [AsrWaves8],
            [AsrWaves8 / 4, AsrWaves8 % 4],
            [, AsrWaves8 / 4],
            [AsrWaves8 % 4],
            8
        )
    };

    // SAFETY: `AsrWaves8 * AsrWave8 == TalkBatch` and `TwoHalves * HalfHead == Head`.
    (
        unsafe { q_w.reshape() },
        unsafe { k_w.reshape() },
        unsafe { v_w.reshape() },
        next,
    )
}

pub(crate) fn load_decode_res_dm_waves<W: DecodeWaveLayout, const WAVES: usize>(
    device: &mut Device,
    h: &HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
) -> DecodeResDm<W> {
    type Cl = m![TalkHidden / ({ HalfOf<TalkHidden> })];
    macro_rules! load_res {
        ($kept:ty, [$($wv:tt)*]) => {{
            // SAFETY: `W::SIZE == WAVES` matches `$kept` (`<W as DecodeWaveLayout>::ResKept`).
            let v: HbmTensorView<'_, bf16, Chip, m![TalkHidden / 32, $($wv)* AsrWave8, TalkHidden % 32]> =
                unsafe { h.view().reshape() };
            let dm: DmTensor<bf16, Chip, Cl, $kept, m![AsrWave8, TalkHidden % 32]> =
                v.to_dm(&mut device.tdma);
            unsafe { dm.reshape() }
        }};
    }
    if const { WAVES <= 1 } {
        load_res!(m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, 1 # 8], [])
    } else if const { WAVES <= 2 } {
        load_res!(
            m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, 1 # 4, AsrWaves8 = 2],
            [AsrWaves8 = 2,]
        )
    } else if const { WAVES <= 4 } {
        load_res!(
            m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, 1 # 2, AsrWaves8 = 4],
            [AsrWaves8 = 4,]
        )
    } else {
        load_res!(
            m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, AsrWaves8 / 4, AsrWaves8 % 4],
            [AsrWaves8,]
        )
    }
}

#[inline(always)]
fn add_residual_wave8_dm<S: M>(
    device: &mut Device,
    sum_dm: &DmTensor<
        f32,
        Chip,
        m![TalkHidden / ({ HalfOf<TalkHidden> })],
        S,
        m![AsrWave8, TalkHidden % 32],
    >,
    res_dm: &DmTensor<
        bf16,
        Chip,
        m![TalkHidden / ({ HalfOf<TalkHidden> })],
        S,
        m![AsrWave8, TalkHidden % 32],
    >,
) -> DmTensor<bf16, Chip, m![TalkHidden / ({ HalfOf<TalkHidden> })], S, m![AsrWave8, TalkHidden % 32]>
{
    let res_vrf: VrfTensor<
        f32,
        Chip,
        m![TalkHidden / ({ HalfOf<TalkHidden> })],
        S,
        m![AsrWave8, TalkHidden % 32],
    > = device
        .sub
        .begin(res_dm.view())
        .fetch::<m![AsrWave8, TalkHidden % 32 / 16], m![TalkHidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![AsrWave8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
        .to_vrf();
    device
        .main
        .begin(sum_dm.view())
        .fetch::<m![AsrWave8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
        .collect::<m![AsrWave8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![AsrWave8, TalkHidden % 32 / 4], m![TalkHidden % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
        .vector_widen_concat::<m![AsrWave8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
        .vector_final()
        .cast::<bf16, m![TalkHidden % 8 # 16]>()
        .commit_trim::<m![TalkHidden % 8]>()
        .commit()
}

/// Zero-switch `Sl = [4, 64]` wave-sliced residual projection (`o_proj` / `down_proj`) with
/// DM-resident `BlkW32` residual add.
pub(crate) fn residual_out4in64_waves<In: AxisName, W: DecodeWaveLayout, const WAVES: usize, N>(
    _proj: &AsrDenseOut4In64<In, TalkHidden>,
    device: &mut Device,
    w_dm: AsrDenseOut4In64WeightDm<In, TalkHidden>,
    input: &HbmTensor<bf16, Chip, BlkW32<W, In>>,
    res_dm: DecodeResDm<W>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (
    HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
    DecodeResDm<W>,
    N,
) {
    type Cl = m![TalkHidden / ({ HalfOf<TalkHidden> })];
    type Sl<In> = m![
        TalkHidden % ({ HalfOf<TalkHidden> }) / ({ EighthOf<TalkHidden> }),
        In / ({ SixtyFourthOf<In> })
    ];

    let mut out_w: HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>> = HbmTensor::new();

    macro_rules! finish_res {
        ($sum_dm:expr, $res_dm_c:expr, $next:expr, [$($wv:tt)*]) => {{
            let out_dm = add_residual_wave8_dm(device, &$sum_dm, &$res_dm_c);
            drop($sum_dm);
            drop($res_dm_c);
            // SAFETY: `W::SIZE == WAVES` matches `$wv`.
            let out_v: HbmTensorViewMut<'_, bf16, Chip, m![TalkHidden / 32, $($wv)* AsrWave8, TalkHidden % 32]> =
                unsafe { out_w.view_mut().reshape() };
            out_dm.view().to_hbm_view(&mut device.tdma, out_v);
            // SAFETY: `Kept` equals `<W as DecodeWaveLayout>::ResKept`.
            (unsafe { out_dm.reshape() }, $next)
        }};
    }

    macro_rules! run_res_p1 {
        ($kept:ty, [$($wv:tt)*], [$($wvc:tt)*]) => {{
            type Kept = $kept;
            // SAFETY: `W::SIZE == WAVES` matches `$wv` and `<W as DecodeWaveLayout>::ResKept`.
            let x_v: HbmTensorView<'_, bf16, Chip, m![In / 32, $($wv)* AsrWave8, In % 32]> =
                unsafe { input.view().reshape() };
            let x_dm: DmTensor<bf16, Chip, Cl, Sl<In>, m![In % ({ SixtyFourthOf<In> }) / 32, $($wv)* AsrWave8, In % 32]> =
                x_v.to_dm(&mut device.tdma);
            let next = prefetch(device);
            let res_dm_c: DmTensor<bf16, Chip, Cl, Kept, m![AsrWave8, TalkHidden % 32]> =
                unsafe { res_dm.reshape() };
            let x_trf: TrfTensor<bf16, Chip, Cl, Sl<In>, m![AsrWave8], m![In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 16, $($wv)* In % 16 # 16]> =
                device
                    .sub
                    .begin(x_dm.view())
                    .fetch::<m![AsrWave8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 16 $($wvc)*], m![In % 16]>()
                    .collect::<m![AsrWave8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 16 $($wvc)*], m![In % 16 # 16]>()
                    .to_trf();
            drop(x_dm);
            let sum_dm: DmTensor<f32, Chip, Cl, Kept, m![AsrWave8, TalkHidden % 32]> = device
                .main
                .begin(w_dm.view())
                .fetch::<m![TalkHidden % 256 / 32, TalkHidden % 32, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 16], m![In % 16]>()
                .collect::<m![TalkHidden % 256 / 32, TalkHidden % 32, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 16], m![In % 16 # 16]>()
                .contract_outer::<m![TalkHidden % 256 / 32, TalkHidden % 32, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 16 $($wvc)*], m![In % 16 # 16], _, _, _>(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![TalkHidden % 256 / 32, TalkHidden % 32 $($wvc)*]>()
                .contract_lane::<m![TalkHidden % 256 / 32, TalkHidden % 32 $($wvc)*], m![AsrWave8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<Kept, m![TalkHidden % 32]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .transpose::<m![TalkHidden % 32 / 2, AsrWave8], m![TalkHidden % 2 # 8]>()
                .commit_trim::<m![TalkHidden % 2]>()
                .commit();
            drop(w_dm);
            drop(x_trf);
            finish_res!(sum_dm, res_dm_c, next, [$($wv)*])
        }};
    }

    macro_rules! run_res_p8 {
        ($kept:ty, [$($w_ax:tt)*], [$($w_outer:tt)*], [$($w_fetch:tt)*], [$($w_inner:tt)*]) => {{
            type Kept = $kept;
            // SAFETY: `W::SIZE == WAVES` matches `$w_ax` and `<W as DecodeWaveLayout>::ResKept`.
            let x_v: HbmTensorView<'_, bf16, Chip, m![In / 32, $($w_ax)*, AsrWave8, In % 32]> =
                unsafe { input.view().reshape() };
            let x_dm: DmTensor<bf16, Chip, Cl, Sl<In>, m![In % ({ SixtyFourthOf<In> }) / 32, $($w_ax)*, AsrWave8, In % 32]> =
                x_v.to_dm(&mut device.tdma);
            let next = prefetch(device);
            let res_dm_c: DmTensor<bf16, Chip, Cl, Kept, m![AsrWave8, TalkHidden % 32]> =
                unsafe { res_dm.reshape() };
            let x_trf: TrfTensor<bf16, Chip, Cl, Sl<In>, m![AsrWave8], m![In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 4, $($w_outer)*, In % 4]> =
                device
                    .sub
                    .begin(x_dm.view())
                    .fetch::<m![AsrWave8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 4 $($w_fetch)*], m![$($w_inner)*, In % 4]>()
                    .collect::<m![AsrWave8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 4 $($w_fetch)*], m![$($w_inner)*, In % 4]>()
                    .to_trf();
            drop(x_dm);
            let sum_dm: DmTensor<f32, Chip, Cl, Kept, m![AsrWave8, TalkHidden % 32]> = device
                .main
                .begin(w_dm.view())
                .fetch::<m![TalkHidden % 256 / 32, TalkHidden % 32 / 8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 4], m![TalkHidden % 8, In % 4]>()
                .collect::<m![(TalkHidden % 256 / 32, TalkHidden % 32 / 8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 4), TalkHidden % 8 / 4], m![TalkHidden % 4, In % 4]>()
                .contract_outer::<m![TalkHidden % 256 / 32, TalkHidden % 32 / 8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 4, $($w_outer)*], m![TalkHidden % 8, In % 4], _, _, _>(&x_trf)
                .contract_packet::<m![TalkHidden % 8]>()
                .contract_time::<m![TalkHidden % 256 / 32, TalkHidden % 32 / 8, $($w_outer)*]>()
                .contract_lane::<m![TalkHidden % 256 / 32, TalkHidden % 32 / 8, $($w_outer)*, TalkHidden % 8], m![AsrWave8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<Kept, m![TalkHidden % 32 / 8, TalkHidden % 8]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .transpose::<m![TalkHidden % 32 / 2, AsrWave8], m![TalkHidden % 2 # 8]>()
                .commit_trim::<m![TalkHidden % 2]>()
                .commit();
            drop(w_dm);
            drop(x_trf);
            finish_res!(sum_dm, res_dm_c, next, [$($w_ax)*,])
        }};
    }

    let (next_res_dm, next) = dispatch_waves4!(
        [TalkHidden % ({ HalfOf<TalkHidden> }) / 32],
        run_res_p1,
        run_res_p8
    );
    (out_w, next_res_dm, next)
}

#[inline(always)]
fn apply_swiglu_wave8_dm_into<S: M>(
    device: &mut Device,
    sum_dm: &DmTensor<
        f32,
        Chip,
        Sl464Cl<TalkMlpThird>,
        S,
        m![GateUpSplit, AsrWave8, TalkMlpThird % 32],
    >,
    dst: &mut DmTensor<
        bf16,
        Chip,
        Sl464Cl<TalkMlpThird>,
        S,
        m![MlpThirds, AsrWave8, TalkMlpThird % 32],
    >,
    third: usize,
) {
    let up_vrf: VrfTensor<
        f32,
        Chip,
        Sl464Cl<TalkMlpThird>,
        S,
        m![AsrWave8, TalkMlpThird % 32],
    > = device
        .sub
        .begin(sum_dm.view().tile::<
            m![GateUpSplit],
            1,
            m![GateUpSplit = 1 # 2, AsrWave8, TalkMlpThird % 32],
        >(1))
        .fetch::<m![AsrWave8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
        .collect::<m![AsrWave8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
        .to_vrf();
    device
        .main
        .begin(
            sum_dm
                .view()
                .tile::<m![GateUpSplit], 1, m![GateUpSplit = 1 # 2, AsrWave8, TalkMlpThird % 32]>(
                    0,
                ),
        )
        .fetch::<m![AsrWave8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
        .collect::<m![AsrWave8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![AsrWave8, TalkMlpThird % 32 / 4], m![TalkMlpThird % 4]>()
        .vector_silu()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
        .vector_widen_concat::<m![AsrWave8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
        .vector_final()
        .cast::<bf16, m![TalkMlpThird % 8 # 16]>()
        .commit_trim::<m![TalkMlpThird % 8]>()
        .commit_view(
            dst.view_mut()
                .tile::<m![MlpThirds], 1, m![MlpThirds = 1 #{!} 3, AsrWave8, TalkMlpThird % 32]>(
                    third,
                ),
        );
}

/// Zero-switch `Sl = [4, 64]` fused in-DM `RMSNorm` + 3-third Gate+Up+SwiGLU for decode.
pub(crate) fn swiglu_run_three_thirds_waves<W: AxisName, const WAVES: usize, N>(
    device: &mut Device,
    w_thirds: [AsrSwiGluWeightDm; MlpThirds::SIZE],
    input: &HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
    norm_w_dm: &Sl464NormDmView<'_, TalkMlpThird>,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, BlkW32<W, TalkInter>>, N) {
    type Cl = Sl464Cl<TalkMlpThird>;
    let [w0_dm, w1_dm, w2_dm] = w_thirds;

    let mut act_3d: HbmTensor<
        bf16,
        Chip,
        m![MlpThirds, TalkMlpThird / 32, W, AsrWave8, TalkMlpThird % 32],
    > = HbmTensor::new();

    macro_rules! run_swiglu_p1 {
        ($kept:ty, [$($wv:tt)*], [$($wvc:tt)*]) => {{
            type Kept = $kept;
            type Out3Dm = DmTensor<bf16, Chip, Cl, Kept, m![MlpThirds, AsrWave8, TalkMlpThird % 32]>;
            let (x_trf, next) = decode_stage_norm_trf_p1!(
                device, input, norm_w_dm, TalkMlpThird, prefetch_next, [$($wv)*], [$($wvc)*]
            );
            let mut out3_dm: Out3Dm = DmTensor::new();
            let run_one = |dev: &mut Device, dst: &mut Out3Dm, w_dm: AsrSwiGluWeightDm, third: usize| {
                let sum_dm: DmTensor<f32, Chip, Cl, Kept, m![GateUpSplit, AsrWave8, TalkMlpThird % 32]> = dev
                    .main
                    .begin(w_dm.view())
                    .fetch::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32, TalkHidden % 32 / 16], m![TalkHidden % 16]>()
                    .collect::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32, TalkHidden % 32 / 16], m![TalkHidden % 16 # 16]>()
                    .contract_outer::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32, TalkHidden % 32 / 16 $($wvc)*], m![TalkHidden % 16 # 16], _, _, _>(&x_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 $($wvc)*]>()
                    .contract_lane::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 $($wvc)*], m![AsrWave8]>(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<Kept, m![GateUpSplit, TalkMlpThird % 32]>(InterSliceReduceOpF32::Add)
                    .vector_final()
                    .transpose::<m![GateUpSplit, TalkMlpThird % 32 / 2, AsrWave8], m![TalkMlpThird % 2 # 8]>()
                    .commit_trim::<m![TalkMlpThird % 2]>()
                    .commit();
                drop(w_dm);
                apply_swiglu_wave8_dm_into(dev, &sum_dm, dst, third);
            };
            run_one(device, &mut out3_dm, w0_dm, 0);
            run_one(device, &mut out3_dm, w1_dm, 1);
            run_one(device, &mut out3_dm, w2_dm, 2);
            // SAFETY: `W::SIZE == WAVES` matches `$wv`.
            let out_w: HbmTensorViewMut<'_, bf16, Chip, m![MlpThirds, TalkMlpThird / 32, $($wv)* AsrWave8, TalkMlpThird % 32]> =
                unsafe { act_3d.view_mut().reshape() };
            out3_dm.view().to_hbm_view(&mut device.tdma, out_w);
            next
        }};
    }

    macro_rules! run_swiglu_p8 {
        ($kept:ty, [$($w_ax:tt)*], [$($w_outer:tt)*], [$($w_fetch:tt)*], [$($w_inner:tt)*]) => {{
            type Kept = $kept;
            type Out3Dm = DmTensor<bf16, Chip, Cl, Kept, m![MlpThirds, AsrWave8, TalkMlpThird % 32]>;
            let (x_trf, next) = decode_stage_norm_trf_p8!(
                device, input, norm_w_dm, TalkMlpThird, prefetch_next,
                [$($w_ax)*], [$($w_outer)*], [$($w_fetch)*], [$($w_inner)*]
            );
            let mut out3_dm: Out3Dm = DmTensor::new();
            let run_one = |dev: &mut Device, dst: &mut Out3Dm, w_dm: AsrSwiGluWeightDm, third: usize| {
                let sum_dm: DmTensor<f32, Chip, Cl, Kept, m![GateUpSplit, AsrWave8, TalkMlpThird % 32]> = dev
                    .main
                    .begin(w_dm.view())
                    .fetch::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 / 8, TalkHidden % 32 / 4], m![TalkMlpThird % 8, TalkHidden % 4]>()
                    .collect::<m![(GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 / 8, TalkHidden % 32 / 4), TalkMlpThird % 8 / 4], m![TalkMlpThird % 4, TalkHidden % 4]>()
                    .contract_outer::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 / 8, TalkHidden % 32 / 4, $($w_outer)*], m![TalkMlpThird % 8, TalkHidden % 4], _, _, _>(&x_trf)
                    .contract_packet::<m![TalkMlpThird % 8]>()
                    .contract_time::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 / 8, $($w_outer)*]>()
                    .contract_lane::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 / 8, $($w_outer)*, TalkMlpThird % 8], m![AsrWave8]>(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<Kept, m![GateUpSplit, TalkMlpThird % 32 / 8, TalkMlpThird % 8]>(InterSliceReduceOpF32::Add)
                    .vector_final()
                    .transpose::<m![GateUpSplit, TalkMlpThird % 32 / 2, AsrWave8], m![TalkMlpThird % 2 # 8]>()
                    .commit_trim::<m![TalkMlpThird % 2]>()
                    .commit();
                drop(w_dm);
                apply_swiglu_wave8_dm_into(dev, &sum_dm, dst, third);
            };
            run_one(device, &mut out3_dm, w0_dm, 0);
            run_one(device, &mut out3_dm, w1_dm, 1);
            run_one(device, &mut out3_dm, w2_dm, 2);
            // SAFETY: `W::SIZE == WAVES` matches `$w_ax`.
            let out_w: HbmTensorViewMut<'_, bf16, Chip, m![MlpThirds, TalkMlpThird / 32, $($w_ax)*, AsrWave8, TalkMlpThird % 32]> =
                unsafe { act_3d.view_mut().reshape() };
            out3_dm.view().to_hbm_view(&mut device.tdma, out_w);
            next
        }};
    }

    let next = dispatch_waves4!(
        [TalkMlpThird % ({ HalfOf<TalkMlpThird> }) / 32],
        run_swiglu_p1,
        run_swiglu_p8
    );
    // SAFETY: `MlpThirds * (TalkMlpThird / 32) == TalkInter / 32`.
    let act: HbmTensor<bf16, Chip, BlkW32<W, TalkInter>> = unsafe { act_3d.reshape() };
    (act, next)
}
