//! Fused residual (`PredDenseResidual`) and SwiGLU (`PredDenseSwiGlu`) 1-cluster BF16 GEMM
//! blocks for the 4-PE Code Predictor.

use super::super::common::*;
use super::{
    AttnSlices, GateUpSplit, GatedDm, GatedRed, HalfBatch, NormPart, NormSlices, NormSlicesSplit,
    PredCluster, PredGroups, PredHidDm, PredHidRed, PredHidden, PredInter, PredQueries,
    SixteenthOf,
};
use crate::load::{Context, LoadError};
use crate::models::decoder::attention::Head;
use crate::ops::vector::Silu as _;
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

/// 1-pass pure-BF16 residual projection `[HalfBatch, In] + residual -> PredHidDm`
/// (`16` output blocks of `64` x `16` input parts, `Broadcast1(8, 16)`, fused FP32 residual add
/// directly from DM-resident `PredHidDm`, bit-exact with trunk BF16 reduction tree).
#[derive(DeviceSend)]
pub struct PredDenseResidual<In: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            PredHidden / 64,
            In / ({ SixteenthOf<In> }),
            PredHidden % 8,
            PredHidden % 64 / 8,
            In % ({ SixteenthOf<In> })
        ],
    >,
}

pub(super) type PredResWeightDm<In> = Dm1<
    bf16,
    m![PredHidden / 512, PredHidden % 512 / 64, In / ({ SixteenthOf<In> })],
    m![PredHidden % 8, PredHidden % 64 / 8, In % ({ SixteenthOf<In> })],
>;

pub(super) type PredResWeightTrf<In> = Trf1<
    bf16,
    m![PredHidden / 512, PredHidden % 512 / 64, In / ({ SixteenthOf<In> })],
    m![PredHidden % 8],
    m![PredHidden % 64 / 8, In % ({ SixteenthOf<In> }) / 16, In % 16],
>;

pub(super) type PredResGatedTrf = Trf1<
    bf16,
    m![PredHidden / 512, PredHidden % 512 / 64, PredInter / ({ SixteenthOf<PredInter> })],
    m![PredHidden % 8],
    m![
        PredHidden % 64 / 8,
        PredInter % ({ SixteenthOf<PredInter> }) / 96,
        PredInter % 96 / 16,
        PredInter % 16
    ],
>;

impl<In: AxisName> PredDenseResidual<In> {
    pub(super) fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, LoadError> {
        let packed = pack_interleaved_bf16(PredHidden::SIZE / 64, 16, 64, In::SIZE / 16, coeff);
        Ok(Self {
            weight: hbm_load!(
                cx,
                bf16,
                m![
                    PredHidden / 64,
                    In / ({ SixteenthOf<In> }),
                    PredHidden % 8,
                    PredHidden % 64 / 8,
                    In % ({ SixteenthOf<In> })
                ],
                packed
            )?,
        })
    }

    pub(super) fn stage_weight(&self, device: &mut Device) -> PredResWeightDm<In> {
        self.weight.to_dm(&mut device.tdma)
    }

    pub(super) fn load_trf(
        device: &mut Device,
        w_dm: &PredResWeightDm<In>,
    ) -> PredResWeightTrf<In> {
        sub_trf!(
            device,
            w_dm.view(),
            m![PredHidden % 8, PredHidden % 64 / 8, In % ({ SixteenthOf<In> }) / 16],
            m![In % 16]
        )
    }

    pub(super) fn stage_trf(
        device: &mut Device,
        w_dm: PredResWeightDm<In>,
    ) -> PredResWeightTrf<In> {
        let w_trf = Self::load_trf(device, &w_dm);
        drop(w_dm);
        w_trf
    }
}

macro_rules! pred_res_mma_step {
    (
        $device:expr, $w_trf:expr, $src:expr, $res:expr, $dst:expr,
        $In:ty, $Sl:ty, $Red:ty,
        w: [$($w:tt)*],
        in_fetch: [$($ifetch:tt)+]
    ) => {{
        let res_vrf: Vrf1<f32, $Red, m![$($w)* HalfBatch % 8, PredHidden % 64]> =
            sub_vrf!(cast $device, $res, m![$($w)* HalfBatch % 8, PredHidden % 64 / 16], m![PredHidden % 16] => m![$($w)* HalfBatch % 8, PredHidden % 64 / 8], m![PredHidden % 8]);
        pe4_mma!(
            $device, $src, &$w_trf,
            fetch: [m![$($w)* $($ifetch)+], m![$In % 16]],
            switch: [$Sl, m![$($w)* $($ifetch)+, HalfBatch % 8], 8, 16],
            collect: [m![$In % 16]],
            outer: [m![$($w)* $($ifetch)+, HalfBatch % 8, PredHidden % 64 / 8]],
            time: [m![$($w)* HalfBatch % 8, PredHidden % 64 / 8]],
            lane: [m![PredHidden % 8]],
            red: [$Red]
        )
            .vector_narrow_split::<m![$($w)* HalfBatch % 8, PredHidden % 64 / 4], m![PredHidden % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
            .vector_widen_concat::<m![$($w)* HalfBatch % 8, PredHidden % 64 / 8], m![PredHidden % 8]>()
            .vector_final()
            .cast::<bf16, m![PredHidden % 8 # 16]>()
            .commit_trim::<m![PredHidden % 8]>()
            .commit_view($dst);
    }};
}

macro_rules! pred_res_mma_4waves {
    (
        $device:expr, $waves:expr, $w_trf:expr, $x_src:expr, $residual:expr, $out_dm:expr,
        $In:ty, $Sl:ty, $SrcSl:ty, $Red:ty,
        x_rest: [$($xr:tt)+],
        in_fetch: [$($ifetch:tt)+]
    ) => {{
        waves_1234!(
            $waves,
            pred_res_mma_step!($device, $w_trf, pred_wave_view!(elem, ro, $x_src.view(), 1, [$($xr)+]), pred_wave_view!(elem, ro, $residual.view(), 1, [HalfBatch % 8, PredHidden % 64]), pred_wave_view!(elem, mut, $out_dm.view_mut(), 1, [HalfBatch % 8, PredHidden % 64]), $In, $Sl, $Red, w: [], in_fetch: [$($ifetch)+]),
            pred_res_mma_step!($device, $w_trf, pred_wave_view!(elem, ro, $x_src.view(), 2, [$($xr)+]), pred_wave_view!(elem, ro, $residual.view(), 2, [HalfBatch % 8, PredHidden % 64]), pred_wave_view!(elem, mut, $out_dm.view_mut(), 2, [HalfBatch % 8, PredHidden % 64]), $In, $Sl, $Red, w: [HalfBatch % 16 / 8,], in_fetch: [$($ifetch)+]),
            pred_res_mma_step!($device, $w_trf, pred_wave_view!(elem, ro, $x_src.view(), 3, (PredCluster, $SrcSl; [$($xr)+])), pred_wave_view!(elem, ro, $residual.view(), 3, (PredCluster, $Red; [HalfBatch % 8, PredHidden % 64])), pred_wave_view!(elem, mut, $out_dm.view_mut(), 3, (PredCluster, $Red; [HalfBatch % 8, PredHidden % 64])), $In, $Sl, $Red, w: [HalfBatch / 8 = 3,], in_fetch: [$($ifetch)+]),
            pred_res_mma_step!($device, $w_trf, $x_src.view(), $residual.view(), $out_dm.view_mut(), $In, $Sl, $Red, w: [HalfBatch / 16, HalfBatch % 16 / 8,], in_fetch: [$($ifetch)+])
        );
    }};
}

impl PredDenseResidual<PredQueries> {
    pub(super) fn run_with_trf_attn<N>(
        device: &mut Device,
        w_trf: PredResWeightTrf<PredQueries>,
        attn_dm: &Dm1<bf16, AttnSlices, m![PredGroups # 8, Head]>,
        residual: &PredHidDm,
        waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (PredHidDm, N) {
        type Sl = m![
            PredHidden / 512,
            PredHidden % 512 / 64,
            PredQueries / ({ SixteenthOf<PredQueries> })
        ];
        type SrcSl = m![
            PredHidden / 512,
            HalfBatch % 8,
            PredQueries / ({ SixteenthOf<PredQueries> })
        ];
        type Red = PredHidRed;

        let x_split: DmV1<
            '_,
            bf16,
            m![
                HalfBatch / 16,
                HalfBatch % 16 / 8,
                HalfBatch % 8,
                PredQueries / 256
            ],
            m![PredQueries % 256 / 128 # 8, PredQueries % 128],
            // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
        > = unsafe { attn_dm.view().reshape() };
        let mut x_src: Dm1<
            bf16,
            SrcSl,
            m![HalfBatch / 16, HalfBatch % 16 / 8, PredQueries % ({ SixteenthOf<PredQueries> })],
        > = DmTensor::new();
        let mut out_dm: PredHidDm = DmTensor::new();

        pred_copy_waves!(
            device, waves,
            slice x_split => (PredCluster, m![PredQueries % 256 / 128 # 8, PredQueries % 128]; [HalfBatch % 8, PredQueries / 256]),
            elem x_src.view_mut() => (PredCluster, SrcSl; [PredQueries % ({ SixteenthOf<PredQueries> })])
        );
        let next = prefetch(device);
        pred_res_mma_4waves!(
            device, waves, w_trf, x_src, residual, out_dm,
            PredQueries, Sl, SrcSl, Red,
            x_rest: [PredQueries % ({ SixteenthOf<PredQueries> })],
            in_fetch: [PredQueries % ({ SixteenthOf<PredQueries> }) / 16]
        );
        (out_dm, next)
    }
}

impl PredDenseResidual<PredInter> {
    pub(super) fn load_trf_gated(
        device: &mut Device,
        w_dm: &PredResWeightDm<PredInter>,
    ) -> PredResGatedTrf {
        sub_trf!(
            device,
            w_dm.view(),
            m![
                PredHidden % 8,
                PredHidden % 64 / 8,
                PredInter % ({ SixteenthOf<PredInter> }) / 96,
                PredInter % 96 / 16
            ],
            m![PredInter % 16]
        )
    }

    pub(super) fn stage_trf_gated(
        device: &mut Device,
        w_dm: PredResWeightDm<PredInter>,
    ) -> PredResGatedTrf {
        let w_trf = Self::load_trf_gated(device, &w_dm);
        drop(w_dm);
        w_trf
    }

    pub(super) fn run_with_trf_gated<N>(
        device: &mut Device,
        w_trf: PredResGatedTrf,
        gated_dm: GatedDm,
        residual: &PredHidDm,
        waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (PredHidDm, N) {
        type Sl = m![
            PredHidden / 512,
            PredHidden % 512 / 64,
            PredInter / ({ SixteenthOf<PredInter> })
        ];
        type SrcSl = m![
            PredHidden / 512,
            HalfBatch % 8,
            PredInter / ({ SixteenthOf<PredInter> })
        ];
        type Red = PredHidRed;

        let mut x_src: Dm1<
            bf16,
            SrcSl,
            m![
                HalfBatch / 16,
                HalfBatch % 16 / 8,
                PredInter % ({ SixteenthOf<PredInter> }) / 96,
                PredInter % 96
            ],
        > = DmTensor::new();
        let mut out_dm: PredHidDm = DmTensor::new();

        pred_copy_waves!(
            device, waves,
            elem gated_dm.view() => (PredCluster, m![PredInter / 96, 1 # 8]; [HalfBatch % 8, PredInter % 96]),
            elem x_src.view_mut() => (PredCluster, SrcSl; [PredInter % ({ SixteenthOf<PredInter> }) / 96, PredInter % 96])
        );
        let next = prefetch(device);
        pred_res_mma_4waves!(
            device, waves, w_trf, x_src, residual, out_dm,
            PredInter, Sl, SrcSl, Red,
            x_rest: [PredInter % ({ SixteenthOf<PredInter> }) / 96, PredInter % 96],
            in_fetch: [PredInter % ({ SixteenthOf<PredInter> }) / 96, PredInter % 96 / 16]
        );
        (out_dm, next)
    }
}

pub(super) type PredSwiGluWeightDm = Dm1<
    bf16,
    m![PredInter / 192, PredInter % 192 / 96, PredHidden / 128],
    m![
        PredInter % 8,
        GateUpSplit,
        PredInter % 96 / 8,
        PredHidden % 128
    ],
>;

pub(super) type PredSwiGluWeightTrf = Trf1<
    bf16,
    m![PredInter / 192, PredInter % 192 / 96, PredHidden / 128],
    m![PredInter % 8],
    m![
        GateUpSplit,
        PredInter % 96 / 8,
        PredHidden % 128 / 16,
        PredHidden % 16
    ],
>;

/// 1-pass pure-BF16 Gate+Up+SwiGLU `[HalfBatch, PredHidden(1024)] -> GatedDm` (`32` blocks of `96`
/// gate + `96` up x `8` input parts of `128`, `Broadcast1(2, 8)`, dynamic waves, `<= 12 KB/slice`
/// peak FP32 accumulator).
#[derive(DeviceSend)]
pub struct PredDenseSwiGlu {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            PredInter / 96,
            PredHidden / 128,
            PredInter % 8,
            GateUpSplit,
            PredInter % 96 / 8,
            PredHidden % 128
        ],
    >,
}

impl PredDenseSwiGlu {
    pub(super) fn pack(
        cx: &mut Context<'_>,
        gate_coeff: impl Fn(usize, usize) -> f32,
        up_coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, LoadError> {
        let mut packed = Vec::with_capacity(2 * PredInter::SIZE * PredHidden::SIZE);
        for b in 0..(PredInter::SIZE / 96) {
            for ch in 0..(PredHidden::SIZE / 128) {
                for lane in 0..8 {
                    for side in 0..2 {
                        for grp in 0..(96 / 8) {
                            let out = b * 96 + grp * 8 + lane;
                            for p in 0..128 {
                                let v = if side == 0 {
                                    gate_coeff(out, ch * 128 + p)
                                } else {
                                    up_coeff(out, ch * 128 + p)
                                };
                                packed.push(bf16::from_f32(v));
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            weight: hbm_load!(
                cx,
                bf16,
                m![
                    PredInter / 96,
                    PredHidden / 128,
                    PredInter % 8,
                    GateUpSplit,
                    PredInter % 96 / 8,
                    PredHidden % 128
                ],
                packed
            )?,
        })
    }

    pub(super) fn stage_weight(&self, device: &mut Device) -> PredSwiGluWeightDm {
        self.weight.to_dm(&mut device.tdma)
    }

    pub(super) fn load_trf(device: &mut Device, w_dm: &PredSwiGluWeightDm) -> PredSwiGluWeightTrf {
        sub_trf!(
            device,
            w_dm.view(),
            m![
                PredInter % 8,
                GateUpSplit,
                PredInter % 96 / 8,
                PredHidden % 128 / 16
            ],
            m![PredHidden % 16]
        )
    }

    pub(super) fn stage_trf(device: &mut Device, w_dm: PredSwiGluWeightDm) -> PredSwiGluWeightTrf {
        let w_trf = Self::load_trf(device, &w_dm);
        drop(w_dm);
        w_trf
    }

    pub(super) fn run_with_trf<N>(
        device: &mut Device,
        w_trf: PredSwiGluWeightTrf,
        input_dm: &Dm1<bf16, NormSlices, NormPart>,
        waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (GatedDm, N) {
        type Sl = m![PredInter / 192, PredInter % 192 / 96, PredHidden / 128];
        type SrcSl = m![PredInter / 192, HalfBatch % 2, PredHidden / 128];
        type Red = GatedRed;

        // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
        let x_split: DmV1<'_, bf16, NormSlicesSplit, NormPart> =
            unsafe { input_dm.view().reshape() };
        let mut x_src: Dm1<
            bf16,
            SrcSl,
            m![
                HalfBatch / 16,
                HalfBatch % 16 / 8,
                HalfBatch % 8 / 2,
                PredHidden % 128
            ],
        > = DmTensor::new();

        pred_copy_waves!(
            device, waves,
            slice x_split => (PredCluster, NormPart; [HalfBatch % 8, PredHidden / 128]),
            elem x_src.view_mut() => (PredCluster, SrcSl; [HalfBatch % 8 / 2, PredHidden % 128])
        );

        let next = prefetch(device);
        let mut gated_dm: GatedDm = DmTensor::new();

        macro_rules! gu_mma {
            ($src:expr, [$($w:tt)*]) => {
                pe4_mma!(
                    device, $src, &w_trf,
                    fetch: [m![$($w)* HalfBatch % 8 / 2, PredHidden % 128 / 16], m![PredHidden % 16]],
                    switch: [Sl, m![$($w)* HalfBatch % 8 / 2, PredHidden % 128 / 16, HalfBatch % 2], 2, 8],
                    collect: [m![PredHidden % 16]],
                    outer: [m![$($w)* HalfBatch % 8 / 2, PredHidden % 128 / 16, HalfBatch % 2, GateUpSplit, PredInter % 96 / 8]],
                    time: [m![$($w)* HalfBatch % 8 / 2, HalfBatch % 2, GateUpSplit, PredInter % 96 / 8]],
                    lane: [m![PredInter % 8]],
                    red: [Red]
                )
                .vector_final().commit_trim::<m![PredInter % 8]>()
            };
        }

        macro_rules! gu_swiglu {
            ($sum_view:expr, $dst:expr, tile_pre: [$($tp:tt)*], w: [$($w:tt)*]) => {{
                let up_vrf: Vrf1<f32, Red, m![$($w)* HalfBatch % 8, PredInter % 96]> =
                    sub_vrf!(device, $sum_view.tile::< m![GateUpSplit], 1, m![$($tp)* HalfBatch % 8, GateUpSplit = 1 # 2, PredInter % 96], >(1), m![$($w)* HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]);
                vec_main!(device, $sum_view.tile::< m![GateUpSplit], 1, m![$($tp)* HalfBatch % 8, GateUpSplit = 1 # 2, PredInter % 96], >(0), m![$($w)* HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8], TagMode::Zero, .vector_narrow_split::<m![$($w)* HalfBatch % 8, PredInter % 96 / 4], m![PredInter % 4]>(), .vector_silu(), .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf), .vector_widen_concat::<m![$($w)* HalfBatch % 8, PredInter % 96 / 8], m![PredInter % 8]>())
                    .cast::<bf16, m![PredInter % 8 # 16]>()
                    .commit_trim::<m![PredInter % 8]>()
                    .commit_view($dst);
            }};
        }

        macro_rules! run_gu_swiglu_h {
            ($h:expr) => {{
                let sum_h: Dm1<f32,
                    Red,
                    m![HalfBatch % 16 / 8, HalfBatch % 8 / 2, HalfBatch % 2, GateUpSplit, PredInter % 96],
                > = gu_mma!(
                    x_src.view().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, HalfBatch % 8 / 2, PredHidden % 128],
                    >($h),
                    [HalfBatch % 16 / 8,]
                )
                .commit();
                let sum_flat: Dm1<f32,
                    Red,
                    m![HalfBatch % 16 / 8, HalfBatch % 8, GateUpSplit, PredInter % 96],
                // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
                > = unsafe { sum_h.reshape() };
                gu_swiglu!(
                    sum_flat.view(),
                    gated_dm.view_mut().tile::<
                        m![HalfBatch / 16],
                        1,
                        m![HalfBatch / 16 = 1 #{!} 2, HalfBatch % 16 / 8, HalfBatch % 8, PredInter % 96],
                    >($h),
                    tile_pre: [HalfBatch % 16 / 8,],
                    w: [HalfBatch % 16 / 8,]
                );
            }};
        }

        waves_1234!(
            waves,
            {
                let sum_q: Dm1<
                    f32,
                    Red,
                    m![
                        HalfBatch % 8 / 2,
                        HalfBatch % 2,
                        GateUpSplit,
                        PredInter % 96
                    ],
                > = gu_mma!(
                    pred_wave_view!(
                        elem,
                        ro,
                        x_src.view(),
                        1,
                        [HalfBatch % 8 / 2, PredHidden % 128]
                    ),
                    []
                )
                .commit();
                // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
                let sum_flat: Dm1<f32, Red, m![HalfBatch % 8, GateUpSplit, PredInter % 96]> =
                    unsafe { sum_q.reshape() };
                gu_swiglu!(sum_flat.view(), pred_wave_view!(elem, mut, gated_dm.view_mut(), 1, [HalfBatch % 8, PredInter % 96]), tile_pre: [], w: []);
            },
            run_gu_swiglu_h!(0),
            {
                let mut sum_all: Dm1<
                    f32,
                    Red,
                    m![
                        HalfBatch / 8,
                        HalfBatch % 8 / 2,
                        HalfBatch % 2,
                        GateUpSplit,
                        PredInter % 96
                    ],
                > = DmTensor::new();
                gu_mma!(pred_wave_view!(elem, ro, x_src.view(), 3, (PredCluster, SrcSl; [HalfBatch % 8 / 2, PredHidden % 128])), [HalfBatch / 8 = 3,])
                    .commit_view(sum_all.view_mut().tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, HalfBatch % 8 / 2, HalfBatch % 2, GateUpSplit, PredInter % 96]>(0));
                let sum_flat: Dm1<
                    f32,
                    Red,
                    m![HalfBatch / 8, HalfBatch % 8, GateUpSplit, PredInter % 96],
                    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
                > = unsafe { sum_all.reshape() };
                macro_rules! gu_w3_part {
                    ($cnt:literal, $off:literal, [$($w:tt)*]) => {{
                        // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
                        let gated_w4: DmVm1<'_, bf16, Red, m![HalfBatch / 8, HalfBatch % 8, PredInter % 96]> = unsafe { gated_dm.view_mut().reshape() };
                        let s_part = sum_flat.view().tile::<m![HalfBatch / 8], $cnt, m![HalfBatch / 8 = $cnt # 4, HalfBatch % 8, GateUpSplit, PredInter % 96]>($off);
                        gu_swiglu!(s_part, gated_w4.tile::<m![HalfBatch / 8], $cnt, m![HalfBatch / 8 = $cnt #{!} 4, HalfBatch % 8, PredInter % 96]>($off), tile_pre: [HalfBatch / 8 = $cnt # 4,], w: [$($w)*]);
                    }};
                }
                gu_w3_part!(2, 0, [HalfBatch / 8 = 2,]);
                gu_w3_part!(1, 2, []);
            },
            {
                run_gu_swiglu_h!(0);
                run_gu_swiglu_h!(1);
            }
        );

        (gated_dm, next)
    }
}
