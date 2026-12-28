//! 1-cluster BF16 QKV and Codec LM-head GEMM projections for the 4-PE Code Predictor.

use super::super::common::*;
use super::{
    AttnCluster, AttnSlices, AttnSlicesSplit, HalfBatch, NormPart, NormSlices, NormSlicesSplit,
    PredCluster, PredGroups, PredHidden, PredKvHeads, PredLmHeadOutDm, PredLmHeadWeightDm, PredQkv,
    PredQkvWeightDm, PredQkvWeightTrf, TwoHalves,
};
use crate::load::{Context, LoadError};
use crate::models::decoder::attention::Head;
use crate::models::decoder::attention::qwen3_tts::Codebook;
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

#[derive(DeviceSend)]
pub struct PredDenseQkv {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            PredQkv / 128,
            PredHidden / 128,
            PredQkv % 8,
            PredQkv % 128 / 8,
            PredHidden % 128
        ],
    >,
}

impl PredDenseQkv {
    pub(super) fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<Self, LoadError> {
        let packed =
            pack_interleaved_bf16(PredQkv::SIZE / 128, PredHidden::SIZE / 128, 128, 128, coeff);
        Ok(Self {
            weight: hbm_load!(
                cx,
                bf16,
                m![
                    PredQkv / 128,
                    PredHidden / 128,
                    PredQkv % 8,
                    PredQkv % 128 / 8,
                    PredHidden % 128
                ],
                packed
            )?,
        })
    }

    pub(super) fn stage_weight(&self, device: &mut Device) -> PredQkvWeightDm {
        self.weight.to_dm(&mut device.tdma)
    }

    pub(super) fn load_trf(device: &mut Device, w_dm: &PredQkvWeightDm) -> PredQkvWeightTrf {
        sub_trf!(
            device,
            w_dm.view(),
            m![PredQkv % 8, PredQkv % 128 / 8, PredHidden % 128 / 16],
            m![PredHidden % 16]
        )
    }

    pub(super) fn stage_trf(device: &mut Device, w_dm: PredQkvWeightDm) -> PredQkvWeightTrf {
        let w_trf = Self::load_trf(device, &w_dm);
        drop(w_dm);
        w_trf
    }

    pub(super) fn run_with_trf<N, T>(
        device: &mut Device,
        w_trf: PredQkvWeightTrf,
        input_dm: &Dm1<bf16, NormSlices, NormPart>,
        waves: usize,
        prefetch: impl FnOnce(&mut Device) -> N,
        on_trf_free: impl FnOnce(&mut Device) -> T,
    ) -> (Dm1<bf16, AttnSlices, m![TwoHalves, PredGroups, Head]>, N, T) {
        type Sl = m![PredQkv / 512, PredQkv % 512 / 128, PredHidden / 128];
        type SrcSl = m![PredQkv / 512, HalfBatch % 4, PredHidden / 128];
        type Red = m![PredQkv / 128, 1 # 8];

        // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
        let x_split: DmV1<'_, bf16, NormSlicesSplit, NormPart> =
            unsafe { input_dm.view().reshape() };
        let mut x_src: Dm1<
            bf16,
            SrcSl,
            m![
                HalfBatch / 16,
                HalfBatch % 16 / 8,
                HalfBatch % 8 / 4,
                PredHidden % 128
            ],
        > = DmTensor::new();
        let mut out_dm: Dm1<
            bf16,
            Red,
            m![
                HalfBatch / 16,
                HalfBatch % 16 / 8,
                HalfBatch % 8 / 4,
                HalfBatch % 4,
                PredQkv % 128
            ],
        > = DmTensor::new();

        pred_copy_waves!(
            device, waves,
            slice x_split => (PredCluster, NormPart; [HalfBatch % 8, PredHidden / 128]),
            elem x_src.view_mut() => (PredCluster, SrcSl; [HalfBatch % 8 / 4, PredHidden % 128])
        );

        let next = prefetch(device);

        macro_rules! run_qkv_mma {
            ($src:expr, $dst:expr, [$($w:tt)*]) => {
                pe4_mma!(
                    device, $src, &w_trf,
                    fetch: [m![$($w)* HalfBatch % 8 / 4, PredHidden % 128 / 16], m![PredHidden % 16]],
                    switch: [Sl, m![$($w)* HalfBatch % 8 / 4, PredHidden % 128 / 16, HalfBatch % 4], 4, 8],
                    collect: [m![PredHidden % 16]],
                    outer: [m![$($w)* HalfBatch % 8 / 4, PredHidden % 128 / 16, HalfBatch % 4, PredQkv % 128 / 8]],
                    time: [m![$($w)* HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128 / 8]],
                    lane: [m![PredQkv % 8]],
                    red: [Red]
                )
                .vector_final().cast::<bf16, m![PredQkv % 8 # 16]>().commit_trim::<m![PredQkv % 8]>().commit_view($dst);
            };
        }

        macro_rules! qkv_w {
            ($w:tt, [$($ax:tt)*]) => {
                run_qkv_mma!(
                    pred_wave_view!(elem, ro, x_src.view(), $w, [HalfBatch % 8 / 4, PredHidden % 128]),
                    pred_wave_view!(elem, mut, out_dm.view_mut(), $w, [HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128]),
                    [$($ax)*]
                );
            };
        }
        waves_1234!(
            waves,
            qkv_w!(1, []),
            qkv_w!(2, [HalfBatch % 16 / 8,]),
            run_qkv_mma!(
                pred_wave_view!(elem, ro, x_src.view(), 3, (PredCluster, SrcSl; [HalfBatch % 8 / 4, PredHidden % 128])),
                pred_wave_view!(elem, mut, out_dm.view_mut(), 3, (PredCluster, Red; [HalfBatch % 8 / 4, HalfBatch % 4, PredQkv % 128])),
                [HalfBatch / 8 = 3,]
            ),
            run_qkv_mma!(
                x_src.view(),
                out_dm.view_mut(),
                [HalfBatch / 16, HalfBatch % 16 / 8,]
            )
        );
        drop(w_trf);
        drop(x_src);
        let trf_out = on_trf_free(device);

        // SAFETY: `PredQkv / 128 == PredKvHeads * TwoHalves * PredGroups`,
        // `(HalfBatch % 8 / 4) * (HalfBatch % 4) == HalfBatch % 8`, `PredQkv % 128 == Head`.
        let out_qkv: Dm1<
            bf16,
            m![PredKvHeads, TwoHalves, PredGroups, 1 # 8],
            m![HalfBatch / 16, HalfBatch % 16 / 8, HalfBatch % 8, Head],
            // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
        > = unsafe { out_dm.reshape() };
        let mut qkv_split: Dm1<bf16, AttnSlicesSplit, m![TwoHalves, PredGroups, Head]> =
            DmTensor::new();

        pred_copy_waves!(
            device, waves,
            elem out_qkv.view() => (PredCluster, m![PredKvHeads, TwoHalves, PredGroups, 1 # 8]; [HalfBatch % 8, Head]),
            slice qkv_split.view_mut() => (AttnCluster, m![TwoHalves, PredGroups, Head]; [HalfBatch % 8, PredKvHeads])
        );
        // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
        (unsafe { qkv_split.reshape() }, next, trf_out)
    }
}

/// 1-pass LM head weight `[Codebook / 64, PredHidden / 128, Codebook % 8, Codebook % 64 / 8, PredHidden % 128]`
/// stored directly as `HbmTensor` so `Slice<PredLmHeadWeight>` implements `DeviceSend`.
pub type PredLmHeadWeight = HbmTensor<
    bf16,
    Chip,
    m![
        Codebook / 64,
        PredHidden / 128,
        Codebook % 8,
        Codebook % 64 / 8,
        PredHidden % 128
    ],
>;

pub(super) type PredLmHeadWeightTrf = Trf1<
    bf16,
    m![Codebook / 512, Codebook % 512 / 64, PredHidden / 128],
    m![Codebook % 8],
    m![Codebook % 64 / 8, PredHidden % 128 / 16, PredHidden % 16],
>;

pub struct PredDenseLmHead;

impl PredDenseLmHead {
    pub(super) fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
    ) -> Result<PredLmHeadWeight, LoadError> {
        let packed =
            pack_interleaved_bf16(Codebook::SIZE / 64, PredHidden::SIZE / 128, 64, 128, coeff);
        hbm_load!(
            cx,
            bf16,
            m![
                Codebook / 64,
                PredHidden / 128,
                Codebook % 8,
                Codebook % 64 / 8,
                PredHidden % 128
            ],
            packed
        )
    }

    pub(super) fn stage_weight(
        weight: &PredLmHeadWeight,
        device: &mut Device,
    ) -> PredLmHeadWeightDm {
        weight.to_dm(&mut device.tdma)
    }

    pub(super) fn stage_trf(device: &mut Device, w_dm: PredLmHeadWeightDm) -> PredLmHeadWeightTrf {
        let w_trf = sub_trf!(
            device,
            w_dm.view(),
            m![Codebook % 8, Codebook % 64 / 8, PredHidden % 128 / 16],
            m![PredHidden % 16]
        );
        drop(w_dm);
        w_trf
    }

    pub(super) fn run_with_trf(
        device: &mut Device,
        w_trf: PredLmHeadWeightTrf,
        input_dm: &Dm1<bf16, NormSlices, NormPart>,
        waves: usize,
    ) -> PredLmHeadOutDm {
        type Sl = m![Codebook / 512, Codebook % 512 / 64, PredHidden / 128];
        type SrcSl = m![Codebook / 512, HalfBatch % 8, PredHidden / 128];
        type Red = m![Codebook / 64, 1 # 8];

        // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
        let x_split: DmV1<'_, bf16, NormSlicesSplit, NormPart> =
            unsafe { input_dm.view().reshape() };
        let mut x_src: Dm1<bf16, SrcSl, m![HalfBatch / 16, HalfBatch % 16 / 8, PredHidden % 128]> =
            DmTensor::new();
        let mut out_dm: Dm1<
            bf16,
            Red,
            m![
                HalfBatch / 16,
                HalfBatch % 16 / 8,
                HalfBatch % 8,
                Codebook % 64
            ],
        > = DmTensor::new();

        pred_copy_waves!(
            device, waves,
            slice x_split => (PredCluster, NormPart; [HalfBatch % 8, PredHidden / 128]),
            elem x_src.view_mut() => (PredCluster, SrcSl; [PredHidden % 128])
        );

        macro_rules! run_lm_mma {
            ($src:expr, $dst:expr, [$($w:tt)*]) => {
                pe4_mma!(
                    device, $src, &w_trf,
                    fetch: [m![$($w)* PredHidden % 128 / 16], m![PredHidden % 16]],
                    switch: [Sl, m![$($w)* PredHidden % 128 / 16, HalfBatch % 8], 8, 8],
                    collect: [m![PredHidden % 16]],
                    outer: [m![$($w)* PredHidden % 128 / 16, HalfBatch % 8, Codebook % 64 / 8]],
                    time: [m![$($w)* HalfBatch % 8, Codebook % 64 / 8]],
                    lane: [m![Codebook % 8]],
                    red: [Red]
                )
                .vector_final().cast::<bf16, m![Codebook % 8 # 16]>().commit_trim::<m![Codebook % 8]>().commit_view($dst);
            };
        }

        macro_rules! lm_w {
            ($w:tt, [$($ax:tt)*]) => {
                run_lm_mma!(
                    pred_wave_view!(elem, ro, x_src.view(), $w, [PredHidden % 128]),
                    pred_wave_view!(elem, mut, out_dm.view_mut(), $w, [HalfBatch % 8, Codebook % 64]),
                    [$($ax)*]
                );
            };
        }
        waves_1234!(
            waves,
            lm_w!(1, []),
            lm_w!(2, [HalfBatch % 16 / 8,]),
            run_lm_mma!(
                pred_wave_view!(elem, ro, x_src.view(), 3, (PredCluster, SrcSl; [PredHidden % 128])),
                pred_wave_view!(elem, mut, out_dm.view_mut(), 3, (PredCluster, Red; [HalfBatch % 8, Codebook % 64])),
                [HalfBatch / 8 = 3,]
            ),
            run_lm_mma!(
                x_src.view(),
                out_dm.view_mut(),
                [HalfBatch / 16, HalfBatch % 16 / 8,]
            )
        );
        out_dm
    }
}
