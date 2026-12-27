//! 0-transpose 1-pass all-windows-parallel bidirectional scaled dot-product attention leaf kernel
//! for 8-PE audio encoders (`Qkv3072 -> HeadMajor32`).
//!
//! Computes `softmax((Q * scale) K^T + mask) V` over `WinKeys = 128` keys per window, where
//! `scale = 1 / sqrt(Head64)` is pre-folded into `Q` projections at load time, `scores` accumulate
//! in FP32, `exp(scores - max)` rounds to BF16 for `P @ V`, and the normalized context writes
//! directly in `HeadMajor32` BF16 layout.

use furiosa_opt_std::prelude::*;

use crate::tensor::parallel::Chip;

axes![
    Tile64 = 64,
    Tile32 = 32,
    Tile16 = 16,
    Tile8 = 8,
    QGroups4 = 4,
    QGroups8 = 8,
    QGroups16 = 16,
    WinKeys = 128,
    Inner = 1024,
    Qkv3072 = 3072,
    Qkv3 = 3,
    HeadCl = 2,
    Head8 = 8,
    Head64 = 64
];

const _: () = assert!(Inner::SIZE == HeadCl::SIZE * Head8::SIZE * Head64::SIZE);
const _: () = assert!(Qkv3072::SIZE == HeadCl::SIZE * Head8::SIZE * Qkv3::SIZE * Head64::SIZE);
const _: () = assert!(WinKeys::SIZE == QGroups4::SIZE * Tile32::SIZE);
const _: () = assert!(WinKeys::SIZE == QGroups8::SIZE * Tile16::SIZE);
const _: () = assert!(WinKeys::SIZE == QGroups16::SIZE * Tile8::SIZE);

/// Cluster mapping for 16-head 8-PE bidirectional windowed attention (`2` clusters x `8` heads).
pub type AttnCl = m![HeadCl];

/// Run 1-pass all-windows-parallel bidirectional attention across `Wins` windows of `WinKeys`
/// tokens (`WinKeys = QG * QT`), overlapping `after_v` TDMA preloads with `Q@K^T`, softmax, and
/// `P@V` compute.
pub fn attend_all_windows_1pass<Wins: AxisName, QG: AxisName, QT: AxisName, AttnSl: M, P>(
    device: &mut Device,
    qkv: &HbmTensor<bf16, Chip, m![Qkv3072 / Head64, Wins, WinKeys, Qkv3072 % Head64]>,
    mask_dm: &DmTensor<bf16, Chip, AttnCl, AttnSl, m![WinKeys]>,
    after_v: impl FnOnce(&mut Device) -> P,
) -> (
    HbmTensor<bf16, Chip, m![Inner / 32, Wins, WinKeys, Inner % 32]>,
    P,
) {
    // SAFETY: `Qkv3072/Head64 = 48 = HeadCl*Head8*Qkv3`, `WinKeys = QG * QT`.
    let qkv_6d: HbmTensorView<'_, bf16, Chip, m![HeadCl, Head8, Qkv3, Wins, QG, QT, Head64]> =
        unsafe { qkv.view().reshape() };
    let qkv_k6d: HbmTensorView<'_, bf16, Chip, m![HeadCl, Head8, Qkv3, Wins, WinKeys, Head64]> =
        unsafe { qkv.view().reshape() };

    let k_dm: DmTensor<bf16, Chip, AttnCl, AttnSl, m![WinKeys, Head64]> = qkv_k6d
        .tile::<m![Qkv3], 1, m![HeadCl, Head8, Qkv3 = 1 # 3, Wins, WinKeys, Head64]>(1)
        .to_dm(&mut device.tdma);
    // Overlap `mask_vrf` fetch from hoisted `mask_dm` with `k_dm` DMA (0 HBM DMA, 0 stall).
    let mask_vrf: VrfTensor<f32, Chip, AttnCl, AttnSl, m![WinKeys]> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![WinKeys / 16], m![WinKeys % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![WinKeys / 8], m![WinKeys % 8]>()
        .to_vrf();
    let k_trf: TrfTensor<
        bf16,
        Chip,
        AttnCl,
        AttnSl,
        m![WinKeys % 8],
        m![WinKeys / 8, Head64 / 16, Head64 % 16 # 16],
    > = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![WinKeys % 8, WinKeys / 8, Head64 / 16], m![Head64 % 16]>()
        .collect::<m![WinKeys % 8, WinKeys / 8, Head64 / 16], m![Head64 % 16 # 16]>()
        .to_trf();
    drop(k_dm);

    let q_dm: DmTensor<bf16, Chip, AttnCl, AttnSl, m![QT, Head64]> = qkv_6d
        .tile::<m![Qkv3], 1, m![HeadCl, Head8, Qkv3 = 1 # 3, Wins, QG, QT, Head64]>(0)
        .to_dm(&mut device.tdma);

    // Load `v_dm` right after `q_dm` so it overlaps 100% with the Q@K^T + softmax window.
    let v_dm: DmTensor<bf16, Chip, AttnCl, AttnSl, m![WinKeys, Head64]> = qkv_k6d
        .tile::<m![Qkv3], 1, m![HeadCl, Head8, Qkv3 = 1 # 3, Wins, WinKeys, Head64]>(2)
        .to_dm(&mut device.tdma);
    // Overlap post-V preloads (`out_proj` `res_dm`, plus `Win1` `fc1` preload) with idle TDMA.
    let pre = after_v(device);

    let scores_masked: DmTensor<f32, Chip, AttnCl, AttnSl, m![QT, WinKeys]> = device
        .main
        .begin(q_dm.view())
        .fetch::<m![QT, WinKeys / 8, Head64 / 16], m![Head64 % 16]>()
        .collect::<m![QT, WinKeys / 8, Head64 / 16], m![Head64 % 16 # 16]>()
        .contract_outer::<m![QT, WinKeys / 8, Head64 / 16], m![Head64 % 16 # 16], _, _, _>(&k_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![QT, WinKeys / 8]>()
        .contract_lane::<m![QT, WinKeys / 8], m![WinKeys % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
        .vector_final()
        .commit_trim::<m![WinKeys % 8]>()
        .commit();
    drop(q_dm);
    drop(k_trf);
    drop(mask_vrf);

    let max_dm: DmTensor<f32, Chip, AttnCl, AttnSl, m![QT, 1 # 8]> = device
        .main
        .begin(scores_masked.view())
        .fetch::<m![QT, WinKeys / 8], m![WinKeys % 8]>()
        .collect::<m![QT, WinKeys / 8], m![WinKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![QT, WinKeys / 4], m![WinKeys % 4]>()
        .vector_intra_slice_reduce::<WinKeys, m![QT], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let max_vrf: VrfTensor<f32, Chip, AttnCl, AttnSl, m![QT, 1 # 8]> = device
        .sub
        .begin(max_dm.view())
        .fetch::<m![QT], m![1 # 8]>()
        .collect::<m![QT], m![1 # 8]>()
        .to_vrf();
    drop(max_dm);

    let probs_dm: DmTensor<bf16, Chip, AttnCl, AttnSl, m![QT, WinKeys]> = device
        .main
        .begin(scores_masked.view())
        .fetch::<m![QT, WinKeys / 8], m![WinKeys % 8]>()
        .collect::<m![QT, WinKeys / 8], m![WinKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![QT, WinKeys / 4], m![WinKeys % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![QT, WinKeys / 8], m![WinKeys % 8]>()
        .vector_final()
        .cast::<bf16, m![WinKeys % 8 # 16]>()
        .commit_trim::<m![WinKeys % 8]>()
        .commit();
    drop(scores_masked);
    drop(max_vrf);

    let mass_dm: DmTensor<f32, Chip, AttnCl, AttnSl, m![QT, 1 # 8]> = device
        .main
        .begin(probs_dm.view())
        .fetch::<m![QT, WinKeys / 8], m![WinKeys % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![QT, WinKeys / 8], m![WinKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![QT, WinKeys / 4], m![WinKeys % 4]>()
        .vector_intra_slice_reduce::<WinKeys, m![QT], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 1e-6_f32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    // Overlap `probs_trf` (`sub`, 2.36k) 100% with `mass_dm` (`main`, 2.45k).
    let probs_trf: TrfTensor<
        bf16,
        Chip,
        AttnCl,
        AttnSl,
        m![QT % 8],
        m![QT / 8, WinKeys / 16, WinKeys % 16],
    > = device
        .sub
        .begin(probs_dm.view())
        .fetch::<m![QT % 8, QT / 8, WinKeys / 16], m![WinKeys % 16]>()
        .collect::<m![QT % 8, QT / 8, WinKeys / 16], m![WinKeys % 16]>()
        .to_trf();
    drop(probs_dm);

    let mass_vrf: VrfTensor<f32, Chip, AttnCl, AttnSl, m![QT / 8, QT % 8, 1 # 8]> = device
        .sub
        .begin(mass_dm.view())
        .fetch::<m![QT / 8, QT % 8], m![1 # 8]>()
        .collect::<m![QT / 8, QT % 8], m![1 # 8]>()
        .to_vrf();
    drop(mass_dm);

    // Fused `P @ V / mass` + direct `f32 -> bf16` cast matching `HeadMajor32`.
    let ctx_dm: DmTensor<bf16, Chip, AttnCl, AttnSl, m![Head64 / 32, QT, Head64 % 32]> = device
        .main
        .begin(v_dm.view())
        .fetch::<m![Head64 / 32, WinKeys], m![Head64 % 32]>()
        .collect::<m![Head64 / 32, WinKeys, Head64 % 32 / 16], m![Head64 % 16]>()
        .contract_outer::<m![Head64 / 32, WinKeys, QT / 8], m![Head64 % 32], _, _, _>(&probs_trf)
        .contract_packet::<m![Head64 % 32]>()
        .contract_time::<m![Head64 / 32, QT / 8]>()
        .contract_lane::<m![Head64 / 32, QT / 8, QT % 8, Head64 % 32 / 8], m![Head64 % 8]>(
            LaneMode::Sequential,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Head64 / 32, QT / 8, QT % 8, Head64 % 32 / 4], m![Head64 % 4]>()
        .vector_fp_div(&mass_vrf)
        .vector_widen_concat::<m![Head64 / 32, QT / 8, QT % 8, Head64 % 32 / 8], m![Head64 % 8]>()
        .vector_final()
        .cast::<bf16, m![Head64 % 8 # 16]>()
        .commit_trim::<m![Head64 % 8]>()
        .commit();
    drop(v_dm);
    drop(probs_trf);
    drop(mass_vrf);

    let mut out_7d: HbmTensor<
        bf16,
        Chip,
        m![HeadCl, Head8, Head64 / 32, Wins, QG, QT, Head64 % 32],
    > = HbmTensor::new();
    ctx_dm
        .view()
        .to_hbm_view(&mut device.tdma, out_7d.view_mut());
    // SAFETY: `HeadCl*Head8*(Head64/32) == Inner/32`, `QG*QT == WinKeys`.
    (unsafe { out_7d.reshape() }, pre)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windowed_attention_geometry_invariants() {
        assert_eq!(HeadCl::SIZE * Head8::SIZE, 16);
        assert_eq!(Inner::SIZE, HeadCl::SIZE * Head8::SIZE * Head64::SIZE);
        assert_eq!(
            Qkv3072::SIZE,
            HeadCl::SIZE * Head8::SIZE * Qkv3::SIZE * Head64::SIZE
        );
        assert_eq!(WinKeys::SIZE, QGroups4::SIZE * Tile32::SIZE);
        assert_eq!(WinKeys::SIZE, QGroups8::SIZE * Tile16::SIZE);
        assert_eq!(WinKeys::SIZE, QGroups16::SIZE * Tile8::SIZE);
        // 8 windows x 8 heads/cluster x 4 query groups = 256 active slices per cluster.
        assert_eq!(Head8::SIZE * 8 * QGroups4::SIZE, 256);
    }
}
