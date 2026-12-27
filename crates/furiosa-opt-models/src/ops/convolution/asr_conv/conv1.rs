//! Stage 1 of the 8-PE fused ASR audio frontend: 8-band `p3` mel patch extraction +
//! 4-chunk-parallel `conv2d1` with fused `Gelu2x`.

use furiosa_opt_std::prelude::*;

use super::{
    CG8, Chunk4, Chunk8, ChunkGroups8, ConvCh, Freq64, Mel, Mel102, Pair2, Patch16, STORED_CH, T50,
    T51, T64, Tap3, commit_gelu2x_f32,
};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::parallel::Chip;

type P3WeightHbm =
    HbmTensor<bf16, Chip, m![Freq64 / 8, Mel / 16, Freq64 % 8, Patch16, Tap3, Mel % 16]>;
type Conv1WeightHbm = HbmTensor<bf16, Chip, m![ConvCh / 64, ConvCh % 64, Patch16]>;
type Conv1BiasHbm = HbmTensor<f32, Chip, m![ConvCh]>;

type Conv1Out<C> = HbmTensor<
    bf16,
    Chip,
    m![{ CG8<C> }, ConvCh / 64, ConvCh % 64 / 16, T64, Chunk8 / 4, Chunk4, Freq64, ConvCh % 16],
>;

macro_rules! tile_c1_out {
    ($conv1_out:expr, $cg:expr, $t_len:literal, $t_pos:expr) => {
        $conv1_out
            .view_mut()
            .tile::<CG8<C>, 1, m![
                { CG8<C> } = 1 #{!} ({ CG8<C> }),
                ConvCh / 64, ConvCh % 64 / 16, T64, Chunk8 / 4, Chunk4, Freq64, ConvCh % 16
            ]>($cg)
            .tile::<m![T64], $t_len, m![
                { CG8<C> } = 1 #{!} ({ CG8<C> }),
                ConvCh / 64, ConvCh % 64 / 16, T64 = $t_len #{!} 64, Chunk8 / 4, Chunk4, Freq64, ConvCh % 16
            ]>($t_pos)
    };
}

macro_rules! copy_p3_tap {
    ($device:expr, $src_50:expr, $pair_idx:literal, $col_dm:expr, $tap_idx:literal, $cl:ty, $sl:ty) => {{
        let col_t51: DmTensorViewMut<'_, bf16, Chip, $cl, $sl, m![T51 = 50, Tap3, Mel % 16]> =
            unsafe { $col_dm.view_mut().reshape() };
        $device
            .main
            .begin(
                $src_50.tile::<m![Pair2], 1, m![T51 = 50 # 51, Pair2 = 1 # 2, Mel % 16]>($pair_idx),
            )
            .fetch::<m![T51 = 50], m![Mel % 16]>()
            .collect::<m![T51 = 50], m![Mel % 16]>()
            .commit_trim::<m![Mel % 16]>()
            .commit_view(
                col_t51.tile::<m![Tap3], 1, m![T51 = 50, Tap3 = 1 #{!} 3, Mel % 16]>($tap_idx),
            );
    }};
}

/// Build the constant `p3` patch-extraction matrix and load `conv2d1` weights/bias from checkpoint.
pub fn load_p3_and_conv1_weights(
    cx: &mut Context<'_>,
    from: &Checkpoint,
) -> Result<(P3WeightHbm, Conv1WeightHbm, Conv1BiasHbm), LoadError> {
    let mut p3 = vec![bf16::from_f32(0.0); Freq64::SIZE * Patch16::SIZE * Tap3::SIZE * Mel::SIZE];
    for f in 0..Freq64::SIZE {
        let fg = f / 8;
        let fl = f % 8;
        for kt in 0..3 {
            for kf in 0..3 {
                let src_f = (2 * f) as isize + (kf as isize) - 1;
                if src_f >= 0 && (src_f as usize) < Mel::SIZE {
                    let s = src_f as usize;
                    let mg = s / 16;
                    let ml = s % 16;
                    let patch = kt * 3 + kf;
                    let idx = (((((fg * (Mel::SIZE / 16) + mg) * 8 + fl) * Patch16::SIZE + patch)
                        * Tap3::SIZE
                        + kt)
                        * 16)
                        + ml;
                    p3[idx] = bf16::from_f32(1.0);
                }
            }
        }
    }
    let p3_weight = cx.field("p3", "", |cx| {
        HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Freq64 / 8, Mel / 16, Freq64 % 8, Patch16, Tap3, Mel % 16]>::from_vec(
                p3,
            ),
        )
    })?;

    let (conv1_weight, conv1_bias) = cx.field("conv2d1", "conv2d1", |cx| {
        let w = cx.field("weight", "weight", |cx| {
            cx.floats(from, &[STORED_CH, 1, 3, 3])
        })?;
        let b = cx.field("bias", "bias", |cx| cx.floats(from, &[STORED_CH]))?;
        let mut packed = vec![bf16::from_f32(0.0); ConvCh::SIZE * Patch16::SIZE];
        for c in 0..STORED_CH {
            for kt in 0..3 {
                for kf in 0..3 {
                    packed[c * Patch16::SIZE + (kt * 3 + kf)] =
                        bf16::from_f32(w[(c * 3 + kf) * 3 + kt]);
                }
            }
        }
        let mut bias = vec![0.0_f32; ConvCh::SIZE];
        bias[..STORED_CH].copy_from_slice(&b);
        Ok((
            cx.field("w", "", |cx| {
                HbmTensor::load(
                    cx,
                    HostTensor::<bf16, m![ConvCh / 64, ConvCh % 64, Patch16]>::from_vec(packed),
                )
            })?,
            cx.field("b", "", |cx| {
                HbmTensor::load(cx, HostTensor::<f32, m![ConvCh]>::from_vec(bias))
            })?,
        ))
    })?;

    Ok((p3_weight, conv1_weight, conv1_bias))
}

/// Stage 1: 8-band `p3` (contiguous `[C, Mel/16, Mel102, Mel%16]` bursts, double-buffered across
/// `CG8`) + 4-chunk-parallel `conv2d1` (`C1Sl = [Chunk4, ConvCh/64, Freq64/8]`, 4x less `patches`
/// replication, fused `Gelu2x`, double-buffered across `CG8`).
pub fn run_conv2d1_v6<C: AxisName, N>(
    device: &mut Device,
    p3_weight: &P3WeightHbm,
    conv1_weight: &Conv1WeightHbm,
    conv1_bias: &Conv1BiasHbm,
    mel: &HbmTensor<bf16, Chip, m![C, Mel / 16, Mel102, Mel % 16]>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (
    HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, ConvCh / 16, T64, Chunk8 / 4, Chunk4, Freq64, ConvCh % 16],
    >,
    N,
) {
    type P3Cl = m![Chunk8 / 4];
    type P3Sl = m![Chunk4, Freq64 / 8, Mel / 16];
    type P3Kept = m![Chunk4, Freq64 / 8, Freq64 % 8];
    type MelDm = DmTensor<bf16, Chip, P3Cl, P3Sl, m![Mel102, Mel % 16]>;
    type PatchDm = DmTensor<bf16, Chip, P3Cl, P3Kept, m![T50, Patch16]>;

    let p3_dm: DmTensor<bf16, Chip, P3Cl, P3Sl, m![Freq64 % 8, Patch16, Tap3, Mel % 16]> =
        p3_weight.to_dm(&mut device.tdma);
    let p3_trf: TrfTensor<
        bf16,
        Chip,
        P3Cl,
        P3Sl,
        m![Patch16 % 8],
        m![Freq64 % 8, Patch16 / 8, Tap3, Mel % 16 # 16],
    > = device
        .sub
        .begin(p3_dm.view())
        .fetch::<m![Patch16 % 8, Freq64 % 8, Patch16 / 8, Tap3], m![Mel % 16]>()
        .collect::<m![Patch16 % 8, Freq64 % 8, Patch16 / 8, Tap3], m![Mel % 16 # 16]>()
        .to_trf();
    drop(p3_dm);

    let mel_g: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ CG8<C> }, Chunk8 / 4, Chunk4, Mel / 16, Mel102, Mel % 16],
    > = unsafe { mel.view().reshape() };
    let mut patches: HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, Chunk8 / 4, Chunk4, Freq64, T50, Patch16],
    > = HbmTensor::new();

    let load_mel = |device: &mut Device, cg: usize, dst: &mut MelDm| {
        mel_g
            .tile::<CG8<C>, 1, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                Chunk8 / 4,
                Chunk4,
                Mel / 16,
                Mel102,
                Mel % 16
            ]>(cg)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let run_p3 = |device: &mut Device, mel_dm: &MelDm, dst: &mut PatchDm| {
        let mel_51: DmTensorView<'_, bf16, Chip, P3Cl, P3Sl, m![T51, Pair2, Mel % 16]> =
            unsafe { mel_dm.view().reshape() };
        let mut col_dm: DmTensor<bf16, Chip, P3Cl, P3Sl, m![T50, Tap3, Mel % 16]> = DmTensor::new();
        let head_50 = mel_51.tile::<m![T51], 50, m![T51 = 50 # 51, Pair2, Mel % 16]>(0);
        let tail_50 = mel_51.tile::<m![T51], 50, m![T51 = 50 # 51, Pair2, Mel % 16]>(1);
        copy_p3_tap!(device, head_50, 0, col_dm, 0, P3Cl, P3Sl);
        copy_p3_tap!(device, head_50, 1, col_dm, 1, P3Cl, P3Sl);
        copy_p3_tap!(device, tail_50, 0, col_dm, 2, P3Cl, P3Sl);

        device
            .main
            .begin(col_dm.view())
            .fetch::<m![T50, Tap3], m![Mel % 16]>()
            .collect::<m![T50, Tap3], m![Mel % 16 # 16]>()
            .contract_outer::<m![T50, Tap3, Freq64 % 8, Patch16 / 8], m![Mel % 16 # 16], _, _, _>(
                &p3_trf,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![T50, Freq64 % 8, Patch16 / 8]>()
            .contract_lane::<m![T50, Freq64 % 8, Patch16 / 8], m![Patch16 % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<P3Kept, m![T50, Patch16 / 8]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .cast::<bf16, m![Patch16 % 8 # 16]>()
            .commit_trim::<m![Patch16 % 8]>()
            .commit_view(dst.view_mut());
    };
    let store_patch = |device: &mut Device,
                       src: &PatchDm,
                       patches: &mut HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, Chunk8 / 4, Chunk4, Freq64, T50, Patch16],
    >,
                       cg: usize| {
        src.view().to_hbm_view(
            &mut device.tdma,
            patches.view_mut().tile::<CG8<C>, 1, m![
                { CG8<C> } = 1 #{!} ({ CG8<C> }),
                Chunk8 / 4,
                Chunk4,
                Freq64,
                T50,
                Patch16
            ]>(cg),
        );
    };

    let n_cg = ChunkGroups8::<C>::SIZE;
    let mut m0: MelDm = DmTensor::new();
    let mut m1: MelDm = DmTensor::new();
    let mut pa0: PatchDm = DmTensor::new();
    let mut pa1: PatchDm = DmTensor::new();

    load_mel(device, 0, &mut m0);
    if const { ChunkGroups8::<C>::SIZE > 1 } {
        load_mel(device, 1, &mut m1);
    }
    for pair in 0..n_cg / 2 {
        let cg = 2 * pair;
        run_p3(device, &m0, &mut pa0);
        store_patch(device, &pa0, &mut patches, cg);
        if cg + 2 < n_cg {
            load_mel(device, cg + 2, &mut m0);
        }
        run_p3(device, &m1, &mut pa1);
        store_patch(device, &pa1, &mut patches, cg + 1);
        if cg + 3 < n_cg {
            load_mel(device, cg + 3, &mut m1);
        }
    }
    if const { ChunkGroups8::<C>::SIZE % 2 == 1 } {
        run_p3(device, &m0, &mut pa0);
        store_patch(device, &pa0, &mut patches, n_cg - 1);
    }
    drop(p3_trf);
    drop(m0);
    drop(m1);
    drop(pa0);
    drop(pa1);

    // Conv2d1: ALL 4 chunks in parallel (`C1Sl = [Chunk4, ConvCh/64, Freq64/8]` -> 2x less
    // `patches` replication + 680 GB/s HBM writes on `store_c1`, fused `Gelu2x`, double-buffered).
    type C1Cl = m![Chunk8 / 4];
    type C1Sl = m![Chunk4, ConvCh / 64, Freq64 / 8];
    type PDm = DmTensor<bf16, Chip, C1Cl, C1Sl, m![Freq64 % 8, T50, Patch16]>;
    type B1Dm = DmTensor<f32, Chip, C1Cl, C1Sl, m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16]>;
    type YDm = DmTensor<bf16, Chip, C1Cl, C1Sl, m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16]>;

    let w1_dm: DmTensor<bf16, Chip, C1Cl, C1Sl, m![ConvCh % 64, Patch16]> =
        conv1_weight.to_dm(&mut device.tdma);
    let w1_trf: TrfTensor<
        bf16,
        Chip,
        C1Cl,
        C1Sl,
        m![ConvCh % 8],
        m![ConvCh % 64 / 16, ConvCh % 16 / 8, Patch16 # 16],
    > = device
        .sub
        .begin(w1_dm.view())
        .fetch::<m![ConvCh % 8, ConvCh % 64 / 16, ConvCh % 16 / 8], m![Patch16]>()
        .collect::<m![ConvCh % 8, ConvCh % 64 / 16, ConvCh % 16 / 8], m![Patch16 # 16]>()
        .to_trf();
    drop(w1_dm);

    let b1_dm: DmTensor<f32, Chip, C1Cl, C1Sl, m![ConvCh % 64]> =
        conv1_bias.to_dm(&mut device.tdma);
    let b1_vrf: VrfTensor<
        f32,
        Chip,
        C1Cl,
        C1Sl,
        m![ConvCh % 64 / 16, ConvCh % 16 / 8, ConvCh % 8],
    > = device
        .sub
        .begin(b1_dm.view())
        .fetch::<m![ConvCh % 64 / 16, ConvCh % 16 / 8], m![ConvCh % 8]>()
        .collect::<m![ConvCh % 64 / 16, ConvCh % 16 / 8], m![ConvCh % 8]>()
        .to_vrf();
    drop(b1_dm);

    let mut zero1: DmTensor<
        bf16,
        Chip,
        C1Cl,
        C1Sl,
        m![ConvCh % 64 / 16, T64 = 1, Freq64 % 8, ConvCh % 16],
    > = DmTensor::new();
    zero1
        .view_mut()
        .memset(const { bf16::from_bits(0) }, &mut device.sub);

    let mut conv1_out: Conv1Out<C> = HbmTensor::new();

    let load_p = |device: &mut Device, cg: usize, dst: &mut PDm| {
        patches
            .view()
            .tile::<CG8<C>, 1, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                Chunk8 / 4,
                Chunk4,
                Freq64,
                T50,
                Patch16
            ]>(cg)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let run_c1_mm_gelu = |device: &mut Device, p_dm: &PDm, b_dm: &mut B1Dm, y_dm: &mut YDm| {
        device
            .main
            .begin(p_dm.view())
            .fetch::<m![ConvCh % 64 / 16, T50, Freq64 % 8], m![Patch16]>()
            .collect::<m![ConvCh % 64 / 16, T50, Freq64 % 8], m![Patch16 # 16]>()
            .contract_outer::<
                m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16 / 8],
                m![Patch16 # 16],
                _,
                _,
                _,
            >(&w1_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16 / 8]>()
            .contract_lane::<
                m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16 / 8],
                m![ConvCh % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &b1_vrf)
            .vector_final()
            .commit_trim::<m![ConvCh % 8]>()
            .commit_view(b_dm.view_mut());
        commit_gelu2x_f32!(
            device,
            b_dm.view(),
            y_dm.view_mut(),
            collect = m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16 / 8],
            narrow = m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16 / 4],
            ax = ConvCh,
        );
    };
    let store_c1 = |device: &mut Device, y_dm: &YDm, conv1_out: &mut Conv1Out<C>, cg: usize| {
        let y_t64: DmTensorView<
            '_,
            bf16,
            Chip,
            C1Cl,
            C1Sl,
            m![ConvCh % 64 / 16, T64 = 50, Freq64 % 8, ConvCh % 16],
        > = unsafe { y_dm.view().reshape() };
        y_t64.to_hbm_view(&mut device.tdma, tile_c1_out!(conv1_out, cg, 50, 1));
    };

    let mut p0: PDm = DmTensor::new();
    let mut p1: PDm = DmTensor::new();
    let mut b_tmp: B1Dm = DmTensor::new();
    let mut y0: YDm = DmTensor::new();
    let mut y1: YDm = DmTensor::new();

    load_p(device, 0, &mut p0);
    if const { ChunkGroups8::<C>::SIZE > 1 } {
        load_p(device, 1, &mut p1);
    }
    let next = if const { ChunkGroups8::<C>::SIZE % 2 == 1 } {
        for pair in 0..n_cg / 2 {
            let cg = 2 * pair;
            run_c1_mm_gelu(device, &p0, &mut b_tmp, &mut y0);
            store_c1(device, &y0, &mut conv1_out, cg);
            run_c1_mm_gelu(device, &p1, &mut b_tmp, &mut y1);
            if cg + 2 < n_cg {
                load_p(device, cg + 2, &mut p0);
            }
            store_c1(device, &y1, &mut conv1_out, cg + 1);
            if cg + 3 < n_cg {
                load_p(device, cg + 3, &mut p1);
            }
        }
        drop(p1);
        drop(y1);
        let next = prefetch(device);
        run_c1_mm_gelu(device, &p0, &mut b_tmp, &mut y0);
        store_c1(device, &y0, &mut conv1_out, n_cg - 1);
        next
    } else {
        for pair in 0..n_cg / 2 - 1 {
            let cg = 2 * pair;
            run_c1_mm_gelu(device, &p0, &mut b_tmp, &mut y0);
            store_c1(device, &y0, &mut conv1_out, cg);
            run_c1_mm_gelu(device, &p1, &mut b_tmp, &mut y1);
            load_p(device, cg + 2, &mut p0);
            store_c1(device, &y1, &mut conv1_out, cg + 1);
            load_p(device, cg + 3, &mut p1);
        }
        let cg = n_cg - 2;
        run_c1_mm_gelu(device, &p0, &mut b_tmp, &mut y0);
        store_c1(device, &y0, &mut conv1_out, cg);
        drop(p0);
        let next = prefetch(device);
        run_c1_mm_gelu(device, &p1, &mut b_tmp, &mut y1);
        store_c1(device, &y1, &mut conv1_out, cg + 1);
        next
    };
    for cg in 0..n_cg {
        zero1
            .view()
            .to_hbm_view(&mut device.tdma, tile_c1_out!(conv1_out, cg, 1, 0));
        zero1
            .view()
            .to_hbm_view(&mut device.tdma, tile_c1_out!(conv1_out, cg, 1, 51));
    }

    drop(w1_trf);
    drop(b1_vrf);
    drop(zero1);
    drop(patches);
    // SAFETY: `(ConvCh/64) * (ConvCh%64/16) == ConvCh/16`.
    (unsafe { conv1_out.reshape() }, next)
}
