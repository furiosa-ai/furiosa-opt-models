//! Row-major/block layout conversions, decode/prefill embedding gathers, and RoPE gathers.

use furiosa_opt_std::prelude::*;

use crate::tensor::parallel::Chip;

use super::weights::FastAsrDecoder;
use super::{
    AsrAudioBufCap, AsrBatch, AsrKvCap, AsrVocab, AsrWave8, AsrWaves8, Blk, Blk32, BlkNormCluster,
    BlkNormSlices, BlkW32, HalfHead, HalfOf, PrefillQBatch, PrefillShape, RowTiles64, TalkHidden,
    Tile64, Tiles64,
};

pub(crate) fn rowmajor_to_blk<R: AxisName>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, m![R, TalkHidden]>,
) -> HbmTensor<bf16, Chip, Blk<R, TalkHidden>> {
    // SAFETY: `R == Tiles64<R> * Tile64`.
    let x_tiled: HbmTensorView<'_, bf16, Chip, m![{ Tiles64<R> }, Tile64, TalkHidden]> =
        unsafe { input.view().reshape() };
    let mut out: HbmTensor<bf16, Chip, Blk<R, TalkHidden>> = HbmTensor::new();
    #[unroll]
    for tile in 0..RowTiles64::<R>::SIZE {
        let dm: DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNormSlices,
            m![Tile64 % 4, TalkHidden % 64],
        > = x_tiled
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                Tile64,
                TalkHidden
            ]>(tile)
            .to_dm(&mut device.tdma);
        dm.view().to_hbm_view(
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

/// Convert block-contiguous `Blk32<R, TalkHidden>` to row-major `[R, TalkHidden]` once at prefill
/// exit in one full-burst intra-cluster DM transpose (`2 KB` reads -> `4 KB` row-major writes).
pub(crate) fn blk_to_rowmajor<R: PrefillShape>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
) -> HbmTensor<bf16, Chip, m![R, TalkHidden]> {
    type Cl = m![Tile64 / 32];
    let mut out_tiled: HbmTensor<bf16, Chip, m![{ Tiles64<R> }, Tile64, TalkHidden]> =
        HbmTensor::new();

    macro_rules! transpose_dm_to_hbm {
        ($in_sl:ty, $out_sl:ty, $src:expr, $dst:expr) => {{
            let in_dm: DmTensor<
                bf16,
                Chip,
                Cl,
                $in_sl,
                m![TalkHidden % 64 / 32, Tile64 % 32, TalkHidden % 32],
            > = $src.to_dm(&mut device.tdma);
            let mut rm_dm: DmTensor<
                bf16,
                Chip,
                Cl,
                $out_sl,
                m![TalkHidden / 64, TalkHidden % 64 / 32, TalkHidden % 32],
            > = DmTensor::new();
            in_dm.view().to_dm_view(&mut device.tdma, rm_dm.view_mut());
            drop(in_dm);
            // SAFETY: `(TalkHidden / 64) * 2 * 32 == TalkHidden`.
            let rm_flat: DmTensor<bf16, Chip, Cl, $out_sl, m![TalkHidden]> =
                unsafe { rm_dm.reshape() };
            rm_flat.view().to_hbm_view(&mut device.tdma, $dst);
        }};
    }

    if const { R::BLOCKS <= 8 } {
        transpose_dm_to_hbm!(
            m![{ Tiles64<R> } # 8, TalkHidden / 64],
            m![{ Tiles64<R> } # 8, Tile64 % 32],
            input,
            out_tiled.view_mut()
        );
    } else {
        macro_rules! convert_range {
            ($c:literal, $start:expr) => {
                transpose_dm_to_hbm!(
                    m![{ Tiles64<R> } = $c # 8, TalkHidden / 64],
                    m![{ Tiles64<R> } = $c # 8, Tile64 % 32],
                    input.view().tile::<m![{ Tiles64<R> }], $c, m![
                        { Tiles64<R> } = $c # ({ Tiles64<R> }),
                        TalkHidden / 32,
                        Tile64,
                        TalkHidden % 32
                    ]>($start),
                    out_tiled.view_mut().tile::<m![{ Tiles64<R> }], $c, m![
                        { Tiles64<R> } = $c #{!} ({ Tiles64<R> }),
                        Tile64,
                        TalkHidden
                    ]>($start)
                );
            };
        }
        convert_range!(8, 0);
        if const { R::BLOCKS == 10 } {
            convert_range!(2, 8);
        } else {
            convert_range!(4, 8);
        }
    }
    // SAFETY: `Tiles64<R> * Tile64 == R`.
    unsafe { out_tiled.reshape() }
}

/// Convert `[Tile64]` `i32` row indices to byte offsets (`idx * 4096`) on device.
#[inline(always)]
fn scale_indices_to_bytes_dm<S: M>(
    device: &mut Device,
    src_dm: &DmTensor<i32, Chip, m![1 # 2], S, m![Tile64]>,
) -> DmTensor<i32, Chip, m![1 # 2], S, m![Tile64]> {
    device
        .main
        .begin(src_dm.view())
        .fetch::<m![Tile64 / 8], m![Tile64 % 8]>()
        .collect::<m![Tile64 / 8], m![Tile64 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(
            FxpBinaryOp::MulInt,
            (TalkHidden::SIZE * size_of::<bf16>()) as i32,
        )
        .vector_final()
        .commit_trim::<m![Tile64 % 8]>()
        .commit()
}

/// Wave-sliced on-device embedding gather for decode: `[AsrBatch]` `i32` token IDs ->
/// contiguous `BlkW32<W, TalkHidden>`.
pub(crate) fn gather_embed_decode_waves<W: AxisName, const WAVES: usize>(
    device: &mut Device,
    embed_tokens: &HbmTensor<bf16, Chip, m![AsrVocab, TalkHidden]>,
    token_ids: &HbmTensor<i32, Chip, m![AsrBatch]>,
) -> HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>> {
    // SAFETY: `AsrBatch == Tile64 == AsrWaves8 * AsrWave8`.
    let ids_64: HbmTensorView<'_, i32, Chip, m![Tile64]> = unsafe { token_ids.view().reshape() };
    let ids_dm: DmTensor<i32, Chip, m![1 # 2], m![1 # 256], m![Tile64]> =
        ids_64.to_dm(&mut device.tdma);
    let tok_off_64: HbmTensor<i32, Chip, m![Tile64]> =
        scale_indices_to_bytes_dm(device, &ids_dm).to_hbm(&mut device.tdma);
    let off_w: HbmTensorView<'_, i32, Chip, m![AsrWaves8, AsrWave8]> =
        unsafe { tok_off_64.view().reshape() };
    let mut out_w: HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>> = HbmTensor::new();

    macro_rules! gather_w {
        ($w:literal) => {{
            let mut off_t: HbmTensor<i32, Chip, m![AsrWaves8 = $w, AsrWave8]> = HbmTensor::new();
            off_w
                .tile::<m![AsrWaves8], $w, m![AsrWaves8 = $w # 8, AsrWave8]>(0)
                .to_hbm_view(&mut device.tdma, off_t.view_mut());
            let gathered_dm: DmTensor<
                bf16,
                Chip,
                m![1 # 2],
                m![[AsrWaves8 = $w, AsrWave8] # 256],
                m![TalkHidden / 32, TalkHidden % 32],
            > = embed_tokens
                .gather::<m![AsrVocab], m![TalkHidden]>()
                .by_byte_offsets(&off_t)
                .to_dm(&mut device.tdma);
            // SAFETY: `W::SIZE == $w`.
            let dst_v: HbmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![TalkHidden / 32, AsrWaves8 = $w, AsrWave8, TalkHidden % 32],
            > = unsafe { out_w.view_mut().reshape() };
            gathered_dm.view().to_hbm_view(&mut device.tdma, dst_v);
        }};
    }

    if const { WAVES <= 1 } {
        gather_w!(1);
    } else if const { WAVES <= 2 } {
        gather_w!(2);
    } else if const { WAVES <= 4 } {
        gather_w!(4);
    } else {
        // SAFETY: `Tile64 == AsrWaves8 * AsrWave8` and `W::SIZE == 8`.
        let off_full: HbmTensor<i32, Chip, m![AsrWaves8, AsrWave8]> =
            unsafe { tok_off_64.reshape() };
        let gathered_dm: DmTensor<
            bf16,
            Chip,
            m![1 # 2],
            m![[AsrWaves8, AsrWave8] # 256],
            m![TalkHidden / 32, TalkHidden % 32],
        > = embed_tokens
            .gather::<m![AsrVocab], m![TalkHidden]>()
            .by_byte_offsets(&off_full)
            .to_dm(&mut device.tdma);
        let dst_v: HbmTensorViewMut<
            '_,
            bf16,
            Chip,
            m![TalkHidden / 32, AsrWaves8, AsrWave8, TalkHidden % 32],
        > = unsafe { out_w.view_mut().reshape() };
        gathered_dm.view().to_hbm_view(&mut device.tdma, dst_v);
    }

    out_w
}

/// On-device prefill embedding assembly (`audio_offsets >= 0 ? audio_embeds : embed_tokens`),
/// writing block-contiguous `Blk32<R, TalkHidden>` directly in HBM.
pub(crate) fn assemble_prefill<R: PrefillShape>(
    device: &mut Device,
    embed_tokens: &HbmTensor<bf16, Chip, m![AsrVocab, TalkHidden]>,
    token_ids: &HbmTensor<i32, Chip, m![R]>,
    audio_embeds: &HbmTensor<bf16, Chip, m![AsrAudioBufCap, TalkHidden]>,
    audio_offsets: &HbmTensor<i32, Chip, m![R]>,
) -> HbmTensor<bf16, Chip, Blk32<R, TalkHidden>> {
    use BitReq::{Ignore, One};

    // SAFETY: `R == Tiles64<R> * Tile64`.
    let ids_tiled: HbmTensorView<'_, i32, Chip, m![{ Tiles64<R> }, Tile64]> =
        unsafe { token_ids.view().reshape() };
    let aoff_tiled: HbmTensorView<'_, i32, Chip, m![{ Tiles64<R> }, Tile64]> =
        unsafe { audio_offsets.view().reshape() };

    type OffSl<R> = m![{ Tiles64<R> } # 256];
    let ids_dm: DmTensor<i32, Chip, m![1 # 2], OffSl<R>, m![Tile64]> =
        ids_tiled.to_dm(&mut device.tdma);
    let tok_byte_off: HbmTensor<i32, Chip, m![{ Tiles64<R> }, Tile64]> =
        scale_indices_to_bytes_dm(device, &ids_dm).to_hbm(&mut device.tdma);

    let aoff_1_dm: DmTensor<i32, Chip, m![1 # 2], OffSl<R>, m![Tile64]> =
        aoff_tiled.clone().to_dm(&mut device.tdma);
    let aud_idx_dm: DmTensor<i32, Chip, m![1 # 2], OffSl<R>, m![Tile64]> = device
        .main
        .begin(aoff_1_dm.view())
        .fetch::<m![Tile64 / 8], m![Tile64 % 8]>()
        .collect::<m![Tile64 / 8], m![Tile64 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpI32::Max, 0i32)
        .vector_final()
        .commit_trim::<m![Tile64 % 8]>()
        .commit();
    let aud_byte_off: HbmTensor<i32, Chip, m![{ Tiles64<R> }, Tile64]> =
        scale_indices_to_bytes_dm(device, &aud_idx_dm).to_hbm(&mut device.tdma);

    type RowCl = m![Tile64 / 32];
    let is_aud_guard = TagGuard::matches([One, Ignore, Ignore, Ignore]);

    macro_rules! blend_and_store {
        ($row_sl:ty, $store_sl:ty, $tok_off:expr, $aud_off:expr, $aoff_src:expr, $dst:expr) => {{
            let tok_dm: DmTensor<
                bf16,
                Chip,
                RowCl,
                $row_sl,
                m![TalkHidden / 512, TalkHidden % 512],
            > = embed_tokens
                .gather::<m![AsrVocab], m![TalkHidden]>()
                .by_byte_offsets($tok_off)
                .to_dm(&mut device.tdma);
            let aud_dm: DmTensor<
                bf16,
                Chip,
                RowCl,
                $row_sl,
                m![TalkHidden / 512, TalkHidden % 512],
            > = audio_embeds
                .gather::<m![AsrAudioBufCap], m![TalkHidden]>()
                .by_byte_offsets($aud_off)
                .to_dm(&mut device.tdma);
            let aoff_dm: DmTensor<i32, Chip, RowCl, $row_sl, m![1 # 8]> =
                $aoff_src.to_dm(&mut device.tdma);

            let aud_mask_dm: DmTensor<f32, Chip, RowCl, $row_sl, m![1 # 8]> = device
                .main
                .begin(aoff_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Greater(-1),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_reinterpret::<f32>()
                .vector_narrow_split::<m![1 # 4], m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(is_aud_guard, 1.0f32))
                .vector_widen_concat::<m![1], m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let tok_mask_dm: DmTensor<f32, Chip, RowCl, $row_sl, m![1 # 8]> = device
                .main
                .begin(aud_mask_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![1 # 4], m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
                .vector_fp_binary(FpBinaryOp::AddF, 1.0f32)
                .vector_widen_concat::<m![1], m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let aud_mask_vrf: VrfTensor<f32, Chip, RowCl, $row_sl, m![1 # 8]> = device
                .sub
                .begin(aud_mask_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let tok_mask_vrf: VrfTensor<f32, Chip, RowCl, $row_sl, m![1 # 8]> = device
                .sub
                .begin(tok_mask_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();

            let mut blended_dm: DmTensor<
                bf16,
                Chip,
                RowCl,
                $row_sl,
                m![TalkHidden / 512, TalkHidden % 512],
            > = DmTensor::new();
            #[unroll]
            for q in 0..4 {
                let aud_part_dm: DmTensor<f32, Chip, RowCl, $row_sl, m![TalkHidden % 512]> = device
                    .main
                    .begin(aud_dm.view().tile::<
                        m![TalkHidden / 512],
                        1,
                        m![TalkHidden / 512 = 1 # 4, TalkHidden % 512],
                    >(q))
                    .fetch::<m![TalkHidden % 512 / 16], m![TalkHidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![TalkHidden % 512 / 4], m![TalkHidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &aud_mask_vrf)
                    .vector_widen_concat::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                    .vector_final()
                    .commit_trim::<m![TalkHidden % 8]>()
                    .commit();
                let aud_part_vrf: VrfTensor<f32, Chip, RowCl, $row_sl, m![TalkHidden % 512]> =
                    device
                        .sub
                        .begin(aud_part_dm.view())
                        .fetch::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                        .collect::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                        .to_vrf();
                device
                    .main
                    .begin(tok_dm.view().tile::<
                        m![TalkHidden / 512],
                        1,
                        m![TalkHidden / 512 = 1 # 4, TalkHidden % 512],
                    >(q))
                    .fetch::<m![TalkHidden % 512 / 16], m![TalkHidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![TalkHidden % 512 / 4], m![TalkHidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &tok_mask_vrf)
                    .vector_fp_binary(FpBinaryOp::AddF, &aud_part_vrf)
                    .vector_widen_concat::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                    .vector_final()
                    .cast::<bf16, m![TalkHidden % 8 # 16]>()
                    .commit_trim::<m![TalkHidden % 8]>()
                    .commit_view(blended_dm.view_mut().tile::<
                        m![TalkHidden / 512],
                        1,
                        m![TalkHidden / 512 = 1 #{!} 4, TalkHidden % 512],
                    >(q));
            }
            drop(tok_dm);
            drop(aud_dm);

            // SAFETY: `TalkHidden == 32 * 2 * 32`.
            let blended_blk: DmTensor<
                bf16,
                Chip,
                RowCl,
                $row_sl,
                m![TalkHidden / 64, TalkHidden % 64 / 32, TalkHidden % 32],
            > = unsafe { blended_dm.reshape() };
            let mut out_store: DmTensor<
                bf16,
                Chip,
                RowCl,
                $store_sl,
                m![TalkHidden % 64 / 32, Tile64 % 32, TalkHidden % 32],
            > = DmTensor::new();
            blended_blk
                .view()
                .to_dm_view(&mut device.tdma, out_store.view_mut());
            drop(blended_blk);
            out_store.view().to_hbm_view(&mut device.tdma, $dst);
        }};
    }

    macro_rules! assemble_range {
        ($c:literal, $start:expr, $out_blk:expr) => {{
            let mut tok_off_c: HbmTensor<i32, Chip, m![{ Tiles64<R> } = $c, Tile64]> =
                HbmTensor::new();
            tok_byte_off
                .view()
                .tile::<m![{ Tiles64<R> }], $c, m![
                    { Tiles64<R> } = $c # ({ Tiles64<R> }),
                    Tile64
                ]>($start)
                .to_hbm_view(&mut device.tdma, tok_off_c.view_mut());
            let mut aud_off_c: HbmTensor<i32, Chip, m![{ Tiles64<R> } = $c, Tile64]> =
                HbmTensor::new();
            aud_byte_off
                .view()
                .tile::<m![{ Tiles64<R> }], $c, m![
                    { Tiles64<R> } = $c # ({ Tiles64<R> }),
                    Tile64
                ]>($start)
                .to_hbm_view(&mut device.tdma, aud_off_c.view_mut());
            let aoff_c = aoff_tiled.clone().tile::<m![{ Tiles64<R> }], $c, m![
                { Tiles64<R> } = $c # ({ Tiles64<R> }),
                Tile64
            ]>($start);
            blend_and_store!(
                m![{ Tiles64<R> } = $c # 8, Tile64 % 32],
                m![{ Tiles64<R> } = $c # 8, TalkHidden / 64],
                &tok_off_c,
                &aud_off_c,
                aoff_c,
                $out_blk.view_mut().tile::<m![{ Tiles64<R> }], $c, m![
                    { Tiles64<R> } = $c #{!} ({ Tiles64<R> }),
                    TalkHidden / 32,
                    Tile64,
                    TalkHidden % 32
                ]>($start)
            );
        }};
    }

    let mut out_blk: HbmTensor<bf16, Chip, Blk32<R, TalkHidden>> = HbmTensor::new();
    if const { R::BLOCKS <= 8 } {
        blend_and_store!(
            m![{ Tiles64<R> } # 8, Tile64 % 32],
            m![{ Tiles64<R> } # 8, TalkHidden / 64],
            &tok_byte_off,
            &aud_byte_off,
            aoff_tiled,
            out_blk.view_mut()
        );
    } else if const { R::BLOCKS == 10 } {
        assemble_range!(8, 0, out_blk);
        assemble_range!(2, 8, out_blk);
    } else {
        assemble_range!(8, 0, out_blk);
        assemble_range!(4, 8, out_blk);
    }
    out_blk
}

pub(crate) fn gather_prefill_rope<R: PrefillShape>(
    device: &mut Device,
    model: &FastAsrDecoder,
    rope_offsets: &HbmTensor<i32, Chip, m![R]>,
) -> (
    HbmTensor<bf16, Chip, m![R, HalfHead]>,
    HbmTensor<bf16, Chip, m![R, HalfHead]>,
) {
    macro_rules! gather_pair {
        ($cl:ty, $sl:ty, $offs:expr) => {{
            let c: DmTensor<bf16, Chip, $cl, $sl, m![HalfHead]> = model
                .rope_cos
                .view()
                .gather::<m![AsrKvCap], m![HalfHead]>()
                .by_byte_offsets($offs)
                .to_dm(&mut device.tdma);
            let s: DmTensor<bf16, Chip, $cl, $sl, m![HalfHead]> = model
                .rope_sin
                .view()
                .gather::<m![AsrKvCap], m![HalfHead]>()
                .by_byte_offsets($offs)
                .to_dm(&mut device.tdma);
            (c, s)
        }};
    }
    if const { R::BLOCKS <= 4 } {
        let (c, s) = gather_pair!(m![1 # 2], m![R / 64 # 4, R % 64], rope_offsets);
        (c.to_hbm(&mut device.tdma), s.to_hbm(&mut device.tdma))
    } else if const { R::BLOCKS == 6 } {
        let (c, s) = gather_pair!(
            m![R / 128 # 4 / 2],
            m![R / 128 # 4 % 2, R % 128],
            rope_offsets
        );
        (c.to_hbm(&mut device.tdma), s.to_hbm(&mut device.tdma))
    } else if const { R::BLOCKS == 8 } {
        let (c, s) = gather_pair!(
            m![R / ({ HalfOf<R> })],
            m![R % ({ HalfOf<R> })],
            rope_offsets
        );
        (c.to_hbm(&mut device.tdma), s.to_hbm(&mut device.tdma))
    } else {
        // SAFETY: `R == Tiles64<R> * PrefillQBatch`.
        let rope_2d: HbmTensorView<'_, i32, Chip, m![{ Tiles64<R> }, PrefillQBatch]> =
            unsafe { rope_offsets.view().reshape() };
        let mut cos_2d: HbmTensor<bf16, Chip, m![{ Tiles64<R> }, PrefillQBatch, HalfHead]> =
            HbmTensor::new();
        let mut sin_2d: HbmTensor<bf16, Chip, m![{ Tiles64<R> }, PrefillQBatch, HalfHead]> =
            HbmTensor::new();
        macro_rules! gather_rope_slice {
            ($c:literal, $start:expr, $cl:ty, $sl:ty) => {{
                let mut rt: HbmTensor<i32, Chip, m![{ Tiles64<R> } = $c, PrefillQBatch]> =
                    HbmTensor::new();
                rope_2d
                    .tile::<m![{ Tiles64<R> }], $c, m![
                        { Tiles64<R> } = $c # ({ Tiles64<R> }),
                        PrefillQBatch
                    ]>($start)
                    .to_hbm_view(&mut device.tdma, rt.view_mut());
                let (ct, st) = gather_pair!($cl, $sl, &rt);
                ct.view().to_hbm_view(
                    &mut device.tdma,
                    cos_2d.view_mut().tile::<m![{ Tiles64<R> }], $c, m![
                        { Tiles64<R> } = $c #{!} ({ Tiles64<R> }),
                        PrefillQBatch,
                        HalfHead
                    ]>($start),
                );
                st.view().to_hbm_view(
                    &mut device.tdma,
                    sin_2d.view_mut().tile::<m![{ Tiles64<R> }], $c, m![
                        { Tiles64<R> } = $c #{!} ({ Tiles64<R> }),
                        PrefillQBatch,
                        HalfHead
                    ]>($start),
                );
            }};
        }
        gather_rope_slice!(
            8,
            0,
            m![{ Tiles64<R> } = 8 / 4],
            m![{ Tiles64<R> } = 8 % 4, PrefillQBatch]
        );
        if const { R::BLOCKS == 10 } {
            gather_rope_slice!(2, 8, m![1 # 2], m![{ Tiles64<R> } = 2 # 4, PrefillQBatch]);
        } else {
            gather_rope_slice!(4, 8, m![1 # 2], m![{ Tiles64<R> } = 4 # 4, PrefillQBatch]);
        }
        // SAFETY: `Tiles64<R> * PrefillQBatch == R`.
        (unsafe { cos_2d.reshape() }, unsafe { sin_2d.reshape() })
    }
}
