//! Final weighted stream collapse + RMSNorm + FP8 quant for the 43-layer tail.

use furiosa_opt_std::prelude::*;

use super::super::Chips;
use super::tail::{Exact43TailWeights, TailLane, TailTile};
use super::types::{
    ACT_FP8_SCALE, C4Hidden, C4LocalRows, C4Streams, StrictLocalBf16, StrictLocalFp8,
    StrictStreamsHbm,
};
use crate::ops::pointwise::cast::Finite;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_tail_norm(
    device: &mut Device,
    tail: &Exact43TailWeights,
    streams: &StrictStreamsHbm,
    tiles: usize,
    eps: f32,
    pre_hbm: &HbmTensor<f32, Chips, m![C4LocalRows, TailLane]>,
    out_bf16: &mut StrictLocalBf16,
    out_fp8: &mut StrictLocalFp8,
) {
    type NCl = m![TailTile / 32];
    type NSl = m![TailTile % 32, C4Hidden / 512];
    type NRed = m![TailTile % 32, 1 # 8];
    let gain_dm: DmTensor<bf16, Chips, NCl, NSl, m![C4Hidden % 512]> =
        tail.norm.view().to_dm(&mut device.tdma);
    let gain_vrf: VrfTensor<f32, Chips, NCl, NSl, m![C4Hidden % 512]> = device
        .sub
        .begin(gain_dm.view())
        .fetch::<m![C4Hidden % 512 / 16], m![C4Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![C4Hidden % 512 / 8], m![C4Hidden % 8]>()
        .to_vrf();
    drop(gain_dm);

    let s_t = unsafe {
        streams
            .view()
            .reshape::<Chips, m![C4LocalRows / 64, TailTile, C4Streams, C4Hidden]>()
    };
    let p_t = unsafe {
        pre_hbm
            .view()
            .reshape::<Chips, m![C4LocalRows / 64, TailTile, TailLane]>()
    };
    let inv_h = const { 1.0_f32 / C4Hidden::SIZE as f32 };
    for t in 0..tiles {
        let xs: DmTensor<bf16, Chips, NCl, NSl, m![C4Streams, C4Hidden % 512]> = s_t
            .clone()
            .tile::<
                m![C4LocalRows / 64],
                1,
                m![C4LocalRows / 64 = 1 # (C4LocalRows / 64), TailTile, C4Streams, C4Hidden],
            >(t)
            .to_dm(&mut device.tdma);
        let pr: DmTensor<f32, Chips, NCl, NSl, m![TailLane]> = p_t
            .clone()
            .tile::<
                m![C4LocalRows / 64],
                1,
                m![C4LocalRows / 64 = 1 # (C4LocalRows / 64), TailTile, TailLane],
            >(t)
            .to_dm(&mut device.tdma);
        let pr_vrf: VrfTensor<f32, Chips, NCl, NSl, m![C4Streams, 1 # 8]> = device
            .sub
            .begin(unsafe {
                pr.view()
                    .reshape::<Chips, NCl, NSl, m![C4Streams # TailLane]>()
            })
            .fetch::<m![C4Streams], m![1 # 8]>()
            .collect::<m![C4Streams], m![1 # 8]>()
            .to_vrf();
        drop(pr);
        let col: DmTensor<f32, Chips, NCl, NSl, m![C4Hidden % 512]> = device
            .main
            .begin(xs.view())
            .fetch::<m![C4Hidden % 512 / 16, C4Streams], m![C4Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![C4Hidden % 512 / 16, C4Streams, C4Hidden % 16 / 8], m![C4Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![C4Hidden % 512 / 16, C4Streams, C4Hidden % 16 / 4], m![C4Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &pr_vrf)
            .vector_intra_slice_reduce::<C4Streams, m![C4Hidden % 512 / 16, C4Hidden % 16 / 4], m![C4Hidden % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![C4Hidden % 512 / 8], m![C4Hidden % 8]>()
            .vector_final()
            .commit_trim::<m![C4Hidden % 8]>()
            .commit();
        drop(xs);
        drop(pr_vrf);
        let msq_raw: DmTensor<f32, Chips, NCl, NRed, m![1 # 8]> = device
            .main
            .begin(col.view())
            .fetch::<m![C4Hidden % 512 / 8], m![C4Hidden % 8]>()
            .collect::<m![C4Hidden % 512 / 8], m![C4Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![C4Hidden % 512 / 4], m![C4Hidden % 4]>()
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode00,
                0.0f32,
            )
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
            .vector_intra_slice_reduce::<C4Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, eps / 8.0)
            .vector_inter_slice_reduce::<NRed, m![1]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let msq: DmTensor<f32, Chips, NCl, NSl, m![1 # 8]> = unsafe { msq_raw.reshape() };
        let irms: VrfTensor<f32, Chips, NCl, NSl, m![1 # 8]> = device
            .sub
            .begin(msq.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();
        drop(msq);
        let y: DmTensor<bf16, Chips, NCl, NSl, m![C4Hidden % 512]> = device
            .main
            .begin(col.view())
            .fetch::<m![C4Hidden % 512 / 8], m![C4Hidden % 8]>()
            .collect::<m![C4Hidden % 512 / 8], m![C4Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![C4Hidden % 512 / 4], m![C4Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &irms)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &gain_vrf)
            .vector_widen_concat::<m![C4Hidden % 512 / 8], m![C4Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![C4Hidden % 8 # 16]>()
            .commit_trim::<m![C4Hidden % 8]>()
            .commit();
        drop(col);
        drop(irms);
        y.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                out_bf16
                    .view_mut()
                    .reshape::<Chips, m![C4LocalRows / 64, TailTile, C4Hidden]>()
            }
            .tile::<
                m![C4LocalRows / 64],
                1,
                m![C4LocalRows / 64 = 1 #{!} (C4LocalRows / 64), TailTile, C4Hidden],
            >(t),
        );
        let q: DmTensor<f8e4m3, Chips, NCl, NSl, m![C4Hidden % 512]> = device
            .main
            .begin(y.view())
            .fetch::<m![C4Hidden % 512 / 16], m![C4Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![C4Hidden % 512 / 8], m![C4Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![C4Hidden % 512 / 4], m![C4Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ACT_FP8_SCALE)
            .vector_widen_concat::<m![C4Hidden % 512 / 8], m![C4Hidden % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
            .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
            .vector_final()
            .cast::<f8e4m3, m![C4Hidden % 8 # 32]>()
            .commit_trim::<m![C4Hidden % 8]>()
            .commit();
        drop(y);
        q.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                out_fp8
                    .view_mut()
                    .reshape::<Chips, m![C4LocalRows / 64, TailTile, C4Hidden]>()
            }
            .tile::<
                m![C4LocalRows / 64],
                1,
                m![C4LocalRows / 64 = 1 #{!} (C4LocalRows / 64), TailTile, C4Hidden],
            >(t),
        );
        drop(q);
    }
    drop(gain_vrf);
}
