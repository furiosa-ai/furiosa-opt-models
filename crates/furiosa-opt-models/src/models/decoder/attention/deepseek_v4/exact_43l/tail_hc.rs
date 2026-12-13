//! Final `hc_head` `WeightedCollapse` + final RMSNorm for the 43-layer step.

use furiosa_opt_std::prelude::*;

use super::super::Chips;
use super::tail::{Exact43TailWeights, Jn, TailLane, TailTile};
use super::tail_norm::run_tail_norm;
use super::types::{C4LocalRows, C4Streams, StrictLocalBf16, StrictLocalFp8, StrictStreamsHbm};

#[allow(clippy::too_many_arguments)]
pub(super) fn run_hc_collapse(
    device: &mut Device,
    tail: &Exact43TailWeights,
    streams: &StrictStreamsHbm,
    n_local: usize,
    eps: f32,
    pre_hbm: &mut HbmTensor<f32, Chips, m![C4LocalRows, TailLane]>,
    out_bf16: &mut StrictLocalBf16,
    out_fp8: &mut StrictLocalFp8,
) {
    let tiles = (n_local + TailTile::SIZE - 1) / TailTile::SIZE;
    let w_dm: DmTensor<f32, Chips, m![TailTile / 32], m![Jn / 64], m![C4Streams, Jn % 64]> = unsafe {
        tail.hc_head_fn
            .view()
            .to_dm::<m![2], m![Jn / 64], m![C4Streams, Jn % 64]>(&mut device.tdma)
            .reshape()
    };
    let w_vrf: VrfTensor<f32, Chips, m![TailTile / 32], m![Jn / 64], m![C4Streams, Jn % 64]> =
        device
            .sub
            .begin(w_dm.view())
            .fetch::<m![C4Streams, Jn % 64 / 8], m![Jn % 8]>()
            .collect::<m![C4Streams, Jn % 64 / 8], m![Jn % 8]>()
            .to_vrf();
    drop(w_dm);

    let affine =
        |dev: &mut Device,
         src: &HbmTensor<f32, Chips, m![C4Streams]>|
         -> VrfTensor<f32, Chips, m![TailTile / 32], m![1 # 256], m![C4Streams, 1 # 8]> {
            let d: DmTensor<f32, Chips, m![TailTile / 32], m![1 # 256], m![C4Streams]> = unsafe {
                src.view()
                    .to_dm::<m![2], m![1 # 256], m![C4Streams]>(&mut dev.tdma)
                    .reshape()
            };
            dev.sub
                .begin(d.view())
                .fetch::<m![C4Streams], m![1 # 8]>()
                .collect::<m![C4Streams], m![1 # 8]>()
                .to_vrf()
        };
    let (scale_vrf, base_vrf) = (
        affine(device, &tail.hc_head_scale),
        affine(device, &tail.hc_head_base),
    );
    let joined = unsafe {
        streams
            .view()
            .reshape::<Chips, m![C4LocalRows / 64, TailTile, Jn]>()
    };
    for t in 0..tiles {
        let x: DmTensor<bf16, Chips, m![TailTile / 32], m![Jn / 64], m![TailTile % 32, Jn % 64]> =
            joined
                .clone()
                .tile::<
                    m![C4LocalRows / 64],
                    1,
                    m![C4LocalRows / 64 = 1 # (C4LocalRows / 64), TailTile, Jn],
                >(t)
                .to_dm(&mut device.tdma);
        let sq_raw: DmTensor<f32, Chips, m![TailTile / 32], m![256], m![TailTile % 32, 1 # 8]> =
            device
                .main
                .begin(x.view())
                .fetch::<m![TailTile % 32, Jn % 64 / 8], m![Jn % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![TailTile % 32, Jn % 64 / 8], m![Jn % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![TailTile % 32, Jn % 64 / 8, Jn % 8 / 4], m![Jn % 4]>()
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    BinaryArgMode::Mode00,
                    0.0f32,
                )
                .vector_intra_slice_reduce::<Jn, m![TailTile % 32], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_fp_div(16384.0f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Add, eps / 256.0)
                .vector_inter_slice_reduce::<m![256], m![TailTile % 32]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        let sq: DmTensor<f32, Chips, m![TailTile / 32], m![Jn / 64], m![TailTile % 32, 1 # 8]> =
            unsafe { sq_raw.reshape() };
        let inv: VrfTensor<f32, Chips, m![TailTile / 32], m![Jn / 64], m![TailTile % 32, 1 # 8]> =
            device
                .sub
                .begin(sq.view())
                .fetch::<m![TailTile % 32], m![1 # 8]>()
                .collect::<m![TailTile % 32], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf();
        drop(sq);
        let normed: DmTensor<
            f32,
            Chips,
            m![TailTile / 32],
            m![Jn / 64],
            m![TailTile % 32, Jn % 64],
        > = device
            .main
            .begin(x.view())
            .fetch::<m![TailTile % 32, Jn % 64 / 8], m![Jn % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![TailTile % 32, Jn % 64 / 8], m![Jn % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![TailTile % 32, Jn % 64 / 8, Jn % 8 / 4], m![Jn % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv)
            .vector_widen_concat::<m![TailTile % 32, Jn % 64 / 8], m![Jn % 8]>()
            .vector_final()
            .commit_trim::<m![Jn % 8]>()
            .commit();
        drop(x);
        drop(inv);
        let parts: DmTensor<
            f32,
            Chips,
            m![TailTile / 32],
            m![Jn / 64],
            m![TailTile % 32, C4Streams, 1 # 8],
        > = device
            .main
            .begin(normed.view())
            .fetch::<m![TailTile % 32, C4Streams, Jn % 64 / 8], m![Jn % 8]>()
            .collect::<m![TailTile % 32, C4Streams, Jn % 64 / 8], m![Jn % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![TailTile % 32, C4Streams, Jn % 64 / 4], m![Jn % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
            .vector_intra_slice_reduce::<Jn, m![TailTile % 32, C4Streams], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(normed);
        let mut p: DmTensor<
            f32,
            Chips,
            m![TailTile / 32],
            m![1 # 256],
            m![TailTile % 32, TailLane],
        > = DmTensor::new();
        device
            .main
            .begin(parts.view())
            .fetch::<m![TailTile % 32, C4Streams], m![1 # 8]>()
            .collect::<m![TailTile % 32, C4Streams], m![1 # 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<m![1 # 256], m![TailTile % 32, C4Streams]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &base_vrf)
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, eps)
            .vector_final()
            .transpose::<m![TailTile % 32, C4Streams / 2], m![C4Streams % 2 # 8]>()
            .commit_trim::<m![C4Streams % 2]>()
            .commit_view(unsafe {
                p.view_mut().reshape::<
                    Chips,
                    m![TailTile / 32],
                    m![1 # 256],
                    m![TailTile % 32, C4Streams / 2 # 4, C4Streams % 2],
                >()
            });
        drop(parts);
        p.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                pre_hbm
                    .view_mut()
                    .reshape::<Chips, m![C4LocalRows / 64, TailTile, TailLane]>()
            }
            .tile::<
                m![C4LocalRows / 64],
                1,
                m![C4LocalRows / 64 = 1 #{!} (C4LocalRows / 64), TailTile, TailLane],
            >(t),
        );
        drop(p);
    }
    drop(w_vrf);
    drop(scale_vrf);
    drop(base_vrf);
    run_tail_norm(
        device, tail, streams, tiles, eps, pre_hbm, out_bf16, out_fp8,
    );
}
