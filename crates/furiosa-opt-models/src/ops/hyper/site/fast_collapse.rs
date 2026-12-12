//! Fast 32-channel DM-resident collapse + RMSNorm + FP8 + `InterTranspose` 256-B store.

use furiosa_opt_std::prelude::*;

use super::{ChunkWaves4, FastRed32Sl, FastSl32, SiteCl, SiteWave, TermsPad8};
use crate::ops::hyper::{EPSILON, decode_eps};
use crate::ops::linear::fp8::Fp8Rows;

#[allow(clippy::too_many_arguments)]
pub(super) fn collapse_dm<
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    dev: &mut Device,
    w_abs: usize,
    x_dm: DmTensorView<
        '_,
        bf16,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![ChunkWaves4 = 1 # 4, SiteWave % 8, Streams, Hidden % (Hidden / 32)],
    >,
    pre_dm: &DmTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, TermsPad8]>,
    gain_vrf: &VrfTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![Hidden % (Hidden / 32)]>,
    inv_scale: f32,
    act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>,
) {
    let eps = const { decode_eps::<EPSILON>() };
    let inv_h = const { 1.0_f32 / Hidden::SIZE as f32 };

    let pre_vrf: VrfTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, Streams, 1 # 8]> =
        dev.sub
            .begin(unsafe {
                pre_dm.view().reshape::<
                    Chips,
                    SiteCl,
                    FastSl32<Hidden>,
                    m![SiteWave % 8, Streams # TermsPad8],
                >()
            })
            .fetch::<m![SiteWave % 8, Streams], m![1 # 8]>()
            .collect::<m![SiteWave % 8, Streams], m![1 # 8]>()
            .to_vrf();

    let collapsed: DmTensor<
        f32,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![SiteWave % 8, Hidden % (Hidden / 32)],
    > = dev
        .main
        .begin(x_dm)
        .fetch::<m![SiteWave % 8, Hidden % (Hidden / 32) / 16, Streams], m![Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<
            m![SiteWave % 8, Hidden % (Hidden / 32) / 16, Streams, Hidden % 16 / 8],
            m![Hidden % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![SiteWave % 8, Hidden % (Hidden / 32) / 16, Streams, Hidden % 16 / 4],
            m![Hidden % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &pre_vrf)
        .vector_intra_slice_reduce::<
            Streams,
            m![SiteWave % 8, Hidden % (Hidden / 32) / 16, Hidden % 16 / 4],
            m![Hidden % 4],
        >(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![SiteWave % 8, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    drop(pre_vrf);

    let part_sq: DmTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, 1 # 8]> = dev
        .main
        .begin(collapsed.view())
        .fetch::<m![SiteWave % 8, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .collect::<m![SiteWave % 8, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![SiteWave % 8, Hidden % (Hidden / 32) / 4], m![Hidden % 4]>()
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode00,
            0.0_f32,
        )
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
        .vector_intra_slice_reduce::<Hidden, m![SiteWave % 8], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let inv_rms_red: DmTensor<f32, Chips, SiteCl, FastRed32Sl, m![SiteWave % 8, 1 # 8]> = dev
        .main
        .begin(part_sq.view())
        .fetch::<m![SiteWave % 8], m![1 # 8]>()
        .collect::<m![SiteWave % 8], m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<FastRed32Sl, m![SiteWave % 8]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, eps)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_scale)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(part_sq);

    let inv_rms_bc: DmTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, 1 # 8]> =
        unsafe { inv_rms_red.reshape() };
    let inv_rms: VrfTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, 1 # 8]> = dev
        .sub
        .begin(inv_rms_bc.view())
        .fetch::<m![SiteWave % 8], m![1 # 8]>()
        .collect::<m![SiteWave % 8], m![1 # 8]>()
        .to_vrf();
    drop(inv_rms_bc);

    let q_dm: DmTensor<
        f8e4m3,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![SiteWave % 8, Hidden % (Hidden / 32)],
    > = dev
        .main
        .begin(collapsed.view())
        .fetch::<m![SiteWave % 8, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .collect::<m![SiteWave % 8, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![SiteWave % 8, Hidden % (Hidden / 32) / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain_vrf)
        .vector_widen_concat::<m![SiteWave % 8, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -448.0_f32)
        .vector_clip(ClipBinaryOpF32::Min, 448.0_f32)
        .vector_final()
        .cast::<f8e4m3, m![Hidden % 8 # 32]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    drop(collapsed);
    drop(inv_rms);

    type QOutSl<H> = m![SiteWave % 64 / 8, H / 256, SiteWave % 8 / 4];
    let q_tmp: DmTensor<
        f8e4m3,
        Chips,
        SiteCl,
        QOutSl<Hidden>,
        m![
            SiteWave % 4,
            Hidden % 128 / 32,
            Hidden % 256 / 128,
            Hidden % 32
        ],
    > = dev
        .sub
        .begin(q_dm.view())
        .fetch::<m![SiteWave % 4, Hidden % 128 / 32, SiteWave % 8 / 4], m![Hidden % 32]>()
        .switch::<QOutSl<Hidden>, m![SiteWave % 4, Hidden % 128 / 32, Hidden % 256 / 128]>(
            SwitchConfig::InterTranspose {
                slice1: 2,
                slice0: 1,
                time0: 1,
            },
        )
        .collect::<m![SiteWave % 4, Hidden % 128 / 32, Hidden % 256 / 128], m![Hidden % 32]>()
        .commit_trim::<m![Hidden % 32]>()
        .commit();
    drop(q_dm);
    let q_dm_256: DmTensor<f8e4m3, Chips, SiteCl, QOutSl<Hidden>, m![SiteWave % 4, Hidden % 256]> =
        dev.main
            .begin(q_tmp.view())
            .fetch::<m![SiteWave % 4, Hidden % 256 / 128, Hidden % 128 / 32], m![Hidden % 32]>()
            .collect::<m![SiteWave % 4, Hidden % 256 / 128, Hidden % 128 / 32], m![Hidden % 32]>()
            .commit_trim::<m![Hidden % 32]>()
            .commit();
    drop(q_tmp);

    q_dm_256.view().to_hbm_view(
        &mut dev.tdma,
        unsafe {
            act_fp8
                .view_mut()
                .reshape::<Chips, m![MaxRows / 128, SiteWave, Hidden]>()
        }
        .tile::<m![MaxRows / 128], 1, m![
            MaxRows / 128 = 1 #{!} (MaxRows / 128),
            SiteWave,
            Hidden
        ]>(w_abs),
    );
}
