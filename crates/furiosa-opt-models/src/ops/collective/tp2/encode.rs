//! Weighted BF16 slot combine and per-256-elem lossless `i8 + f32 scale` block encoding.

use furiosa_opt_std::prelude::*;

use super::{Cl256, Comb256, I8_FLOOR, MAGNITUDE, O256, PairI8, PairPeer, PairScale, Sg8, Sl256};
use crate::ops::collective::ChipMap;

pub(super) type SlotTile<S, H> =
    DmTensor<bf16, ChipMap<4>, Cl256, Sl256<H>, m![Comb256 % 4, S, H % (H / 8)]>;
pub(super) type WeightTile<H> = DmTensor<f32, ChipMap<4>, Cl256, Sl256<H>, m![Comb256 % 4, 16]>;

fn encode_dm_block<SlotsPerRow: AxisName, Hidden: AxisName>(
    device: &mut Device,
    xs: &SlotTile<SlotsPerRow, Hidden>,
    ws: &WeightTile<Hidden>,
) -> (
    DmTensor<i8, ChipMap<4>, Cl256, Sl256<Hidden>, m![Comb256 % 4, Hidden % (Hidden / 8)]>,
    DmTensor<
        f32,
        ChipMap<4>,
        Cl256,
        m![Comb256 % 128 / 4, Sg8],
        m![
            Comb256 % 4,
            Hidden / (Hidden / 8),
            Hidden % (Hidden / 8) / 256
        ],
    >,
) {
    let w_vrf: VrfTensor<
        f32,
        ChipMap<4>,
        Cl256,
        Sl256<Hidden>,
        m![Comb256 % 4, SlotsPerRow, 1 # 8],
    > = device
        .sub
        .begin(unsafe {
            ws.view()
                .reshape::<ChipMap<4>, Cl256, Sl256<Hidden>, m![Comb256 % 4, SlotsPerRow # 16]>()
        })
        .fetch::<m![Comb256 % 4, SlotsPerRow], m![1 # 8]>()
        .collect::<m![Comb256 % 4, SlotsPerRow], m![1 # 8]>()
        .to_vrf();
    let sm: DmTensor<bf16, ChipMap<4>, Cl256, Sl256<Hidden>, m![Comb256 % 4, Hidden % (Hidden / 8)]> =
        device
            .main
            .begin(xs.view())
            .fetch::<m![Comb256 % 4, Hidden % (Hidden / 8) / 8, SlotsPerRow], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Comb256 % 4, Hidden % (Hidden / 8) / 8, SlotsPerRow], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Comb256 % 4, Hidden % (Hidden / 8) / 8, SlotsPerRow, Hidden % 8 / 4],
                m![Hidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
            .vector_intra_slice_reduce::<
                SlotsPerRow,
                m![Comb256 % 4, Hidden % (Hidden / 8) / 8, Hidden % 8 / 4],
                m![Hidden % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Comb256 % 4, Hidden % (Hidden / 8) / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
    drop(w_vrf);

    let sm_g: DmTensorView<
        '_,
        bf16,
        ChipMap<4>,
        Cl256,
        Sl256<Hidden>,
        m![Comb256 % 4, Hidden % (Hidden / 8) / 256, O256],
    > = unsafe { sm.view().reshape() };
    let sc: DmTensor<
        f32,
        ChipMap<4>,
        Cl256,
        Sl256<Hidden>,
        m![Comb256 % 4, Hidden % (Hidden / 8) / 256],
    > = device
        .main
        .begin(sm_g.clone())
        .fetch::<m![Comb256 % 4, Hidden % (Hidden / 8) / 256, O256 / 16], m![O256 % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Comb256 % 4, Hidden % (Hidden / 8) / 256, O256 / 8], m![O256 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![Comb256 % 4, Hidden % (Hidden / 8) / 256, O256 / 4], m![O256 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32 / 127.0)
        .vector_intra_slice_reduce::<O256, m![Comb256 % 4, Hidden % (Hidden / 8) / 256], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, I8_FLOOR)
        .vector_final()
        .transpose::<m![Comb256 % 4], m![Hidden % (Hidden / 8) / 256 # 8]>()
        .commit_trim::<m![Hidden % (Hidden / 8) / 256]>()
        .commit();

    let inv: VrfTensor<
        f32,
        ChipMap<4>,
        Cl256,
        Sl256<Hidden>,
        m![Comb256 % 4, Hidden % (Hidden / 8) / 256, 1 # 8],
    > = device
        .sub
        .begin(sc.view())
        .fetch::<m![Comb256 % 4, Hidden % (Hidden / 8) / 256], m![1 # 8]>()
        .collect::<m![Comb256 % 4, Hidden % (Hidden / 8) / 256], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary_with_mode(FpBinaryOp::DivF, BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();

    let codes_g: DmTensor<
        i8,
        ChipMap<4>,
        Cl256,
        Sl256<Hidden>,
        m![Comb256 % 4, Hidden % (Hidden / 8) / 256, O256],
    > = device
        .main
        .begin(sm_g)
        .fetch::<m![Comb256 % 4, Hidden % (Hidden / 8) / 256, O256 / 16], m![O256 % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Comb256 % 4, Hidden % (Hidden / 8) / 256, O256 / 8], m![O256 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Comb256 % 4, Hidden % (Hidden / 8) / 256, O256 / 4], m![O256 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv)
        .vector_widen_concat::<m![Comb256 % 4, Hidden % (Hidden / 8) / 256, O256 / 8], m![O256 % 8]>()
        .vector_fp_to_fxp(31)
        .vector_clip(ClipBinaryOpI32::Max, -127i32)
        .vector_clip(ClipBinaryOpI32::Min, 127i32)
        .vector_final()
        .cast::<i8, m![O256 % 8 # 32]>()
        .commit_trim::<m![O256 % 8]>()
        .commit();
    drop(inv);
    drop(sm);

    // Pack 8 slices into contiguous row-major scale bursts above the 256-B HBM3 write cliff.
    let sc_pack: DmTensor<
        f32,
        ChipMap<4>,
        Cl256,
        m![Comb256 % 128 / 4, Sg8],
        m![
            Comb256 % 4,
            Hidden / (Hidden / 8),
            Hidden % (Hidden / 8) / 256
        ],
    > = device
        .main
        .begin(sc.view())
        .fetch::<m![Comb256 % 4], m![Hidden % (Hidden / 8) / 256 # 8]>()
        .switch::<m![Comb256 % 128 / 4, Sg8], m![Comb256 % 4, Hidden / (Hidden / 8)]>(
            SwitchConfig::CustomBroadcast { ring_size: 8 },
        )
        .collect::<m![Comb256 % 4, Hidden / (Hidden / 8)], m![Hidden % (Hidden / 8) / 256 # 8]>()
        .commit_trim::<m![Hidden % (Hidden / 8) / 256]>()
        .commit();
    drop(sc);

    let codes: DmTensor<
        i8,
        ChipMap<4>,
        Cl256,
        Sl256<Hidden>,
        m![Comb256 % 4, Hidden % (Hidden / 8)],
    > = unsafe { codes_g.reshape() };
    (codes, sc_pack)
}

pub(super) fn combine_encode<SlotsPerRow: AxisName, MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    xs: &SlotTile<SlotsPerRow, Hidden>,
    ws: &WeightTile<Hidden>,
    peer: usize,
    blk: usize,
    local_i8: &mut PairI8<MaxLocal, Hidden>,
    local_sc: &mut PairScale<MaxLocal, Hidden>,
) {
    let (codes, sc_pack) = encode_dm_block::<SlotsPerRow, Hidden>(device, xs, ws);
    codes.view().to_hbm_view(
        &mut device.tdma,
        unsafe {
            local_i8
                .view_mut()
                .reshape::<ChipMap<4>, m![PairPeer, MaxLocal / 256, Comb256, Hidden]>()
        }
        .tile::<m![PairPeer], 1, m![PairPeer = 1 #{!} 2, MaxLocal / 256, Comb256, Hidden]>(peer)
        .tile::<m![MaxLocal / 256], 1, m![
            PairPeer = 1 #{!} 2,
            MaxLocal / 256 = 1 #{!} (MaxLocal / 256),
            Comb256,
            Hidden
        ]>(blk),
    );
    sc_pack
        .view()
        .slice_tile::<m![Sg8], 1, m![Comb256 % 128 / 4, Sg8 = 1 # 8]>(0)
        .to_hbm_view(
            &mut device.tdma,
            unsafe {
                local_sc.view_mut().reshape::<
                    ChipMap<4>,
                    m![PairPeer, MaxLocal / 256, Comb256, Hidden / 256],
                >()
            }
            .tile::<m![PairPeer], 1, m![PairPeer = 1 #{!} 2, MaxLocal / 256, Comb256, Hidden / 256]>(
                peer,
            )
            .tile::<m![MaxLocal / 256], 1, m![
                PairPeer = 1 #{!} 2,
                MaxLocal / 256 = 1 #{!} (MaxLocal / 256),
                Comb256,
                Hidden / 256
            ]>(blk),
        );
}
