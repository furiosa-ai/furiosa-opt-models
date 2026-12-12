//! Single-pass FP32 owner dequant, 2-peer sum, and shared residual add into BF16.

use furiosa_opt_std::prelude::*;

use super::{Cl128, Comb128, O256, PairI8, PairPeer, PairScale, Sl128};
use crate::ops::collective::ChipMap;

pub(super) fn owner_reduce<MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    n_local: usize,
    exchanged_i8: &PairI8<MaxLocal, Hidden>,
    exchanged_sc: &PairScale<MaxLocal, Hidden>,
    shared_bf16: &HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
    out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
) {
    type RecI8<H> =
        DmTensor<i8, ChipMap<4>, Cl128, Sl128<H>, m![PairPeer, Comb128 % 2, H % (H / 8)]>;
    type RecSc<H> =
        DmTensor<f32, ChipMap<4>, Cl128, Sl128<H>, m![PairPeer, Comb128 % 2, H % (H / 8) / 256]>;
    type ShDm<H> = DmTensor<bf16, ChipMap<4>, Cl128, Sl128<H>, m![Comb128 % 2, H % (H / 8)]>;

    let comb_blocks = (n_local + Comb128::SIZE - 1) / Comb128::SIZE;
    let ex_i8_v = unsafe {
        exchanged_i8
            .view()
            .reshape::<ChipMap<4>, m![PairPeer, MaxLocal / 128, Comb128, Hidden]>()
    };
    let ex_sc_v = unsafe {
        exchanged_sc
            .view()
            .reshape::<ChipMap<4>, m![PairPeer, MaxLocal / 128, Comb128, Hidden / 256]>()
    };
    let sh_v = unsafe {
        shared_bf16
            .view()
            .reshape::<ChipMap<4>, m![MaxLocal / 128, Comb128, Hidden]>()
    };

    let (mut rc_a, mut rc_b) = (RecI8::<Hidden>::new(), RecI8::<Hidden>::new());
    let (mut rs_a, mut rs_b) = (RecSc::<Hidden>::new(), RecSc::<Hidden>::new());
    let (mut sh_a, mut sh_b) = (ShDm::<Hidden>::new(), ShDm::<Hidden>::new());

    let load_owner = |dev: &mut Device,
                      blk: usize,
                      rc: &mut RecI8<Hidden>,
                      rs: &mut RecSc<Hidden>,
                      sh: &mut ShDm<Hidden>| {
        ex_i8_v
            .clone()
            .tile::<
                m![MaxLocal / 128],
                1,
                m![PairPeer, MaxLocal / 128 = 1 # (MaxLocal / 128), Comb128, Hidden],
            >(blk)
            .to_dm_view(&mut dev.tdma, rc.view_mut());
        ex_sc_v
            .clone()
            .tile::<
                m![MaxLocal / 128],
                1,
                m![PairPeer, MaxLocal / 128 = 1 # (MaxLocal / 128), Comb128, Hidden / 256],
            >(blk)
            .to_dm_view(&mut dev.tdma, rs.view_mut());
        sh_v.clone()
            .tile::<
                m![MaxLocal / 128],
                1,
                m![MaxLocal / 128 = 1 # (MaxLocal / 128), Comb128, Hidden],
            >(blk)
            .to_dm_view(&mut dev.tdma, sh.view_mut());
    };

    let run_owner =
        |dev: &mut Device,
         blk: usize,
         rc: &RecI8<Hidden>,
         rs: &RecSc<Hidden>,
         sh: &ShDm<Hidden>,
         out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>| {
            let sv: VrfTensor<
                f32,
                ChipMap<4>,
                Cl128,
                Sl128<Hidden>,
                m![Comb128 % 2, Hidden % (Hidden / 8) / 256, PairPeer, 1 # 8],
            > = dev
                .sub
                .begin(rs.view())
                .fetch::<m![Comb128 % 2, Hidden % (Hidden / 8) / 256, PairPeer], m![1 # 8]>()
                .collect::<m![Comb128 % 2, Hidden % (Hidden / 8) / 256, PairPeer], m![1 # 8]>()
                .to_vrf();
            let sh_g: DmTensorView<
                '_,
                bf16,
                ChipMap<4>,
                Cl128,
                Sl128<Hidden>,
                m![Comb128 % 2, Hidden % (Hidden / 8) / 256, O256],
            > = unsafe { sh.view().reshape() };
            let sh_vrf: VrfTensor<
                f32,
                ChipMap<4>,
                Cl128,
                Sl128<Hidden>,
                m![Comb128 % 2, Hidden % (Hidden / 8) / 256, O256],
            > = dev
                .sub
                .begin(sh_g)
                .fetch::<m![Comb128 % 2, Hidden % (Hidden / 8) / 256, O256 / 16], m![O256 % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Comb128 % 2, Hidden % (Hidden / 8) / 256, O256 / 8], m![O256 % 8]>()
                .to_vrf();
            let rc_g: DmTensorView<
                '_,
                i8,
                ChipMap<4>,
                Cl128,
                Sl128<Hidden>,
                m![PairPeer, Comb128 % 2, Hidden % (Hidden / 8) / 256, O256],
            > = unsafe { rc.view().reshape() };
            let sum_g: DmTensor<
            bf16,
            ChipMap<4>,
            Cl128,
            Sl128<Hidden>,
            m![Comb128 % 2, Hidden % (Hidden / 8) / 256, O256],
        > = dev
            .main
            .begin(rc_g)
            .fetch::<
                m![Comb128 % 2, Hidden % (Hidden / 8) / 256, O256 / 8, PairPeer],
                m![O256 % 8],
            >()
            .fetch_cast::<i32>()
            .collect::<
                m![Comb128 % 2, Hidden % (Hidden / 8) / 256, O256 / 8, PairPeer],
                m![O256 % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp_to_fp(31)
            .vector_narrow_split::<
                m![Comb128 % 2, Hidden % (Hidden / 8) / 256, O256 / 8, PairPeer, O256 % 8 / 4],
                m![O256 % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sv)
            .vector_intra_slice_reduce::<
                PairPeer,
                m![Comb128 % 2, Hidden % (Hidden / 8) / 256, O256 / 8, O256 % 8 / 4],
                m![O256 % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<
                m![Comb128 % 2, Hidden % (Hidden / 8) / 256, O256 / 8],
                m![O256 % 8],
            >()
            .vector_clip(ClipBinaryOpF32::Add, &sh_vrf)
            .vector_final()
            .cast::<bf16, m![O256 % 8 # 16]>()
            .commit_trim::<m![O256 % 8]>()
            .commit();
            drop(sv);
            drop(sh_vrf);
            let sum: ShDm<Hidden> = unsafe { sum_g.reshape() };
            sum.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                out_bf16
                    .view_mut()
                    .reshape::<ChipMap<4>, m![MaxLocal / 128, Comb128, Hidden]>()
            }
            .tile::<
                m![MaxLocal / 128],
                1,
                m![MaxLocal / 128 = 1 #{!} (MaxLocal / 128), Comb128, Hidden],
            >(blk),
        );
        };

    load_owner(device, 0, &mut rc_a, &mut rs_a, &mut sh_a);
    let pairs = comb_blocks / 2;
    for pair in 0..pairs {
        let b0 = pair * 2;
        let b1 = b0 + 1;
        load_owner(device, b1, &mut rc_b, &mut rs_b, &mut sh_b);
        run_owner(device, b0, &rc_a, &rs_a, &sh_a, out_bf16);
        if b1 + 1 < comb_blocks {
            load_owner(device, b1 + 1, &mut rc_a, &mut rs_a, &mut sh_a);
        }
        run_owner(device, b1, &rc_b, &rs_b, &sh_b, out_bf16);
    }
    if comb_blocks % 2 == 1 {
        run_owner(device, comb_blocks - 1, &rc_a, &rs_a, &sh_a, out_bf16);
    }
}
