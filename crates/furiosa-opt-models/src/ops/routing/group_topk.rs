//! Pairwise-rank + `vector_filter` top-K expert selection and normalized weight emission.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::BitReq::{Ignore, One};
use furiosa_opt_std::prelude::*;

use super::group_score::NORM_FLOOR;

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);

axes![Flit8 = 8];

#[derive(Clone, Copy, Debug)]
struct ExpRival<E>(PhantomData<E>);

impl<E: AxisName> AxisName for ExpRival<E> {
    const NAME: Ident = Ident::new("ExpRival");
    const SIZE: usize = E::SIZE;
}

type Er<E> = Symbol<ExpRival<E>>;

#[allow(clippy::too_many_arguments)]
pub(super) fn pick_topk<
    Experts: AxisName,
    TopK: AxisName,
    Chips: M,
    DCl: M,
    DSl: M,
    const SCALE: u32,
>(
    device: &mut Device,
    eligible: DmTensor<i32, Chips, DCl, DSl, m![Experts]>,
    scores: DmTensor<f32, Chips, DCl, DSl, m![Experts]>,
    _ranks_dm: &DmTensor<i32, Chips, DCl, DSl, m![Experts]>,
    ranks_vrf: &VrfTensor<i32, Chips, DCl, DSl, m![Experts]>,
) -> (
    DmTensor<i32, Chips, DCl, DSl, m![TopK, 1 # 2]>,
    DmTensor<f32, Chips, DCl, DSl, m![TopK, 1 # 2]>,
) {
    const {
        assert!(Experts::SIZE <= 64);
        assert!(TopK::SIZE <= 8);
    }
    let scores_vrf: VrfTensor<f32, Chips, DCl, DSl, m![Experts]> = device
        .sub
        .begin(scores.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .to_vrf();
    drop(scores);

    let packed: DmTensor<i32, Chips, DCl, DSl, m![Experts]> = device
        .main
        .begin(eligible.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, -256_i32)
        .vector_logic(LogicBinaryOpI32::BitOr, ranks_vrf)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    drop(eligible);

    let packed_vrf: VrfTensor<i32, Chips, DCl, DSl, m![{ Er<Experts> }]> = device
        .sub
        .begin(unsafe {
            packed
                .view()
                .reshape::<Chips, DCl, DSl, m![{ Er<Experts> }]>()
        })
        .fetch::<m![{ Er<Experts> } / 8], m![{ Er<Experts> } % 8]>()
        .collect::<m![{ Er<Experts> } / 8], m![{ Er<Experts> } % 8]>()
        .to_vrf();
    let pairs: DmTensor<i32, Chips, DCl, DSl, m![Experts / 8, { Er<Experts> }, Experts % 8]> =
        device
            .main
            .begin(packed.view())
            .fetch::<m![Experts / 8, { Er<Experts> }], m![Experts % 8]>()
            .collect::<m![Experts / 8, { Er<Experts> }], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &packed_vrf)
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();
    drop(packed);
    drop(packed_vrf);

    let top_rank: DmTensor<i32, Chips, DCl, DSl, m![Experts]> = device
        .main
        .begin(pairs.view())
        .fetch::<m![Experts / 8, { Er<Experts> }], m![Experts % 8]>()
        .collect::<m![Experts / 8, { Er<Experts> }], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, 1))
        .vector_narrow_split::<m![Experts / 8, { Er<Experts> }, Experts % 8 / 4], m![Experts % 4]>()
        .vector_intra_slice_reduce::<
            ExpRival<Experts>,
            m![Experts / 8, Experts % 8 / 4],
            m![Experts % 4],
        >(IntraSliceReduceOpI32::AddSat)
        .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    drop(pairs);

    let ids_flit: DmTensor<i32, Chips, DCl, DSl, m![1, Experts % 8]> = device
        .main
        .begin(top_rank.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(TopK::SIZE as i32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(MATCHED, ranks_vrf))
        .vector_fxp_with_mode(
            FxpBinaryOp::SubFxp,
            BinaryArgMode::Mode10,
            (Experts::SIZE - 1) as i32,
        )
        .vector_filter::<m![1]>(MATCHED)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    let out_ids: DmTensor<i32, Chips, DCl, DSl, m![TopK, 1 # 2]> = device
        .main
        .begin(unsafe { ids_flit.view().reshape::<Chips, DCl, DSl, m![TopK # 8]>() })
        .fetch::<m![1], m![TopK # 8]>()
        .collect::<m![1], m![TopK # 8]>()
        .transpose::<m![TopK], m![1 # 8]>()
        .commit_trim::<m![1 # 2]>()
        .commit();
    drop(ids_flit);

    let scores_flit: DmTensor<f32, Chips, DCl, DSl, m![1, Experts % 8]> = device
        .main
        .begin(top_rank.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(TopK::SIZE as i32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<f32>()
        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
        .vector_logic(LogicBinaryOpF32::BitOr, Branched::rf(MATCHED, &scores_vrf))
        .vector_filter::<m![1]>(MATCHED)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    drop(top_rank);
    drop(scores_vrf);

    let chosen_scores: DmTensor<f32, Chips, DCl, DSl, m![TopK, 1 # 2]> = device
        .main
        .begin(unsafe {
            scores_flit
                .view()
                .reshape::<Chips, DCl, DSl, m![TopK # 8]>()
        })
        .fetch::<m![1], m![TopK # 8]>()
        .collect::<m![1], m![TopK # 8]>()
        .transpose::<m![TopK], m![1 # 8]>()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let total: DmTensor<f32, Chips, DCl, DSl, m![1 # 8]> = device
        .main
        .begin(unsafe { scores_flit.view().reshape::<Chips, DCl, DSl, m![Flit8]>() })
        .fetch::<m![1], m![Flit8]>()
        .collect::<m![1], m![Flit8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Flit8 / 4], m![Flit8 % 4]>()
        .vector_intra_slice_reduce::<Flit8, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, f32::from_bits(NORM_FLOOR))
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(scores_flit);
    let total_vrf: VrfTensor<f32, Chips, DCl, DSl, m![1 # 8]> = device
        .sub
        .begin(total.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    drop(total);
    let out_w: DmTensor<f32, Chips, DCl, DSl, m![TopK, 1 # 2]> = device
        .main
        .begin(chosen_scores.view())
        .fetch::<m![TopK], m![1 # 2]>()
        .collect::<m![TopK], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), f32::from_bits(SCALE))
        .vector_fp_div(&total_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    drop(total_vrf);
    drop(chosen_scores);
    (out_ids, out_w)
}
