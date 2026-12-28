//! On-device greedy, 256-slice Top-K + Gumbel-Max (`sample_topk50_256`), and 32-slice
//! Top-K + Top-P (`SampleTopK50`) samplers for the 4-PE Code Predictor.

use super::super::common::*;
use super::{
    HalfBatch, MASKED_KEY, S32Dm, S32Vrf, S256Dm, S256Vrf, SamplePart256, SampleRedAll,
    SampleRedOne, SampleSlices256,
};
use crate::Op;
use crate::models::decoder::attention::qwen3_tts::Codebook;
use crate::models::decoder::attention::qwen3_tts::predictor::{Steps15, TopK50};
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

/// On-device Top-K (`K <= 50`) + Top-P (`apply_top_p != 0`) inverse-CDF sampler across all 32
/// batch slots (fallback when `top_p < 1.0`; `apply_top_p == 0` uses 256-slice `sample_topk50_256`).
pub(super) struct SampleTopK50;

impl<'x>
    Op<(
        &'x HbmTensor<bf16, Chip, m![HalfBatch, Codebook]>,
        &'x HbmTensor<f32, Chip, m![HalfBatch]>,
        &'x HbmTensor<f32, Chip, m![1]>,
        &'x HbmTensor<f32, Chip, m![1]>,
        &'x HbmTensor<i32, Chip, m![1]>,
        &'x HbmTensor<f32, Chip, m![TopK50, 1 # 8]>,
        &'x HbmTensor<i32, Chip, m![Codebook]>,
    )> for SampleTopK50
{
    type Output = HbmTensor<i32, Chip, m![HalfBatch]>;

    fn forward(
        &self,
        device: &mut Device,
        (logits, uniforms, inv_temp, top_p, k_steps_t, k_mask, ranks): (
            &'x HbmTensor<bf16, Chip, m![HalfBatch, Codebook]>,
            &'x HbmTensor<f32, Chip, m![HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![TopK50, 1 # 8]>,
            &'x HbmTensor<i32, Chip, m![Codebook]>,
        ),
    ) -> Self::Output {
        use BitReq::{Ignore, One, Zero};

        macro_rules! s32_sub {
            ($view:expr, $f0:ty, $f1:ty, $c0:ty, $c1:ty) => {
                device.sub.begin($view).fetch::<$f0, $f1>().collect::<$c0, $c1>().to_vrf()
            };
            ($view:expr) => { s32_sub!($view, m![1], m![1 # 8], m![1], m![1 # 8]) };
        }
        macro_rules! s32_main {
            (@run $b:expr, $c0:ty, $c1:ty, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))*) => {
                $b.collect::<$c0, $c1>()
                    .vector_init()
                    .vector_intra_slice_tag($tag)
                    $(.$op $(::<$($t),+>)? ($($a),*))*
                    .vector_final()
            };
            (1 $view:expr, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))*) => {
                s32_main!(@run device.main.begin($view).fetch::<m![1], m![1 # 8]>(), m![1], m![1 # 8], $tag, $(.$op $(::<$($t),+>)? ($($a),*))*)
                    .commit_trim::<m![1 # 8]>().commit()
            };
            (fp1 $view:expr, $op:expr, $rhs:expr) => {
                s32_main!(
                    1 $view, TagMode::Zero,
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary($op, $rhs)
                    .vector_widen_pad::<m![1 # 8]>()
                )
            };
            (cb $view:expr, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))+) => {
                s32_main!(@run device.main.begin($view).fetch::<m![Codebook / 8], m![Codebook % 8]>(), m![Codebook / 8], m![Codebook % 8], $tag, $(.$op $(::<$($t),+>)? ($($a),*))+)
                    .commit_trim::<m![Codebook % 8]>().commit()
            };
            (cb_max $view:expr, $tag:expr, $trim:ty, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))*) => {
                s32_main!(
                    @run device.main.begin($view).fetch::<m![Codebook / 8], m![Codebook % 8]>(), m![Codebook / 8], m![Codebook % 8], $tag,
                    $(.$op $(::<$($t),+>)? ($($a),*))*
                    .vector_narrow_split::<m![Codebook / 4], m![Codebook % 4]>()
                    .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                    .vector_widen_pad::<m![1 # 8]>()
                ).commit_trim::<$trim>()
            };
            (decode $view:expr, $n:ty, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))*) => {
                s32_main!(
                    @run device.main.begin($view).fetch::<$n, m![1 # 2]>(), $n, m![1 # 8],
                    TagMode::Comparison([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]),
                    .vector_logic(LogicBinaryOpI32::BitAnd, -2048i32)
                    .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(TagGuard::matches([One, Ignore, Ignore, Ignore]), 0x07ff_f000))
                    .vector_fxp(FxpBinaryOp::LeftShift, 4)
                    .vector_reinterpret::<f32>()
                    $(.$op $(::<$($t),+>)? ($($a),*))*
                ).commit_trim::<m![1 # 8]>().commit()
            };
        }

        let logits_dm: S32Dm<bf16, m![Codebook]> = logits.to_dm(&mut device.tdma);
        let ranks_dm: S32Dm<i32, m![Codebook]> = ranks.to_dm(&mut device.tdma);
        let neg = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        let zero = TagGuard::matches([Ignore, One, Ignore, Ignore]);
        let keys: S32Dm<i32, m![Codebook]> = {
            let ranks_vrf: S32Vrf<i32, m![Codebook]> = s32_sub!(
                ranks_dm.view(),
                m![Codebook / 8],
                m![Codebook % 8],
                m![Codebook / 8],
                m![Codebook % 8]
            );
            s32_main!(
                @run device.main.begin(logits_dm.view()).fetch::<m![Codebook / 8], m![Codebook % 8]>().fetch_cast::<f32>(),
                m![Codebook / 8], m![Codebook % 8],
                TagMode::Comparison([Cmp::Less(0.0f32), Cmp::Equal(0.0f32), Cmp::False, Cmp::False]),
                .vector_reinterpret::<i32>()
                .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(neg, 0x7fff_0000))
                .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(zero, 0))
                .vector_fxp(FxpBinaryOp::ArithRightShift, 4)
                .vector_clip(ClipBinaryOpI32::AddFxp, &ranks_vrf)
            ).commit_trim::<m![Codebook % 8]>().commit()
        };

        let k_steps = k_steps_t.extent::<m![51]>();
        let mut picked_key: S32Dm<i32, m![1 # 8]> =
            s32_main!(cb_max keys.view(), TagMode::Zero, m![1 # 8],).commit();

        if k_steps > 1 {
            // Exact Top-K + Top-P inverse-CDF path.
            let mut chosen: S32Dm<i32, m![TopK50, 1 # 2]> = DmTensor::new();
            macro_rules! chosen_ro { ($idx:expr) => { chosen.view().tile::<m![TopK50], 1, m![TopK50 = 1 # 50, 1 # 2]>($idx) }; }
            macro_rules! chosen_mut { ($idx:expr) => { chosen.view_mut().tile::<m![TopK50], 1, m![TopK50 = 1 #{!} 50, 1 # 2]>($idx) }; }
            s32_main!(@run device.main.begin(picked_key.view()).fetch::<m![1], m![1 # 8]>(), m![1], m![1 # 8], TagMode::Zero,)
                .commit_trim::<m![1 # 2]>().commit_view(chosen_mut!(0));

            let at_or_above = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
            for at in 0..(TopK50::SIZE - 1) {
                let previous: S32Vrf<i32, m![1 # 8]> =
                    s32_sub!(chosen_ro!(at), m![1], m![1 # 2], m![1], m![1 # 8]);
                let dist: S32Dm<i32, m![Codebook]> = s32_main!(cb keys.view(), TagMode::Zero, .vector_fxp(FxpBinaryOp::SubFxp, &previous));
                s32_main!(
                    cb_max dist.view(),
                    TagMode::Comparison([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]),
                    m![1 # 2],
                    .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(at_or_above, MASKED_KEY))
                    .vector_fxp(FxpBinaryOp::AddFxp, &previous)
                )
                .commit_view(chosen_mut!(at + 1));
            }

            let max_s_dm: S32Dm<f32, m![1 # 8]> = s32_main!(decode chosen_ro!(0), m![1],);
            let max_s_vrf: S32Vrf<f32, m![1 # 8]> = s32_sub!(max_s_dm.view());
            let inv_t_pad: HbmTensor<f32, Chip, m![1 # 8]> = inv_temp.to_hbm(&mut device.tdma);
            let inv_t_dm: S32Dm<f32, m![1 # 8]> = inv_t_pad.to_dm(&mut device.tdma);
            let inv_t_vrf: S32Vrf<f32, m![1 # 8]> = s32_sub!(inv_t_dm.view());
            let k_mask_dm: S32Dm<f32, m![TopK50, 1 # 8]> = k_mask.to_dm(&mut device.tdma);
            let k_mask_vrf: S32Vrf<f32, m![TopK50, 1 # 8]> = s32_sub!(
                k_mask_dm.view(),
                m![TopK50],
                m![1 # 8],
                m![TopK50],
                m![1 # 8]
            );
            let u_dm: S32Dm<f32, m![1 # 8]> = uniforms.to_dm(&mut device.tdma);
            let u_vrf: S32Vrf<f32, m![1 # 8]> = s32_sub!(u_dm.view());

            let exp_weights: S32Dm<f32, m![TopK50, 1 # 8]> = s32_main!(
                decode chosen.view(), m![TopK50],
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &max_s_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &inv_t_vrf)
                .vector_fp_unary(FpUnaryOp::Exp)
                .vector_widen_pad::<m![1 # 8]>()
            );
            let weights: S32Dm<f32, m![TopK50, 1 # 8]> = s32_main!(
                @run device.main.begin(exp_weights.view()).fetch::<m![TopK50], m![1 # 8]>(), m![TopK50], m![1 # 8], TagMode::Zero,
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &k_mask_vrf)
                .vector_widen_pad::<m![1 # 8]>()
            ).commit_trim::<m![1 # 8]>().commit();

            let mut cumsums: S32Dm<f32, m![TopK50, 1 # 8]> = DmTensor::new();
            let mut run_dm: S32Dm<f32, m![1 # 8]> = DmTensor::new();
            for k in 0..TopK50::SIZE {
                let w_view = weights
                    .view()
                    .tile::<m![TopK50], 1, m![TopK50 = 1 # 50, 1 # 8]>(k);
                run_dm = if k == 0 {
                    s32_main!(1 w_view, TagMode::Zero,)
                } else {
                    let prev_run: S32Vrf<f32, m![1 # 8]> = s32_sub!(run_dm.view());
                    s32_main!(fp1 w_view, FpBinaryOp::AddF, &prev_run)
                };
                run_dm.view().to_dm_view(
                    &mut device.tdma,
                    cumsums
                        .view_mut()
                        .tile::<m![TopK50], 1, m![TopK50 = 1 #{!} 50, 1 # 8]>(k),
                );
            }

            let mut eff_total_dm: S32Dm<f32, m![1 # 8]> = run_dm;
            let reached = TagGuard::matches([One, Ignore, Ignore, Ignore]);
            let not_reached = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
            let top_p_pad: HbmTensor<f32, Chip, m![1 # 8]> = top_p.to_hbm(&mut device.tdma);
            let top_p_dm: S32Dm<f32, m![1 # 8]> = top_p_pad.to_dm(&mut device.tdma);
            let top_p_vrf: S32Vrf<f32, m![1 # 8]> = s32_sub!(top_p_dm.view());
            let p_cutoff_dm: S32Dm<f32, m![1 # 8]> =
                s32_main!(fp1 eff_total_dm.view(), FpBinaryOp::MulF(FpMulAlu::Mul0), &top_p_vrf);
            let p_cutoff_vrf: S32Vrf<f32, m![1 # 8]> = s32_sub!(p_cutoff_dm.view());
            for rev in 0..(TopK50::SIZE - 1) {
                let k = (TopK50::SIZE - 2) - rev;
                let ck = cumsums
                    .view()
                    .tile::<m![TopK50], 1, m![TopK50 = 1 # 50, 1 # 8]>(k);
                let diff_dm: S32Dm<f32, m![1 # 8]> =
                    s32_main!(fp1 ck.clone(), FpBinaryOp::SubF, &p_cutoff_vrf);
                let c_vrf: S32Vrf<f32, m![1 # 8]> = s32_sub!(ck);
                let cur_vrf: S32Vrf<f32, m![1 # 8]> = s32_sub!(eff_total_dm.view());
                eff_total_dm = s32_main!(
                    1 diff_dm.view(),
                    TagMode::Comparison([Cmp::Less(0.0f32), Cmp::False, Cmp::False, Cmp::False]),
                    .vector_logic(LogicBinaryOpF32::BitAnd, 0.0f32)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, Branched::rf(not_reached, &c_vrf))
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_clip(ClipBinaryOpF32::Add, Branched::rf(reached, &cur_vrf))
                );
            }

            let target_dm: S32Dm<f32, m![1 # 8]> =
                s32_main!(fp1 eff_total_dm.view(), FpBinaryOp::MulF(FpMulAlu::Mul0), &u_vrf);
            let target_vrf: S32Vrf<f32, m![1 # 8]> = s32_sub!(target_dm.view());

            picked_key = s32_main!(
                @run device.main.begin(chosen_ro!(TopK50::SIZE - 1)).fetch::<m![1], m![1 # 2]>(),
                m![1], m![1 # 8], TagMode::Zero,
            )
            .commit_trim::<m![1 # 8]>()
            .commit();

            for rev in 0..(TopK50::SIZE - 1) {
                let k = (TopK50::SIZE - 2) - rev;
                let diff_dm: S32Dm<f32, m![1 # 8]> = s32_main!(
                    fp1 cumsums.view().tile::<m![TopK50], 1, m![TopK50 = 1 # 50, 1 # 8]>(k),
                    FpBinaryOp::SubF, &target_vrf
                );
                let cand_vrf: S32Vrf<i32, m![1 # 8]> =
                    s32_sub!(chosen_ro!(k), m![1], m![1 # 2], m![1], m![1 # 8]);
                let cur_vrf: S32Vrf<i32, m![1 # 8]> = s32_sub!(picked_key.view());
                picked_key = s32_main!(
                    1 diff_dm.view(),
                    TagMode::Comparison([Cmp::Greater(0.0f32), Cmp::False, Cmp::False, Cmp::False]),
                    .vector_reinterpret::<i32>()
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                    .vector_fxp(FxpBinaryOp::AddFxp, Branched::rf(reached, &cand_vrf))
                    .vector_clip(ClipBinaryOpI32::AddFxp, Branched::rf(not_reached, &cur_vrf))
                );
            }
        }

        // Extract token index: `2047 - (picked_key & 2047)`.
        let code_dm: S32Dm<i32, m![1 # 8]> = s32_main!(
            1 picked_key.view(), TagMode::Zero,
            .vector_logic(LogicBinaryOpI32::BitAnd, 2047i32)
            .vector_fxp_with_mode(FxpBinaryOp::SubFxp, BinaryArgMode::Mode10, const { Codebook::SIZE as i32 - 1 })
        );
        code_dm.to_hbm(&mut device.tdma)
    }
}

/// Runs all 16 autoregressive steps of the 5-layer pure-BF16 code predictor (`pos 0..=15`) in ONE
/// single device launch with 3 full BF16 layers resident in on-chip DM (`layers[0, 2, 4]`),
/// 2 interleaved streamed layers (`layers[1, 3]`), DM-resident activations, dynamic
/// `B <= 8 / 16 / 24 / 32` active-row waves, fused DM `HeadNormRope`, and on-device sampling.
#[derive(DeviceSend)]

/// 256/256-slice DM-resident greedy / Top-K + temperature Gumbel-Max sampler (`apply_top_p == 0`):
/// 32 rows x 8 slices (`256` tokens/slice) cuts binary-search + Gumbel-Max latency ~6x vs 32-slice
/// `SampleTopK50` and keeps all 15 steps 100% DM-resident (0 HBM spills).
/// Hoisted 256-slice sampling constants shared across all 15 predictor decode steps.
pub(super) struct TopK50Consts<'a> {
    pub(super) k_dm: &'a S256Dm<i32, m![1 # 8]>,
    pub(super) inv_t_dm: &'a S256Dm<f32, m![1 # 8]>,
    pub(super) ranks_dm: &'a S256Dm<i32, SamplePart256>,
    pub(super) salts_dm: &'a S256Dm<i32, SamplePart256>,
}

pub(super) fn sample_topk50_256(
    device: &mut Device,
    logits_dm: &S256Dm<bf16, SamplePart256>,
    uniform_i32_view: DmV1<'_, i32, SampleSlices256, m![Steps15 = 1 # 15, Codebook % 8]>,
    k_steps_val: usize,
    consts: &TopK50Consts<'_>,
) -> Dm1<i32, SampleRedOne, m![1 # 8]> {
    let TopK50Consts {
        k_dm,
        inv_t_dm,
        ranks_dm,
        salts_dm,
    } = *consts;
    use BitReq::{Ignore, One, Zero};

    macro_rules! s256_sub1 { ($dm:expr) => { sub_vrf!(device, $dm.view(), m![1], m![1 # 8]) }; }
    macro_rules! s256_main_part {
        ($view:expr, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))+) => {
            vec_main!(device, $view, m![Codebook % 256 / 8], m![Codebook % 8], $tag $(, .$op $(::<$($t),+>)? ($($a),*))+)
                .commit_trim::<m![Codebook % 8]>().commit()
        };
        (cast $view:expr, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))+) => {
            vec_main!(cast device, $view, m![Codebook % 256 / 8], m![Codebook % 8], $tag $(, .$op $(::<$($t),+>)? ($($a),*))+)
                .commit_trim::<m![Codebook % 8]>().commit()
        };
        (vrf $view:expr, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))+) => {
            vec_main!(device, $view, m![Codebook % 256 / 8], m![Codebook % 8], $tag $(, .$op $(::<$($t),+>)? ($($a),*))+)
                .to_vrf(&mut device.sub)
        };
        (max_red $view:expr, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))*) => {
            vec_main!(
                device, $view, m![Codebook % 256 / 8], m![Codebook % 8], $tag
                $(, .$op $(::<$($t),+>)? ($($a),*))*,
                .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>(),
                .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max),
                .vector_widen_pad::<m![1 # 8]>(),
                .vector_inter_slice_reduce::<SampleRedOne, m![1]>(InterSliceReduceOpI32::Max)
            ).commit_trim::<m![1 # 8]>().commit()
        };
    }
    macro_rules! s256_main_s1 {
        ($view:expr, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))+) => {
            vec_main!(device, $view, m![1], m![1 # 8], $tag $(, .$op $(::<$($t),+>)? ($($a),*))+)
                .commit_trim::<m![1 # 8]>().commit()
        };
        (vrf $view:expr, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))+) => {
            vec_main!(device, $view, m![1], m![1 # 8], $tag $(, .$op $(::<$($t),+>)? ($($a),*))+)
                .to_vrf(&mut device.sub)
        };
    }
    macro_rules! s256_count_red {
        ($view:expr, $tag:expr, $add_arg:expr) => {{
            let red: Dm1<i32, SampleRedAll, m![1 # 8]> = vec_main!(
                device, $view, m![Codebook % 256 / 8], m![Codebook % 8], $tag,
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32),
                .vector_fxp(FxpBinaryOp::AddFxp, $add_arg),
                .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>(),
                .vector_intra_slice_reduce::<Codebook, m![1], m![1 # 4]>(IntraSliceReduceOpI32::AddSat),
                .vector_widen_pad::<m![1 # 8]>(),
                .vector_inter_slice_reduce::<SampleRedAll, m![1]>(InterSliceReduceOpI32::Add)
            ).commit_trim::<m![1 # 8]>().commit();
            // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
            let dm: S256Dm<i32, m![1 # 8]> = unsafe { red.reshape() };
            dm
        }};
    }

    let neg = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let zero = TagGuard::matches([Ignore, One, Ignore, Ignore]);

    let ranks_vrf: S256Vrf<i32, SamplePart256> = sub_vrf!(
        device,
        ranks_dm.view(),
        m![Codebook % 256 / 8],
        m![Codebook % 8]
    );
    let keys: S256Dm<i32, SamplePart256> = s256_main_part!(
        cast logits_dm.view(),
        TagMode::Comparison([Cmp::Less(0.0f32), Cmp::Equal(0.0f32), Cmp::False, Cmp::False]),
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(neg, 0x7fff_0000))
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(zero, 0))
        .vector_fxp(FxpBinaryOp::ArithRightShift, 4)
        .vector_clip(ClipBinaryOpI32::AddFxp, &ranks_vrf)
    );

    let picked_key: Dm1<i32, SampleRedOne, m![1 # 8]> = if k_steps_val > 1 {
        let ge = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

        let lo_dm: S256Dm<i32, m![1 # 8]> = if k_steps_val == TopK50::SIZE {
            // Exact 16-bit BF16 threshold via Radix-3 packed 2-count search (`21` 256-elem
            // passes + `20` 1-elem passes, 0 intermediate `StoVrf`, 100% bit-exact for all
            // 65,536 BF16 keys). Every VRF binding is immutable (`let` + explicit `drop`).
            const LO_INIT: i32 = -0x0800_0000i32;
            const UNIT: i32 = 1i32 << 12;
            const K50: i32 = TopK50::SIZE as i32;
            const K50_HI: i32 = K50 << 12;
            let ge2_cmp = TagGuard::matches([Zero, Zero, Ignore, Ignore]);
            let ge1_only_cmp = TagGuard::matches([Zero, One, Ignore, Ignore]);
            let ge2_code = TagGuard::matches([Ignore, Zero, Ignore, Ignore]);
            let ge1_only_code = TagGuard::matches([Zero, One, Ignore, Ignore]);

            macro_rules! bsearch_r3_256 {
                (@emit $src:expr, $t1:expr, $t2:expr, $(.$op:ident ($($a:expr),* $(,)?))+) => {{
                    let cnt_dm = s256_count_red!(
                        $src,
                        TagMode::Comparison([Cmp::Less($t1), Cmp::Less($t2), Cmp::False, Cmp::False]),
                        Branched::imm(ge2_cmp, 4097i32).imm(ge1_only_cmp, 1i32)
                    );
                    let code_dm: S256Dm<i32, m![1 # 8]> = s256_main_s1!(
                        cnt_dm.view(),
                        TagMode::Comparison([Cmp::Less(K50_HI), Cmp::False, Cmp::False, Cmp::False]),
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0x0fffi32)
                        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(ge, 0x1000i32))
                    );
                    s256_main_s1!(
                        vrf code_dm.view(),
                        TagMode::Comparison([Cmp::Less(K50), Cmp::Less(4096i32), Cmp::False, Cmp::False]),
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                        $(.$op($($a),*))+
                    )
                }};
                ($lo:ident; $(($t1:expr, $t2:expr)),+ $(,)?) => { $(let $lo = bsearch_r3_256!($lo, $t1, $t2);)+ };
                ($prev:ident, $t1:expr, $t2:expr) => {{
                    const T1: i32 = ($t1) * UNIT;
                    const T2: i32 = ($t2) * UNIT;
                    let diff_dm: S256Dm<i32, SamplePart256> =
                        s256_main_part!(keys.view(), TagMode::Zero, .vector_fxp(FxpBinaryOp::SubFxp, &$prev));
                    let next_lo: S256Vrf<i32, m![1 # 8]> = bsearch_r3_256!(
                        @emit diff_dm.view(), T1, T2,
                        .vector_fxp(FxpBinaryOp::AddFxp, &$prev)
                        .vector_clip(ClipBinaryOpI32::AddFxp, Branched::imm(ge2_code, T2).imm(ge1_only_code, T1))
                    );
                    drop($prev);
                    next_lo
                }};
            }
            // Iter 0 (`W = 65536 -> 21846`) runs directly on `keys` with zero `diff_dm` pass.
            const T1_0: i32 = LO_INIT + 21_846 * UNIT;
            const T2_0: i32 = LO_INIT + 43_692 * UNIT;
            let lo_vrf: S256Vrf<i32, m![1 # 8]> = bsearch_r3_256!(
                @emit keys.view(), T1_0, T2_0,
                .vector_fxp(FxpBinaryOp::AddFxp, Branched::imm(ge2_code, T2_0).imm(ge1_only_code, T1_0).imm(TagGuard::all(), LO_INIT))
            );
            bsearch_r3_256!(lo_vrf; (7_282, 14_564), (2_428, 4_856), (810, 1_620), (270, 540), (90, 180), (30, 60), (10, 20), (4, 8), (1, 3));

            // Final radix-2 step (`W = 2 -> 1`, `STEP = 1 << 12`), committing `lo_dm`.
            let diff_dm: S256Dm<i32, SamplePart256> = s256_main_part!(keys.view(), TagMode::Zero, .vector_fxp(FxpBinaryOp::SubFxp, &lo_vrf));
            let cnt_dm = s256_count_red!(
                diff_dm.view(),
                TagMode::Comparison([Cmp::Less(UNIT), Cmp::False, Cmp::False, Cmp::False]),
                Branched::imm(ge, 1i32)
            );
            let out_dm = s256_main_s1!(
                cnt_dm.view(),
                TagMode::Comparison([Cmp::Less(K50), Cmp::False, Cmp::False, Cmp::False]),
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_fxp(FxpBinaryOp::AddFxp, &lo_vrf)
                .vector_clip(ClipBinaryOpI32::AddFxp, Branched::imm(ge, UNIT))
            );
            drop(lo_vrf);
            out_dm
        } else {
            // Exact 16-bit Radix-2 fallback for arbitrary `k_steps_val != 50`.
            let k_vrf: S256Vrf<i32, m![1 # 8]> = s256_sub1!(k_dm);
            let lo_vrf: S256Vrf<i32, m![1 # 8]> = s256_main_s1!(
                vrf k_dm.view(),
                TagMode::Zero,
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_fxp(FxpBinaryOp::AddFxp, -0x0800_0000i32)
            );

            macro_rules! bsearch_step_256 {
                (@one $prev:ident, $step:expr, $($mode:ident)?) => {{
                    const STEP: i32 = $step;
                    let diff_dm: S256Dm<i32, SamplePart256> =
                        s256_main_part!(keys.view(), TagMode::Zero, .vector_fxp(FxpBinaryOp::SubFxp, &$prev));
                    let cnt_dm = s256_count_red!(
                        diff_dm.view(),
                        TagMode::Comparison([Cmp::Less(STEP), Cmp::False, Cmp::False, Cmp::False]),
                        Branched::imm(ge, 1i32)
                    );
                    let cnt_diff: S256Dm<i32, m![1 # 8]> =
                        s256_main_s1!(cnt_dm.view(), TagMode::Zero, .vector_fxp(FxpBinaryOp::SubFxp, &k_vrf));
                    let next_lo = s256_main_s1!(
                        $($mode)? cnt_diff.view(),
                        TagMode::Comparison([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]),
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                        .vector_fxp(FxpBinaryOp::AddFxp, &$prev)
                        .vector_clip(ClipBinaryOpI32::AddFxp, Branched::imm(ge, STEP))
                    );
                    drop($prev);
                    next_lo
                }};
                ($lo:ident; $($sh:literal),+ $(,)?) => { $(let $lo: S256Vrf<i32, m![1 # 8]> = bsearch_step_256!(@one $lo, 1i32 << $sh, vrf);)+ };
            }
            bsearch_step_256!(lo_vrf; 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13);
            bsearch_step_256!(@one lo_vrf, 1i32 << 12,)
        };

        let lo_vrf: S256Vrf<i32, m![1 # 8]> = s256_sub1!(lo_dm);
        let mask_diff: S256Dm<i32, SamplePart256> =
            s256_main_part!(keys.view(), TagMode::Zero, .vector_fxp(FxpBinaryOp::SubFxp, &lo_vrf));
        let mask_vrf: S256Vrf<f32, SamplePart256> = s256_main_part!(
            vrf mask_diff.view(),
            TagMode::Comparison([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]),
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_reinterpret::<f32>()
            .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(neg, -1e30f32))
            .vector_widen_concat::<m![Codebook % 256 / 8], m![Codebook % 8]>()
        );

        let seed_vrf: S256Vrf<i32, m![Codebook % 8]> =
            sub_vrf!(device, uniform_i32_view, m![1], m![Codebook % 8]);

        // Full-avalanche 32-bit Murmur3-style hash using `vector_stash` + `MulInt`, fused directly
        // into `-ln(u_i)` (3 passes total instead of 15 passes).
        let h1_dm: S256Dm<i32, SamplePart256> = s256_main_part!(
            salts_dm.view(),
            TagMode::Zero,
            .vector_logic(LogicBinaryOpI32::BitXor, &seed_vrf)
            .vector_fxp(FxpBinaryOp::MulInt, 0x27d4_eb2du32 as i32)
            .vector_fxp(FxpBinaryOp::AddFxp, 0x1656_67b1u32 as i32)
        );
        let h2_dm: S256Dm<i32, SamplePart256> = s256_main_part!(
            h1_dm.view(),
            TagMode::Zero,
            .vector_stash()
            .vector_logic(LogicBinaryOpI32::LogicRightShift, 15)
            .vector_logic(LogicBinaryOpI32::BitXor, Stash)
            .vector_fxp(FxpBinaryOp::MulInt, 0x85eb_ca6bu32 as i32)
        );
        let neg_ln_u: S256Dm<f32, SamplePart256> = s256_main_part!(
            h2_dm.view(),
            TagMode::Zero,
            .vector_stash()
            .vector_logic(LogicBinaryOpI32::LogicRightShift, 16)
            .vector_logic(LogicBinaryOpI32::BitXor, Stash)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0x007f_fff0i32)
            .vector_logic(LogicBinaryOpI32::BitOr, 0x3f80_0008i32)
            .vector_reinterpret::<f32>()
            .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, 1.0f32)
            .vector_fp_unary(FpUnaryOp::Log)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
            .vector_widen_concat::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, 1e-7f32)
        );
        let gumbel_vrf: S256Vrf<f32, SamplePart256> = s256_main_part!(
            vrf neg_ln_u.view(),
            TagMode::Zero,
            .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
            .vector_fp_unary(FpUnaryOp::Log)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
            .vector_widen_concat::<m![Codebook % 256 / 8], m![Codebook % 8]>()
        );

        let inv_t_vrf: S256Vrf<f32, m![1 # 8]> = s256_sub1!(inv_t_dm);
        let perturbed: S256Dm<f32, SamplePart256> = s256_main_part!(
            cast logits_dm.view(),
            TagMode::Zero,
            .vector_narrow_split::<m![Codebook % 256 / 4], m![Codebook % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_t_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &gumbel_vrf)
            .vector_widen_concat::<m![Codebook % 256 / 8], m![Codebook % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
        );
        drop(gumbel_vrf);
        drop(mask_vrf);
        drop(inv_t_vrf);

        // Fused order-preserving float->i32 + rank packing + max argmax reduction (1 pass).
        s256_main_part!(
            max_red perturbed.view(),
            TagMode::Comparison([Cmp::Less(0.0f32), Cmp::Equal(0.0f32), Cmp::False, Cmp::False]),
            .vector_reinterpret::<i32>()
            .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(neg, 0x7fff_ffff))
            .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(zero, 0).imm(TagGuard::all(), -2048i32))
            .vector_fxp(FxpBinaryOp::AddFxp, &ranks_vrf)
        )
    } else {
        s256_main_part!(max_red keys.view(), TagMode::Zero,)
    };

    // Extract token index: `2047 - (picked_key & 2047)` on `SampleRedOne` (`32` slices, direct store).
    s256_main_s1!(
        picked_key.view(),
        TagMode::Zero,
        .vector_logic(LogicBinaryOpI32::BitAnd, 2047i32)
        .vector_fxp_with_mode(
            FxpBinaryOp::SubFxp,
            BinaryArgMode::Mode10,
            const { Codebook::SIZE as i32 - 1 },
        )
    )
}
