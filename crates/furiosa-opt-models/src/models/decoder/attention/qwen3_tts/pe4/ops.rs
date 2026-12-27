//! 4-PE half-chip Qwen3-TTS utility ops: re-exports of generic 4-PE leaf ops from [`crate::ops`]
//! plus the TTS-specific on-device [`FirstSamplerPe4`] first-codebook sampler.

use super::super::{CodecRows, Talked, Text, TextInner, TextWidth};
use super::common::*;
use super::talker::TalkBatch32;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::axis::Sixteen;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

pub use crate::ops::index::frame_rows_pe4::{
    EightGroups, GatherChunks, GatherChunksAxis, GroupsPerChunk, GroupsPerChunkAxis, Lanes256,
    TwoHalves,
};
pub use crate::ops::index::gather_pe4::GatherPe4;
pub use crate::ops::linear::pe4::{
    Half1024, RowTiles32Axis, SingleLinear1024Pe4, SixteenthAxis, SixteenthOf, Tile32, Tiles32,
};
pub use crate::ops::pointwise::add_pe4::AddPe4;

/// Qwen3-TTS 4-PE codebook gather + sum + text add from precomputed byte offsets.
pub type FrameRowsPe4<'a, R, Picks> =
    crate::ops::index::frame_rows_pe4::FrameRowsPe4<'a, R, Picks, CodecRows, Text>;

/// Qwen3-TTS 4-PE zero-host-sync 32-slot codebook gather + sum + text add from `[16, 32]` codes.
pub type FrameRowsPe4FromCodes<'a> =
    crate::ops::index::frame_rows_pe4::FrameRowsPe4FromCodes<'a, CodecRows, Text>;

/// Qwen3-TTS 4-PE 16-slot fast path of [`FrameRowsPe4FromCodes`].
pub type FrameRowsPe4FromCodes16<'a> =
    crate::ops::index::frame_rows_pe4::FrameRowsPe4FromCodes16<'a, CodecRows, Text>;

/// Qwen3-TTS 4-PE `text_projection` (`fc1 -> SiLU -> fc2`, `[R, 2048] -> [R, 2048]`).
pub type TextProjPe4 = crate::ops::linear::pe4::TextProjPe4<TextWidth, TextInner, Text>;

impl<'a> Load<&'a Checkpoint> for TextProjPe4 {
    fn load(cx: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        Self::load_paths(
            cx,
            from,
            "text_projection.linear_fc1",
            "text_projection.linear_fc2",
        )
    }
}

axes![Lanes8 = 8, FirstGroups8 = 8, Picks32 = 512];

const _: () = assert!(
    Talked::SIZE == 3072
        && Talked::SIZE / 384 == FirstGroups8::SIZE
        && TalkBatch32::SIZE * FirstGroups8::SIZE == 256
);
const _: () = assert!(Picks32::SIZE == Sixteen::SIZE * TalkBatch32::SIZE);

type FirstSlices = m![TalkBatch32, Talked / 384];
type FirstDm<D, E> = Dm1<D, FirstSlices, E>;
type FirstVrf<D, E> = Vrf1<D, FirstSlices, E>;
type FirstPart = m![Talked % 384];
type FirstRedAll = m![TalkBatch32, FirstGroups8];
type FirstRedOne = m![TalkBatch32, 1 # 8];

macro_rules! first_sub_vrf1 {
    ($dev:expr, $dm:expr) => { sub_vrf!($dev, $dm.view(), m![1], m![1 # 8]) };
}

macro_rules! first_sub_vrf_part {
    ($dev:expr, $dm:expr) => { sub_vrf!($dev, $dm.view(), m![Talked % 384 / 8], m![Talked % 8]) };
    (cast $dev:expr, $dm:expr) => { sub_vrf!(cast $dev, $dm.view(), m![Talked % 384 / 8], m![Talked % 8]) };
}

macro_rules! first_main_part {
    (fp $dev:expr, $dm:expr, $(.$op:ident ($($a:expr),* $(,)?))+ $(; post $(.$pop:ident ($($pa:expr),* $(,)?))+)?) => {
        first_main_part!(
            $dev, $dm, TagMode::Zero,
            .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
            $(.$op($($a),*))+
            .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
            $($(.$pop($($pa),*))+)?)
    };
    (cast_fp $dev:expr, $dm:expr, $(.$op:ident ($($a:expr),* $(,)?))+) => {
        first_main_part!(
            cast $dev, $dm, TagMode::Zero,
            .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
            $(.$op($($a),*))+
            .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
        )
    };
    ($dev:expr, $dm:expr, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))+) => {
        vec_main!($dev, $dm.view(), m![Talked % 384 / 8], m![Talked % 8], $tag $(, .$op $(::<$($t),+>)? ($($a),*))+)
            .commit_trim::<m![Talked % 8]>().commit()
    };
    (cast $dev:expr, $dm:expr, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))+) => {
        vec_main!(cast $dev, $dm.view(), m![Talked % 384 / 8], m![Talked % 8], $tag $(, .$op $(::<$($t),+>)? ($($a),*))+)
            .commit_trim::<m![Talked % 8]>().commit()
    };
    (bf16 $dev:expr, $dm:expr, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))+) => {
        vec_main!($dev, $dm.view(), m![Talked % 384 / 8], m![Talked % 8], $tag $(, .$op $(::<$($t),+>)? ($($a),*))+)
            .cast::<bf16, m![Talked % 8 # 16]>().commit_trim::<m![Talked % 8]>().commit()
    };
}

macro_rules! first_main_s1 {
    ($dev:expr, $view:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))+) => {
        vec_main!($dev, $view, m![1], m![1 # 8], TagMode::Zero $(, .$op $(::<$($t),+>)? ($($a),*))+)
            .commit_trim::<m![1 # 8]>().commit()
    };
}

/// 256/256-slice on-device first-codebook sampler (`32 slots x 8 slices = 256 slices`, `384`
/// tokens/slice for exact `Talked::SIZE = 3072`):
/// - Exact `mask_eos` (`eos_one_hot * eos_bias[slot]`)
/// - Exact HuggingFace/vLLM repetition penalty (`v / rp` if `v >= 0` else `v * rp` for seen tokens)
/// - Exact full-FP32 greedy (`k_steps == 1`), exact Top-K (`2..3071`) via 19-step 3-dispatch binary
///   search + 1-dispatch `-ln(-ln(u))` Gumbel-Max + full-FP32 argmax, or full-vocab (`k_steps >= 3072`)
/// - In-place `seen_mask[slot, picked] = 1.0` update on device gated by `slot_active[slot]`
/// - Emits `firsts: HbmTensor<i32, Chip, m![TalkBatch32]>` ready for `FastPredictorPe4Launch`.
#[derive(DeviceSend)]
pub struct FirstSamplerPe4<'a> {
    pub ranks: &'a HbmTensor<i32, Chip, m![Talked]>,
    pub salts: &'a HbmTensor<i32, Chip, m![Talked]>,
    pub eos_one_hot: &'a HbmTensor<bf16, Chip, m![Talked]>,
}

impl<X> !Op<X> for FirstSamplerPe4<'_> {}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![TalkBatch32, Talked]>,
            &'x HbmTensor<f32, Chip, m![TalkBatch32, 1 # 8]>,
            &'x HbmTensor<f32, Chip, m![TalkBatch32, 1 # 8]>,
            &'x HbmTensor<f32, Chip, m![1 # 8]>,
            &'x HbmTensor<f32, Chip, m![1 # 8]>,
            &'x HbmTensor<f32, Chip, m![1 # 8]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1 # 8]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32, Lanes8]>,
        ),
        E,
        &mut HbmTensor<bf16, Chip, m![TalkBatch32, Talked]>,
    > for FirstSamplerPe4<'_>
{
    type Output = HbmTensor<i32, Chip, m![TalkBatch32]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        seen_mask: &mut HbmTensor<bf16, Chip, m![TalkBatch32, Talked]>,
        (
            logits,
            eos_bias,
            slot_active,
            inv_temp,
            rp_pos_delta,
            rp_neg_delta,
            k_steps,
            max_lt,
            seeds,
        ): (
            &'x HbmTensor<bf16, Chip, m![TalkBatch32, Talked]>,
            &'x HbmTensor<f32, Chip, m![TalkBatch32, 1 # 8]>,
            &'x HbmTensor<f32, Chip, m![TalkBatch32, 1 # 8]>,
            &'x HbmTensor<f32, Chip, m![1 # 8]>,
            &'x HbmTensor<f32, Chip, m![1 # 8]>,
            &'x HbmTensor<f32, Chip, m![1 # 8]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1 # 8]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32, Lanes8]>,
        ),
    ) -> Self::Output {
        use BitReq::{Ignore, One, Zero};

        let neg = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        let non_neg = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
        let zero = TagGuard::matches([Ignore, One, Ignore, Ignore]);

        let logits_dm: FirstDm<bf16, FirstPart> = logits.to_dm(&mut device.tdma);
        let seen_dm: FirstDm<bf16, FirstPart> = seen_mask.to_dm(&mut device.tdma);
        let ranks_dm: FirstDm<i32, FirstPart> = self.ranks.to_dm(&mut device.tdma);
        let eos_oh_dm: FirstDm<bf16, FirstPart> = self.eos_one_hot.to_dm(&mut device.tdma);
        let eos_bias_dm: FirstDm<f32, m![1 # 8]> = eos_bias.to_dm(&mut device.tdma);
        let slot_active_dm: FirstDm<f32, m![1 # 8]> = slot_active.to_dm(&mut device.tdma);
        let rp_pos_dm: FirstDm<f32, m![1 # 8]> = rp_pos_delta.to_dm(&mut device.tdma);
        let rp_neg_dm: FirstDm<f32, m![1 # 8]> = rp_neg_delta.to_dm(&mut device.tdma);
        let k_steps_val = k_steps.extent::<m![3073]>();

        // 1) Apply `mask_eos` (`eos_bias[slot]` at `eos_id`, `0.0` elsewhere).
        let eos_add_dm: FirstDm<f32, FirstPart> = {
            let eos_bias_vrf: FirstVrf<f32, m![1 # 8]> = first_sub_vrf1!(device, eos_bias_dm);
            first_main_part!(cast_fp device, eos_oh_dm, .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &eos_bias_vrf))
        };
        let logits_masked_dm: FirstDm<f32, FirstPart> = {
            let eos_add_vrf: FirstVrf<f32, FirstPart> = first_sub_vrf_part!(device, eos_add_dm);
            first_main_part!(
                cast device, logits_dm, TagMode::Zero,
                .vector_clip(ClipBinaryOpF32::Add, &eos_add_vrf)
            )
        };

        // 2) Exact HuggingFace/vLLM repetition penalty in 1 fused stash dispatch:
        //    `logit_pen = v + v * (v < 0 ? rp - 1 : 1/rp - 1) * seen`.
        let logit_pen_dm: FirstDm<f32, FirstPart> = {
            let seen_vrf: FirstVrf<f32, FirstPart> = first_sub_vrf_part!(cast device, seen_dm);
            let rp_pos_vrf: FirstVrf<f32, m![1 # 8]> = first_sub_vrf1!(device, rp_pos_dm);
            let rp_neg_vrf: FirstVrf<f32, m![1 # 8]> = first_sub_vrf1!(device, rp_neg_dm);
            first_main_part!(
                device,
                logits_masked_dm,
                TagMode::Comparison([Cmp::Less(0.0f32), Cmp::False, Cmp::False, Cmp::False]),
                .vector_stash()
                .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Branched::rf(neg, &rp_neg_vrf))
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), Branched::rf(non_neg, &rp_pos_vrf))
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Fma), &seen_vrf)
                .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, Stash)
            )
        };

        // 3) Pick winning rank (`3071 - picked_tok`, replicated across all 8 slices per slot):
        //    greedy (`k <= 1`), Top-K (`2..3071`), or full-vocab (`k >= 3072`).
        let picked_rank_all: Dm1<i32, FirstRedAll, m![1 # 8]> = if k_steps_val <= 1 {
            argmax_f32_rank(device, &logit_pen_dm, &ranks_dm)
        } else {
            let mask_bias: FirstDm<f32, FirstPart> = if k_steps_val < Talked::SIZE {
                let keys: FirstDm<i32, FirstPart> = {
                    let ranks_vrf: FirstVrf<i32, FirstPart> = first_sub_vrf_part!(device, ranks_dm);
                    first_main_part!(
                        device,
                        logit_pen_dm,
                        TagMode::Comparison([Cmp::Less(0.0f32), Cmp::Equal(0.0f32), Cmp::False, Cmp::False]),
                        .vector_reinterpret::<i32>()
                        .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(neg, 0x7fff_ffff))
                        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(zero, 0))
                        .vector_fxp(FxpBinaryOp::ArithRightShift, 13)
                        .vector_fxp(FxpBinaryOp::LeftShift, 12)
                        .vector_clip(ClipBinaryOpI32::AddFxp, &ranks_vrf)
                    )
                };
                let max_lt_dm: FirstDm<i32, m![1 # 8]> = max_lt.to_dm(&mut device.tdma);
                let max_lt_vrf: FirstVrf<i32, m![1 # 8]> = first_sub_vrf1!(device, max_lt_dm);
                let mut lo_dm: FirstDm<i32, m![1 # 8]> = first_main_s1!(
                    device, max_lt_dm.view(),
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                    .vector_fxp(FxpBinaryOp::AddFxp, -0x4000_0000i32)
                );

                macro_rules! bsearch_step_384 {
                    ($($bit:literal),+ $(,)?) => {$({
                        const BIT: i32 = $bit;
                        const STEP: i32 = 1i32 << $bit;
                        let mid_dm: FirstDm<i32, m![1 # 8]> =
                            first_main_s1!(device, lo_dm.view(), .vector_fxp(FxpBinaryOp::AddFxp, STEP));
                        let mid_vrf: FirstVrf<i32, m![1 # 8]> = first_sub_vrf1!(device, mid_dm);
                        let lt_red: Dm1<i32, FirstRedAll, m![1 # 8]> = vec_main!(
                            device, keys.view(), m![Talked % 384 / 8], m![Talked % 8], TagMode::Zero,
                            .vector_fxp(FxpBinaryOp::SubFxp, &mid_vrf),
                            .vector_fxp(FxpBinaryOp::LogicRightShift, 31),
                            .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>(),
                            .vector_intra_slice_reduce::<Talked, m![1], m![1 # 4]>(IntraSliceReduceOpI32::AddSat),
                            .vector_widen_pad::<m![1 # 8]>(),
                            .vector_inter_slice_reduce::<FirstRedAll, m![1]>(InterSliceReduceOpI32::Add)
                        ).commit_trim::<m![1 # 8]>().commit();
                        // SAFETY: `FirstGroups8 == Talked / 384 == 8`.
                        let lt_dm: FirstDm<i32, m![1 # 8]> = unsafe { lt_red.reshape() };
                        lo_dm = first_main_s1!(
                            device, lt_dm.view(),
                            .vector_fxp_with_mode(FxpBinaryOp::SubFxp, BinaryArgMode::Mode10, &max_lt_vrf)
                            .vector_fxp(FxpBinaryOp::ArithRightShift, 31)
                            .vector_fxp(FxpBinaryOp::LeftShift, BIT)
                            .vector_clip(ClipBinaryOpI32::AddFxp, &mid_vrf)
                        );
                    })+};
                }
                bsearch_step_384!(
                    30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12
                );

                let lo_vrf: FirstVrf<i32, m![1 # 8]> = first_sub_vrf1!(device, lo_dm);
                first_main_part!(
                    device, keys, TagMode::Zero,
                    .vector_fxp(FxpBinaryOp::SubFxp, &lo_vrf)
                    .vector_fxp(FxpBinaryOp::LogicRightShift, 31)
                    .vector_fxp_to_fp(31)
                    .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1e30f32)
                    .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
                )
            } else {
                first_main_part!(
                    device, ranks_dm, TagMode::Zero,
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                    .vector_reinterpret::<f32>()
                )
            };

            let salts_dm: FirstDm<i32, FirstPart> = self.salts.to_dm(&mut device.tdma);
            let seeds_dm_l8: FirstDm<i32, m![Lanes8]> = seeds.to_dm(&mut device.tdma);
            // SAFETY: `Lanes8 == Talked % 8 == 8` with identical value across all 8 lanes.
            let seeds_dm: FirstDm<i32, m![Talked % 8]> = unsafe { seeds_dm_l8.reshape() };
            let seeds_vrf: FirstVrf<i32, m![Talked % 8]> =
                sub_vrf!(device, seeds_dm.view(), m![1], m![Talked % 8]);
            let mut h_dm: FirstDm<i32, FirstPart> = first_main_part!(
                device, salts_dm, TagMode::Zero,
                .vector_fxp(FxpBinaryOp::AddFxp, &seeds_vrf)
            );

            macro_rules! xorshift_step {
                ($(($op:expr, $shift:literal)),+ $(,)?) => {$(
                    h_dm = first_main_part!(
                        device, h_dm, TagMode::Zero,
                        .vector_stash()
                        .vector_logic($op, $shift)
                        .vector_logic(LogicBinaryOpI32::BitXor, Stash)
                    );
                )+};
            }
            xorshift_step!(
                (LogicBinaryOpI32::LeftShift, 13),
                (LogicBinaryOpI32::LogicRightShift, 17),
                (LogicBinaryOpI32::LeftShift, 5),
                (LogicBinaryOpI32::LeftShift, 13),
                (LogicBinaryOpI32::LogicRightShift, 17),
                (LogicBinaryOpI32::LeftShift, 5),
            );

            let neg_ln_u_dm: FirstDm<f32, FirstPart> = first_main_part!(
                device, h_dm, TagMode::Zero,
                .vector_logic(LogicBinaryOpI32::BitAnd, 0x007f_fff0i32)
                .vector_logic(LogicBinaryOpI32::BitOr, 0x3f80_0008i32)
                .vector_reinterpret::<f32>()
                .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, 1.0f32)
                .vector_fp_unary(FpUnaryOp::Log)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
                .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, 1e-7f32)
            );

            let inv_t_dm: FirstDm<f32, m![1 # 8]> = inv_temp.to_dm(&mut device.tdma);
            let inv_t_vrf: FirstVrf<f32, m![1 # 8]> = first_sub_vrf1!(device, inv_t_dm);
            let scaled_dm: FirstDm<f32, FirstPart> = first_main_part!(fp device, logit_pen_dm, .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_t_vrf));
            let scaled_vrf: FirstVrf<f32, FirstPart> = first_sub_vrf_part!(device, scaled_dm);
            let mask_vrf: FirstVrf<f32, FirstPart> = first_sub_vrf_part!(device, mask_bias);

            let perturbed_dm: FirstDm<f32, FirstPart> = first_main_part!(
                fp device, neg_ln_u_dm,
                .vector_fp_unary(FpUnaryOp::Log)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
                .vector_fp_binary(FpBinaryOp::AddF, &scaled_vrf);
                post .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
            );

            argmax_f32_rank(device, &perturbed_dm, &ranks_dm)
        };

        // 4) Update `seen_mask[slot, picked] = 1.0` IN PLACE on device (gated by `slot_active`),
        //    and emit `firsts: [32] i32`.
        // SAFETY: `FirstGroups8 == Talked / 384 == 8`; every slice of a slot holds `picked_rank`.
        let picked_rank_dm: FirstDm<i32, m![1 # 8]> = unsafe { picked_rank_all.reshape() };

        let picked_rank_vrf: FirstVrf<i32, m![1 # 8]> = first_sub_vrf1!(device, picked_rank_dm);
        let diff_dm: FirstDm<i32, FirstPart> = first_main_part!(
            device, ranks_dm, TagMode::Zero,
            .vector_fxp(FxpBinaryOp::SubFxp, &picked_rank_vrf)
        );
        let slot_active_vrf: FirstVrf<f32, m![1 # 8]> = first_sub_vrf1!(device, slot_active_dm);
        let seen_vrf: FirstVrf<f32, FirstPart> = first_sub_vrf_part!(cast device, seen_dm);
        let is_picked = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        let new_seen_dm: FirstDm<bf16, FirstPart> = first_main_part!(
            bf16 device, diff_dm,
            TagMode::Comparison([Cmp::Equal(0i32), Cmp::False, Cmp::False, Cmp::False]),
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_reinterpret::<f32>()
            .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, Branched::rf(is_picked, &slot_active_vrf))
            .vector_widen_concat::<m![Talked % 384 / 8], m![Talked % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, &seen_vrf)
        );
        new_seen_dm
            .view()
            .to_hbm_view(&mut device.tdma, seen_mask.view_mut());

        // Emit `firsts = 3071 - picked_rank` from slice 0 of each slot (`32` slices -> `[32]`).
        let picked_rank_one = picked_rank_dm
            .view()
            .slice_tile::<m![Talked / 384], 1, m![TalkBatch32, Talked / 384 = 1 # 8]>(0);
        let firsts_dm: Dm1<i32, m![TalkBatch32, Talked / 384 = 1 # 8], m![1 # 8]> = first_main_s1!(
            device, picked_rank_one,
            .vector_fxp_with_mode(
                FxpBinaryOp::SubFxp,
                BinaryArgMode::Mode10,
                const { Talked::SIZE as i32 - 1 },
            )
        );
        // SAFETY: `Talked / 384 = 1 # 8` addresses the exact same 32 slices as `FirstRedOne`.
        let firsts_one: Dm1<i32, FirstRedOne, m![1 # 8]> = unsafe { firsts_dm.reshape() };
        firsts_one.to_hbm(&mut device.tdma)
    }
}

/// Exact full 23-bit FP32 argmax over `3072` tokens (`32 slots x 8 slices`), breaking ties by
/// smallest token index (`largest rank = 3071 - tok`). Returns `picked_rank` replicated across
/// all 8 slices per slot (`FirstRedAll`).
fn argmax_f32_rank(
    device: &mut Device,
    scores_dm: &FirstDm<f32, FirstPart>,
    ranks_dm: &FirstDm<i32, FirstPart>,
) -> Dm1<i32, FirstRedAll, m![1 # 8]> {
    use BitReq::{Ignore, One, Zero};
    let is_eq = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let not_eq = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
    let max_val_all: Dm1<f32, FirstRedAll, m![1 # 8]> = vec_main!(
        device, scores_dm.view(), m![Talked % 384 / 8], m![Talked % 8], TagMode::Zero,
        .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>(),
        .vector_intra_slice_reduce::<Talked, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max),
        .vector_widen_pad::<m![1 # 8]>(),
        .vector_inter_slice_reduce::<FirstRedAll, m![1]>(InterSliceReduceOpF32::Max)
    )
    .commit_trim::<m![1 # 8]>()
    .commit();
    // SAFETY: `FirstGroups8 == Talked / 384 == 8`.
    let max_val_dm: FirstDm<f32, m![1 # 8]> = unsafe { max_val_all.reshape() };
    let max_val_vrf: FirstVrf<f32, m![1 # 8]> = first_sub_vrf1!(device, max_val_dm);
    let diff_dm: FirstDm<f32, FirstPart> = first_main_part!(
        fp device, scores_dm,
        .vector_fp_binary(FpBinaryOp::SubF, &max_val_vrf)
    );
    let ranks_vrf: FirstVrf<i32, FirstPart> = first_sub_vrf_part!(device, ranks_dm);
    vec_main!(
        device, diff_dm.view(), m![Talked % 384 / 8], m![Talked % 8],
        TagMode::Comparison([Cmp::Equal(0.0f32), Cmp::False, Cmp::False, Cmp::False]),
        .vector_reinterpret::<i32>(),
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32),
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(not_eq, -1i32)),
        .vector_fxp(FxpBinaryOp::AddFxp, Branched::rf(is_eq, &ranks_vrf)),
        .vector_narrow_split::<m![Talked % 384 / 4], m![Talked % 4]>(),
        .vector_intra_slice_reduce::<Talked, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max),
        .vector_widen_pad::<m![1 # 8]>(),
        .vector_inter_slice_reduce::<FirstRedAll, m![1]>(InterSliceReduceOpI32::Max)
    )
    .commit_trim::<m![1 # 8]>()
    .commit()
}
