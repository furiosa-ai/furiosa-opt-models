//! Single-launch 16-step 5-layer schedule (`FastPredictorPe4Launch`) for the 4-PE Code Predictor.

use super::super::common::*;
use super::fused::{PredDenseResidual, PredDenseSwiGlu, PredResWeightTrf};
use super::ops::{
    head_norm_only_to_slot, head_norm_rope_3_dm, pred_attend_dm_with_sub, rms_norm_64_dm_with_sub,
    write_head_view_to_slot,
};
use super::proj::{PredDenseLmHead, PredDenseQkv};
use super::sample::{SampleTopK50, TopK50Consts, sample_topk50_256};
use super::weights::{FastPredLayer, FastPredictorPe4, ResidentPredLayer};
use super::{
    AttnSlices, HalfBatch, HalfHead, Lanes8, MaskStep, NormPart, NormSlices, OutputHalf,
    PredCluster, PredGroups, PredHidDm, PredHidRed, PredHidden, PredInter, PredLayers, PredQueries,
    QkvHeads3, QkvHeads4, S256Dm, SampleCluster, SamplePart256, SampleRedOne, SampleSlices256,
    SampleSlices256Split, Seq16, TwoHalves,
};
use crate::models::decoder::attention::Head;
use crate::models::decoder::attention::qwen3_tts::pe4::ops::Half1024;
use crate::models::decoder::attention::qwen3_tts::predictor::{ProjectedRows, Steps15, TopK50};
use crate::models::decoder::attention::qwen3_tts::{Codebook, Talked, Text};
use crate::tensor::parallel::Chip;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

#[derive(DeviceSend)]
pub struct FastPredictorPe4Launch<'a>(pub &'a FastPredictorPe4);

impl<X> !Op<X> for FastPredictorPe4Launch<'_> {}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![ProjectedRows, PredHidden]>,
            &'x HbmTensor<bf16, Chip, m![HalfBatch, Text]>,
            &'x HbmTensor<i32, Chip, m![HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![Steps15, HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![TopK50, 1 # 8]>,
            &'x HbmTensor<f32, Chip, m![Steps15, HalfBatch, Lanes8]>,
        ),
        E,
        &mut (),
    > for FastPredictorPe4Launch<'_>
{
    type Output = HbmTensor<i32, Chip, m![Steps15, HalfBatch]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (
            projected_table,
            talker_hidden,
            firsts,
            uniforms,
            inv_temp,
            top_p,
            live_waves,
            k_steps,
            apply_top_p,
            k_mask,
            uniforms_vec8,
        ): (
            &'x HbmTensor<bf16, Chip, m![ProjectedRows, PredHidden]>,
            &'x HbmTensor<bf16, Chip, m![HalfBatch, Text]>,
            &'x HbmTensor<i32, Chip, m![HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![Steps15, HalfBatch]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<f32, Chip, m![TopK50, 1 # 8]>,
            &'x HbmTensor<f32, Chip, m![Steps15, HalfBatch, Lanes8]>,
        ),
    ) -> Self::Output {
        let pred = self.0;
        let waves = live_waves.extent::<m![5]>();

        // Keep entire 5-layer predictor KV cache resident in on-chip DM (`40 KB/slice`).
        let zero_kv_dm: Dm1<bf16, AttnSlices, m![Seq16, Head]> =
            pred.zero_kv.to_dm(&mut device.tdma);
        let mut k_dm_layers: [Dm1<bf16, AttnSlices, m![Seq16, Head]>; PredLayers::SIZE] =
            pred_arr5!(_I => DmTensor::new());
        let mut v_dm_layers: [Dm1<bf16, AttnSlices, m![Seq16, Head]>; PredLayers::SIZE] =
            pred_arr5!(_I => DmTensor::new());
        #[unroll]
        for l in 0..PredLayers::SIZE {
            zero_kv_dm
                .view()
                .to_dm_view(&mut device.tdma, k_dm_layers[l].view_mut());
            zero_kv_dm
                .view()
                .to_dm_view(&mut device.tdma, v_dm_layers[l].view_mut());
        }
        drop(zero_kv_dm);

        // Hoist per-layer Q/K head-norm weights, RMSNorm weights, RoPE tables, and causal masks ONCE.
        let qk_norm_dm = pred_arr5!(L => pred.layers[L].qk_norm_w.to_dm(&mut device.tdma));
        let in_norm_dm: [Dm1<bf16, NormSlices, NormPart>; PredLayers::SIZE] = pred_arr5!(L => pred.layers[L].input_layernorm.weight().tensor().to_dm(&mut device.tdma));
        let post_norm_dm: [Dm1<bf16, NormSlices, NormPart>; PredLayers::SIZE] = pred_arr5!(L => pred.layers[L].post_attention_layernorm.weight().tensor().to_dm(&mut device.tdma));
        let final_norm_w: Dm1<bf16, NormSlices, NormPart> =
            pred.norm.weight().tensor().to_dm(&mut device.tdma);
        let rope_low_all_dm: Dm1<bf16, AttnSlices, m![Seq16, OutputHalf, HalfHead]> =
            pred.rope_low_all.to_dm(&mut device.tdma);
        let rope_high_all_dm: Dm1<bf16, AttnSlices, m![Seq16, OutputHalf, HalfHead]> =
            pred.rope_high_all.to_dm(&mut device.tdma);
        let causal_masks_all_dm: Dm1<bf16, AttnSlices, m![MaskStep, Seq16]> =
            pred.causal_masks_all.to_dm(&mut device.tdma);

        // Hoist 3 full pure-BF16 layers (`layers[0, 2, 4]`, `3 * 120 = 360 KB/slice`) ONCE across
        // all 16 steps, interleaved with 2 streamed layers (`layers[1, 3]`) so each streamed layer
        // overlaps its `qkv_w` prefetch with the preceding resident layer's MLP.
        let stage_resident = |device: &mut Device, layer: &FastPredLayer| ResidentPredLayer {
            qkv_w: layer.qkv_proj.stage_weight(device),
            o_w: layer.o_proj.stage_weight(device),
            gu_w: layer.gate_up_proj.stage_weight(device),
            down_w: layer.down_proj.stage_weight(device),
        };
        let res_l0 = stage_resident(device, &pred.layers[0]);
        let res_l2 = stage_resident(device, &pred.layers[2]);
        let res_l4 = stage_resident(device, &pred.layers[4]);

        // ---- Step 0: project 32 talker hidden rows and populate DM KV slot 0 across 5 layers ----
        let x_proj: HbmTensor<bf16, Chip, m![HalfBatch, Half1024]> =
            pred.small_to_mtp_projection.run(device, talker_hidden);
        // SAFETY: `Half1024 == PredHidden == 1024`.
        let x_hbm: HbmTensor<bf16, Chip, m![HalfBatch, PredHidden]> = unsafe { x_proj.reshape() };
        let x_dm: PredHidDm = x_hbm.to_dm(&mut device.tdma);
        drop(x_hbm);

        macro_rules! qkv_kv_view {
            ($qkv:expr, $g:expr) => {
                $qkv.view()
                    .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, PredGroups, Head]>(1)
                    .tile::<m![PredGroups], 1, m![TwoHalves = 1 # 2, PredGroups = 1 # 2, Head]>($g)
            };
        }
        macro_rules! kv_slot_mut {
            ($slot:expr, $t:expr) => {
                $slot.view_mut().tile::<m![Seq16], 1, m![Seq16 = 1 #{!} 16, Head]>($t)
            };
        }
        macro_rules! run_qkv_prelude {
            ($i:expr, $x:expr, $load_qkv:expr, $on_trf_free:expr) => {{
                let (normed, qkv_trf) =
                    rms_norm_64_dm_with_sub(device, &$x, &in_norm_dm[$i], waves, $load_qkv);
                let (qkv_dm, (), trf_tok) = PredDenseQkv::run_with_trf(
                    device,
                    qkv_trf,
                    &normed,
                    waves,
                    |_| (),
                    $on_trf_free,
                );
                drop(normed);
                (qkv_dm, trf_tok)
            }};
        }

        fn step0_kv_attn_and_mlp<N1, N2>(
            device: &mut Device,
            (qkv_dm, o_w_trf, x_dm): (
                Dm1<bf16, AttnSlices, m![TwoHalves, PredGroups, Head]>,
                PredResWeightTrf<PredQueries>,
                PredHidDm,
            ),
            (k_slot, v_slot): (
                &mut Dm1<bf16, AttnSlices, m![Seq16, Head]>,
                &mut Dm1<bf16, AttnSlices, m![Seq16, Head]>,
            ),
            (qk_norm_w, waves): (&Dm1<bf16, AttnSlices, m![QkvHeads3, Head]>, usize),
            on_v_done: impl FnOnce(&mut Device) -> N1,
            run_mlp: impl FnOnce(&mut Device, PredHidDm, N1) -> (PredHidDm, N2),
        ) -> (PredHidDm, N2) {
            let v_view = qkv_kv_view!(qkv_dm, 1);
            v_view
                .clone()
                .to_dm_view(&mut device.tdma, kv_slot_mut!(v_slot, 0));
            let mut attn_lanes: Dm1<bf16, AttnSlices, m![Lanes8, Head]> = DmTensor::new();
            #[unroll]
            for g in 0..PredGroups::SIZE {
                v_view.clone().to_dm_view(
                    &mut device.tdma,
                    attn_lanes
                        .view_mut()
                        .tile::<m![Lanes8], 1, m![Lanes8 = 1 #{!} 8, Head]>(g),
                );
            }
            // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
            let attn_dm: Dm1<bf16, AttnSlices, m![PredGroups # 8, Head]> =
                unsafe { attn_lanes.reshape() };
            let mid_tok = on_v_done(device);
            let k_norm_view = qk_norm_w
                .view()
                .tile::<m![QkvHeads3], 1, m![QkvHeads3 = 1 # 3, Head]>(2);
            head_norm_only_to_slot(device, qkv_kv_view!(qkv_dm, 0), k_norm_view, k_slot);
            drop(qkv_dm);
            let (x_mid, ()) = PredDenseResidual::<PredQueries>::run_with_trf_attn(
                device,
                o_w_trf,
                &attn_dm,
                &x_dm,
                waves,
                |_| (),
            );
            drop(attn_dm);
            drop(x_dm);
            run_mlp(device, x_mid, mid_tok)
        }

        macro_rules! pred_mlp {
            (res $d:expr, $layer:expr, $xm:expr, $i:expr, $pgu:expr, $pdown:expr) => {{
                let (normed2, gu_w_trf) =
                    rms_norm_64_dm_with_sub($d, &$xm, &post_norm_dm[$i], waves, |d| {
                        PredDenseSwiGlu::load_trf(d, &($layer).gu_w)
                    });
                let (gated, n1) =
                    PredDenseSwiGlu::run_with_trf($d, gu_w_trf, &normed2, waves, $pgu);
                drop(normed2);
                let down_trf = PredDenseResidual::<PredInter>::load_trf_gated($d, &($layer).down_w);
                let (out, n2) = PredDenseResidual::<PredInter>::run_with_trf_gated(
                    $d, down_trf, gated, &$xm, waves, $pdown,
                );
                (out, (n1, n2))
            }};
            (str $d:expr, $layer:expr, $gu_w:expr, $xm:expr, $i:expr, $pnext:expr) => {{
                let (normed2, gu_w_trf) =
                    rms_norm_64_dm_with_sub($d, &$xm, &post_norm_dm[$i], waves, |d| {
                        PredDenseSwiGlu::stage_trf(d, $gu_w)
                    });
                let (gated, down_w) =
                    PredDenseSwiGlu::run_with_trf($d, gu_w_trf, &normed2, waves, |d| {
                        ($layer).down_proj.stage_weight(d)
                    });
                drop(normed2);
                let down_trf = PredDenseResidual::<PredInter>::stage_trf_gated($d, down_w);
                PredDenseResidual::<PredInter>::run_with_trf_gated(
                    $d, down_trf, gated, &$xm, waves, $pnext,
                )
            }};
        }

        macro_rules! pred_s0_layer {
            (res $i:expr, $layer:expr, $x:expr, $pgu:expr, $pdown:expr) => {{
                let (qkv_dm, o_trf) = run_qkv_prelude!(
                    $i, $x,
                    |d| PredDenseQkv::load_trf(d, &($layer).qkv_w),
                    |d| PredDenseResidual::<PredQueries>::load_trf(d, &($layer).o_w)
                );
                let (out, (n1, n2)) = step0_kv_attn_and_mlp(
                    device,
                    (qkv_dm, o_trf, $x),
                    (&mut k_dm_layers[$i], &mut v_dm_layers[$i]),
                    (&qk_norm_dm[$i], waves),
                    |_| (),
                    |d, xm, ()| pred_mlp!(res d, $layer, xm, $i, $pgu, $pdown),
                );
                (out, n1, n2)
            }};
            (str $i:expr, $layer:expr, $x:expr, $qw:expr, $ow:expr, $pnext:expr) => {{
                let (qkv_dm, o_trf) = run_qkv_prelude!(
                    $i, $x,
                    |d| PredDenseQkv::stage_trf(d, $qw),
                    |d| PredDenseResidual::<PredQueries>::stage_trf(d, $ow)
                );
                step0_kv_attn_and_mlp(
                    device,
                    (qkv_dm, o_trf, $x),
                    (&mut k_dm_layers[$i], &mut v_dm_layers[$i]),
                    (&qk_norm_dm[$i], waves),
                    |d| ($layer).gate_up_proj.stage_weight(d),
                    |d, xm, gu_w| pred_mlp!(str d, $layer, gu_w, xm, $i, $pnext),
                )
            }};
        }

        let (x_dm, l1_qkv_w, l1_o_w) = pred_s0_layer!(
            res 0, &res_l0, x_dm,
            |d| pred.layers[1].qkv_proj.stage_weight(d),
            |d| pred.layers[1].o_proj.stage_weight(d)
        );
        let (x_dm, ()) = pred_s0_layer!(str 1, &pred.layers[1], x_dm, l1_qkv_w, l1_o_w, |_| ());
        let (x_dm, l3_qkv_w, l3_o_w) = pred_s0_layer!(
            res 2, &res_l2, x_dm,
            |d| pred.layers[3].qkv_proj.stage_weight(d),
            |d| pred.layers[3].o_proj.stage_weight(d)
        );
        let (x_dm, ()) = pred_s0_layer!(str 3, &pred.layers[3], x_dm, l3_qkv_w, l3_o_w, |_| ());
        // Step 0, layer 4: only populate K/V slot 0 (`x_last0` is unused).
        {
            let (qkv_dm, ()) = run_qkv_prelude!(
                4,
                x_dm,
                |d| PredDenseQkv::load_trf(d, &res_l4.qkv_w),
                |_| ()
            );
            drop(x_dm);
            qkv_kv_view!(qkv_dm, 1).to_dm_view(&mut device.tdma, kv_slot_mut!(v_dm_layers[4], 0));
            let k_norm_view = qk_norm_dm[4]
                .view()
                .tile::<m![QkvHeads3], 1, m![QkvHeads3 = 1 # 3, Head]>(2);
            head_norm_only_to_slot(
                device,
                qkv_kv_view!(qkv_dm, 0),
                k_norm_view,
                &mut k_dm_layers[4],
            );
            drop(qkv_dm);
        }

        // ---- Steps 1..=15: SPM gather -> 5 interleaved DM/streamed layers -> head -> sample ----
        let mut out_codes_dm: Dm1<i32, SampleRedOne, m![Steps15, 1 # 8]> = DmTensor::new();

        // Hoist 256-slice sampler tables, scalars, and all `[15, 32]` uniforms ONCE across all 15 steps.
        let ranks_dm256: S256Dm<i32, SamplePart256> = pred.ranks.to_dm(&mut device.tdma);
        let salts_dm256: S256Dm<i32, SamplePart256> = pred.gumbel_salts.to_dm(&mut device.tdma);
        let k_pad_hbm: HbmTensor<i32, Chip, m![1 # 8]> = k_steps.to_hbm(&mut device.tdma);
        let k_dm256: S256Dm<i32, m![1 # 8]> = k_pad_hbm.to_dm(&mut device.tdma);
        let inv_t_pad_hbm: HbmTensor<f32, Chip, m![1 # 8]> = inv_temp.to_hbm(&mut device.tdma);
        let inv_t_dm256: S256Dm<f32, m![1 # 8]> = inv_t_pad_hbm.to_dm(&mut device.tdma);
        let uniforms_all_dm: Dm1<f32, SampleSlices256, m![Steps15, Lanes8]> =
            uniforms_vec8.to_dm(&mut device.tdma);
        let uniforms_i32_l8: Dm1<i32, SampleSlices256, m![Steps15, Lanes8]> = vec_main!(device, uniforms_all_dm.view(), m![Steps15], m![Lanes8], TagMode::Zero, .vector_reinterpret::<i32>())
            .commit_trim::<m![Lanes8]>()
            .commit();
        drop(uniforms_all_dm);
        // SAFETY: `Lanes8 == Codebook % 8 == 8` with identical uniform bits across all 8 lanes.
        let uniforms_i32_all_dm: Dm1<i32, SampleSlices256, m![Steps15, Codebook % 8]> =
            unsafe { uniforms_i32_l8.reshape() };
        let k_steps_val = k_steps.extent::<m![51]>();
        let apply_top_p_val = apply_top_p.extent::<m![2]>();

        let firsts_dm: Dm1<i32, SampleRedOne, m![1 # 8]> = firsts.to_dm(&mut device.tdma);
        let mut next_pos_spm: SpmTensor<i32, Chip, SampleCluster, m![1 # 4], m![HalfBatch]> =
            firsts_dm.to_spm(&mut device.tdma);
        macro_rules! s1_i32 { ($src:expr, $(.$op:ident ($($a:expr),* $(,)?))+) => { vec_main!(device, $src, m![1], m![1 # 8], TagMode::Zero $(, .$op($($a),*))+).commit_trim::<m![1 # 8]>().commit() }; }
        let mut base_dm: Dm1<i32, SampleRedOne, m![1 # 8]> = s1_i32!(
            firsts_dm.view(),
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_fxp(FxpBinaryOp::AddFxp, const { Talked::SIZE as i32 })
        );

        fn decode_qkv_rope_attend<T, S>(
            device: &mut Device,
            qkv_dm: Dm1<bf16, AttnSlices, m![TwoHalves, PredGroups, Head]>,
            (k_slot, v_slot): (
                &mut Dm1<bf16, AttnSlices, m![Seq16, Head]>,
                &mut Dm1<bf16, AttnSlices, m![Seq16, Head]>,
            ),
            (qk_norm_w, low_view, high_view, mask_view): (
                &Dm1<bf16, AttnSlices, m![QkvHeads3, Head]>,
                DmV1<'_, bf16, AttnSlices, m![Seq16 = 1 # 16, OutputHalf, HalfHead]>,
                DmV1<'_, bf16, AttnSlices, m![Seq16 = 1 # 16, OutputHalf, HalfHead]>,
                DmV1<'_, bf16, AttnSlices, m![MaskStep = 1 # 16, Seq16]>,
            ),
            (step, direct_k_store): (usize, bool),
            on_v_done: impl FnOnce(&mut Device) -> T,
            sub_during_attend: impl FnOnce(&mut Device) -> S,
        ) -> (Dm1<bf16, AttnSlices, m![PredGroups # 8, Head]>, T, S) {
            qkv_kv_view!(qkv_dm, 1).to_dm_view(&mut device.tdma, kv_slot_mut!(v_slot, step));
            let v_tok = on_v_done(device);
            // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
            let qkv_flat_view: DmV1<'_, bf16, AttnSlices, m![QkvHeads4, Head]> =
                unsafe { qkv_dm.view().reshape() };
            // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
            let qkv3_view: DmV1<'_, bf16, AttnSlices, m![QkvHeads3 # 4, Head]> = unsafe {
                qkv_flat_view
                    .tile::<m![QkvHeads4], 3, m![QkvHeads4 = 3 # 4, Head]>(0)
                    .reshape()
            };
            let qk_rot_dm =
                head_norm_rope_3_dm(device, qkv3_view, qk_norm_w.view(), low_view, high_view);
            drop(qkv_dm);
            let k_rot_view = qk_rot_dm
                .view()
                .tile::<m![QkvHeads3], 1, m![QkvHeads3 = 1 # 3, Head]>(2);
            if direct_k_store {
                k_rot_view.to_dm_view(&mut device.tdma, kv_slot_mut!(k_slot, step));
            } else {
                write_head_view_to_slot(device, k_rot_view, k_slot, step);
            }
            // SAFETY: in-bounds 4-PE tensor layout reinterpretation with matching element count.
            let q_rot_view: DmV1<'_, bf16, AttnSlices, m![PredGroups # 3, Head]> = unsafe {
                qk_rot_dm
                    .view()
                    .tile::<m![QkvHeads3], 2, m![QkvHeads3 = 2 # 3, Head]>(0)
                    .reshape()
            };
            let (attn_dm, sub_tok) = pred_attend_dm_with_sub(
                device,
                q_rot_view,
                k_slot,
                v_slot,
                mask_view,
                sub_during_attend,
            );
            drop(qk_rot_dm);
            (attn_dm, v_tok, sub_tok)
        }

        macro_rules! pred_dec_layer {
            (res $i:expr, $layer:expr, $h:expr, $lv:expr, $hv:expr, $mv:expr, $step:expr, $pgu:expr, $pdown:expr) => {{
                let (qkv_dm, ()) = run_qkv_prelude!($i, $h, |d| PredDenseQkv::load_trf(d, &($layer).qkv_w), |_| ());
                let (attn_dm, (), o_trf) = decode_qkv_rope_attend(
                    device,
                    qkv_dm,
                    (&mut k_dm_layers[$i], &mut v_dm_layers[$i]),
                    (&qk_norm_dm[$i], $lv, $hv, $mv),
                    ($step, true),
                    |_| (),
                    |d| PredDenseResidual::<PredQueries>::load_trf(d, &($layer).o_w),
                );
                let (h_mid, ()) =
                    PredDenseResidual::<PredQueries>::run_with_trf_attn(device, o_trf, &attn_dm, &$h, waves, |_| ());
                drop(attn_dm);
                drop($h);
                let (out, (n1, n2)) = pred_mlp!(res device, $layer, h_mid, $i, $pgu, $pdown);
                (out, n1, n2)
            }};
            (str $i:expr, $layer:expr, $h:expr, $qw:expr, $ow:expr, $lv:expr, $hv:expr, $mv:expr, $step:expr, $pnext:expr) => {{
                let (qkv_dm, o_trf) = run_qkv_prelude!(
                    $i, $h,
                    |d| PredDenseQkv::stage_trf(d, $qw),
                    |d| PredDenseResidual::<PredQueries>::stage_trf(d, $ow)
                );
                let (attn_dm, gu_w, ()) = decode_qkv_rope_attend(
                    device,
                    qkv_dm,
                    (&mut k_dm_layers[$i], &mut v_dm_layers[$i]),
                    (&qk_norm_dm[$i], $lv, $hv, $mv),
                    ($step, false),
                    |d| ($layer).gate_up_proj.stage_weight(d),
                    |_| (),
                );
                let (h_mid, ()) =
                    PredDenseResidual::<PredQueries>::run_with_trf_attn(device, o_trf, &attn_dm, &$h, waves, |_| ());
                drop(attn_dm);
                drop($h);
                pred_mlp!(str device, $layer, gu_w, h_mid, $i, $pnext)
            }};
        }

        for step in 1..Seq16::SIZE {
            let h_gather_dm: Dm1<
                bf16,
                m![HalfBatch / 16, HalfBatch % 16 / 8, HalfBatch % 8, 1 # 8],
                m![PredHidden],
            > = projected_table
                .gather::<m![ProjectedRows], m![PredHidden]>()
                .by_positions::<m![HalfBatch]>(&next_pos_spm)
                .to_dm(&mut device.tdma);
            let mut h_dm: PredHidDm = DmTensor::new();

            pred_copy_waves!(
                device, waves,
                slice h_gather_dm.view() => (SampleCluster, m![PredHidden]; [HalfBatch % 8, 1 # 8]),
                elem h_dm.view_mut() => (PredCluster, PredHidRed; [HalfBatch % 8, PredHidden % 64])
            );
            drop(h_gather_dm);

            let low_view = rope_low_all_dm
                .view()
                .tile::<m![Seq16], 1, m![Seq16 = 1 # 16, OutputHalf, HalfHead]>(step);
            let high_view = rope_high_all_dm
                .view()
                .tile::<m![Seq16], 1, m![Seq16 = 1 # 16, OutputHalf, HalfHead]>(step);
            let mask_view = causal_masks_all_dm
                .view()
                .tile::<m![MaskStep], 1, m![MaskStep = 1 # 16, Seq16]>(step);

            let (h_dm, l1_qkv_w, l1_o_w) = pred_dec_layer!(
                res 0, &res_l0, h_dm, low_view.clone(), high_view.clone(), mask_view.clone(), step,
                |d| pred.layers[1].qkv_proj.stage_weight(d),
                |d| pred.layers[1].o_proj.stage_weight(d)
            );
            let (h_dm, ()) = pred_dec_layer!(
                str 1, &pred.layers[1], h_dm, l1_qkv_w, l1_o_w,
                low_view.clone(), high_view.clone(), mask_view.clone(), step, |_| ()
            );
            let (h_dm, l3_qkv_w, l3_o_w) = pred_dec_layer!(
                res 2, &res_l2, h_dm, low_view.clone(), high_view.clone(), mask_view.clone(), step,
                |d| pred.layers[3].qkv_proj.stage_weight(d),
                |d| pred.layers[3].o_proj.stage_weight(d)
            );
            let (h_dm, ()) = pred_dec_layer!(
                str 3, &pred.layers[3], h_dm, l3_qkv_w, l3_o_w,
                low_view.clone(), high_view.clone(), mask_view.clone(), step, |_| ()
            );
            let (h_last, head_w, ()) = pred_dec_layer!(
                res 4, &res_l4, h_dm, low_view, high_view, mask_view, step,
                |d| PredDenseLmHead::stage_weight(&pred.lm_heads[step - 1], d), |_| ()
            );

            let (h_final_dm, head_w_trf) =
                rms_norm_64_dm_with_sub(device, &h_last, &final_norm_w, waves, |d| {
                    PredDenseLmHead::stage_trf(d, head_w)
                });
            drop(h_last);
            let logits_out_dm =
                PredDenseLmHead::run_with_trf(device, head_w_trf, &h_final_dm, waves);
            drop(h_final_dm);

            let code_dm: Dm1<i32, SampleRedOne, m![1 # 8]> = if apply_top_p_val == 0 {
                let mut logits_split: Dm1<bf16, SampleSlices256Split, SamplePart256> =
                    DmTensor::new();

                pred_copy_waves!(
                    device, waves,
                    elem logits_out_dm.view() => (PredCluster, m![Codebook / 64, 1 # 8]; [HalfBatch % 8, Codebook % 64]),
                    slice logits_split.view_mut() => (SampleCluster, SamplePart256; [HalfBatch % 8, Codebook / 256])
                );
                drop(logits_out_dm);
                // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
                let logits_dm: Dm1<bf16, SampleSlices256, SamplePart256> =
                    unsafe { logits_split.reshape() };
                let u_step_view = uniforms_i32_all_dm
                    .view()
                    .tile::<m![Steps15], 1, m![Steps15 = 1 # 15, Codebook % 8]>(step - 1);
                sample_topk50_256(
                    device,
                    &logits_dm,
                    u_step_view,
                    k_steps_val,
                    &TopK50Consts {
                        k_dm: &k_dm256,
                        inv_t_dm: &inv_t_dm256,
                        ranks_dm: &ranks_dm256,
                        salts_dm: &salts_dm256,
                    },
                )
            } else {
                let logits64: HbmTensor<bf16, Chip, m![HalfBatch, Codebook]> =
                    logits_out_dm.to_hbm(&mut device.tdma);
                let mut u64: HbmTensor<f32, Chip, m![HalfBatch]> = HbmTensor::new();
                uniforms
                    .view()
                    .tile::<m![Steps15], 1, m![Steps15 = 1 # 15, HalfBatch]>(step - 1)
                    .to_hbm_view(&mut device.tdma, u64.view_mut());
                let sampled_hbm = Op::forward(
                    &SampleTopK50,
                    &mut *device,
                    (
                        &logits64,
                        &u64,
                        inv_temp,
                        top_p,
                        k_steps,
                        k_mask,
                        &pred.ranks,
                    ),
                );
                sampled_hbm.to_dm(&mut device.tdma)
            };

            code_dm.view().to_dm_view(
                &mut device.tdma,
                out_codes_dm
                    .view_mut()
                    .tile::<m![Steps15], 1, m![Steps15 = 1 #{!} 15, 1 # 8]>(step - 1),
            );
            if step + 1 < Seq16::SIZE {
                let base_vrf: Vrf1<i32, SampleRedOne, m![1 # 8]> =
                    sub_vrf!(device, base_dm.view(), m![1], m![1 # 8]);
                let pos_dm: Dm1<i32, SampleRedOne, m![1 # 8]> =
                    s1_i32!(code_dm.view(), .vector_fxp(FxpBinaryOp::AddFxp, &base_vrf));
                next_pos_spm = pos_dm.to_spm(&mut device.tdma);
                base_dm = s1_i32!(base_dm.view(), .vector_fxp(FxpBinaryOp::AddFxp, const { Codebook::SIZE as i32 }));
            }
        }
        drop(res_l0);
        drop(res_l2);
        drop(res_l4);

        out_codes_dm.to_hbm(&mut device.tdma)
    }
}
