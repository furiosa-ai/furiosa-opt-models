//! Checkpoint weight packing, DM-resident layer hoisting, and table projection launch
//! for the 4-PE Qwen3-TTS Code Predictor.

use super::fused::{PredDenseResidual, PredDenseSwiGlu, PredResWeightDm, PredSwiGluWeightDm};
use super::proj::{PredDenseLmHead, PredDenseQkv, PredLmHeadWeight};
use super::{
    HalfHead, MASKED_ATTN, MaskStep, OutputHalf, PredHidden, PredInter, PredKvWidth, PredLayers,
    PredNorm, PredQkvWeightDm, PredQueries, QkvHeads3, ROPE_THETA, Seq16,
};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::models::decoder::attention::Head;
use crate::models::decoder::attention::qwen3_tts::pe4::ops::{Half1024, SingleLinear1024Pe4};
use crate::models::decoder::attention::qwen3_tts::{Codebook, GROUPS, Text};
use crate::tensor::parallel::Chip;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

pub(super) struct ResidentPredLayer {
    pub(super) qkv_w: PredQkvWeightDm,
    pub(super) o_w: PredResWeightDm<PredQueries>,
    pub(super) gu_w: PredSwiGluWeightDm,
    pub(super) down_w: PredResWeightDm<PredInter>,
}

/// One transformer layer of the 5-layer pure-BF16 code predictor.
#[derive(DeviceSend)]
pub struct FastPredLayer {
    pub input_layernorm: PredNorm,
    pub qkv_proj: PredDenseQkv,
    pub qk_norm_w: HbmTensor<bf16, Chip, m![QkvHeads3, Head]>,
    pub o_proj: PredDenseResidual<PredQueries>,
    pub post_attention_layernorm: PredNorm,
    pub gate_up_proj: PredDenseSwiGlu,
    pub down_proj: PredDenseResidual<PredInter>,
}

/// Complete single-launch pure-BF16 code predictor weights and precomputed tables.
#[derive(DeviceSend)]
pub struct FastPredictorPe4 {
    pub small_to_mtp_projection: SingleLinear1024Pe4<Text>,
    pub layers: [FastPredLayer; PredLayers::SIZE],
    pub norm: PredNorm,
    pub lm_heads: Slice<PredLmHeadWeight>,
    pub rope_low_all: HbmTensor<bf16, Chip, m![Seq16, OutputHalf, HalfHead]>,
    pub rope_high_all: HbmTensor<bf16, Chip, m![Seq16, OutputHalf, HalfHead]>,
    pub causal_masks_all: HbmTensor<bf16, Chip, m![MaskStep, Seq16]>,
    pub ranks: HbmTensor<i32, Chip, m![Codebook]>,
    pub gumbel_salts: HbmTensor<i32, Chip, m![Codebook]>,
    /// 4 KB zero `[Seq16, Head]` template used to zero-init DM-resident `k_dm_layers` / `v_dm_layers`
    /// so unpopulated future slots (`t > step`) never hold uninitialized DM bytes (such as NaN).
    pub zero_kv: HbmTensor<bf16, Chip, m![Seq16, Head]>,
}

impl<'a> Load<&'a Checkpoint> for FastPredictorPe4 {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            for unread in [
                "model.layers",
                "model.norm",
                "model.text_embedding",
                "model.codec_embedding",
                "codec_head",
                "text_projection",
            ] {
                cx.ignore(unread);
            }
            cx.config("talker_config", |cx| {
                cx.config("code_predictor_config", |cx| {
                    cx.field("", "code_predictor", |cx| load_predictor_inner(cx, from))
                })
            })
        })
    }
}

/// 1-cluster `small_to_mtp_projection` launch for pre-projecting `128`-row blocks of `codecs`.
#[derive(DeviceSend)]
pub struct ProjectTablePe4Launch<'a>(pub &'a SingleLinear1024Pe4<Text>);

impl<X> !Op<X> for ProjectTablePe4Launch<'_> {}

impl<'x, R: AxisName, E> Module<&'x HbmTensor<bf16, Chip, m![R, Text]>, E, &mut ()>
    for ProjectTablePe4Launch<'_>
{
    type Output = HbmTensor<bf16, Chip, m![R, PredHidden]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![R, Text]>,
    ) -> Self::Output {
        let out: HbmTensor<bf16, Chip, m![R, Half1024]> = self.0.run(device, input);
        // SAFETY: `Half1024 == PredHidden == 1024`.
        unsafe { out.reshape() }
    }
}

pub(super) fn load_layer(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    idx: usize,
) -> Result<FastPredLayer, LoadError> {
    let p = format!("model.layers.{idx}");
    macro_rules! lh {
        ($f:expr, $suf:expr, $ty:ty) => {
            cx.field($f, &format!("{p}.{}", $suf), |cx| {
                from.host::<bf16, $ty, $ty>(cx)
            })?
            .into_vec()
        };
    }
    let input_layernorm = cx.field("input_layernorm", &format!("{p}.input_layernorm"), |cx| {
        PredNorm::load(cx, from)
    })?;
    let q_vec = lh!(
        "q_proj",
        "self_attn.q_proj.weight",
        m![PredQueries, PredHidden]
    );
    let k_vec = lh!(
        "k_proj",
        "self_attn.k_proj.weight",
        m![PredKvWidth, PredHidden]
    );
    let v_vec = lh!(
        "v_proj",
        "self_attn.v_proj.weight",
        m![PredKvWidth, PredHidden]
    );
    let qkv_proj = PredDenseQkv::pack(cx, |out, inp| {
        let (b, d) = (out / Head::SIZE, out % Head::SIZE);
        let (kv_head, slot) = (b / 4, b % 4);
        if slot < 2 {
            q_vec[((kv_head * 2 + slot) * Head::SIZE + d) * PredHidden::SIZE + inp].to_f32()
        } else if slot == 2 {
            k_vec[(kv_head * Head::SIZE + d) * PredHidden::SIZE + inp].to_f32()
        } else {
            v_vec[(kv_head * Head::SIZE + d) * PredHidden::SIZE + inp].to_f32()
        }
    })?;
    let o_w = lh!(
        "o_proj",
        "self_attn.o_proj.weight",
        m![PredHidden, PredQueries]
    );
    let o_proj = PredDenseResidual::<PredQueries>::pack(cx, |out, inp| {
        o_w[out * PredQueries::SIZE + inp].to_f32()
    })?;
    let post_attention_layernorm = cx.field(
        "post_attention_layernorm",
        &format!("{p}.post_attention_layernorm"),
        |cx| PredNorm::load(cx, from),
    )?;
    let g_vec = lh!(
        "gate_proj",
        "mlp.gate_proj.weight",
        m![PredInter, PredHidden]
    );
    let u_vec = lh!("up_proj", "mlp.up_proj.weight", m![PredInter, PredHidden]);
    let gate_up_proj = PredDenseSwiGlu::pack(
        cx,
        |out, inp| g_vec[out * PredHidden::SIZE + inp].to_f32(),
        |out, inp| u_vec[out * PredHidden::SIZE + inp].to_f32(),
    )?;
    let d_vec = lh!(
        "down_proj",
        "mlp.down_proj.weight",
        m![PredHidden, PredInter]
    );
    let down_proj = PredDenseResidual::<PredInter>::pack(cx, |out, inp| {
        d_vec[out * PredInter::SIZE + inp].to_f32()
    })?;
    let q_norm_vec = lh!("q_norm_w", "self_attn.q_norm.weight", m![Head]);
    let k_norm_vec = lh!("k_norm_w", "self_attn.k_norm.weight", m![Head]);
    let mut qk_norm_vec = Vec::with_capacity(QkvHeads3::SIZE * Head::SIZE);
    qk_norm_vec.extend_from_slice(&q_norm_vec);
    qk_norm_vec.extend_from_slice(&q_norm_vec);
    qk_norm_vec.extend_from_slice(&k_norm_vec);

    Ok(FastPredLayer {
        input_layernorm,
        qkv_proj,
        qk_norm_w: hbm_load!(cx, bf16, m![QkvHeads3, Head], qk_norm_vec)?,
        o_proj,
        post_attention_layernorm,
        gate_up_proj,
        down_proj,
    })
}

pub(super) fn load_predictor_inner(
    cx: &mut Context<'_>,
    from: &Checkpoint,
) -> Result<FastPredictorPe4, LoadError> {
    cx.ignore("model.codec_embedding");
    let mtp_w = cx
        .field(
            "small_to_mtp_projection.weight",
            "small_to_mtp_projection.weight",
            |cx| from.host::<bf16, m![PredHidden, Text], m![PredHidden, Text]>(cx),
        )?
        .into_vec();
    let mtp_b = cx
        .field(
            "small_to_mtp_projection.bias",
            "small_to_mtp_projection.bias",
            |cx| from.host::<f32, m![PredHidden], m![PredHidden]>(cx),
        )?
        .into_vec();
    let small_to_mtp_projection = SingleLinear1024Pe4::<Text>::pack(
        cx,
        |out, inp| mtp_w[out * Text::SIZE + inp].to_f32(),
        |out| mtp_b[out],
    )?;

    let layers: [FastPredLayer; PredLayers::SIZE] = (0..PredLayers::SIZE)
        .map(|l| load_layer(cx, from, l))
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .unwrap_or_else(|_| unreachable!("5 predictor layers"));
    let norm = cx.field("norm", "model.norm", |cx| PredNorm::load(cx, from))?;

    let mut lm_heads = Vec::with_capacity(GROUPS);
    for g in 0..GROUPS {
        let name = format!("lm_head.{g}.weight");
        let w = cx
            .field(&name, &name, |cx| {
                from.host::<bf16, m![Codebook, PredHidden], m![Codebook, PredHidden]>(cx)
            })?
            .into_vec();
        lm_heads.push(PredDenseLmHead::pack(cx, |out, inp| {
            w[out * PredHidden::SIZE + inp].to_f32()
        })?);
    }

    let mut low_all = Vec::with_capacity(Seq16::SIZE * OutputHalf::SIZE * HalfHead::SIZE);
    let mut high_all = Vec::with_capacity(Seq16::SIZE * OutputHalf::SIZE * HalfHead::SIZE);
    for pos in 0..Seq16::SIZE {
        let mut cos_row = [bf16::from_f32(0.0); HalfHead::SIZE];
        let mut sin_row = [bf16::from_f32(0.0); HalfHead::SIZE];
        let mut neg_sin_row = [bf16::from_f32(0.0); HalfHead::SIZE];
        for i in 0..HalfHead::SIZE {
            let freq = ROPE_THETA.powf(-2.0 * (i as f64) / (Head::SIZE as f64));
            let angle = (pos as f64) * freq;
            let c = angle.cos() as f32;
            let s = angle.sin() as f32;
            cos_row[i] = bf16::from_f32(c);
            sin_row[i] = bf16::from_f32(s);
            neg_sin_row[i] = bf16::from_f32(-s);
        }
        // `low = [cos, sin]`, `high = [-sin, cos]` for single-pass SplitHalf RoPE.
        low_all.extend_from_slice(&cos_row);
        low_all.extend_from_slice(&sin_row);
        high_all.extend_from_slice(&neg_sin_row);
        high_all.extend_from_slice(&cos_row);
    }
    let rope_low_all = hbm_load!(cx, bf16, m![Seq16, OutputHalf, HalfHead], low_all)?;
    let rope_high_all = hbm_load!(cx, bf16, m![Seq16, OutputHalf, HalfHead], high_all)?;

    let mut masks_all = Vec::with_capacity(Seq16::SIZE * Seq16::SIZE);
    for pos in 0..Seq16::SIZE {
        for t in 0..Seq16::SIZE {
            masks_all.push(bf16::from_f32(if t <= pos { 0.0 } else { MASKED_ATTN }));
        }
    }
    let causal_masks_all = hbm_load!(cx, bf16, m![MaskStep, Seq16], masks_all)?;

    let ranks = hbm_load!(
        cx,
        i32,
        m![Codebook],
        (0..Codebook::SIZE)
            .map(|i| (Codebook::SIZE - 1 - i) as i32)
            .collect::<Vec<_>>(),
    )?;

    let mut salt_state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut salts_vec = Vec::with_capacity(Codebook::SIZE);
    for _ in 0..Codebook::SIZE {
        salt_state = salt_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = salt_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        salts_vec.push((z & 0xffff_ffff) as u32 as i32);
    }
    let gumbel_salts = hbm_load!(cx, i32, m![Codebook], salts_vec)?;
    let zero_kv = hbm_load!(
        cx,
        bf16,
        m![Seq16, Head],
        vec![bf16::from_f32(0.0); Seq16::SIZE * Head::SIZE]
    )?;

    Ok(FastPredictorPe4 {
        small_to_mtp_projection,
        layers,
        norm,
        lm_heads: Slice::from(lm_heads),
        rope_low_all,
        rope_high_all,
        causal_masks_all,
        ranks,
        gumbel_salts,
        zero_kv,
    })
}
