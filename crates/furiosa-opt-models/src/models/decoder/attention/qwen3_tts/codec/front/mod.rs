//! The speech decoder's front on the device: a launch's codes through `quantizer`, `pre_conv` and
//! `pre_transformer` into the latent rows [`super::Waveform`] decodes.
//!
//! - On 8-PE (`!cx.is_pe4()`), [`FrontBackend::Base`] loads PR #99's baseline weights using
//!   standard `Linear` / `Biased` / `Gather` ops.
//! - On 4-PE (`cx.is_pe4()`), [`FrontBackend::Pe4`] loads packed [`CausalConv`] weights and runs
//!   all 8 `pre_transformer` layers in one DM-resident launch with 256-slice SplitHalf RoPE and
//!   per-head sliding-window causal attention.

use furiosa_opt_std::prelude::*;

use super::{
    CausalConv, Frames, Frames32, Frames64, LEAD, Latent, Tap1, Tap3, floats, taps, zeros,
};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::linear::Linear;
use crate::ops::normalization::RmsNorm;
use crate::tensor::axis;
use crate::tensor::form::Weight;
use crate::tensor::parallel::Chip;

pub use base::{FrontBase, LayerBase};
pub use quantizer::{QuantizeLaunch32Pe4, QuantizeLaunch64Pe4, QuantizeLaunchPe4};
pub use transformer::{
    PreTransformer32Pe4, PreTransformer64PackedPe4, PreTransformerPackedPe4,
    PreTransformerPe4Launch,
};

pub mod base;
pub mod quantizer;
pub mod transformer;

axes![
    Code = 256,
    Entries = 32768,
    Picked = 4096,
    Quantized = 512,
    Narrow = 512,
    Attention = 1024,
    Keyed = 2048,
    Heads16 = 16,
    Head64 = 64,
    HalfHead32 = 32,
    TwoHalves = 2,
    Step2 = 2,
    Step4 = 4,
    Step8 = 8,
    KeyFrames = 128,
    KeyFrames64 = 64,
    KeyFrames32 = 32,
    Inner = 1024,
    GateUp2048 = 2048
];

/// The codebooks of a frame's codes, and the entries of each.
pub const GROUPS: usize = 16;
pub const ENTRIES: usize = 2048;

/// The transformer's heads, their width and its layers.
pub const HEADS: usize = 16;
pub const HEAD: usize = 64;
pub const LAYERS: usize = 8;

/// Frames a row attends: itself and the 71 before it.
pub const SLIDING: usize = 72;

/// A launch's picks: [`GROUPS`] codebook entries a frame, frame-major.
pub type Picks = axis::Rows<2048>;
pub type Picks64 = axis::Rows<1024>;
pub type Picks32 = axis::Rows<512>;

const MASKED: f32 = -30000.0;
const EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// `Qwen3TTSTokenizerV2DecoderRMSNorm` of the transformer's width.
pub type Norm = RmsNorm<Narrow, { EPSILON }, Chip, Weight<m![Narrow], Chip>>;

/// A launch's rows of every head's features.
pub type FrameHeads = HbmTensor<bf16, Chip, m![Frames, Attention]>;

// ---------------------------------------------------------------------------
// PR #99 8-PE baseline front-end weights

// ---------------------------------------------------------------------------

/// Packed 4-PE `pre_transformer` layer.
#[derive(DeviceSend)]
pub struct Layer {
    pub input_layernorm: Norm,
    pub q: CausalConv<Narrow, Attention, Tap1>,
    pub k: CausalConv<Narrow, Attention, Tap1>,
    pub v: CausalConv<Narrow, Attention, Tap1>,
    pub o_proj: CausalConv<Attention, Narrow, Tap1>,
    pub post_attention_layernorm: Norm,
    pub gate_up: CausalConv<Narrow, GateUp2048, Tap1>,
    pub down: CausalConv<Inner, Narrow, Tap1>,
}

/// Packed 4-PE `pre_transformer` weights and rotary/mask tables.
#[derive(DeviceSend)]
pub struct PreTransformerWeights {
    pub input_proj: CausalConv<Latent, Narrow, Tap1>,
    pub layers: [Layer; LAYERS],
    pub norm: Norm,
    pub output_proj: CausalConv<Narrow, Latent, Tap1>,
    pub rope_cos: HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub rope_sin: HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub rope_cos_32: HbmTensor<bf16, Chip, m![Frames32, HalfHead32]>,
    pub rope_sin_32: HbmTensor<bf16, Chip, m![Frames32, HalfHead32]>,
    pub rope_cos_64: HbmTensor<bf16, Chip, m![Frames64, HalfHead32]>,
    pub rope_sin_64: HbmTensor<bf16, Chip, m![Frames64, HalfHead32]>,
    pub rope_cos_2x64: HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub rope_sin_2x64: HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub rope_cos_4x32: HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub rope_sin_4x32: HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub rope_cos_2x32: HbmTensor<bf16, Chip, m![Frames64, HalfHead32]>,
    pub rope_sin_2x32: HbmTensor<bf16, Chip, m![Frames64, HalfHead32]>,
    pub mask: HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
    pub mask_32: HbmTensor<bf16, Chip, m![Frames32, KeyFrames32]>,
    pub mask_64: HbmTensor<bf16, Chip, m![Frames64, KeyFrames64]>,
    pub mask_2x64: HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
    pub mask_4x32: HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
    pub mask_2x32: HbmTensor<bf16, Chip, m![Frames64, KeyFrames64]>,
}

/// 4-PE fast front-end weights.
#[derive(DeviceSend)]
pub struct FrontPe4 {
    pub quantize: CausalConv<Picked, Quantized, Tap1>,
    pub pre_conv: CausalConv<Quantized, Latent, Tap3>,
    pub transformer: PreTransformerWeights,
}

/// Topology-dispatched front-end weights.
pub enum FrontBackend {
    Base(Box<FrontBase>),
    Pe4(Box<FrontPe4>),
}

/// The codebooks, `pre_conv` and the transformer, with the framed buffer a launch reads.
pub struct Front {
    pub codebooks: HbmTensor<bf16, Chip, m![Entries, Code]>,
    pub framed: HbmBuffer,
    pub backend: FrontBackend,
}

impl Front {
    pub(super) fn read(cx: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        let (code, quantized, latent, narrow) =
            (Code::SIZE, Quantized::SIZE, Latent::SIZE, Narrow::SIZE);
        let mut entries = Vec::with_capacity(Entries::SIZE * code);
        for group in 0..GROUPS {
            let at = match group {
                0 => "quantizer.rvq_first.vq.layers.0._codebook".to_string(),
                _ => format!("quantizer.rvq_rest.vq.layers.{}._codebook", group - 1),
            };
            let usage = floats(cx, from, &format!("{at}.cluster_usage"), &[ENTRIES])?;
            let sums = floats(cx, from, &format!("{at}.embedding_sum"), &[ENTRIES, code])?;
            entries.extend(
                (0..ENTRIES * code).map(|at| bf16::from_f32(sums[at] / usage[at / code].max(1e-5))),
            );
        }
        let codebooks =
            HbmTensor::load(cx, HostTensor::<bf16, m![Entries, Code]>::from_vec(entries))?;
        let first = floats(
            cx,
            from,
            "quantizer.rvq_first.output_proj.weight",
            &[quantized, code, 1],
        )?;
        let rest = floats(
            cx,
            from,
            "quantizer.rvq_rest.output_proj.weight",
            &[quantized, code, 1],
        )?;
        for ignored in [
            "quantizer.rvq_first.input_proj",
            "quantizer.rvq_rest.input_proj",
        ] {
            cx.ignore(ignored);
        }
        let q_coeff = |out: usize, input: usize| {
            let (group, c) = (input / code, input % code);
            let stored = if group == 0 { &first } else { &rest };
            stored[out * code + c]
        };
        let pc_w = floats(cx, from, "pre_conv.conv.weight", &[latent, quantized, 3])?;
        let pc_b = floats(cx, from, "pre_conv.conv.bias", &[latent])?;
        let at = "pre_transformer";
        let in_w = floats(
            cx,
            from,
            &format!("{at}.input_proj.weight"),
            &[narrow, latent],
        )?;
        let in_b = floats(cx, from, &format!("{at}.input_proj.bias"), &[narrow])?;
        let out_w = floats(
            cx,
            from,
            &format!("{at}.output_proj.weight"),
            &[latent, narrow],
        )?;
        let out_b = floats(cx, from, &format!("{at}.output_proj.bias"), &[latent])?;
        let framed = zeros::<axis::Rows<{ LEAD + 128 }>, Quantized>(cx)?;

        let backend = if cx.is_pe4() {
            let quantize =
                CausalConv::<Picked, Quantized, Tap1>::pack(cx, |o, _, i| q_coeff(o, i), |_| 0.0)?;
            let pre_conv = CausalConv::<Quantized, Latent, Tap3>::pack(
                cx,
                |out, tap, inp| pc_w[(out * quantized + inp) * 3 + tap],
                |out| pc_b[out],
            )?;
            let input_proj = CausalConv::<Latent, Narrow, Tap1>::pack(
                cx,
                |out, _, inp| in_w[out * latent + inp],
                |out| in_b[out],
            )?;
            let mut layers = Vec::with_capacity(LAYERS);
            for layer in 0..LAYERS {
                layers.push(Layer::read(cx, from, &format!("{at}.layers.{layer}"))?);
            }
            let norm = norm(cx, from, &format!("{at}.norm.weight"))?;
            let output_proj = CausalConv::<Narrow, Latent, Tap1>::pack(
                cx,
                |out, _, inp| out_w[out * narrow + inp],
                |out| out_b[out],
            )?;
            let (rope_cos, rope_sin) = load_rope::<Frames>(cx, Frames::SIZE)?;
            let (rope_cos_32, rope_sin_32) = load_rope::<Frames32>(cx, Frames32::SIZE)?;
            let (rope_cos_64, rope_sin_64) = load_rope::<Frames64>(cx, Frames64::SIZE)?;
            let (rope_cos_2x64, rope_sin_2x64) = load_rope::<Frames>(cx, 64)?;
            let (rope_cos_4x32, rope_sin_4x32) = load_rope::<Frames>(cx, 32)?;
            let (rope_cos_2x32, rope_sin_2x32) = load_rope::<Frames64>(cx, 32)?;
            let mask = load_mask::<Frames, KeyFrames>(cx, Frames::SIZE)?;
            let mask_32 = load_mask::<Frames32, KeyFrames32>(cx, Frames32::SIZE)?;
            let mask_64 = load_mask::<Frames64, KeyFrames64>(cx, Frames64::SIZE)?;
            let mask_2x64 = load_mask::<Frames, KeyFrames>(cx, 64)?;
            let mask_4x32 = load_mask::<Frames, KeyFrames>(cx, 32)?;
            let mask_2x32 = load_mask::<Frames64, KeyFrames64>(cx, 32)?;
            FrontBackend::Pe4(Box::new(FrontPe4 {
                quantize,
                pre_conv,
                transformer: PreTransformerWeights {
                    input_proj,
                    layers: layers.try_into().unwrap_or_else(|_| unreachable!()),
                    norm,
                    output_proj,
                    rope_cos,
                    rope_sin,
                    rope_cos_32,
                    rope_sin_32,
                    rope_cos_64,
                    rope_sin_64,
                    rope_cos_2x64,
                    rope_sin_2x64,
                    rope_cos_4x32,
                    rope_sin_4x32,
                    rope_cos_2x32,
                    rope_sin_2x32,
                    mask,
                    mask_32,
                    mask_64,
                    mask_2x64,
                    mask_4x32,
                    mask_2x32,
                },
            }))
        } else {
            let quantize = linear::<Picked, Quantized>(cx, q_coeff)?;
            let pre_conv = taps::<3, Quantized, Latent>(
                cx,
                |tap, out, inp| Some(pc_w[(out * quantized + inp) * 3 + tap]),
                |out| Some(pc_b[out]),
            )?;
            let [input_proj] = taps::<1, Latent, Narrow>(
                cx,
                |_, out, inp| Some(in_w[out * latent + inp]),
                |out| Some(in_b[out]),
            )?;
            let mut layers = Vec::with_capacity(LAYERS);
            for layer in 0..LAYERS {
                layers.push(LayerBase::read(cx, from, &format!("{at}.layers.{layer}"))?);
            }
            let norm = norm(cx, from, &format!("{at}.norm.weight"))?;
            let [output_proj] = taps::<1, Narrow, Latent>(
                cx,
                |_, out, inp| Some(out_w[out * narrow + inp]),
                |out| Some(out_b[out]),
            )?;
            let angle = |idx: usize| {
                let (frame, feature) = (idx / Attention::SIZE, idx % Attention::SIZE);
                let pair = feature % HEAD % (HEAD / 2);
                frame as f64 * 10000f64.powf(-2.0 * pair as f64 / HEAD as f64)
            };
            let table = |turn: fn(f64) -> f64| {
                HostTensor::<bf16, m![Frames, Attention]>::from_vec(
                    (0..Frames::SIZE * Attention::SIZE)
                        .map(|idx| bf16::from_f32(turn(angle(idx)) as f32))
                        .collect::<Vec<_>>(),
                )
            };
            let rotation = [
                HbmTensor::load(cx, table(f64::cos))?,
                HbmTensor::load(cx, table(f64::sin))?,
            ];
            let one = |same: bool| bf16::from_f32(if same { 1.0 } else { 0.0 });
            let keyed = Keyed::SIZE / HEADS;
            let mut keys = Vec::with_capacity(HEADS);
            for head in 0..HEADS {
                let mask = (0..Frames::SIZE * Attention::SIZE)
                    .map(|idx| one(idx % Attention::SIZE / HEAD == head))
                    .collect::<Vec<_>>();
                keys.push(HbmTensor::load(
                    cx,
                    HostTensor::<bf16, m![Frames, Attention]>::from_vec(mask),
                )?);
            }
            let values = HbmTensor::load(
                cx,
                HostTensor::<bf16, m![Attention, Keyed]>::from_vec(
                    (0..Attention::SIZE * Keyed::SIZE)
                        .map(|idx| one(idx / Keyed::SIZE / HEAD == idx % Keyed::SIZE / keyed))
                        .collect::<Vec<_>>(),
                ),
            )?;
            let masses =
                linear::<Keyed, Attention>(cx, |out, inp| f32::from(out / HEAD == inp / keyed))?;
            let window = HbmTensor::load(
                cx,
                HostTensor::<bf16, m![Frames, Keyed]>::from_vec(
                    (0..Frames::SIZE * Keyed::SIZE)
                        .map(|idx| {
                            let (row, key) = (idx / Keyed::SIZE, idx % Keyed::SIZE % keyed);
                            let seen = key <= row && row - key < SLIDING;
                            bf16::from_f32(if seen { 0.0 } else { MASKED })
                        })
                        .collect::<Vec<_>>(),
                ),
            )?;
            FrontBackend::Base(Box::new(FrontBase {
                quantize,
                pre_conv,
                input_proj,
                layers: layers.try_into().unwrap_or_else(|_| unreachable!()),
                norm,
                output_proj,
                rotation,
                keys: keys.try_into().unwrap_or_else(|_| unreachable!()),
                values,
                masses,
                window,
                repeated: [zeros::<Keyed, Attention>(cx)?, zeros::<Keyed, Narrow>(cx)?],
            }))
        };

        Ok(Self {
            codebooks,
            framed,
            backend,
        })
    }
}

impl Layer {
    fn read(cx: &mut Context<'_>, from: &Checkpoint, at: &str) -> Result<Self, LoadError> {
        let (narrow, attention, inner) = (Narrow::SIZE, Attention::SIZE, Inner::SIZE);
        let input_layernorm = norm(cx, from, &format!("{at}.input_layernorm.weight"))?;
        let q_w = floats(
            cx,
            from,
            &format!("{at}.self_attn.q_proj.weight"),
            &[attention, narrow],
        )?;
        let q_scale = 1.0 / (HEAD as f32).sqrt();
        let q = CausalConv::<Narrow, Attention, Tap1>::pack(
            cx,
            |o, _, i| q_scale * q_w[o * narrow + i],
            |_| 0.0,
        )?;
        let k_w = floats(
            cx,
            from,
            &format!("{at}.self_attn.k_proj.weight"),
            &[attention, narrow],
        )?;
        let k = CausalConv::<Narrow, Attention, Tap1>::pack(
            cx,
            |o, _, i| k_w[o * narrow + i],
            |_| 0.0,
        )?;
        let v_w = floats(
            cx,
            from,
            &format!("{at}.self_attn.v_proj.weight"),
            &[attention, narrow],
        )?;
        let v = CausalConv::<Narrow, Attention, Tap1>::pack(
            cx,
            |o, _, i| v_w[o * narrow + i],
            |_| 0.0,
        )?;
        let o_scale = floats(
            cx,
            from,
            &format!("{at}.self_attn_layer_scale.scale"),
            &[narrow],
        )?;
        let o_w = floats(
            cx,
            from,
            &format!("{at}.self_attn.o_proj.weight"),
            &[narrow, attention],
        )?;
        let o_proj = CausalConv::<Attention, Narrow, Tap1>::pack(
            cx,
            |o, _, i| o_scale[o] * o_w[o * attention + i],
            |_| 0.0,
        )?;
        let post_attention_layernorm =
            norm(cx, from, &format!("{at}.post_attention_layernorm.weight"))?;
        let g_w = floats(
            cx,
            from,
            &format!("{at}.mlp.gate_proj.weight"),
            &[inner, narrow],
        )?;
        let u_w = floats(
            cx,
            from,
            &format!("{at}.mlp.up_proj.weight"),
            &[inner, narrow],
        )?;
        let gate_up = CausalConv::<Narrow, GateUp2048, Tap1>::pack(
            cx,
            |out, _, inp| {
                let (blk, within) = (out / 256, out % 256);
                if within < 128 {
                    g_w[(blk * 128 + within) * narrow + inp]
                } else {
                    u_w[(blk * 128 + (within - 128)) * narrow + inp]
                }
            },
            |_| 0.0,
        )?;
        let d_scale = floats(cx, from, &format!("{at}.mlp_layer_scale.scale"), &[narrow])?;
        let d_w = floats(
            cx,
            from,
            &format!("{at}.mlp.down_proj.weight"),
            &[narrow, inner],
        )?;
        let down = CausalConv::<Inner, Narrow, Tap1>::pack(
            cx,
            |o, _, i| d_scale[o] * d_w[o * inner + i],
            |_| 0.0,
        )?;
        Ok(Self {
            input_layernorm,
            q,
            k,
            v,
            o_proj,
            post_attention_layernorm,
            gate_up,
            down,
        })
    }
}

// ---------------------------------------------------------------------------
// 4-PE single-cluster device kernels

fn load_rope<F: AxisName>(
    cx: &mut Context<'_>,
    period: usize,
) -> Result<
    (
        HbmTensor<bf16, Chip, m![F, HalfHead32]>,
        HbmTensor<bf16, Chip, m![F, HalfHead32]>,
    ),
    LoadError,
> {
    let mut cos = Vec::with_capacity(F::SIZE * HalfHead32::SIZE);
    let mut sin = Vec::with_capacity(F::SIZE * HalfHead32::SIZE);
    for frame in 0..F::SIZE {
        let local = frame % period;
        for pair in 0..HalfHead32::SIZE {
            let angle = local as f64 * 10000f64.powf(-2.0 * pair as f64 / HEAD as f64);
            cos.push(bf16::from_f32(angle.cos() as f32));
            sin.push(bf16::from_f32(angle.sin() as f32));
        }
    }
    Ok((
        HbmTensor::load(cx, HostTensor::<bf16, m![F, HalfHead32]>::from_vec(cos))?,
        HbmTensor::load(cx, HostTensor::<bf16, m![F, HalfHead32]>::from_vec(sin))?,
    ))
}

fn load_mask<F: AxisName, K: AxisName>(
    cx: &mut Context<'_>,
    slot: usize,
) -> Result<HbmTensor<bf16, Chip, m![F, K]>, LoadError> {
    let values = (0..F::SIZE * K::SIZE)
        .map(|at| {
            let (row, key) = (at / K::SIZE, at % K::SIZE);
            let same_slot = (row / slot) == (key / slot);
            let seen = same_slot && key <= row && row - key < SLIDING;
            bf16::from_f32(if seen { 0.0 } else { MASKED })
        })
        .collect::<Vec<_>>();
    HbmTensor::load(cx, HostTensor::<bf16, m![F, K]>::from_vec(values))
}

fn norm(cx: &mut Context<'_>, from: &Checkpoint, path: &str) -> Result<Norm, LoadError> {
    let weight = floats(cx, from, path, &[Narrow::SIZE])?;
    let weight = HostTensor::<bf16, m![Narrow]>::from_vec(
        weight.into_iter().map(bf16::from_f32).collect::<Vec<_>>(),
    );
    Ok(RmsNorm::new(Weight::new(HbmTensor::load(cx, weight)?)))
}

fn linear<In: AxisName, Out: AxisName>(
    cx: &mut Context<'_>,
    weight: impl Fn(usize, usize) -> f32,
) -> Result<Linear<In, Out, Chip>, LoadError> {
    let values: Vec<bf16> = (0..Out::SIZE * In::SIZE)
        .map(|at| bf16::from_f32(weight(at / In::SIZE, at % In::SIZE)))
        .collect();
    let tensor = HbmTensor::load(cx, HostTensor::<bf16, m![Out, In]>::from_vec(values))?;
    Ok(Linear::new(Weight::new(tensor)))
}
