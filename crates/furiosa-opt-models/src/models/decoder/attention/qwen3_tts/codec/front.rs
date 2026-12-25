//! The speech decoder's front on the device: a launch's codes through `quantizer`, `pre_conv` and
//! `pre_transformer` into the latent rows [`super::Waveform`] decodes.
//!
//! - A frame's sixteen codes pick one entry of each codebook. Every codebook's entries lie in one
//!   table, so one gather by the byte offsets the host plans picks a frame's sixteen entries as one
//!   row, and one projection, the codebooks' `output_proj` side by side, sums them.
//! - `pre_conv` is three tap projections of a framed buffer, as the waveform's convolutions are.
//! - All 8 `pre_transformer` layers run as ONE DM-resident [`PreTransformer`] launch over
//!   `Live<Spread<Narrow, Frames>, Frames>`: Q/K/V write zero-stride block-major `Projected`
//!   buffers, [`HeadRope16`] applies SplitHalf RoPE directly in DM across all 256 slices (no
//!   redundant rotated-weight projections or HBM pointwise ops), [`SlidingAttention`] attends the
//!   72-frame sliding window with contiguous DM output transpose, and O/MLP/residual stay in DM.

use furiosa_opt_std::prelude::*;

use super::{
    Biased, CausalConv, CausalDense1, CausalDense1Residual, CausalDense1SwiGlu, Frames, Frames32,
    Frames64, LEAD, Latent, Tap1, Tap3, Tile32, Tile64, floats, taps, zeros,
};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::linear::Linear;
use crate::ops::normalization::RmsNorm;
use crate::tensor::axis;
use crate::tensor::form::Weight;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

axes![
    Code = 256,
    Entries = 32768,
    Picked = 4096,
    Quantized = 512,
    Narrow = 512,
    Attention = 1024,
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

/// The additive mask of a score outside its row's window, whose exponential is zero.
const MASKED: f32 = -30000.0;

/// The transformer's `rms_norm_eps`.
const EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// `Qwen3TTSTokenizerV2DecoderRMSNorm` of the transformer's width.
pub type Norm = RmsNorm<Narrow, { EPSILON }, Chip, Weight<m![Narrow], Chip>>;

/// `Qwen3TTSTokenizerV2DecoderTransformerLayer`: pre-norm attention over the sliding window, then
/// a pre-norm SiLU-gated feed-forward, each scaled and added to its input.
#[derive(DeviceSend)]
pub struct Layer {
    pub input_layernorm: Norm,
    /// `q_proj` scaled by `1 / sqrt(64)`.
    pub q: CausalConv<Narrow, Attention, Tap1>,
    /// `k_proj`.
    pub k: CausalConv<Narrow, Attention, Tap1>,
    /// `v_proj`.
    pub v: CausalConv<Narrow, Attention, Tap1>,
    /// Times `self_attn_layer_scale`.
    pub o_proj: CausalConv<Attention, Narrow, Tap1>,
    pub post_attention_layernorm: Norm,
    /// Fused `[gate(128), up(128)]` blocks for DM-resident SwiGLU (`512 -> 2048`).
    pub gate_up: CausalConv<Narrow, GateUp2048, Tap1>,
    /// Times `mlp_layer_scale`.
    pub down: CausalConv<Inner, Narrow, Tap1>,
}

/// `pre_transformer` weights and rotary/mask tables passed directly to device launches.
#[derive(DeviceSend)]
pub struct PreTransformerWeights {
    pub input_proj: CausalConv<Latent, Narrow, Tap1>,
    pub layers: [Layer; LAYERS],
    pub norm: Norm,
    pub output_proj: CausalConv<Narrow, Latent, Tap1>,
    /// Cosine and sine of each frame's rotary angles (`[Frames, HalfHead32]`).
    pub rope_cos: HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub rope_sin: HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    /// Rotary angles for 32-frame solo chunks (`[Frames32, HalfHead32]`).
    pub rope_cos_32: HbmTensor<bf16, Chip, m![Frames32, HalfHead32]>,
    pub rope_sin_32: HbmTensor<bf16, Chip, m![Frames32, HalfHead32]>,
    /// Rotary angles for 64-frame solo chunks (`[Frames64, HalfHead32]`).
    pub rope_cos_64: HbmTensor<bf16, Chip, m![Frames64, HalfHead32]>,
    pub rope_sin_64: HbmTensor<bf16, Chip, m![Frames64, HalfHead32]>,
    /// Rotary angles for two independent 64-frame clips packed into `[0..64)` and `[64..128)`.
    pub rope_cos_2x64: HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub rope_sin_2x64: HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    /// Rotary angles for four independent 32-frame clips packed into `[0..32)`, `[32..64)`, `[64..96)`, `[96..128)`.
    pub rope_cos_4x32: HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub rope_sin_4x32: HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    /// Rotary angles for two independent 32-frame clips packed into `[0..32)` and `[32..64)`.
    pub rope_cos_2x32: HbmTensor<bf16, Chip, m![Frames64, HalfHead32]>,
    pub rope_sin_2x32: HbmTensor<bf16, Chip, m![Frames64, HalfHead32]>,
    /// Zero where query `row` sees `key` (`key <= row && row - key < SLIDING`), [`MASKED`] else.
    pub mask: HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
    /// Causal attention mask for 32-frame solo chunks (`32 < SLIDING`, full causal triangle).
    pub mask_32: HbmTensor<bf16, Chip, m![Frames32, KeyFrames32]>,
    /// Causal attention mask for 64-frame solo chunks (`64 < SLIDING`, full causal triangle).
    pub mask_64: HbmTensor<bf16, Chip, m![Frames64, KeyFrames64]>,
    /// Block-diagonal causal sliding mask isolating two packed 64-frame clips (`[0..64)`, `[64..128)`).
    pub mask_2x64: HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
    /// Block-diagonal causal mask isolating four packed 32-frame clips.
    pub mask_4x32: HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
    /// Block-diagonal causal mask isolating two packed 32-frame clips in 64 frames.
    pub mask_2x32: HbmTensor<bf16, Chip, m![Frames64, KeyFrames64]>,
}

/// The codebooks, `pre_conv` and the transformer, with the constants and buffers a launch reads.
pub struct Front {
    /// Each codebook's entries, `embedding_sum / cluster_usage`, codebook-major.
    pub codebooks: HbmTensor<bf16, Chip, m![Entries, Code]>,
    /// The first codebook's `output_proj`, then the others', each of a frame's entries.
    pub quantize: Linear<Picked, Quantized, Chip>,
    /// Packed 4-PE `quantize` projection (populated only when loading for 4-PE).
    pub quantize_pe4: Option<CausalConv<Picked, Quantized, Tap1>>,
    pub pre_conv: [Biased<Quantized, Latent>; 3],
    /// Packed 4-PE 3-tap `pre_conv` (populated only when loading for 4-PE).
    pub pre_conv_pe4: Option<CausalConv<Quantized, Latent, Tap3>>,
    pub transformer: PreTransformerWeights,
    /// `pre_conv`'s framed input.
    pub framed: HbmBuffer,
}

/// A launch's rows of every head's features.
pub type FrameHeads = HbmTensor<bf16, Chip, m![Frames, Attention]>;

impl Front {
    /// `quantizer`, `pre_conv` and `pre_transformer` at the current name; the quantizer's
    /// `input_proj`, which only encoding reads, ignored.
    pub(super) fn read(cx: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        let (code, quantized) = (Code::SIZE, Quantized::SIZE);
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
        let quantize = linear::<Picked, Quantized>(cx, |out, input| {
            let (group, input) = (input / code, input % code);
            let stored = if group == 0 { &first } else { &rest };
            stored[out * code + input]
        })?;
        let quantize_pe4 = if cx.is_pe4() {
            Some(CausalConv::<Picked, Quantized, Tap1>::pack(
                cx,
                |out, _, input| {
                    let (group, input) = (input / code, input % code);
                    let stored = if group == 0 { &first } else { &rest };
                    stored[out * code + input]
                },
                |_| 0.0,
            )?)
        } else {
            None
        };
        let latent = Latent::SIZE;
        let weight = floats(cx, from, "pre_conv.conv.weight", &[latent, quantized, 3])?;
        let bias = floats(cx, from, "pre_conv.conv.bias", &[latent])?;
        let pre_conv = taps::<3, Quantized, Latent>(
            cx,
            |tap, out, input| Some(weight[(out * quantized + input) * 3 + tap]),
            |out| Some(bias[out]),
        )?;
        let pre_conv_pe4 = if cx.is_pe4() {
            Some(CausalConv::<Quantized, Latent, Tap3>::pack(
                cx,
                |out, tap, input| weight[(out * quantized + input) * 3 + tap],
                |out| bias[out],
            )?)
        } else {
            None
        };
        let narrow = Narrow::SIZE;
        let at = "pre_transformer";
        let weight = floats(
            cx,
            from,
            &format!("{at}.input_proj.weight"),
            &[narrow, latent],
        )?;
        let bias = floats(cx, from, &format!("{at}.input_proj.bias"), &[narrow])?;
        let input_proj = CausalConv::<Latent, Narrow, Tap1>::pack(
            cx,
            |out, _, input| weight[out * latent + input],
            |out| bias[out],
        )?;
        let mut layers = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            layers.push(Layer::read(cx, from, &format!("{at}.layers.{layer}"))?);
        }
        let norm = norm(cx, from, &format!("{at}.norm.weight"))?;
        let weight = floats(
            cx,
            from,
            &format!("{at}.output_proj.weight"),
            &[latent, narrow],
        )?;
        let bias = floats(cx, from, &format!("{at}.output_proj.bias"), &[latent])?;
        let output_proj = CausalConv::<Narrow, Latent, Tap1>::pack(
            cx,
            |out, _, input| weight[out * narrow + input],
            |out| bias[out],
        )?;
        // Feature `(frame, pair)` turns at `10000^(-2 pair / 64)` radians per frame.
        let mut cos_vals = Vec::with_capacity(Frames::SIZE * HalfHead32::SIZE);
        let mut sin_vals = Vec::with_capacity(Frames::SIZE * HalfHead32::SIZE);
        for frame in 0..Frames::SIZE {
            for pair in 0..HalfHead32::SIZE {
                let angle = frame as f64 * 10000f64.powf(-2.0 * pair as f64 / HEAD as f64);
                cos_vals.push(bf16::from_f32(angle.cos() as f32));
                sin_vals.push(bf16::from_f32(angle.sin() as f32));
            }
        }
        let cos_32 = cos_vals[..Frames32::SIZE * HalfHead32::SIZE].to_vec();
        let sin_32 = sin_vals[..Frames32::SIZE * HalfHead32::SIZE].to_vec();
        let cos_64 = cos_vals[..Frames64::SIZE * HalfHead32::SIZE].to_vec();
        let sin_64 = sin_vals[..Frames64::SIZE * HalfHead32::SIZE].to_vec();
        let rope_cos = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames, HalfHead32]>::from_vec(cos_vals),
        )?;
        let rope_sin = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames, HalfHead32]>::from_vec(sin_vals),
        )?;
        let rope_cos_32 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames32, HalfHead32]>::from_vec(cos_32),
        )?;
        let rope_sin_32 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames32, HalfHead32]>::from_vec(sin_32),
        )?;
        let rope_cos_64 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames64, HalfHead32]>::from_vec(cos_64),
        )?;
        let rope_sin_64 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames64, HalfHead32]>::from_vec(sin_64),
        )?;
        let mut cos_2x64 = Vec::with_capacity(Frames::SIZE * HalfHead32::SIZE);
        let mut sin_2x64 = Vec::with_capacity(Frames::SIZE * HalfHead32::SIZE);
        for frame in 0..Frames::SIZE {
            let local = frame % 64;
            for pair in 0..HalfHead32::SIZE {
                let angle = local as f64 * 10000f64.powf(-2.0 * pair as f64 / HEAD as f64);
                cos_2x64.push(bf16::from_f32(angle.cos() as f32));
                sin_2x64.push(bf16::from_f32(angle.sin() as f32));
            }
        }
        let rope_cos_2x64 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames, HalfHead32]>::from_vec(cos_2x64),
        )?;
        let rope_sin_2x64 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames, HalfHead32]>::from_vec(sin_2x64),
        )?;
        let mut cos_4x32 = Vec::with_capacity(Frames::SIZE * HalfHead32::SIZE);
        let mut sin_4x32 = Vec::with_capacity(Frames::SIZE * HalfHead32::SIZE);
        for frame in 0..Frames::SIZE {
            let local = frame % 32;
            for pair in 0..HalfHead32::SIZE {
                let angle = local as f64 * 10000f64.powf(-2.0 * pair as f64 / HEAD as f64);
                cos_4x32.push(bf16::from_f32(angle.cos() as f32));
                sin_4x32.push(bf16::from_f32(angle.sin() as f32));
            }
        }
        let cos_2x32 = cos_4x32[..Frames64::SIZE * HalfHead32::SIZE].to_vec();
        let sin_2x32 = sin_4x32[..Frames64::SIZE * HalfHead32::SIZE].to_vec();
        let rope_cos_4x32 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames, HalfHead32]>::from_vec(cos_4x32),
        )?;
        let rope_sin_4x32 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames, HalfHead32]>::from_vec(sin_4x32),
        )?;
        let rope_cos_2x32 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames64, HalfHead32]>::from_vec(cos_2x32),
        )?;
        let rope_sin_2x32 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames64, HalfHead32]>::from_vec(sin_2x32),
        )?;
        let mask = (0..Frames::SIZE * KeyFrames::SIZE)
            .map(|at| {
                let (row, key) = (at / KeyFrames::SIZE, at % KeyFrames::SIZE);
                let seen = key <= row && row - key < SLIDING;
                bf16::from_f32(if seen { 0.0 } else { MASKED })
            })
            .collect::<Vec<_>>();
        let mask = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames, KeyFrames]>::from_vec(mask),
        )?;
        let mask_32 = (0..Frames32::SIZE * KeyFrames32::SIZE)
            .map(|at| {
                let (row, key) = (at / KeyFrames32::SIZE, at % KeyFrames32::SIZE);
                let seen = key <= row;
                bf16::from_f32(if seen { 0.0 } else { MASKED })
            })
            .collect::<Vec<_>>();
        let mask_32 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames32, KeyFrames32]>::from_vec(mask_32),
        )?;
        let mask_64 = (0..Frames64::SIZE * KeyFrames64::SIZE)
            .map(|at| {
                let (row, key) = (at / KeyFrames64::SIZE, at % KeyFrames64::SIZE);
                let seen = key <= row;
                bf16::from_f32(if seen { 0.0 } else { MASKED })
            })
            .collect::<Vec<_>>();
        let mask_64 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames64, KeyFrames64]>::from_vec(mask_64),
        )?;
        let mask_2x64 = (0..Frames::SIZE * KeyFrames::SIZE)
            .map(|at| {
                let (row, key) = (at / KeyFrames::SIZE, at % KeyFrames::SIZE);
                let seen = (key / 64 == row / 64) && key <= row && row - key < SLIDING;
                bf16::from_f32(if seen { 0.0 } else { MASKED })
            })
            .collect::<Vec<_>>();
        let mask_2x64 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames, KeyFrames]>::from_vec(mask_2x64),
        )?;
        let mask_4x32 = (0..Frames::SIZE * KeyFrames::SIZE)
            .map(|at| {
                let (row, key) = (at / KeyFrames::SIZE, at % KeyFrames::SIZE);
                let seen = (key / 32 == row / 32) && key <= row;
                bf16::from_f32(if seen { 0.0 } else { MASKED })
            })
            .collect::<Vec<_>>();
        let mask_4x32 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames, KeyFrames]>::from_vec(mask_4x32),
        )?;
        let mask_2x32 = (0..Frames64::SIZE * KeyFrames64::SIZE)
            .map(|at| {
                let (row, key) = (at / KeyFrames64::SIZE, at % KeyFrames64::SIZE);
                let seen = (key / 32 == row / 32) && key <= row;
                bf16::from_f32(if seen { 0.0 } else { MASKED })
            })
            .collect::<Vec<_>>();
        let mask_2x32 = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Frames64, KeyFrames64]>::from_vec(mask_2x32),
        )?;
        Ok(Self {
            codebooks,
            quantize,
            quantize_pe4,
            pre_conv,
            pre_conv_pe4,
            transformer: PreTransformerWeights {
                input_proj,
                layers: layers
                    .try_into()
                    .unwrap_or_else(|_| unreachable!("a layer an index")),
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
            framed: zeros::<axis::Rows<{ LEAD + 128 }>, Quantized>(cx)?,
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
            |out, _, input| q_scale * q_w[out * narrow + input],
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
            |out, _, input| k_w[out * narrow + input],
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
            |out, _, input| v_w[out * narrow + input],
            |_| 0.0,
        )?;
        let scale = floats(
            cx,
            from,
            &format!("{at}.self_attn_layer_scale.scale"),
            &[narrow],
        )?;
        let weight = floats(
            cx,
            from,
            &format!("{at}.self_attn.o_proj.weight"),
            &[narrow, attention],
        )?;
        let o_proj = CausalConv::<Attention, Narrow, Tap1>::pack(
            cx,
            |out, _, input| scale[out] * weight[out * attention + input],
            |_| 0.0,
        )?;
        let post_attention_layernorm =
            norm(cx, from, &format!("{at}.post_attention_layernorm.weight"))?;
        let gate_w = floats(
            cx,
            from,
            &format!("{at}.mlp.gate_proj.weight"),
            &[inner, narrow],
        )?;
        let up_w = floats(
            cx,
            from,
            &format!("{at}.mlp.up_proj.weight"),
            &[inner, narrow],
        )?;
        // Pack `[gate(128), up(128)]` inside each `OutBlock<Narrow, GateUp2048> = 256` output block.
        let gate_up = CausalConv::<Narrow, GateUp2048, Tap1>::pack(
            cx,
            |out, _, input| {
                let (blk, within) = (out / 256, out % 256);
                if within < 128 {
                    gate_w[(blk * 128 + within) * narrow + input]
                } else {
                    up_w[(blk * 128 + (within - 128)) * narrow + input]
                }
            },
            |_| 0.0,
        )?;
        let scale = floats(cx, from, &format!("{at}.mlp_layer_scale.scale"), &[narrow])?;
        let weight = floats(
            cx,
            from,
            &format!("{at}.mlp.down_proj.weight"),
            &[narrow, inner],
        )?;
        let down = CausalConv::<Inner, Narrow, Tap1>::pack(
            cx,
            |out, _, input| scale[out] * weight[out * inner + input],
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

/// The norm whose weight is at `path`.
fn norm(cx: &mut Context<'_>, from: &Checkpoint, path: &str) -> Result<Norm, LoadError> {
    let weight = floats(cx, from, path, &[Narrow::SIZE])?;
    let weight = HostTensor::<bf16, m![Narrow]>::from_vec(
        weight
            .iter()
            .map(|&value| bf16::from_f32(value))
            .collect::<Vec<_>>(),
    );
    Ok(RmsNorm::new(Weight::new(HbmTensor::load(cx, weight)?)))
}

/// The projection of `In` into `Out` whose coefficient of output `out` and input `in` is
/// `weight(out, in)`.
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

type RopeCluster = m![Heads16 / 8];
type RopeSlices = m![[Heads16 % 8, Frames / 4] # 256];

/// Fused SplitHalf RoPE over 16 heads x 64 dims x 128 frames directly in DM across all 256 slices.
#[derive(Default, Clone, Copy, DeviceSend)]
struct HeadRope16;

impl<'x>
    Op<(
        &'x HbmTensor<bf16, Chip, m![Frames, Heads16, Head64]>,
        &'x HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
        &'x HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    )> for HeadRope16
{
    type Output = HbmTensor<bf16, Chip, m![Frames, Heads16, Head64]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, cos, sin): (
            &'x HbmTensor<bf16, Chip, m![Frames, Heads16, Head64]>,
            &'x HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
            &'x HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
        ),
    ) -> Self::Output {
        let x_dm: DmTensor<bf16, Chip, RopeCluster, RopeSlices, m![Frames % 4, Head64]> =
            x.to_dm(&mut device.tdma);
        // SAFETY: `Head64 == TwoHalves * HalfHead32` (64 == 2 * 32).
        let x_halves: DmTensor<
            bf16,
            Chip,
            RopeCluster,
            RopeSlices,
            m![Frames % 4, TwoHalves, HalfHead32],
        > = unsafe { x_dm.reshape() };

        let cos_dm: DmTensor<bf16, Chip, RopeCluster, RopeSlices, m![Frames % 4, HalfHead32]> =
            cos.to_dm(&mut device.tdma);
        let cos_vrf: VrfTensor<f32, Chip, RopeCluster, RopeSlices, m![Frames % 4, HalfHead32]> =
            device
                .sub
                .begin(cos_dm.view())
                .fetch::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .to_vrf();

        let sin_dm: DmTensor<bf16, Chip, RopeCluster, RopeSlices, m![Frames % 4, HalfHead32]> =
            sin.to_dm(&mut device.tdma);
        let sin_vrf: VrfTensor<f32, Chip, RopeCluster, RopeSlices, m![Frames % 4, HalfHead32]> =
            device
                .sub
                .begin(sin_dm.view())
                .fetch::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .to_vrf();

        let hi_sin_dm: DmTensor<f32, Chip, RopeCluster, RopeSlices, m![Frames % 4, HalfHead32]> =
            device
                .main
                .begin(
                    x_halves
                        .view()
                        .tile::<m![TwoHalves], 1, m![Frames % 4, TwoHalves = 1 # 2, HalfHead32]>(1),
                )
                .fetch::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Frames % 4, HalfHead32 / 4], m![HalfHead32 % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sin_vrf)
                .vector_widen_concat::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .vector_final()
                .commit_trim::<m![HalfHead32 % 8]>()
                .commit();
        let hi_sin_vrf: VrfTensor<f32, Chip, RopeCluster, RopeSlices, m![Frames % 4, HalfHead32]> =
            device
                .sub
                .begin(hi_sin_dm.view())
                .fetch::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .collect::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .to_vrf();

        let lo_sin_dm: DmTensor<f32, Chip, RopeCluster, RopeSlices, m![Frames % 4, HalfHead32]> =
            device
                .main
                .begin(
                    x_halves
                        .view()
                        .tile::<m![TwoHalves], 1, m![Frames % 4, TwoHalves = 1 # 2, HalfHead32]>(0),
                )
                .fetch::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Frames % 4, HalfHead32 / 4], m![HalfHead32 % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sin_vrf)
                .vector_widen_concat::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .vector_final()
                .commit_trim::<m![HalfHead32 % 8]>()
                .commit();
        let lo_sin_vrf: VrfTensor<f32, Chip, RopeCluster, RopeSlices, m![Frames % 4, HalfHead32]> =
            device
                .sub
                .begin(lo_sin_dm.view())
                .fetch::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .collect::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
                .to_vrf();

        let mut out_dm: DmTensor<
            bf16,
            Chip,
            RopeCluster,
            RopeSlices,
            m![Frames % 4, TwoHalves, HalfHead32],
        > = DmTensor::new();

        // out_lo = lo * cos - hi * sin
        device
            .main
            .begin(
                x_halves
                    .view()
                    .tile::<m![TwoHalves], 1, m![Frames % 4, TwoHalves = 1 # 2, HalfHead32]>(0),
            )
            .fetch::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Frames % 4, HalfHead32 / 4], m![HalfHead32 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &cos_vrf)
            .vector_fp_binary(FpBinaryOp::SubF, &hi_sin_vrf)
            .vector_widen_concat::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_final()
            .cast::<bf16, m![HalfHead32 % 8 # 16]>()
            .commit_trim::<m![HalfHead32 % 8]>()
            .commit_view(
                out_dm
                    .view_mut()
                    .tile::<m![TwoHalves], 1, m![Frames % 4, TwoHalves = 1 #{!} 2, HalfHead32]>(0),
            );

        // out_hi = hi * cos + lo * sin
        device
            .main
            .begin(
                x_halves
                    .view()
                    .tile::<m![TwoHalves], 1, m![Frames % 4, TwoHalves = 1 # 2, HalfHead32]>(1),
            )
            .fetch::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Frames % 4, HalfHead32 / 4], m![HalfHead32 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &cos_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &lo_sin_vrf)
            .vector_widen_concat::<m![Frames % 4, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_final()
            .cast::<bf16, m![HalfHead32 % 8 # 16]>()
            .commit_trim::<m![HalfHead32 % 8]>()
            .commit_view(
                out_dm
                    .view_mut()
                    .tile::<m![TwoHalves], 1, m![Frames % 4, TwoHalves = 1 #{!} 2, HalfHead32]>(1),
            );

        // SAFETY: `TwoHalves * HalfHead32 == Head64`.
        let out_flat: DmTensor<bf16, Chip, RopeCluster, RopeSlices, m![Frames % 4, Head64]> =
            unsafe { out_dm.reshape() };
        out_flat.to_hbm(&mut device.tdma)
    }
}

type AttnCluster = m![Attention / 512];
type AttnSlices = m![[Attention % 512 / 64, Frames / 8] # 256];

/// Per-head sliding-window causal attention for `pre_transformer`: `16` heads of `64` dims over
/// `128` frames (`Q` already scaled by `1 / sqrt(64)`), exact FP32 max-subtracted softmax, zero
/// inter-slice communication, reading block-major `V` directly and transposing output in DM before
/// contiguous HBM store.
#[derive(Default, Clone, Copy, DeviceSend)]
pub struct SlidingAttention;

impl<'x>
    Op<(
        &'x FrameHeads,
        &'x FrameHeads,
        &'x FrameHeads,
        &'x HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
    )> for SlidingAttention
{
    type Output = FrameHeads;

    fn forward(
        &self,
        device: &mut Device,
        (q, k, v, mask): (
            &'x FrameHeads,
            &'x FrameHeads,
            &'x FrameHeads,
            &'x HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
        ),
    ) -> Self::Output {
        // SAFETY: `KeyFrames::SIZE == Frames::SIZE == 128`.
        let k_keys: HbmTensorView<'_, bf16, Chip, m![KeyFrames, Attention]> =
            unsafe { k.view().reshape() };
        let k_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![KeyFrames, Attention % 64]> =
            k_keys.to_dm(&mut device.tdma);
        let k_trf: TrfTensor<
            bf16,
            Chip,
            AttnCluster,
            AttnSlices,
            m![KeyFrames % 8],
            m![KeyFrames / 8, Attention % 64 / 16, Attention % 16 # 16],
        > = device
            .sub
            .begin(k_dm.view())
            .fetch::<m![KeyFrames % 8, KeyFrames / 8, Attention % 64 / 16], m![Attention % 16]>()
            .collect::<
                m![KeyFrames % 8, KeyFrames / 8, Attention % 64 / 16],
                m![Attention % 16 # 16],
            >()
            .to_trf();

        let mask_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Frames % 8, KeyFrames]> =
            mask.to_dm(&mut device.tdma);
        let mask_vrf: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![Frames % 8, KeyFrames]> =
            device
                .sub
                .begin(mask_dm.view())
                .fetch::<m![Frames % 8, KeyFrames / 8], m![KeyFrames % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Frames % 8, KeyFrames / 8], m![KeyFrames % 8]>()
                .to_vrf();

        let q_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Frames % 8, Attention % 64]> =
            q.to_dm(&mut device.tdma);

        let scores: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![Frames % 8, KeyFrames]> =
            device
                .main
                .begin(q_dm.view())
                .fetch::<
                    m![Frames % 8, KeyFrames / 8, Attention % 64 / 16],
                    m![Attention % 16],
                >()
                .collect::<
                    m![Frames % 8, KeyFrames / 8, Attention % 64 / 16],
                    m![Attention % 16 # 16],
                >()
                .contract_outer::<
                    m![Frames % 8, KeyFrames / 8, Attention % 64 / 16],
                    m![Attention % 16 # 16],
                    _,
                    _,
                    _,
                >(&k_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Frames % 8, KeyFrames / 8]>()
                .contract_lane::<m![Frames % 8, KeyFrames / 8], m![KeyFrames % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Frames % 8, KeyFrames / 8, KeyFrames % 8 / 4],
                    m![KeyFrames % 4],
                >()
                .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
                .vector_widen_concat::<m![Frames % 8, KeyFrames / 8], m![KeyFrames % 8]>()
                .vector_final()
                .commit_trim::<m![KeyFrames % 8]>()
                .commit();

        let row_max_dm: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![Frames % 8, 1 # 8]> =
            device
                .main
                .begin(scores.view())
                .fetch::<m![Frames % 8, KeyFrames / 8], m![KeyFrames % 8]>()
                .collect::<m![Frames % 8, KeyFrames / 8], m![KeyFrames % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Frames % 8, KeyFrames / 4], m![KeyFrames % 4]>()
                .vector_intra_slice_reduce::<KeyFrames, m![Frames % 8], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        let row_max: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![Frames % 8, 1 # 8]> = device
            .sub
            .begin(row_max_dm.view())
            .fetch::<m![Frames % 8], m![1 # 8]>()
            .collect::<m![Frames % 8], m![1 # 8]>()
            .to_vrf();

        let probs: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Frames % 8, KeyFrames]> =
            device
                .main
                .begin(scores.view())
                .fetch::<m![Frames % 8, KeyFrames / 8], m![KeyFrames % 8]>()
                .collect::<m![Frames % 8, KeyFrames / 8], m![KeyFrames % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Frames % 8, KeyFrames / 4], m![KeyFrames % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &row_max)
                .vector_fp_unary(FpUnaryOp::Exp)
                .vector_widen_concat::<m![Frames % 8, KeyFrames / 8], m![KeyFrames % 8]>()
                .vector_final()
                .cast::<bf16, m![KeyFrames % 8 # 16]>()
                .commit_trim::<m![KeyFrames % 8]>()
                .commit();

        let mass_dm: DmTensor<f32, Chip, AttnCluster, AttnSlices, m![Frames % 8, 1 # 8]> = device
            .main
            .begin(probs.view())
            .fetch::<m![Frames % 8, KeyFrames / 8], m![KeyFrames % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Frames % 8, KeyFrames / 8], m![KeyFrames % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Frames % 8, KeyFrames / 4], m![KeyFrames % 4]>()
            .vector_intra_slice_reduce::<KeyFrames, m![Frames % 8], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, 1e-6f32)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mass: VrfTensor<f32, Chip, AttnCluster, AttnSlices, m![Frames % 8, 1 # 8]> = device
            .sub
            .begin(mass_dm.view())
            .fetch::<m![Frames % 8], m![1 # 8]>()
            .collect::<m![Frames % 8], m![1 # 8]>()
            .to_vrf();

        let probs_trf: TrfTensor<
            bf16,
            Chip,
            AttnCluster,
            AttnSlices,
            m![Frames % 8],
            m![KeyFrames / 16, KeyFrames % 16],
        > = device
            .sub
            .begin(probs.view())
            .fetch::<m![Frames % 8, KeyFrames / 16], m![KeyFrames % 16]>()
            .collect::<m![Frames % 8, KeyFrames / 16], m![KeyFrames % 16]>()
            .to_trf();

        // SAFETY: `KeyFrames::SIZE == Frames::SIZE == 128`.
        let v_keys: HbmTensorView<'_, bf16, Chip, m![KeyFrames, Attention]> =
            unsafe { v.view().reshape() };
        let v_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![KeyFrames, Attention % 64]> =
            v_keys.to_dm(&mut device.tdma);

        let out_f32: DmTensor<
            f32,
            Chip,
            AttnCluster,
            AttnSlices,
            m![Attention % 64 / 32, Frames % 8, Attention % 32],
        > = device
            .main
            .begin(v_dm.view())
            .fetch::<m![Attention % 64 / 32, KeyFrames], m![Attention % 32]>()
            .collect::<
                m![Attention % 64 / 32, KeyFrames, Attention % 32 / 16],
                m![Attention % 16],
            >()
            .contract_outer::<
                m![Attention % 64 / 32, KeyFrames],
                m![Attention % 32],
                _,
                _,
                _,
            >(&probs_trf)
            .contract_packet::<m![Attention % 32]>()
            .contract_time::<m![Attention % 64 / 32]>()
            .contract_lane::<
                m![Attention % 64 / 32, Frames % 8, Attention % 32 / 8],
                m![Attention % 8],
            >(LaneMode::Sequential)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Attention % 64 / 32, Frames % 8, Attention % 32 / 4],
                m![Attention % 4],
            >()
            .vector_fp_div(&mass)
            .vector_widen_concat::<
                m![Attention % 64 / 32, Frames % 8, Attention % 32 / 8],
                m![Attention % 8],
            >()
            .vector_final()
            .commit_trim::<m![Attention % 8]>()
            .commit();

        // Transpose `[Attention % 64 / 32, Frames % 8, Attention % 32]` -> contiguous
        // `[Frames % 8, Attention % 64]` in DM before HBM store.
        let out_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Frames % 8, Attention % 64]> =
            device
                .main
                .begin(out_f32.view())
                .fetch::<m![Frames % 8, Attention % 64 / 32, Attention % 32 / 8], m![Attention % 8]>()
                .collect::<m![Frames % 8, Attention % 64 / 32, Attention % 32 / 8], m![Attention % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Attention % 8 # 16]>()
                .commit_trim::<m![Attention % 8]>()
                .commit();

        out_dm.to_hbm(&mut device.tdma)
    }
}

fn run_pre_transformer(
    device: &mut Device,
    front: &PreTransformerWeights,
    input: &HbmTensor<bf16, Chip, m![Frames, Latent]>,
    rope_cos: &HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    rope_sin: &HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    mask: &HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
) -> HbmTensor<bf16, Chip, m![Frames, Latent]> {
    let mut x: HbmTensor<bf16, Chip, m![Frames, Narrow]> = Op::forward(
        &CausalDense1::<Latent, Narrow, Tap1, Tile64> {
            conv: &front.input_proj,
            tile: core::marker::PhantomData,
        },
        &mut *device,
        input,
    );
    #[unroll]
    for idx in 0..LAYERS {
        let layer = &front.layers[idx];
        let normed = Op::forward(&layer.input_layernorm, &mut *device, &x);
        let q_raw = Op::forward(
            &CausalDense1::<Narrow, Attention, Tap1, Tile64> {
                conv: &layer.q,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            &normed,
        );
        let k_raw = Op::forward(
            &CausalDense1::<Narrow, Attention, Tap1, Tile64> {
                conv: &layer.k,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            &normed,
        );
        let v = Op::forward(
            &CausalDense1::<Narrow, Attention, Tap1, Tile64> {
                conv: &layer.v,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            &normed,
        );

        // SAFETY: `Heads16 * Head64 == Attention`.
        let q_h: HbmTensor<bf16, Chip, m![Frames, Heads16, Head64]> = unsafe { q_raw.reshape() };
        let q_rot = Op::forward(&HeadRope16, &mut *device, (&q_h, rope_cos, rope_sin));
        let q: FrameHeads = unsafe { q_rot.reshape() };

        let k_h: HbmTensor<bf16, Chip, m![Frames, Heads16, Head64]> = unsafe { k_raw.reshape() };
        let k_rot = Op::forward(&HeadRope16, &mut *device, (&k_h, rope_cos, rope_sin));
        let k: FrameHeads = unsafe { k_rot.reshape() };

        let attended = Op::forward(&SlidingAttention, &mut *device, (&q, &k, &v, mask));
        let x_mid = Op::forward(
            &CausalDense1Residual::<Attention, Narrow, Tap1, Tile64> {
                conv: &layer.o_proj,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            (&attended, &x),
        );

        let normed2 = Op::forward(&layer.post_attention_layernorm, &mut *device, &x_mid);
        let gated = Op::forward(
            &CausalDense1SwiGlu::<Narrow, GateUp2048, Inner, Tap1, Tile64> {
                conv: &layer.gate_up,
                marker: core::marker::PhantomData,
            },
            &mut *device,
            &normed2,
        );
        x = Op::forward(
            &CausalDense1Residual::<Inner, Narrow, Tap1, Tile64> {
                conv: &layer.down,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            (&gated, &x_mid),
        );
    }
    let normed = Op::forward(&front.norm, &mut *device, &x);
    Op::forward(
        &CausalDense1::<Narrow, Latent, Tap1, Tile64> {
            conv: &front.output_proj,
            tile: core::marker::PhantomData,
        },
        &mut *device,
        &normed,
    )
}

/// Fused 512-slice codebook gather (`2 clusters x 256 slices`, 4 rows/slice) + `output_proj`
/// (`Picked -> Quantized`) in a single device launch, replacing 256 sequential 8-row 1-cluster
/// `Gather` iterations. Borrows only `codebooks` and `quantize` so callers can `forward_into`
/// `front.framed` without aliasing the launch's own read leases.
#[derive(DeviceSend)]
pub struct QuantizeLaunch<'a> {
    pub codebooks: &'a HbmTensor<bf16, Chip, m![Entries, Code]>,
    pub quantize: &'a Linear<Picked, Quantized, Chip>,
}

impl<X> !Op<X> for QuantizeLaunch<'_> {}

impl<'x, E> Module<&'x HbmTensor<i32, Chip, m![Picks]>, E, &mut ()> for QuantizeLaunch<'_> {
    type Output = HbmTensor<bf16, Chip, m![Frames, Quantized]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        offsets: &'x HbmTensor<i32, Chip, m![Picks]>,
    ) -> Self::Output {
        let whole: DmTensor<
            bf16,
            Chip,
            m![Picks / 1024],
            m![Picks % 1024 / 4],
            m![Picks % 4, Code],
        > = self
            .codebooks
            .gather::<m![Entries], m![Code]>()
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma);
        let picked_hbm: HbmTensor<bf16, Chip, m![Picks, Code]> = whole.to_hbm(&mut device.tdma);
        // SAFETY: `Picks * Code == 2048 * 256 == 128 * 4096 == Frames * Picked`.
        let picked: HbmTensor<bf16, Chip, m![Frames, Picked]> = unsafe { picked_hbm.reshape() };
        Op::forward(self.quantize, &mut *device, &picked)
    }
}

/// The entire 8-layer `pre_transformer` (`input_proj -> 8 layers -> norm -> output_proj`) as ONE
/// single device launch.
#[derive(DeviceSend)]
pub struct PreTransformer<'a>(pub &'a PreTransformerWeights);

impl<X> !Op<X> for PreTransformer<'_> {}

impl<'x, E> Module<&'x HbmTensor<bf16, Chip, m![Frames, Latent]>, E, &mut ()>
    for PreTransformer<'_>
{
    type Output = HbmTensor<bf16, Chip, m![Frames, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![Frames, Latent]>,
    ) -> Self::Output {
        run_pre_transformer(
            device,
            self.0,
            input,
            &self.0.rope_cos,
            &self.0.rope_sin,
            &self.0.mask,
        )
    }
}

/// Batched 2x64 `pre_transformer`: runs two independent <=64-frame clips packed at `[0..64)` and
/// `[64..128)` with block-diagonal causal attention and per-clip rotary positions in one launch.
#[derive(DeviceSend)]
pub struct PreTransformer2x64<'a>(pub &'a PreTransformerWeights);

impl<X> !Op<X> for PreTransformer2x64<'_> {}

impl<'x, E> Module<&'x HbmTensor<bf16, Chip, m![Frames, Latent]>, E, &mut ()>
    for PreTransformer2x64<'_>
{
    type Output = HbmTensor<bf16, Chip, m![Frames, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![Frames, Latent]>,
    ) -> Self::Output {
        run_pre_transformer(
            device,
            self.0,
            input,
            &self.0.rope_cos_2x64,
            &self.0.rope_sin_2x64,
            &self.0.mask_2x64,
        )
    }
}

/// Batched 4x32 `pre_transformer` (8-PE): runs up to four independent <=32-frame clips packed at
/// `[0..32)`, `[32..64)`, `[64..96)`, `[96..128)`.
#[derive(DeviceSend)]
pub struct PreTransformer4x32<'a>(pub &'a PreTransformerWeights);

impl<X> !Op<X> for PreTransformer4x32<'_> {}

impl<'x, E> Module<&'x HbmTensor<bf16, Chip, m![Frames, Latent]>, E, &mut ()>
    for PreTransformer4x32<'_>
{
    type Output = HbmTensor<bf16, Chip, m![Frames, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![Frames, Latent]>,
    ) -> Self::Output {
        run_pre_transformer(
            device,
            self.0,
            input,
            &self.0.rope_cos_4x32,
            &self.0.rope_sin_4x32,
            &self.0.mask_4x32,
        )
    }
}

/// 8-PE `pre_transformer` sharing one compiled kernel across `1x128`, `2x64`, and `4x32` modes.
#[derive(DeviceSend)]
pub struct PreTransformerPacked<'a> {
    pub weights: &'a PreTransformerWeights,
    pub rope_cos: &'a HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub rope_sin: &'a HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub mask: &'a HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
}

impl<'a> PreTransformerPacked<'a> {
    pub fn single(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos,
            rope_sin: &weights.rope_sin,
            mask: &weights.mask,
        }
    }

    pub fn pair_2x64(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos_2x64,
            rope_sin: &weights.rope_sin_2x64,
            mask: &weights.mask_2x64,
        }
    }

    pub fn quad_4x32(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos_4x32,
            rope_sin: &weights.rope_sin_4x32,
            mask: &weights.mask_4x32,
        }
    }
}

impl<X> !Op<X> for PreTransformerPacked<'_> {}

impl<'x, E> Module<&'x HbmTensor<bf16, Chip, m![Frames, Latent]>, E, &mut ()>
    for PreTransformerPacked<'_>
{
    type Output = HbmTensor<bf16, Chip, m![Frames, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![Frames, Latent]>,
    ) -> Self::Output {
        run_pre_transformer(
            device,
            self.weights,
            input,
            self.rope_cos,
            self.rope_sin,
            self.mask,
        )
    }
}

// ============================================================================
// 4-PE single-cluster (`m![1]`, 256 slices) Code2Wav Front
// ============================================================================

type Pe4Cluster = m![1];
type RopeSlicesPe4Of<F, Step> = m![[Heads16, F / ({ Symbol<Step> })] # 256];
type AttnSlicesPe4Of<F> = m![[Attention / 64, F / 8] # 256];

/// 4-PE single-cluster per-row `RmsNorm` on `[F, Narrow(512)]`, 1 row/slice (`F` active slices),
/// zero inter-slice communication.
fn rms_norm_pe4<F: AxisName>(
    device: &mut Device,
    norm: &Norm,
    input: &HbmTensor<bf16, Chip, m![F, Narrow]>,
) -> HbmTensor<bf16, Chip, m![F, Narrow]> {
    type RnSlices<F> = m![F # 256];
    const N_F32: f32 = Narrow::SIZE as f32;
    const EPS: f32 = 1e-5_f32;

    let w_dm: DmTensor<bf16, Chip, Pe4Cluster, RnSlices<F>, m![Narrow]> =
        norm.weight().tensor().to_dm(&mut device.tdma);
    let w_vrf: VrfTensor<f32, Chip, Pe4Cluster, RnSlices<F>, m![Narrow]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Narrow / 8], m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Narrow / 8], m![Narrow % 8]>()
        .to_vrf();
    drop(w_dm);

    let x_dm: DmTensor<bf16, Chip, Pe4Cluster, RnSlices<F>, m![Narrow]> =
        input.to_dm(&mut device.tdma);

    let ms_dm: DmTensor<f32, Chip, Pe4Cluster, RnSlices<F>, m![1 # 8]> = device
        .main
        .begin(x_dm.view())
        .fetch::<m![Narrow / 8], m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Narrow / 8], m![Narrow % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Narrow / 4], m![Narrow % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Narrow, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(N_F32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let rstd_vrf: VrfTensor<f32, Chip, Pe4Cluster, RnSlices<F>, m![1 # 8]> = device
        .sub
        .begin(ms_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, EPS)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    drop(ms_dm);

    let out_dm: DmTensor<bf16, Chip, Pe4Cluster, RnSlices<F>, m![Narrow]> = device
        .main
        .begin(x_dm.view())
        .fetch::<m![Narrow / 8], m![Narrow % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Narrow / 8], m![Narrow % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Narrow / 4], m![Narrow % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rstd_vrf)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &w_vrf)
        .vector_widen_concat::<m![Narrow / 8], m![Narrow % 8]>()
        .vector_final()
        .cast::<bf16, m![Narrow % 8 # 16]>()
        .commit_trim::<m![Narrow % 8]>()
        .commit();

    out_dm.to_hbm(&mut device.tdma)
}

/// 4-PE single-cluster SplitHalf RoPE over 16 heads x 64 dims x `F` frames (`Step` frames/slice)
/// across all 256 slices.
#[derive(Default, Clone, Copy, DeviceSend)]
struct HeadRope16Pe4Of<F: AxisName, Step: AxisName>(core::marker::PhantomData<(F, Step)>);

impl<'x, F: AxisName, Step: AxisName>
    Op<(
        &'x HbmTensor<bf16, Chip, m![F, Heads16, Head64]>,
        &'x HbmTensor<bf16, Chip, m![F, HalfHead32]>,
        &'x HbmTensor<bf16, Chip, m![F, HalfHead32]>,
    )> for HeadRope16Pe4Of<F, Step>
{
    type Output = HbmTensor<bf16, Chip, m![F, Heads16, Head64]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, cos, sin): (
            &'x HbmTensor<bf16, Chip, m![F, Heads16, Head64]>,
            &'x HbmTensor<bf16, Chip, m![F, HalfHead32]>,
            &'x HbmTensor<bf16, Chip, m![F, HalfHead32]>,
        ),
    ) -> Self::Output {
        type Sl<F, Step> = RopeSlicesPe4Of<F, Step>;
        type Rem<F, Step> = m![F % ({ Symbol<Step> })];

        let x_dm: DmTensor<bf16, Chip, Pe4Cluster, Sl<F, Step>, m![{ Rem<F, Step> }, Head64]> =
            x.to_dm(&mut device.tdma);
        // SAFETY: `Head64 == TwoHalves * HalfHead32` (64 == 2 * 32).
        let x_halves: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            Sl<F, Step>,
            m![{ Rem<F, Step> }, TwoHalves, HalfHead32],
        > = unsafe { x_dm.reshape() };

        let cos_dm: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            Sl<F, Step>,
            m![{ Rem<F, Step> }, HalfHead32],
        > = cos.to_dm(&mut device.tdma);
        let cos_vrf: VrfTensor<
            f32,
            Chip,
            Pe4Cluster,
            Sl<F, Step>,
            m![{ Rem<F, Step> }, HalfHead32],
        > = device
            .sub
            .begin(cos_dm.view())
            .fetch::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .to_vrf();

        let sin_dm: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            Sl<F, Step>,
            m![{ Rem<F, Step> }, HalfHead32],
        > = sin.to_dm(&mut device.tdma);
        let sin_vrf: VrfTensor<
            f32,
            Chip,
            Pe4Cluster,
            Sl<F, Step>,
            m![{ Rem<F, Step> }, HalfHead32],
        > = device
            .sub
            .begin(sin_dm.view())
            .fetch::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .to_vrf();

        let hi_sin_dm: DmTensor<
            f32,
            Chip,
            Pe4Cluster,
            Sl<F, Step>,
            m![{ Rem<F, Step> }, HalfHead32],
        > = device
            .main
            .begin(
                x_halves
                    .view()
                    .tile::<m![TwoHalves], 1, m![{ Rem<F, Step> }, TwoHalves = 1 # 2, HalfHead32]>(
                        1,
                    ),
            )
            .fetch::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rem<F, Step> }, HalfHead32 / 4], m![HalfHead32 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sin_vrf)
            .vector_widen_concat::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_final()
            .commit_trim::<m![HalfHead32 % 8]>()
            .commit();
        let hi_sin_vrf: VrfTensor<
            f32,
            Chip,
            Pe4Cluster,
            Sl<F, Step>,
            m![{ Rem<F, Step> }, HalfHead32],
        > = device
            .sub
            .begin(hi_sin_dm.view())
            .fetch::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .collect::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .to_vrf();

        let lo_sin_dm: DmTensor<
            f32,
            Chip,
            Pe4Cluster,
            Sl<F, Step>,
            m![{ Rem<F, Step> }, HalfHead32],
        > = device
            .main
            .begin(
                x_halves
                    .view()
                    .tile::<m![TwoHalves], 1, m![{ Rem<F, Step> }, TwoHalves = 1 # 2, HalfHead32]>(
                        0,
                    ),
            )
            .fetch::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rem<F, Step> }, HalfHead32 / 4], m![HalfHead32 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sin_vrf)
            .vector_widen_concat::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_final()
            .commit_trim::<m![HalfHead32 % 8]>()
            .commit();
        let lo_sin_vrf: VrfTensor<
            f32,
            Chip,
            Pe4Cluster,
            Sl<F, Step>,
            m![{ Rem<F, Step> }, HalfHead32],
        > = device
            .sub
            .begin(lo_sin_dm.view())
            .fetch::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .collect::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .to_vrf();
        drop(sin_vrf);
        drop(sin_dm);
        drop(lo_sin_dm);
        drop(hi_sin_dm);

        let mut out_dm: DmTensor<
            bf16,
            Chip,
            Pe4Cluster,
            Sl<F, Step>,
            m![{ Rem<F, Step> }, TwoHalves, HalfHead32],
        > = DmTensor::new();

        device
            .main
            .begin(x_halves.view().tile::<
                m![TwoHalves],
                1,
                m![{ Rem<F, Step> }, TwoHalves = 1 # 2, HalfHead32],
            >(0))
            .fetch::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rem<F, Step> }, HalfHead32 / 4], m![HalfHead32 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &cos_vrf)
            .vector_fp_binary(FpBinaryOp::SubF, &hi_sin_vrf)
            .vector_widen_concat::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_final()
            .cast::<bf16, m![HalfHead32 % 8 # 16]>()
            .commit_trim::<m![HalfHead32 % 8]>()
            .commit_view(out_dm.view_mut().tile::<
                m![TwoHalves],
                1,
                m![{ Rem<F, Step> }, TwoHalves = 1 #{!} 2, HalfHead32],
            >(0));
        drop(hi_sin_vrf);

        device
            .main
            .begin(x_halves.view().tile::<
                m![TwoHalves],
                1,
                m![{ Rem<F, Step> }, TwoHalves = 1 # 2, HalfHead32],
            >(1))
            .fetch::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rem<F, Step> }, HalfHead32 / 4], m![HalfHead32 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &cos_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &lo_sin_vrf)
            .vector_widen_concat::<m![{ Rem<F, Step> }, HalfHead32 / 8], m![HalfHead32 % 8]>()
            .vector_final()
            .cast::<bf16, m![HalfHead32 % 8 # 16]>()
            .commit_trim::<m![HalfHead32 % 8]>()
            .commit_view(out_dm.view_mut().tile::<
                m![TwoHalves],
                1,
                m![{ Rem<F, Step> }, TwoHalves = 1 #{!} 2, HalfHead32],
            >(1));

        // SAFETY: `TwoHalves * HalfHead32 == Head64`.
        let out_flat: DmTensor<bf16, Chip, Pe4Cluster, Sl<F, Step>, m![{ Rem<F, Step> }, Head64]> =
            unsafe { out_dm.reshape() };
        out_flat.to_hbm(&mut device.tdma)
    }
}

/// 4-PE single-cluster per-head sliding-window causal attention over `F` query frames and `K` key
/// frames (`F == K`, multiple of 16, `<= 128`).
#[derive(Default, Clone, Copy, DeviceSend)]
struct SlidingAttentionPe4Of<F: AxisName, K: AxisName>(core::marker::PhantomData<(F, K)>);

impl<'x, F: AxisName, K: AxisName>
    Op<(
        &'x HbmTensor<bf16, Chip, m![F, Attention]>,
        &'x HbmTensor<bf16, Chip, m![F, Attention]>,
        &'x HbmTensor<bf16, Chip, m![F, Attention]>,
        &'x HbmTensor<bf16, Chip, m![F, K]>,
    )> for SlidingAttentionPe4Of<F, K>
{
    type Output = HbmTensor<bf16, Chip, m![F, Attention]>;

    fn forward(
        &self,
        device: &mut Device,
        (q, k, v, mask): (
            &'x HbmTensor<bf16, Chip, m![F, Attention]>,
            &'x HbmTensor<bf16, Chip, m![F, Attention]>,
            &'x HbmTensor<bf16, Chip, m![F, Attention]>,
            &'x HbmTensor<bf16, Chip, m![F, K]>,
        ),
    ) -> Self::Output {
        const {
            assert!(F::SIZE == K::SIZE);
            assert!(F::SIZE.is_multiple_of(16) && F::SIZE <= 128);
        }
        type Sl<F> = AttnSlicesPe4Of<F>;

        // SAFETY: `K::SIZE == F::SIZE`.
        let k_keys: HbmTensorView<'_, bf16, Chip, m![K, Attention]> = unsafe { k.view().reshape() };
        let k_dm: DmTensor<bf16, Chip, Pe4Cluster, Sl<F>, m![K, Attention % 64]> =
            k_keys.to_dm(&mut device.tdma);
        let k_trf: TrfTensor<
            bf16,
            Chip,
            Pe4Cluster,
            Sl<F>,
            m![K % 8],
            m![K / 8, Attention % 64 / 16, Attention % 16 # 16],
        > = device
            .sub
            .begin(k_dm.view())
            .fetch::<m![K % 8, K / 8, Attention % 64 / 16], m![Attention % 16]>()
            .collect::<m![K % 8, K / 8, Attention % 64 / 16], m![Attention % 16 # 16]>()
            .to_trf();

        let mask_dm: DmTensor<bf16, Chip, Pe4Cluster, Sl<F>, m![F % 8, K]> =
            mask.to_dm(&mut device.tdma);
        let mask_vrf: VrfTensor<f32, Chip, Pe4Cluster, Sl<F>, m![F % 8, K]> = device
            .sub
            .begin(mask_dm.view())
            .fetch::<m![F % 8, K / 8], m![K % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![F % 8, K / 8], m![K % 8]>()
            .to_vrf();

        let q_dm: DmTensor<bf16, Chip, Pe4Cluster, Sl<F>, m![F % 8, Attention % 64]> =
            q.to_dm(&mut device.tdma);

        let scores: DmTensor<f32, Chip, Pe4Cluster, Sl<F>, m![F % 8, K]> = device
            .main
            .begin(q_dm.view())
            .fetch::<m![F % 8, K / 8, Attention % 64 / 16], m![Attention % 16]>()
            .collect::<m![F % 8, K / 8, Attention % 64 / 16], m![Attention % 16 # 16]>()
            .contract_outer::<
                m![F % 8, K / 8, Attention % 64 / 16],
                m![Attention % 16 # 16],
                _,
                _,
                _,
            >(&k_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![F % 8, K / 8]>()
            .contract_lane::<m![F % 8, K / 8], m![K % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![F % 8, K / 8, K % 8 / 4], m![K % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
            .vector_widen_concat::<m![F % 8, K / 8], m![K % 8]>()
            .vector_final()
            .commit_trim::<m![K % 8]>()
            .commit();

        let row_max_dm: DmTensor<f32, Chip, Pe4Cluster, Sl<F>, m![F % 8, 1 # 8]> = device
            .main
            .begin(scores.view())
            .fetch::<m![F % 8, K / 8], m![K % 8]>()
            .collect::<m![F % 8, K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![F % 8, K / 4], m![K % 4]>()
            .vector_intra_slice_reduce::<K, m![F % 8], m![1 # 4]>(IntraSliceReduceOpF32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let row_max: VrfTensor<f32, Chip, Pe4Cluster, Sl<F>, m![F % 8, 1 # 8]> = device
            .sub
            .begin(row_max_dm.view())
            .fetch::<m![F % 8], m![1 # 8]>()
            .collect::<m![F % 8], m![1 # 8]>()
            .to_vrf();

        let probs: DmTensor<bf16, Chip, Pe4Cluster, Sl<F>, m![F % 8, K]> = device
            .main
            .begin(scores.view())
            .fetch::<m![F % 8, K / 8], m![K % 8]>()
            .collect::<m![F % 8, K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![F % 8, K / 4], m![K % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &row_max)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![F % 8, K / 8], m![K % 8]>()
            .vector_final()
            .cast::<bf16, m![K % 8 # 16]>()
            .commit_trim::<m![K % 8]>()
            .commit();

        let mass_dm: DmTensor<f32, Chip, Pe4Cluster, Sl<F>, m![F % 8, 1 # 8]> = device
            .main
            .begin(probs.view())
            .fetch::<m![F % 8, K / 8], m![K % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![F % 8, K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![F % 8, K / 4], m![K % 4]>()
            .vector_intra_slice_reduce::<K, m![F % 8], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, 1e-6f32)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mass: VrfTensor<f32, Chip, Pe4Cluster, Sl<F>, m![F % 8, 1 # 8]> = device
            .sub
            .begin(mass_dm.view())
            .fetch::<m![F % 8], m![1 # 8]>()
            .collect::<m![F % 8], m![1 # 8]>()
            .to_vrf();

        let probs_trf: TrfTensor<bf16, Chip, Pe4Cluster, Sl<F>, m![F % 8], m![K / 16, K % 16]> =
            device
                .sub
                .begin(probs.view())
                .fetch::<m![F % 8, K / 16], m![K % 16]>()
                .collect::<m![F % 8, K / 16], m![K % 16]>()
                .to_trf();

        // SAFETY: `K::SIZE == F::SIZE`.
        let v_keys: HbmTensorView<'_, bf16, Chip, m![K, Attention]> = unsafe { v.view().reshape() };
        let v_dm: DmTensor<bf16, Chip, Pe4Cluster, Sl<F>, m![K, Attention % 64]> =
            v_keys.to_dm(&mut device.tdma);

        let out_f32: DmTensor<
            f32,
            Chip,
            Pe4Cluster,
            Sl<F>,
            m![Attention % 64 / 32, F % 8, Attention % 32],
        > = device
            .main
            .begin(v_dm.view())
            .fetch::<m![Attention % 64 / 32, K], m![Attention % 32]>()
            .collect::<m![Attention % 64 / 32, K, Attention % 32 / 16], m![Attention % 16]>()
            .contract_outer::<m![Attention % 64 / 32, K], m![Attention % 32], _, _, _>(&probs_trf)
            .contract_packet::<m![Attention % 32]>()
            .contract_time::<m![Attention % 64 / 32]>()
            .contract_lane::<
                m![Attention % 64 / 32, F % 8, Attention % 32 / 8],
                m![Attention % 8],
            >(LaneMode::Sequential)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Attention % 64 / 32, F % 8, Attention % 32 / 4],
                m![Attention % 4],
            >()
            .vector_fp_div(&mass)
            .vector_widen_concat::<
                m![Attention % 64 / 32, F % 8, Attention % 32 / 8],
                m![Attention % 8],
            >()
            .vector_final()
            .commit_trim::<m![Attention % 8]>()
            .commit();

        let out_dm: DmTensor<bf16, Chip, Pe4Cluster, Sl<F>, m![F % 8, Attention % 64]> = device
            .main
            .begin(out_f32.view())
            .fetch::<m![F % 8, Attention % 64 / 32, Attention % 32 / 8], m![Attention % 8]>()
            .collect::<m![F % 8, Attention % 64 / 32, Attention % 32 / 8], m![Attention % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Attention % 8 # 16]>()
            .commit_trim::<m![Attention % 8]>()
            .commit();

        out_dm.to_hbm(&mut device.tdma)
    }
}

/// 4-PE single-cluster per-head sliding-window causal attention utilizing all 256 slices
/// (`16 heads x 16 frame groups`, identical per-slice DM/TRF/VRF shapes to 8-PE).
#[derive(Default, Clone, Copy, DeviceSend)]
pub struct SlidingAttentionPe4;

impl<'x>
    Op<(
        &'x FrameHeads,
        &'x FrameHeads,
        &'x FrameHeads,
        &'x HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
    )> for SlidingAttentionPe4
{
    type Output = FrameHeads;

    fn forward(
        &self,
        device: &mut Device,
        input: (
            &'x FrameHeads,
            &'x FrameHeads,
            &'x FrameHeads,
            &'x HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
        ),
    ) -> Self::Output {
        Op::forward(
            &SlidingAttentionPe4Of::<Frames, KeyFrames>(core::marker::PhantomData),
            device,
            input,
        )
    }
}

fn run_pre_transformer_pe4_of<F: AxisName, K: AxisName, Step: AxisName, Tile: AxisName>(
    device: &mut Device,
    front: &PreTransformerWeights,
    input: &HbmTensor<bf16, Chip, m![F, Latent]>,
    rope_cos: &HbmTensor<bf16, Chip, m![F, HalfHead32]>,
    rope_sin: &HbmTensor<bf16, Chip, m![F, HalfHead32]>,
    mask: &HbmTensor<bf16, Chip, m![F, K]>,
) -> HbmTensor<bf16, Chip, m![F, Latent]> {
    let mut x: HbmTensor<bf16, Chip, m![F, Narrow]> = Op::forward(
        &CausalDense1::<Latent, Narrow, Tap1, Tile, 1> {
            conv: &front.input_proj,
            tile: core::marker::PhantomData,
        },
        &mut *device,
        input,
    );
    #[unroll]
    for idx in 0..LAYERS {
        let layer = &front.layers[idx];
        let normed = rms_norm_pe4::<F>(&mut *device, &layer.input_layernorm, &x);
        let q_raw = Op::forward(
            &CausalDense1::<Narrow, Attention, Tap1, Tile, 1> {
                conv: &layer.q,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            &normed,
        );
        let k_raw = Op::forward(
            &CausalDense1::<Narrow, Attention, Tap1, Tile, 1> {
                conv: &layer.k,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            &normed,
        );
        let v = Op::forward(
            &CausalDense1::<Narrow, Attention, Tap1, Tile, 1> {
                conv: &layer.v,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            &normed,
        );

        // SAFETY: `Heads16 * Head64 == Attention`.
        let q_h: HbmTensor<bf16, Chip, m![F, Heads16, Head64]> = unsafe { q_raw.reshape() };
        let q_rot = Op::forward(
            &HeadRope16Pe4Of::<F, Step>(core::marker::PhantomData),
            &mut *device,
            (&q_h, rope_cos, rope_sin),
        );
        let q: HbmTensor<bf16, Chip, m![F, Attention]> = unsafe { q_rot.reshape() };

        let k_h: HbmTensor<bf16, Chip, m![F, Heads16, Head64]> = unsafe { k_raw.reshape() };
        let k_rot = Op::forward(
            &HeadRope16Pe4Of::<F, Step>(core::marker::PhantomData),
            &mut *device,
            (&k_h, rope_cos, rope_sin),
        );
        let k: HbmTensor<bf16, Chip, m![F, Attention]> = unsafe { k_rot.reshape() };

        let attended = Op::forward(
            &SlidingAttentionPe4Of::<F, K>(core::marker::PhantomData),
            &mut *device,
            (&q, &k, &v, mask),
        );
        let x_mid = Op::forward(
            &CausalDense1Residual::<Attention, Narrow, Tap1, Tile, 1> {
                conv: &layer.o_proj,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            (&attended, &x),
        );

        let normed2 = rms_norm_pe4::<F>(&mut *device, &layer.post_attention_layernorm, &x_mid);
        let gated = Op::forward(
            &CausalDense1SwiGlu::<Narrow, GateUp2048, Inner, Tap1, Tile, 1> {
                conv: &layer.gate_up,
                marker: core::marker::PhantomData,
            },
            &mut *device,
            &normed2,
        );
        x = Op::forward(
            &CausalDense1Residual::<Inner, Narrow, Tap1, Tile, 1> {
                conv: &layer.down,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            (&gated, &x_mid),
        );
    }
    let normed = rms_norm_pe4::<F>(&mut *device, &front.norm, &x);
    Op::forward(
        &CausalDense1::<Narrow, Latent, Tap1, Tile, 1> {
            conv: &front.output_proj,
            tile: core::marker::PhantomData,
        },
        &mut *device,
        &normed,
    )
}

fn run_pre_transformer_pe4(
    device: &mut Device,
    front: &PreTransformerWeights,
    input: &HbmTensor<bf16, Chip, m![Frames, Latent]>,
    rope_cos: &HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    rope_sin: &HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    mask: &HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
) -> HbmTensor<bf16, Chip, m![Frames, Latent]> {
    run_pre_transformer_pe4_of::<Frames, KeyFrames, Step8, Tile64>(
        device, front, input, rope_cos, rope_sin, mask,
    )
}

/// 4-PE single-cluster fused 256-slice codebook gather (`2 rows/slice`) + `CausalDense1<..., 1>`
/// for 32-frame solo chunks (`Picks32 = 512`).
#[derive(DeviceSend)]
pub struct QuantizeLaunch32Pe4<'a> {
    pub codebooks: &'a HbmTensor<bf16, Chip, m![Entries, Code]>,
    pub quantize: &'a CausalConv<Picked, Quantized, Tap1>,
}

impl<X> !Op<X> for QuantizeLaunch32Pe4<'_> {}

impl<'x, E> Module<&'x HbmTensor<i32, Chip, m![Picks32]>, E, &mut ()> for QuantizeLaunch32Pe4<'_> {
    type Output = HbmTensor<bf16, Chip, m![Frames32, Quantized]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        offsets: &'x HbmTensor<i32, Chip, m![Picks32]>,
    ) -> Self::Output {
        let whole: DmTensor<bf16, Chip, Pe4Cluster, m![Picks32 / 2], m![Picks32 % 2, Code]> = self
            .codebooks
            .gather::<m![Entries], m![Code]>()
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma);
        let picked_hbm: HbmTensor<bf16, Chip, m![Picks32, Code]> = whole.to_hbm(&mut device.tdma);
        // SAFETY: `Picks32 * Code == 512 * 256 == 32 * 4096 == Frames32 * Picked`.
        let picked: HbmTensor<bf16, Chip, m![Frames32, Picked]> = unsafe { picked_hbm.reshape() };
        Op::forward(
            &CausalDense1::<Picked, Quantized, Tap1, Tile32, 1> {
                conv: self.quantize,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            &picked,
        )
    }
}

/// 4-PE single-cluster 8-layer `pre_transformer` for 32-frame solo chunks (`Frames32`).
#[derive(DeviceSend)]
pub struct PreTransformer32Pe4<'a>(pub &'a PreTransformerWeights);

impl<X> !Op<X> for PreTransformer32Pe4<'_> {}

impl<'x, E> Module<&'x HbmTensor<bf16, Chip, m![Frames32, Latent]>, E, &mut ()>
    for PreTransformer32Pe4<'_>
{
    type Output = HbmTensor<bf16, Chip, m![Frames32, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![Frames32, Latent]>,
    ) -> Self::Output {
        run_pre_transformer_pe4_of::<Frames32, KeyFrames32, Step2, Tile32>(
            device,
            self.0,
            input,
            &self.0.rope_cos_32,
            &self.0.rope_sin_32,
            &self.0.mask_32,
        )
    }
}

/// 4-PE single-cluster fused 256-slice codebook gather (`8 rows/slice`) + `CausalDense1<..., 1>`
/// `output_proj` (`Picked -> Quantized`) in one device launch.
#[derive(DeviceSend)]
pub struct QuantizeLaunchPe4<'a> {
    pub codebooks: &'a HbmTensor<bf16, Chip, m![Entries, Code]>,
    pub quantize: &'a CausalConv<Picked, Quantized, Tap1>,
}

impl<X> !Op<X> for QuantizeLaunchPe4<'_> {}

impl<'x, E> Module<&'x HbmTensor<i32, Chip, m![Picks]>, E, &mut ()> for QuantizeLaunchPe4<'_> {
    type Output = HbmTensor<bf16, Chip, m![Frames, Quantized]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        offsets: &'x HbmTensor<i32, Chip, m![Picks]>,
    ) -> Self::Output {
        let whole: DmTensor<bf16, Chip, Pe4Cluster, m![Picks / 8], m![Picks % 8, Code]> = self
            .codebooks
            .gather::<m![Entries], m![Code]>()
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma);
        let picked_hbm: HbmTensor<bf16, Chip, m![Picks, Code]> = whole.to_hbm(&mut device.tdma);
        // SAFETY: `Picks * Code == 2048 * 256 == 128 * 4096 == Frames * Picked`.
        let picked: HbmTensor<bf16, Chip, m![Frames, Picked]> = unsafe { picked_hbm.reshape() };
        Op::forward(
            &CausalDense1::<Picked, Quantized, Tap1, Tile64, 1> {
                conv: self.quantize,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            &picked,
        )
    }
}

/// 4-PE single-cluster 8-layer `pre_transformer` as one device launch.
#[derive(DeviceSend)]
pub struct PreTransformerPe4<'a>(pub &'a PreTransformerWeights);

impl<X> !Op<X> for PreTransformerPe4<'_> {}

impl<'x, E> Module<&'x HbmTensor<bf16, Chip, m![Frames, Latent]>, E, &mut ()>
    for PreTransformerPe4<'_>
{
    type Output = HbmTensor<bf16, Chip, m![Frames, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![Frames, Latent]>,
    ) -> Self::Output {
        run_pre_transformer_pe4(
            device,
            self.0,
            input,
            &self.0.rope_cos,
            &self.0.rope_sin,
            &self.0.mask,
        )
    }
}

/// 4-PE single-cluster batched 2x64 `pre_transformer` as one device launch.
#[derive(DeviceSend)]
pub struct PreTransformer2x64Pe4<'a>(pub &'a PreTransformerWeights);

impl<X> !Op<X> for PreTransformer2x64Pe4<'_> {}

impl<'x, E> Module<&'x HbmTensor<bf16, Chip, m![Frames, Latent]>, E, &mut ()>
    for PreTransformer2x64Pe4<'_>
{
    type Output = HbmTensor<bf16, Chip, m![Frames, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![Frames, Latent]>,
    ) -> Self::Output {
        run_pre_transformer_pe4(
            device,
            self.0,
            input,
            &self.0.rope_cos_2x64,
            &self.0.rope_sin_2x64,
            &self.0.mask_2x64,
        )
    }
}

/// 4-PE single-cluster batched 4x32 `pre_transformer` as one device launch.
#[derive(DeviceSend)]
pub struct PreTransformer4x32Pe4<'a>(pub &'a PreTransformerWeights);

impl<X> !Op<X> for PreTransformer4x32Pe4<'_> {}

impl<'x, E> Module<&'x HbmTensor<bf16, Chip, m![Frames, Latent]>, E, &mut ()>
    for PreTransformer4x32Pe4<'_>
{
    type Output = HbmTensor<bf16, Chip, m![Frames, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![Frames, Latent]>,
    ) -> Self::Output {
        run_pre_transformer_pe4(
            device,
            self.0,
            input,
            &self.0.rope_cos_4x32,
            &self.0.rope_sin_4x32,
            &self.0.mask_4x32,
        )
    }
}

/// 4-PE `pre_transformer` sharing ONE compiled kernel across `1x128`, `2x64`, and `4x32` modes.
#[derive(DeviceSend)]
pub struct PreTransformerPackedPe4<'a> {
    pub weights: &'a PreTransformerWeights,
    pub rope_cos: &'a HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub rope_sin: &'a HbmTensor<bf16, Chip, m![Frames, HalfHead32]>,
    pub mask: &'a HbmTensor<bf16, Chip, m![Frames, KeyFrames]>,
}

impl<'a> PreTransformerPackedPe4<'a> {
    pub fn single(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos,
            rope_sin: &weights.rope_sin,
            mask: &weights.mask,
        }
    }

    pub fn pair_2x64(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos_2x64,
            rope_sin: &weights.rope_sin_2x64,
            mask: &weights.mask_2x64,
        }
    }

    pub fn quad_4x32(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos_4x32,
            rope_sin: &weights.rope_sin_4x32,
            mask: &weights.mask_4x32,
        }
    }
}

impl<X> !Op<X> for PreTransformerPackedPe4<'_> {}

impl<'x, E> Module<&'x HbmTensor<bf16, Chip, m![Frames, Latent]>, E, &mut ()>
    for PreTransformerPackedPe4<'_>
{
    type Output = HbmTensor<bf16, Chip, m![Frames, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![Frames, Latent]>,
    ) -> Self::Output {
        run_pre_transformer_pe4(
            device,
            self.weights,
            input,
            self.rope_cos,
            self.rope_sin,
            self.mask,
        )
    }
}

/// 4-PE single-cluster fused 256-slice codebook gather (`4 rows/slice`) + `CausalDense1<..., 1>`
/// for 64-frame 2x32 pair chunks (`Picks64 = 1024`).
#[derive(DeviceSend)]
pub struct QuantizeLaunch64Pe4<'a> {
    pub codebooks: &'a HbmTensor<bf16, Chip, m![Entries, Code]>,
    pub quantize: &'a CausalConv<Picked, Quantized, Tap1>,
}

impl<X> !Op<X> for QuantizeLaunch64Pe4<'_> {}

impl<'x, E> Module<&'x HbmTensor<i32, Chip, m![Picks64]>, E, &mut ()> for QuantizeLaunch64Pe4<'_> {
    type Output = HbmTensor<bf16, Chip, m![Frames64, Quantized]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        offsets: &'x HbmTensor<i32, Chip, m![Picks64]>,
    ) -> Self::Output {
        let whole: DmTensor<bf16, Chip, Pe4Cluster, m![Picks64 / 4], m![Picks64 % 4, Code]> = self
            .codebooks
            .gather::<m![Entries], m![Code]>()
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma);
        let picked_hbm: HbmTensor<bf16, Chip, m![Picks64, Code]> = whole.to_hbm(&mut device.tdma);
        // SAFETY: `Picks64 * Code == 1024 * 256 == 64 * 4096 == Frames64 * Picked`.
        let picked: HbmTensor<bf16, Chip, m![Frames64, Picked]> = unsafe { picked_hbm.reshape() };
        Op::forward(
            &CausalDense1::<Picked, Quantized, Tap1, Tile64, 1> {
                conv: self.quantize,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            &picked,
        )
    }
}

/// 4-PE single-cluster batched 2x32 `pre_transformer` on 64 frames (`[0..32)`, `[32..64)`).
#[derive(DeviceSend)]
pub struct PreTransformer2x32Pe4<'a>(pub &'a PreTransformerWeights);

impl<X> !Op<X> for PreTransformer2x32Pe4<'_> {}

impl<'x, E> Module<&'x HbmTensor<bf16, Chip, m![Frames64, Latent]>, E, &mut ()>
    for PreTransformer2x32Pe4<'_>
{
    type Output = HbmTensor<bf16, Chip, m![Frames64, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![Frames64, Latent]>,
    ) -> Self::Output {
        run_pre_transformer_pe4_of::<Frames64, KeyFrames64, Step4, Tile64>(
            device,
            self.0,
            input,
            &self.0.rope_cos_2x32,
            &self.0.rope_sin_2x32,
            &self.0.mask_2x32,
        )
    }
}

/// 4-PE `pre_transformer` sharing ONE compiled 64-frame kernel across solo `1x64` and paired `2x32`.
#[derive(DeviceSend)]
pub struct PreTransformer64PackedPe4<'a> {
    pub weights: &'a PreTransformerWeights,
    pub rope_cos: &'a HbmTensor<bf16, Chip, m![Frames64, HalfHead32]>,
    pub rope_sin: &'a HbmTensor<bf16, Chip, m![Frames64, HalfHead32]>,
    pub mask: &'a HbmTensor<bf16, Chip, m![Frames64, KeyFrames64]>,
}

impl<'a> PreTransformer64PackedPe4<'a> {
    pub fn single(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos_64,
            rope_sin: &weights.rope_sin_64,
            mask: &weights.mask_64,
        }
    }

    pub fn pair_2x32(weights: &'a PreTransformerWeights) -> Self {
        Self {
            weights,
            rope_cos: &weights.rope_cos_2x32,
            rope_sin: &weights.rope_sin_2x32,
            mask: &weights.mask_2x32,
        }
    }
}

impl<X> !Op<X> for PreTransformer64PackedPe4<'_> {}

impl<'x, E> Module<&'x HbmTensor<bf16, Chip, m![Frames64, Latent]>, E, &mut ()>
    for PreTransformer64PackedPe4<'_>
{
    type Output = HbmTensor<bf16, Chip, m![Frames64, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![Frames64, Latent]>,
    ) -> Self::Output {
        run_pre_transformer_pe4_of::<Frames64, KeyFrames64, Step4, Tile64>(
            device,
            self.weights,
            input,
            self.rope_cos,
            self.rope_sin,
            self.mask,
        )
    }
}
