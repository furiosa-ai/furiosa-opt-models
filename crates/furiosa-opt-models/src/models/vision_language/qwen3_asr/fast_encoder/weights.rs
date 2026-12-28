//! Weight structs and checkpoint loader for the 8-PE fused Qwen3-ASR audio encoder.

use furiosa_opt_std::prelude::*;

use super::gemm_single::PackedLinear;
use super::layer_norm::FastLayerNorm;
use super::types::{
    CHUNK_OUT_ROWS, ConvCh, Flat, Freq16, Freq64, Head64, Inner, Intermediate, LAYERS, Layers24,
    Ln4, Mel, PackedConv2dT4, Patch16, Phases16, Projected, Qkv3072, STORED_CH, Tap3, Text, Width,
};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::convolution::asr_conv::{load_p3_and_conv1_weights, pack_conv2d_t4};
use crate::tensor::parallel::Chip;

#[derive(DeviceSend)]
pub struct FastAsrLayerWeights {
    pub qkv: PackedLinear<Width, Qkv3072, 384, 32>,
    pub out_proj: PackedLinear<Inner, Width, 512, 32>,
    pub fc1: PackedLinear<Width, Intermediate, 512, 32>,
    pub fc2: PackedLinear<Intermediate, Width, 512, 32>,
}

#[derive(DeviceSend)]
pub struct FastAsrFrontendWeights {
    pub p3_weight:
        HbmTensor<bf16, Chip, m![Freq64 / 8, Mel / 16, Freq64 % 8, Patch16, Tap3, Mel % 16]>,
    pub conv1_weight: HbmTensor<bf16, Chip, m![ConvCh / 64, ConvCh % 64, Patch16]>,
    pub conv1_bias: HbmTensor<f32, Chip, m![ConvCh]>,
    pub conv2: PackedConv2dT4,
    pub conv3: PackedConv2dT4,
    pub conv_out: PackedLinear<Flat, Width, 512, 64>,
    pub positions: HbmTensor<bf16, Chip, m![Phases16, Width]>,
}

#[derive(DeviceSend)]
pub struct FastAsrEncoderWeights {
    pub frontend: FastAsrFrontendWeights,
    pub ln_all: HbmTensor<bf16, Chip, m![Width / 32, Layers24, Ln4, Width % 32]>,
    pub qkv_b_all: HbmTensor<bf16, Chip, m![Qkv3072 / 192, Layers24, Qkv3072 % 192]>,
    pub out_b_all: HbmTensor<bf16, Chip, m![Width / 32, Layers24, Width % 32]>,
    pub fc1_b_all: HbmTensor<bf16, Chip, m![Intermediate / 128, Layers24, Intermediate % 128]>,
    pub fc2_b_all: HbmTensor<bf16, Chip, m![Width / 32, Layers24, Width % 32]>,
    pub layers: [FastAsrLayerWeights; LAYERS],
    pub ln_post: FastLayerNorm,
    pub linear_1: PackedLinear<Width, Projected, 256, 32>,
    pub linear_2: PackedLinear<Projected, Text, 512, 32>,
}

struct LayerHostParams {
    ln1_w: Vec<bf16>,
    ln1_b: Vec<bf16>,
    ln2_w: Vec<bf16>,
    ln2_b: Vec<bf16>,
    qkv_b: Vec<bf16>,
    out_b: Vec<bf16>,
    fc1_b: Vec<bf16>,
    fc2_b: Vec<bf16>,
}

macro_rules! load_packed_bias_table {
    ($cx:expr, $field:literal, $src:expr, $ax:ident, $blk:literal) => {
        $cx.field($field, "", |cx| {
            HbmTensor::load(
                cx,
                HostTensor::<bf16, m![$ax / $blk, Layers24, $ax % $blk]>::from_vec(
                    pack_layer_blocks(&$src, $ax::SIZE, $blk),
                ),
            )
        })
    };
}

impl Load<&Checkpoint> for FastAsrEncoderWeights {
    fn load(cx: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        let (frontend, layers, ln_all, qkv_b_all, out_b_all, fc1_b_all, fc2_b_all, ln_post) = cx
            .field("audio_tower", "audio_tower", |cx| {
                let frontend = load_frontend_weights(cx, from)?;
                let mut ln1_w = Vec::with_capacity(LAYERS * Width::SIZE);
                let mut ln1_b = Vec::with_capacity(LAYERS * Width::SIZE);
                let mut ln2_w = Vec::with_capacity(LAYERS * Width::SIZE);
                let mut ln2_b = Vec::with_capacity(LAYERS * Width::SIZE);
                let mut qkv_b = Vec::with_capacity(LAYERS * Qkv3072::SIZE);
                let mut out_b = Vec::with_capacity(LAYERS * Width::SIZE);
                let mut fc1_b = Vec::with_capacity(LAYERS * Intermediate::SIZE);
                let mut fc2_b = Vec::with_capacity(LAYERS * Width::SIZE);
                let layers = cx.field("layers", "layers", |cx| {
                    let mut v = Vec::with_capacity(LAYERS);
                    for i in 0..LAYERS {
                        let key = i.to_string();
                        let (lw, lhp) = cx.field(&key, &key, |cx| load_layer_weights(cx, from))?;
                        ln1_w.extend_from_slice(&lhp.ln1_w);
                        ln1_b.extend_from_slice(&lhp.ln1_b);
                        ln2_w.extend_from_slice(&lhp.ln2_w);
                        ln2_b.extend_from_slice(&lhp.ln2_b);
                        qkv_b.extend_from_slice(&lhp.qkv_b);
                        out_b.extend_from_slice(&lhp.out_b);
                        fc1_b.extend_from_slice(&lhp.fc1_b);
                        fc2_b.extend_from_slice(&lhp.fc2_b);
                        v.push(lw);
                    }
                    Ok(v.try_into().ok().expect("exact layer count"))
                })?;

                // Pack all 4 LN tables block-contiguously `[Width/32, Layers24, Ln4, Width%32]`
                // and transpose linear biases `[O/BLK, Layers24, O%BLK]` so prologue hoisting
                // reads 1 contiguous block per slice instead of 24 tiny 64B strided scatters.
                let mut ln_packed = Vec::with_capacity(LAYERS * 4 * Width::SIZE);
                for b in 0..Width::SIZE / 32 {
                    for l in 0..LAYERS {
                        let base = l * Width::SIZE + b * 32;
                        ln_packed.extend_from_slice(&ln1_w[base..base + 32]);
                        ln_packed.extend_from_slice(&ln1_b[base..base + 32]);
                        ln_packed.extend_from_slice(&ln2_w[base..base + 32]);
                        ln_packed.extend_from_slice(&ln2_b[base..base + 32]);
                    }
                }

                let ln_all = cx.field("ln_all", "", |cx| {
                    HbmTensor::load(
                        cx,
                        HostTensor::<bf16, m![Width / 32, Layers24, Ln4, Width % 32]>::from_vec(
                            ln_packed,
                        ),
                    )
                })?;
                let qkv_b_all = load_packed_bias_table!(cx, "qkv_b_all", qkv_b, Qkv3072, 192)?;
                let out_b_all = load_packed_bias_table!(cx, "out_b_all", out_b, Width, 32)?;
                let fc1_b_all = load_packed_bias_table!(cx, "fc1_b_all", fc1_b, Intermediate, 128)?;
                let fc2_b_all = load_packed_bias_table!(cx, "fc2_b_all", fc2_b, Width, 32)?;
                let ln_post = cx.field("ln_post", "ln_post", |cx| FastLayerNorm::load(cx, from))?;
                Ok((
                    frontend, layers, ln_all, qkv_b_all, out_b_all, fc1_b_all, fc2_b_all, ln_post,
                ))
            })?;
        let (linear_1, linear_2) = cx.field("projector", "multi_modal_projector", |cx| {
            let linear_1 = cx.field("linear_1", "linear_1", |cx| {
                PackedLinear::<Width, Projected, 256, 32>::load_scaled(cx, from, 1.0)
            })?;
            let linear_2 = cx.field("linear_2", "linear_2", |cx| {
                PackedLinear::<Projected, Text, 512, 32>::load_scaled(cx, from, 0.5)
            })?;
            Ok((linear_1, linear_2))
        })?;
        Ok(Self {
            frontend,
            ln_all,
            qkv_b_all,
            out_b_all,
            fc1_b_all,
            fc2_b_all,
            layers,
            ln_post,
            linear_1,
            linear_2,
        })
    }
}

fn pack_layer_blocks(src: &[bf16], dim: usize, blk: usize) -> Vec<bf16> {
    let mut dst = Vec::with_capacity(LAYERS * dim);
    for b in 0..dim / blk {
        for l in 0..LAYERS {
            let base = l * dim + b * blk;
            dst.extend_from_slice(&src[base..base + blk]);
        }
    }
    dst
}

fn load_ln_pair(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    label: &str,
    scope: &str,
) -> Result<(Vec<bf16>, Vec<bf16>), LoadError> {
    cx.field(label, scope, |cx| {
        let w = cx.field("weight", "weight", |cx| cx.floats(from, &[Width::SIZE]))?;
        let b = cx.field("bias", "bias", |cx| cx.floats(from, &[Width::SIZE]))?;
        Ok((
            w.into_iter().map(bf16::from_f32).collect(),
            b.into_iter().map(bf16::from_f32).collect(),
        ))
    })
}

fn load_proj_wb(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    name: &str,
) -> Result<(Vec<f32>, Vec<f32>), LoadError> {
    cx.field(name, name, |cx| {
        Ok((
            cx.field("weight", "weight", |cx| {
                cx.floats(from, &[Width::SIZE, Width::SIZE])
            })?,
            cx.field("bias", "bias", |cx| cx.floats(from, &[Width::SIZE]))?,
        ))
    })
}

fn load_linear_with_bias<I: AxisName, O: AxisName, const NS: usize, const KS: usize>(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    name: &str,
    scale: f32,
) -> Result<(PackedLinear<I, O, NS, KS>, Vec<bf16>), LoadError> {
    cx.field(name, name, |cx| {
        let b = cx.field("bias", "bias", |cx| cx.floats(from, &[O::SIZE]))?;
        let p = PackedLinear::<I, O, NS, KS>::load_scaled(cx, from, scale)?;
        Ok((p, b.into_iter().map(bf16::from_f32).collect()))
    })
}

fn load_layer_weights(
    cx: &mut Context<'_>,
    from: &Checkpoint,
) -> Result<(FastAsrLayerWeights, LayerHostParams), LoadError> {
    let (ln1_w, ln1_b) = load_ln_pair(cx, from, "ln1", "self_attn_layer_norm")?;

    let q_scale = 1.0_f32 / (Head64::SIZE as f32).sqrt();
    let (qw, qb, kw, kb, vw, vb) = cx.field("self_attn", "self_attn", |cx| {
        let (qw, qb) = load_proj_wb(cx, from, "q_proj")?;
        let (kw, kb) = load_proj_wb(cx, from, "k_proj")?;
        let (vw, vb) = load_proj_wb(cx, from, "v_proj")?;
        Ok((qw, qb, kw, kb, vw, vb))
    })?;

    // Exact zero-padding layout: `[HeadCl(2), Head8(8), Qkv3(3), Head64(64)]` = 3072 outputs.
    let qkv_b_fn = |o: usize| {
        let h = o / 192;
        let rem = o % 192;
        let slot = rem / 64;
        let d = rem % 64;
        let orig_row = h * 64 + d;
        match slot {
            0 => qb[orig_row] * q_scale,
            1 => kb[orig_row],
            _ => vb[orig_row],
        }
    };
    let qkv_b: Vec<bf16> = (0..Qkv3072::SIZE)
        .map(|o| bf16::from_f32(qkv_b_fn(o)))
        .collect();
    let qkv = cx.field("qkv", "", |cx| {
        PackedLinear::<Width, Qkv3072, 384, 32>::pack(
            cx,
            |o, i| {
                let h = o / 192;
                let rem = o % 192;
                let slot = rem / 64;
                let d = rem % 64;
                let orig_row = h * 64 + d;
                match slot {
                    0 => qw[orig_row * Width::SIZE + i] * q_scale,
                    1 => kw[orig_row * Width::SIZE + i],
                    _ => vw[orig_row * Width::SIZE + i],
                }
            },
            qkv_b_fn,
        )
    })?;

    let (out_proj, out_b) = cx.field("self_attn", "self_attn", |cx| {
        load_linear_with_bias::<Inner, Width, 512, 32>(cx, from, "out_proj", 1.0)
    })?;
    let (ln2_w, ln2_b) = load_ln_pair(cx, from, "ln2", "final_layer_norm")?;
    let (fc1, fc1_b) = load_linear_with_bias::<Width, Intermediate, 512, 32>(cx, from, "fc1", 1.0)?;
    let (fc2, fc2_b) = load_linear_with_bias::<Intermediate, Width, 512, 32>(cx, from, "fc2", 0.5)?;

    Ok((
        FastAsrLayerWeights {
            qkv,
            out_proj,
            fc1,
            fc2,
        },
        LayerHostParams {
            ln1_w,
            ln1_b,
            ln2_w,
            ln2_b,
            qkv_b,
            out_b,
            fc1_b,
            fc2_b,
        },
    ))
}

fn load_frontend_weights(
    cx: &mut Context<'_>,
    from: &Checkpoint,
) -> Result<FastAsrFrontendWeights, LoadError> {
    let (p3_weight, conv1_weight, conv1_bias) = load_p3_and_conv1_weights(cx, from)?;
    let conv2 = cx.field("conv2d2", "conv2d2", |cx| pack_conv2d_t4(cx, from, 0.5))?;
    let conv3 = cx.field("conv2d3", "conv2d3", |cx| pack_conv2d_t4(cx, from, 0.5))?;

    let conv_out = cx.field("conv_out", "conv_out", |cx| {
        let w = cx.field("weight", "weight", |cx| {
            cx.floats(from, &[Width::SIZE, STORED_CH * Freq16::SIZE])
        })?;
        PackedLinear::<Flat, Width, 512, 64>::pack(
            cx,
            |o, flat_i| {
                let block = flat_i / (Freq16::SIZE * 64);
                let rem = flat_i % (Freq16::SIZE * 64);
                let f = rem / 64;
                let ch_in_block = rem % 64;
                let ch = block * 64 + ch_in_block;
                if ch < STORED_CH {
                    w[o * (STORED_CH * Freq16::SIZE) + ch * Freq16::SIZE + f] * 0.5
                } else {
                    0.0
                }
            },
            |_| 0.0,
        )
    })?;

    let half = Width::SIZE / 2;
    let increment = (10000.0_f64).ln() / (half - 1) as f64;
    let mut pos = vec![bf16::from_f32(0.0); Phases16::SIZE * Width::SIZE];
    for t in 0..CHUNK_OUT_ROWS {
        for ch in 0..Width::SIZE {
            let inv = (-increment * (ch % half) as f64).exp() as f32;
            let scaled = (t as f32) * inv;
            let val = if ch < half {
                scaled.sin()
            } else {
                scaled.cos()
            };
            pos[t * Width::SIZE + ch] = bf16::from_f32(val);
        }
    }
    let positions = cx.field("positions", "", |cx| {
        HbmTensor::load(cx, HostTensor::<bf16, m![Phases16, Width]>::from_vec(pos))
    })?;

    Ok(FastAsrFrontendWeights {
        p3_weight,
        conv1_weight,
        conv1_bias,
        conv2,
        conv3,
        conv_out,
        positions,
    })
}
