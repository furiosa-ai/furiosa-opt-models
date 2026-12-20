//! Wan transformer weight tree, block mathematics and learned boundaries.

use super::{Chips, PATCH, reordered};
use crate::models::{
    Family,
    config::{self, Absent, Constant, Enabled, Literal, Size},
};
use crate::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::io;

pub mod attention;
pub mod block;
mod ffn;
mod modulation;
mod normalization;
pub mod positions;
pub(super) mod readout;
mod residual;
pub mod stages;

/// The complete 14B transformer, including each block's learned modulation.
///
/// Source: https://github.com/huggingface/diffusers/blob/f27949dad9f88a34eb22ff80956bbbb940cdbd2b/src/diffusers/models/transformers/transformer_wan.py
#[derive(crate::load::Load)]
pub struct Transformer<X: Memory = Hbm> {
    #[load(rename = "")]
    pub stages: stages::Stages,
    pub blocks: [block::Block<X>; LAYERS],
}

axes![Heads = 40, Head = 128, Expanded = 13824];

/// The transformer feature width, with every attention head in order.
#[derive(Clone, Debug)]
pub struct Hidden;

impl AxisName for Hidden {
    const NAME: Ident = Ident::new("Hidden");
    const SIZE: usize = Heads::SIZE * Head::SIZE;
}

/// Number of transformer blocks in the 14B model.
pub const LAYERS: usize = 40;
const CHANNELS: usize = 16;
const TEXT: usize = 4096;
const FREQUENCY: usize = 256;
const ROTARY_LENGTH: usize = 1024;
const EPSILON: f32 = 1e-6;

/// The shared configuration of a 14B Wan transformer.
#[derive(Clone, Copy, Debug)]
pub struct Config;

/// Transformer configuration in a Diffusers checkpoint.
#[derive(Deserialize)]
pub struct TransformerHf {
    #[serde(rename = "_class_name")]
    class: Literal<"WanTransformer3DModel">,
    attention_head_dim: Size<Head>,
    cross_attn_norm: Enabled,
    eps: f32,
    ffn_dim: Size<Expanded>,
    freq_dim: Constant<FREQUENCY>,
    in_channels: Constant<CHANNELS>,
    num_attention_heads: Size<Heads>,
    num_layers: Constant<LAYERS>,
    out_channels: Constant<CHANNELS>,
    patch_size: [usize; 3],
    qk_norm: Literal<"rms_norm_across_heads">,
    rope_max_seq_len: Constant<ROTARY_LENGTH>,
    text_dim: Constant<TEXT>,
    #[serde(default)]
    added_kv_proj_dim: Absent,
    #[serde(default)]
    image_dim: Absent,
    #[serde(default)]
    pos_embed_seq_len: Absent,
    #[serde(default)]
    quantization_config: Absent,
}

impl TryFrom<TransformerHf> for Config {
    type Error = io::Error;

    fn try_from(value: TransformerHf) -> io::Result<Self> {
        let TransformerHf {
            class: Literal,
            attention_head_dim: Size { .. },
            cross_attn_norm: Enabled,
            eps,
            ffn_dim: Size { .. },
            freq_dim: Constant,
            in_channels: Constant,
            num_attention_heads: Size { .. },
            num_layers: Constant,
            out_channels: Constant,
            patch_size,
            qk_norm: Literal,
            rope_max_seq_len: Constant,
            text_dim: Constant,
            added_kv_proj_dim: Absent,
            image_dim: Absent,
            pos_embed_seq_len: Absent,
            quantization_config: Absent,
        } = value;
        config::compiled("patch_size", patch_size, PATCH)?;
        config::compiled("eps", eps, EPSILON)?;
        Ok(Self)
    }
}

impl Family for Config {
    type Hf = TransformerHf;
}
