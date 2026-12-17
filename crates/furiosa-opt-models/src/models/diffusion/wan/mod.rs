//! Wan 2.1 T2V 14B and Wan 2.2 T2V A14B text-to-video components.

use crate::load::{Checkpoint, Context, LoadError};
use crate::models::Family;
use crate::models::config::{self, Absent, Constant, Enabled, Literal, Size};
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::{Parallel, Parallelism};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::io;

pub use inputs::{Experts, Inputs, Weights};

pub mod attention;
pub mod block;
mod ffn;
mod inputs;
mod modulation;
mod normalization;
pub mod positions;
mod readout;
mod residual;
pub mod sampling;
pub mod stages;
pub mod text;
pub mod video;

/// The complete 14B transformer, including each block's learned modulation.
///
/// Source: https://github.com/huggingface/diffusers/blob/f27949dad9f88a34eb22ff80956bbbb940cdbd2b/src/diffusers/models/transformers/transformer_wan.py
#[derive(crate::load::Load)]
pub struct Transformer<X: Memory = Hbm> {
    #[load(rename = "")]
    pub stages: stages::Stages,
    pub blocks: [block::Block<X>; LAYERS],
}

/// Four chip coordinates for the token-sharded transformer.
pub type Chips = <Parallel<4> as Parallelism>::Chip;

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
const PATCH: [usize; 3] = [1, 2, 2];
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

/// Read a checkpoint matrix with axes S in order E, then give its contiguous
/// axes their model names R. Only E changes the order of the elements.
fn reordered<D: MaterializableScalar, S: M, E: M, R: M>(
    cx: &mut Context<'_>,
    source: &Checkpoint,
) -> Result<HostTensor<D, R>, LoadError> {
    cx.compare(source)?;
    let host = source.host::<D, S, E>(cx)?;
    HostTensor::try_from(host.into_buffer()).map_err(|error| LoadError::InvalidData {
        name: cx.name(),
        reason: error.to_string(),
    })
}

fn located(name: &str, error: io::Error) -> LoadError {
    let name = name.into();
    let reason = error.to_string();
    match error.kind() {
        io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
        _ => LoadError::InvalidData { name, reason },
    }
}
