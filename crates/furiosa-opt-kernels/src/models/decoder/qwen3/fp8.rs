//! Qwen3 with block-scaled E4M3 projections: the model a launch runs in that form.

use super::Qwen3ForCausalLM;
use crate::models::decoder::BlockScaled;
use crate::models::decoder::Chunks;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// The model's axes.
pub type Dimensions = super::Dimensions<4096, 12288, 32, 4, 4096, Chunks>;

/// `num_hidden_layers`.
pub const DEPTH: usize = 36;

/// HF `Qwen3ForCausalLM` of a block-scaled E4M3 checkpoint: the model its launches run.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct ForCausalLM<Model = Qwen3ForCausalLM<Dimensions, BlockScaled<Dimensions>, DEPTH, false>>
{
    pub model: Model,
}
