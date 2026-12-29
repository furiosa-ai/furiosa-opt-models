//! Qwen3-8B with block-scaled E4M3 projections: the model a launch runs in that form.

use super::{QueryHeads, Qwen3ForCausalLM, Size};
use crate::models::decoder::form::BlockScaled;
use crate::models::decoder::{Geometry, Head};
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

const _: () =
    assert!(QueryHeads::<Size<"8B">>::SIZE * Head::SIZE == <Size<"8B"> as Geometry>::Queries::SIZE);

pub const DEPTH: usize = 36;

/// HF `Qwen3ForCausalLM` of a block-scaled E4M3 Qwen3-8B checkpoint: the model its launches run.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct ForCausalLM<Model = Qwen3ForCausalLM<Size<"8B">, BlockScaled, DEPTH, false>> {
    pub model: Model,
}
