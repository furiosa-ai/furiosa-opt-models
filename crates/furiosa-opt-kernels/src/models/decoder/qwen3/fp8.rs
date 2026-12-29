//! Qwen3-8B with block-scaled E4M3 projections: the model a launch runs in that form.

use super::{QueryHeads, Size};
use crate::models::decoder::form::BlockScaled;
use crate::models::decoder::{self, Geometry, Head};
use crate::tensor::memory::{Dram, Transfer};
use furiosa_opt_std::prelude::*;

const _: () =
    assert!(QueryHeads::<Size<"8B">>::SIZE * Head::SIZE == <Size<"8B"> as Geometry>::Queries::SIZE);

/// HF `Qwen3ForCausalLM` of a block-scaled E4M3 Qwen3-8B checkpoint: the model its launches run.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct ForCausalLM<Model = decoder::Model<Size<"8B">, BlockScaled, Dram>> {
    pub model: Model,
}
