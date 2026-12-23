//! Qwen3-8B with block-scaled E4M3 projections: the catalog model a launch runs in that form.

use super::{QueryHeads, Size};
use crate::models::decoder::attention::Head;
use crate::models::decoder::attention::extra_large::QWidth;
use crate::models::decoder::form::BlockScaled;
use crate::models::decoder::launch;
use crate::tensor::memory::Hbm;
use furiosa_opt_std::prelude::*;

const _: () = assert!(QueryHeads::<Size<"8B">>::SIZE * Head::SIZE == QWidth::SIZE);

/// HF `Qwen3ForCausalLM` of a block-scaled E4M3 Qwen3-8B checkpoint: the model its launches run.
#[derive(DeviceSend)]
pub struct ForCausalLM<Model = launch::Model<Size<"8B">, BlockScaled, Hbm>> {
    pub model: Model,
}
