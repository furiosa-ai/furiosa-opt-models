//! Llama 3.1 with native E4M3 channel weights, dynamic token activations and BF16 KV.
//! Checkpoint codes are preserved; the layers are the decoder family's.

use super::{DEPTH, Dimensions, LlamaForCausalLM};
use crate::models::decoder::TokenScaled;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// Llama 3.1 with preserved E4M3 channel weights and dynamic per-token E4M3 activations.
/// Source: <https://github.com/vllm-project/vllm/blob/dc1b4a6f1300003ae27f033afbdff5e2683721ce/vllm/model_executor/models/llama.py>
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct ForCausalLM<Model = LlamaForCausalLM<Dimensions, TokenScaled<Dimensions>, DEPTH>> {
    pub model: Model,
}
