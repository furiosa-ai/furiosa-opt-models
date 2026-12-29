//! Llama 3.1 8B with native E4M3 channel weights, dynamic token activations and BF16 KV.
//! Checkpoint codes are preserved; the layers are the decoder family's.

use crate::models::decoder::{self, Decode, Geometry, Head, KvHeads, form::TokenScaled, qwen3};
use crate::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;

/// Llama 3.1 with preserved E4M3 channel weights and dynamic per-token E4M3 activations.
/// Source: <https://github.com/vllm-project/vllm/blob/dc1b4a6f1300003ae27f033afbdff5e2683721ce/vllm/model_executor/models/llama.py>
#[derive(DeviceSend)]
pub struct ForCausalLM<Model = decoder::Model<Size<"8B">, TokenScaled, Hbm>> {
    pub model: Model,
}

/// A published channel-scaled FP8 Llama 3.1 checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;
type Original = super::Size<"8B">;
pub type Hidden = <Original as Geometry>::Hidden;
pub type Intermediate = <Original as Geometry>::Intermediate;
pub type Vocabulary = <Original as Geometry>::Vocabulary;
pub type Groups = <Original as Geometry>::Groups;
pub type QWidth = <Original as Geometry>::Queries;
pub const DEPTH: usize = 32;
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;

impl Geometry for Size<"8B"> {
    const SIZE: &'static str = "8B";
    const MODEL_TYPE: &'static str = "llama";
    type Queries = QWidth;
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = Groups;
    type Head = Head;
    type Layers<L> = [L; DEPTH];
    type Norm<W: AxisName, Space: Memory> = <Original as Geometry>::Norm<W, Space>;
    const LAYERS: usize = DEPTH;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

impl Decode for Size<"8B"> {
    type Rows = <Original as Decode>::Rows;
    type Windows = <Original as Decode>::Windows;
    type Capacity = <Original as Decode>::Capacity;
    type Reach = <Original as Decode>::Reach;
    type Sequences = <Original as Decode>::Sequences;
    type Slots = <Original as Decode>::Slots;
}

impl qwen3::Front for Size<"8B"> {
    type HeadNorm<Norm> = ();

    fn slice_head_norm<T, U>(_: &(), _: impl FnOnce(&T) -> U) {}
}
