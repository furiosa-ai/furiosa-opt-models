//! Llama 3.1 8B with native E4M3 channel weights, dynamic token activations and BF16 KV.
//! Checkpoint codes are preserved; the catalog reuses the decoder family's layer composition.

use crate::models::decoder::attention::{Geometry, Head, KvHeads, qwen3};
use crate::models::decoder::{form::TokenScaled, launch};
use crate::specialize::attention::Decode;
use crate::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;

/// Llama 3.1 with preserved E4M3 channel weights and dynamic per-token E4M3 activations.
/// Source: <https://github.com/vllm-project/vllm/blob/dc1b4a6f1300003ae27f033afbdff5e2683721ce/vllm/model_executor/models/llama.py>
#[derive(DeviceSend)]
pub struct ForCausalLM<Model = launch::Model<Size, TokenScaled, Hbm>> {
    pub model: Model,
}

/// The 8B geometry with Llama 3.1's scaled rotary spectrum and position table.
pub struct Size;
type Original = super::Size<"8B">;
pub type Hidden = <Original as Geometry>::Hidden;
pub type Intermediate = <Original as Geometry>::Intermediate;
pub type Vocabulary = <Original as Geometry>::Vocabulary;
pub type Groups = <Original as Geometry>::Groups;
pub type QWidth = <Original as Geometry>::Queries;
pub const DEPTH: usize = 32;
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;

impl Geometry for Size {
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
    type Norm<W: AxisName, X: Memory> = <Original as Geometry>::Norm<W, X>;
    const LAYERS: usize = DEPTH;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

impl Decode for Size {
    type Rows = <Original as Decode>::Rows;
    type Windows = <Original as Decode>::Windows;
    type Capacity = <Original as Decode>::Capacity;
    type Reach = <Original as Decode>::Reach;
    type Sequences = <Original as Decode>::Sequences;
    type Slots = <Original as Decode>::Slots;
}

impl qwen3::Front for Size {
    type HeadNorm<Norm> = ();

    fn slice_head_norm<T, U>(_: &(), _: impl FnOnce(&T) -> U) {}
}
