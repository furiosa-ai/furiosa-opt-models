//! Llama 3, by published size: Qwen3's binding over a [`Size`] whose front takes each
//! row's query, key and value heads as projected, e.g.
//! `decoder::Model<Size<"8B">, form::Affine>`.
//!
//! - A size's [`Geometry`] is what its checkpoints declare; its [`Decode`] is how a call of it is
//!   compiled, that of the Qwen3 size of the same attention geometry.
//! - The vocabulary compiles as 131072 rows, `vocab_size` 128256 padded; the head's bias lowers the
//!   padded rows.

use super::qwen3::{self, Front};
use crate::models::decoder::{Decode, Geometry, Head, KvHeads};
use crate::ops::functional::activation::swiglu;
use crate::ops::functional::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::functional::normalization::RmsNorm;
use crate::tensor::Weight;
use crate::tensor::axis::Limit;
use crate::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;

pub mod dense;
pub mod fp8;
pub mod nvfp4;

// 128256 rows leave each of a head's slices 4008, which split only into 167 passes of 24 rows; 131072
// leave 4096, 16 passes of 256.
axes![Vocabulary = 131072, MistralVocabulary = 32768];

/// A published Llama 3 checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// The norm of every Llama 3 size: `rms_norm_eps` 1e-5.
type LlamaNorm<W, Space> = RmsNorm<
    W,
    { EPSILON },
    m![1],
    Weight<m![W], m![1], <Space as Memory>::Tensor<bf16, m![1], m![W]>>,
>;

const EPSILON: usize = 1e-5_f32.to_bits() as usize;

impl Geometry for Size<"8B"> {
    const SIZE: &'static str = "8B";
    const MODEL_TYPE: &'static str = "llama";
    type Queries = QueryWidth<4096>;
    type Hidden = geometry::Hidden<4096>;
    type Intermediate = swiglu::Intermediate<14336>;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<4>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, Space: Memory> = LlamaNorm<W, Space>;

    const LAYERS: usize = 32;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

impl Decode for Size<"8B"> {
    type Rows = Limit<64, 64>;
    type Windows = <qwen3::Size<"8B"> as Decode>::Windows;
    type Capacity = <qwen3::Size<"8B"> as Decode>::Capacity;
    type Reach = <qwen3::Size<"8B"> as Decode>::Reach;
    type Sequences = <qwen3::Size<"8B"> as Decode>::Sequences;
    type Slots = <qwen3::Size<"8B"> as Decode>::Slots;
}

/// A published Llama 3.1 checkpoint size with weights in form `FORM`: that Llama 3 size's axes,
/// under a scaled rotary spectrum.
pub struct Size31<const FORM: &'static str, const N: &'static str>;

impl<const FORM: &'static str> Geometry for Size31<FORM, "8B"> {
    const SIZE: &'static str = "8B";
    const MODEL_TYPE: &'static str = "llama";
    type Queries = <Size<"8B"> as Geometry>::Queries;
    type Hidden = <Size<"8B"> as Geometry>::Hidden;
    type Intermediate = <Size<"8B"> as Geometry>::Intermediate;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = <Size<"8B"> as Geometry>::Groups;
    type Head = Head;
    type Layers<L> = <Size<"8B"> as Geometry>::Layers<L>;
    type Norm<W: AxisName, X: Memory> = LlamaNorm<W, X>;

    const LAYERS: usize = <Size<"8B"> as Geometry>::LAYERS;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

impl<const FORM: &'static str> Decode for Size31<FORM, "8B"> {
    type Rows = <Size<"8B"> as Decode>::Rows;
    type Windows = <Size<"8B"> as Decode>::Windows;
    type Capacity = <Size<"8B"> as Decode>::Capacity;
    type Reach = <Size<"8B"> as Decode>::Reach;
    type Sequences = <Size<"8B"> as Decode>::Sequences;
    type Slots = <Size<"8B"> as Decode>::Slots;
}

/// Mistral 7B, whose tree is Llama's: Llama 3 8B's geometry over a 32768-token vocabulary.
impl Geometry for Size<"Mistral-7B"> {
    const SIZE: &'static str = "Mistral-7B";
    const MODEL_TYPE: &'static str = "mistral";
    type Queries = QueryWidth<4096>;
    type Hidden = geometry::Hidden<4096>;
    type Intermediate = swiglu::Intermediate<14336>;
    type Vocabulary = MistralVocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<4>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, Space: Memory> = LlamaNorm<W, Space>;

    const LAYERS: usize = 32;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

impl Decode for Size<"Mistral-7B"> {
    type Rows = <Size<"8B"> as Decode>::Rows;
    type Windows = <Size<"8B"> as Decode>::Windows;
    type Capacity = <Size<"8B"> as Decode>::Capacity;
    type Reach = <Size<"8B"> as Decode>::Reach;
    type Sequences = <Size<"8B"> as Decode>::Sequences;
    type Slots = <Size<"8B"> as Decode>::Slots;
}

/// Llama projects each row's query, key and value heads and rotates them unnormalized.
impl<const N: &'static str> Front for Size<N> {
    type HeadNorm<Norm> = ();

    fn slice_head_norm<T, U>(_: &(), _: impl FnOnce(&T) -> U) {}
}

impl<const FORM: &'static str, const N: &'static str> Front for Size31<FORM, N> {
    type HeadNorm<Norm> = ();

    fn slice_head_norm<T, U>(_: &(), _: impl FnOnce(&T) -> U) {}
}
