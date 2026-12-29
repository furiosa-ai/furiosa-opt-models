//! Llama 3, by published size: Qwen3's binding over a [`Size`] whose front takes each
//! row's query, key and value heads as projected, e.g.
//! `decoder::Model<Size<"8B">, form::Affine>`.
//!
//! - A size's [`Geometry`] is what its checkpoints declare, and the context it is compiled for.
//! - The vocabulary compiles as 131072 rows, `vocab_size` 128256 padded; the head's bias lowers the
//!   padded rows.

use super::qwen3::Front;
use crate::models::decoder::{Chunks, Geometry, Head, KvHeads};
use crate::ops::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::normalization::RmsNorm;
use crate::ops::swiglu;
use crate::tensor::Weight;
use crate::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;

pub mod fp8;
pub mod nvfp4;

// 128256 rows leave each of a head's slices 4008, which split only into 167 passes of 24 rows; 131072
// leave 4096, 16 passes of 256.
axes![Vocabulary = 131072, MistralVocabulary = 32768];

/// A published Llama 3 checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// The norm of every Llama 3 size: `rms_norm_eps` 1e-5.
type LlamaNorm<W, X> =
    RmsNorm<W, { EPSILON }, m![1], Weight<m![W], m![1], <X as Memory>::Tensor<bf16, m![1], m![W]>>>;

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
    type Windows = Chunks;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = LlamaNorm<W, X>;

    const LAYERS: usize = 32;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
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
    type Windows = Chunks;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = LlamaNorm<W, X>;

    const LAYERS: usize = 32;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

/// Llama projects each row's query, key and value heads and rotates them unnormalized.
impl<const N: &'static str> Front for Size<N> {
    type HeadNorm<Norm> = ();
}
