//! Llama 3, by published size: Qwen3's binding over a [`Size`] that takes each row's
//! query, key and value heads as projected, e.g.
//! `LlamaForCausalLM<Size<"8B">, form::Affine, 32>`.
//!
//! - A size's [`Geometry`] is what its checkpoints declare, and the context it is compiled for.
//! - The vocabulary compiles as 131072 rows, `vocab_size` 128256 padded; the head's bias lowers the
//!   padded rows.

use crate::models::decoder::{self, Chunks, Geometry, Head, KvHeads};
use crate::ops::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::swiglu;
use furiosa_opt_std::prelude::*;

pub mod fp8;
pub mod nvfp4;

// 128256 rows leave each of a head's slices 4008, which split only into 167 passes of 24 rows; 131072
// leave 4096, 16 passes of 256.
axes![Vocabulary = 131072, MistralVocabulary = 32768];

/// A published Llama 3 checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// `rms_norm_eps` 1e-5, as the bits of the FP32 nearest to it.
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;

impl Geometry for Size<"8B"> {
    type Queries = QueryWidth<4096>;
    type Hidden = geometry::Hidden<4096>;
    type Intermediate = swiglu::Intermediate<14336>;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<4>;
    type Head = Head;
    type Windows = Chunks;
}

/// Mistral 7B, whose tree is Llama's: Llama 3 8B's geometry over a 32768-token vocabulary.
impl Geometry for Size<"Mistral-7B"> {
    type Queries = QueryWidth<4096>;
    type Hidden = geometry::Hidden<4096>;
    type Intermediate = swiglu::Intermediate<14336>;
    type Vocabulary = MistralVocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<4>;
    type Head = Head;
    type Windows = Chunks;
}

/// Llama's causal model of `N` layers over `S`'s axes in form `P`: each row's query and key heads
/// rotate as projected, unnormalized.
pub type LlamaForCausalLM<S, P, const N: usize> = decoder::Model<S, P, (), N, EPSILON>;
