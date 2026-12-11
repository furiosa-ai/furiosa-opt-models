//! Llama 3, by published size: Qwen3's catalog binding over a [`Size`] whose front takes each
//! row's query, key and value heads as projected, e.g.
//! `launch::Model<Size<"8B">, form::Affine>`.
//!
//! - A size's [`Geometry`] is what its checkpoints declare; its [`Decode`] is how a call of it is
//!   compiled, that of the Qwen3 size of the same attention geometry.
//! - The vocabulary compiles as 131072 rows, `vocab_size` 128256 padded; the head's bias lowers the
//!   padded rows.

use std::io;

use serde::Deserialize;

use super::qwen3::{self, Front};
use super::{Config, Geometry, Head, KvHeads};
use crate::models::Family;
use crate::models::config::{self, Absent, Disabled, Quantization, decoder, scaling::Spectrum};
use crate::ops::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::normalization::RmsNorm;
use crate::ops::swiglu;
use crate::specialize::attention::Decode;
use crate::tensor::axis::Limit;
use crate::tensor::form::Weight;
use crate::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;

pub mod fp8;
pub mod nvfp4;

// 128256 rows leave each of a head's slices 4008, which split only into 167 passes of 24 rows; 131072
// leave 4096, 16 passes of 256.
axes![Vocabulary = 131072, MistralVocabulary = 32768];

/// A published Llama 3 checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// Llama-3-8B BF16 single-layer block (`Intermediate = 14336`) executed by `@generated` schedule.
pub type Block =
    crate::schedule::decoder::block::DecoderBlock<<Size<"8B"> as Geometry>::Intermediate, EPSILON>;

impl Block {
    /// Runs this Llama-8B decoder layer through the `furiosa-opt-core` `@generated` schedule.
    pub fn forward_scheduled(
        &self,
        device: &mut Device,
        state: &mut crate::schedule::decoder::block::BlockState<'_>,
        x: &crate::schedule::decoder::block::BlockRows,
        live: &crate::tensor::scalar::Value,
    ) -> crate::schedule::decoder::block::BlockRows {
        crate::schedule::generated::llama_block::llama_block_step(
            device,
            self,
            state,
            &crate::schedule::decoder::block::LiveRows { rows: x, live },
        )
    }
}

/// The norm of every Llama 3 size: `rms_norm_eps` 1e-5.
type LlamaNorm<W, X> =
    RmsNorm<W, { EPSILON }, m![1], Weight<m![W], m![1], <X as Memory>::Tensor<bf16, m![1], m![W]>>>;

const EPSILON: usize = 1e-5_f32.to_bits() as usize;

impl Geometry for Size<"8B"> {
    const SIZE: &'static str = "8B";
    const FAMILY: &'static str = "llama";
    type Queries = QueryWidth<4096>;
    type Hidden = geometry::Hidden<4096>;
    type Intermediate = swiglu::Intermediate<14336>;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<4>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = LlamaNorm<W, X>;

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

/// Mistral 7B, whose tree is Llama's: Llama 3 8B's geometry over a 32768-token vocabulary.
impl Geometry for Size<"Mistral-7B"> {
    const SIZE: &'static str = "Mistral-7B";
    const FAMILY: &'static str = "mistral";
    type Queries = QueryWidth<4096>;
    type Hidden = geometry::Hidden<4096>;
    type Intermediate = swiglu::Intermediate<14336>;
    type Vocabulary = MistralVocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<4>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = LlamaNorm<W, X>;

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
}

/// Family-specific fields of a BF16 Llama or Mistral checkpoint.
#[derive(Deserialize)]
pub struct Extra {
    #[serde(flatten, deserialize_with = "config::flattened")]
    rotary: decoder::Rotary,
    #[serde(default)]
    attention_bias: Disabled,
    #[serde(default)]
    mlp_bias: Disabled,
    #[serde(default)]
    sliding_window: Absent,
}

/// Family-specific fields shared by quantized Llama 3.1 checkpoints.
#[derive(Deserialize)]
pub struct Quantized {
    #[serde(flatten, deserialize_with = "config::flattened")]
    pub(super) rotary: Spectrum,
    #[serde(flatten, deserialize_with = "config::flattened")]
    pub(super) activation: decoder::Activation<"silu">,
    #[serde(default)]
    pub(super) attention_bias: Disabled,
    #[serde(default)]
    pub(super) mlp_bias: Disabled,
    #[serde(default)]
    pub(super) sliding_window: Absent,
    pub(super) quantization_config: Option<Quantization>,
}

impl Quantized {
    pub(super) fn check<G: Geometry>(hf: &Config<G, Self>) -> io::Result<()> {
        let Self {
            rotary,
            activation: decoder::Activation,
            attention_bias: Disabled,
            mlp_bias: Disabled,
            sliding_window: Absent,
            ..
        } = &hf.extra;
        hf.check()?;
        config::compiled("vocab_size", hf.vocab_size(), 128256)?;
        rotary.bind::<Head, Head>()?;
        Ok(())
    }
}

impl<const N: &'static str> TryFrom<Config<Self, Extra>> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(hf: Config<Self, Extra>) -> io::Result<Self> {
        hf.check()?;
        let Extra {
            rotary: decoder::Rotary(_),
            attention_bias: Disabled,
            mlp_bias: Disabled,
            sliding_window: Absent,
        } = hf.extra;
        Ok(Size)
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Config<Self, Extra>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::{Checkpoint, Load};
    use crate::models::decoder::{form, launch};
    use crate::tensor::memory::Hbm;

    /// Llama-3-8B's published config selects the size; a scaled spectrum is refused.
    #[test]
    fn parses_the_published_config() {
        let mut config = serde_json::json!({
            "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
            "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 128256,
            "rms_norm_eps": 1e-5, "max_position_embeddings": 8192, "rope_scaling": null,
            "rope_theta": 500000.0, "tie_word_embeddings": false, "attention_bias": false,
        });
        assert!(Size::<"8B">::parse(&config).is_ok());
        config["rope_scaling"] = serde_json::json!({
            "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        });
        let error = Size::<"8B">::parse(&config).err().expect("refused");
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
    }

    /// Mistral-7B-v0.3's published config selects the Mistral size; v0.1's sliding window is
    /// refused.
    #[test]
    fn parses_the_published_mistral_config() {
        let mut config = serde_json::json!({
            "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
            "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 32768,
            "rms_norm_eps": 1e-5, "max_position_embeddings": 32768, "rope_theta": 1000000.0,
            "sliding_window": null, "tie_word_embeddings": false,
        });
        assert!(Size::<"Mistral-7B">::parse(&config).is_ok());
        config["sliding_window"] = 4096.into();
        let error = Size::<"Mistral-7B">::parse(&config).err().expect("refused");
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
    }

    /// The causal root and the BF16 instance of the catalog load from a checkpoint.
    #[test]
    fn causal_model_loads() {
        fn loads<T: for<'a> Load<&'a Checkpoint>>() {}
        loads::<launch::Model<Size<"8B">, form::Affine>>();
        loads::<qwen3::Catalog<Size<"8B">, form::Affine, bf16, Hbm>>();
        loads::<launch::Model<Size<"Mistral-7B">, form::Affine>>();
        loads::<qwen3::Catalog<Size<"Mistral-7B">, form::Affine, bf16, Hbm>>();
    }
}
