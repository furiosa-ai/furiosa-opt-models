//! Llama 3, by published size: Qwen3's catalog binding over a [`Size`] whose front takes each
//! row's query, key and value heads as projected, e.g.
//! `launch::Model<Size<"8B">, form::Affine>`.
//!
//! - A size's [`Geometry`] and the [`decoder::Attention`] of its heads are what its checkpoints
//!   declare; its [`Decode`] is how a call of it is compiled, that of the Qwen3 size of the same
//!   attention geometry.
//! - The vocabulary compiles as 131072 rows, `vocab_size` 128256 padded; the head's bias lowers the
//!   padded rows.

use std::io;

use serde::Deserialize;

use super::qwen3::{self, Front};
use super::{Geometry, Head, KvHeads};
use crate::models::{Family, config, decoder, vocabulary};
use crate::ops::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::normalization::RmsNorm;
use crate::ops::swiglu;
use crate::specialize::attention::Decode;
use crate::tensor::axis::Limit;
use crate::tensor::form::Weight;
use crate::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;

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
    const FAMILY: &'static str = "llama";
    type Hidden = geometry::Hidden<4096>;
    type Intermediate = swiglu::Intermediate<14336>;
    type Vocabulary = Vocabulary;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = LlamaNorm<W, X>;

    const LAYERS: usize = 32;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

impl decoder::Attention for Size<"8B"> {
    type Heads = KvHeads;
    type Head = Head;
    type Groups = QueryGroups<4>;
    type QueryWidth = QueryWidth<4096>;
    type KvWidth = geometry::KvWidth<{ KvHeads::SIZE * Head::SIZE }>;
    type Rotated = Head;
    type Windows = <Self as Decode>::Windows;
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
    type Hidden = geometry::Hidden<4096>;
    type Intermediate = swiglu::Intermediate<14336>;
    type Vocabulary = MistralVocabulary;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = LlamaNorm<W, X>;

    const LAYERS: usize = 32;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

impl decoder::Attention for Size<"Mistral-7B"> {
    type Heads = <Size<"8B"> as decoder::Attention>::Heads;
    type Head = <Size<"8B"> as decoder::Attention>::Head;
    type Groups = <Size<"8B"> as decoder::Attention>::Groups;
    type QueryWidth = <Size<"8B"> as decoder::Attention>::QueryWidth;
    type KvWidth = <Size<"8B"> as decoder::Attention>::KvWidth;
    type Rotated = <Size<"8B"> as decoder::Attention>::Rotated;
    type Windows = <Size<"8B"> as decoder::Attention>::Windows;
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

/// What a Llama checkpoint's config declares that its size fixes, and the features the sizes do
/// not serve.
#[derive(Deserialize)]
pub struct Config {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: Option<usize>,
    vocab_size: usize,
    rms_norm_eps: f64,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(flatten, deserialize_with = "config::flattened")]
    _rotary: config::decoder::Rotary,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    sliding_window: Option<usize>,
}

/// A config is of a size when it declares the size's values, at most its compiled vocabulary rows,
/// and none of the features the size does not serve. A longer declared context is served up to the
/// compiled one, the window the paging constants hold.
impl<const N: &'static str> TryFrom<Config> for Size<N>
where
    Self: Geometry + decoder::Attention,
{
    type Error = io::Error;

    fn try_from(config: Config) -> io::Result<Self> {
        let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
        let heads = <Self as decoder::Attention>::Heads::SIZE;
        // Transformers derives an absent `head_dim` from the hidden width.
        let head =
            (config.head_dim).unwrap_or(config.hidden_size / config.num_attention_heads.max(1));
        let fixed = [
            (
                "hidden_size",
                config.hidden_size,
                <Self as Geometry>::Hidden::SIZE,
            ),
            (
                "intermediate_size",
                config.intermediate_size,
                <Self as Geometry>::Intermediate::SIZE,
            ),
            ("num_hidden_layers", config.num_hidden_layers, Self::LAYERS),
            ("num_key_value_heads", config.num_key_value_heads, heads),
            (
                "num_attention_heads",
                config.num_attention_heads,
                heads * <Self as decoder::Attention>::Groups::SIZE,
            ),
            ("head_dim", head, <Self as decoder::Attention>::Head::SIZE),
        ];
        if let Some((key, declared, held)) = fixed
            .into_iter()
            .find(|(_, declared, held)| declared != held)
        {
            return Err(unsupported(&format!(
                "{key}: {declared}, the size {N} holds {held}"
            )));
        }
        vocabulary::<<Self as Geometry>::Vocabulary>(config.vocab_size)?;
        if (config.rms_norm_eps as f32).to_bits() as usize != Self::EPSILON {
            return Err(unsupported(&format!(
                "rms_norm_eps: {}, another than the size's",
                config.rms_norm_eps
            )));
        }
        if config.tie_word_embeddings != Self::TIED_EMBEDDINGS {
            return Err(unsupported(&format!(
                "tie_word_embeddings: {}, the size ties: {}",
                config.tie_word_embeddings,
                Self::TIED_EMBEDDINGS
            )));
        }
        match (
            config.attention_bias || config.mlp_bias,
            config.sliding_window,
        ) {
            (true, _) => Err(unsupported(
                "attention_bias, mlp_bias: Llama projects without biases",
            )),
            (_, Some(_)) => Err(unsupported(
                "sliding_window: the size attends the whole history",
            )),
            (false, None) => Ok(Size),
        }
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry + decoder::Attention,
{
    type Hf = Config;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::{Checkpoint, Load};
    use crate::models::decoder::{form, launch};
    use crate::tensor::memory::Hbm;

    /// Llama-3-8B's published config.
    fn published() -> serde_json::Value {
        serde_json::json!({
            "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
            "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 128256,
            "rms_norm_eps": 1e-5, "max_position_embeddings": 8192, "rope_scaling": null,
            "rope_theta": 500000.0, "tie_word_embeddings": false, "attention_bias": false,
        })
    }

    /// Llama-3-8B's published config selects the size; a scaled spectrum is refused.
    #[test]
    fn parses_the_published_config() {
        let mut config = published();
        assert!(Size::<"8B">::parse(&config).is_ok());
        config["rope_scaling"] = serde_json::json!({
            "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        });
        let error = Size::<"8B">::parse(&config).err().expect("refused");
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
    }

    /// A config the 8B size does not serve is refused, each case by its kind and reason.
    #[test]
    fn refuses_what_the_size_does_not_hold() {
        use io::ErrorKind::{InvalidData, Unsupported};
        let cases = [
            (
                "hidden_size",
                serde_json::json!(5120),
                Unsupported,
                "hidden_size: 5120, the size 8B holds 4096",
            ),
            (
                "num_key_value_heads",
                serde_json::json!(4),
                Unsupported,
                "num_key_value_heads: 4, the size 8B holds 8",
            ),
            (
                "rms_norm_eps",
                serde_json::json!(1e-6),
                Unsupported,
                "rms_norm_eps: 0.000001, another than the size's",
            ),
            (
                "tie_word_embeddings",
                serde_json::json!(true),
                Unsupported,
                "tie_word_embeddings: true, the size ties: false",
            ),
            (
                "vocab_size",
                serde_json::json!(131073),
                Unsupported,
                "vocab_size: 131073, the size holds 1 to 131072",
            ),
            (
                "vocab_size",
                serde_json::json!(0),
                InvalidData,
                "vocab_size: 0, the size holds 1 to 131072",
            ),
        ];
        for (field, value, kind, reason) in cases {
            let mut config = published();
            config[field] = value;
            let error = Size::<"8B">::parse(&config).map(drop).unwrap_err();
            let refusal = (error.kind(), error.to_string());
            assert_eq!(refusal, (kind, reason.to_string()), "{field}");
        }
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
