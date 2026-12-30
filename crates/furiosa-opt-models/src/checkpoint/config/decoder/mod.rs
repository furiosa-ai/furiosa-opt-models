//! What the config of each decoder must declare.
//!
//! - A decoder whose layers all attend alike checks a [`dense::Config`] of its own.
//! - Those of a sliding and a full attention group share the fields and the rotations here.

mod dense;
pub(crate) mod gemma4;
pub(crate) mod llama;
pub(crate) mod mistral;
pub(crate) mod mistral3;
pub(crate) mod mistral_nemo;
pub(crate) mod muse_glimmer;
pub(crate) mod qwen3;

use super::{Refusal, fixed};
use furiosa_opt_kernels::kernels::attention::gqa;
use furiosa_opt_std::prelude::AxisName;
use serde::Deserialize;

const LAYERS: [&str; 2] = ["sliding_attention", "full_attention"];

/// The keys one cache window holds.
const KEYS: usize = gqa::Cache::SIZE;

/// The fields that decoders of two attention groups read.
#[derive(Deserialize)]
struct Fields {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    rms_norm_eps: f64,
    hidden_activation: String,
    attention_bias: bool,
    tie_word_embeddings: bool,
    layer_types: Vec<String>,
    sliding_window: usize,
    max_position_embeddings: usize,
}

/// What a decoder compiles of [`Fields`].
struct Compiled {
    /// Hidden, intermediate, query, key/value and head sizes, then the vocabulary.
    sizes: [usize; 6],
    layers: usize,
    /// Every how many layers one attends all positions.
    period: usize,
    window: usize,
    positions: usize,
    epsilon: f32,
    activation: &'static str,
    tied: bool,
}

impl Fields {
    fn check(&self, compiled: &Compiled) -> Result<(), Refusal> {
        let [hidden, intermediate, queries, heads, head, vocabulary] = compiled.sizes;
        for (field, found, compiled) in [
            ("hidden_size", self.hidden_size, hidden),
            ("intermediate_size", self.intermediate_size, intermediate),
            ("num_hidden_layers", self.num_hidden_layers, compiled.layers),
            ("num_attention_heads", self.num_attention_heads, queries),
            ("num_key_value_heads", self.num_key_value_heads, heads),
            ("head_dim", self.head_dim, head),
            ("vocab_size", self.vocab_size, vocabulary),
            ("sliding_window", self.sliding_window, compiled.window),
        ] {
            fixed(field, found, compiled)?;
        }
        fixed("rms_norm_eps", self.rms_norm_eps as f32, compiled.epsilon)?;
        let activation = self.hidden_activation.as_str();
        fixed("hidden_activation", activation, compiled.activation)?;
        fixed("attention_bias", self.attention_bias, false)?;
        let tied = self.tie_word_embeddings;
        fixed("tie_word_embeddings", tied, compiled.tied)?;
        let types: Vec<_> = self.layer_types.iter().map(String::as_str).collect();
        let order: Vec<_> = (1..=compiled.layers)
            .map(|layer| LAYERS[usize::from(layer.is_multiple_of(compiled.period))])
            .collect();
        fixed("layer_types", types, order)?;
        match self.max_position_embeddings <= compiled.positions {
            true => Ok(()),
            false => Err(Refusal::Unsupported(format!(
                "max_position_embeddings: found {}, compiled {} at most",
                self.max_position_embeddings, compiled.positions
            ))),
        }
    }
}

/// One group's rotation; a proportional one turns the leading `partial_rotary_factor` of a head by
/// the frequencies of the whole head.
#[derive(Debug, Deserialize, PartialEq)]
struct Rope {
    rope_type: String,
    rope_theta: f64,
    partial_rotary_factor: Option<f64>,
    factor: Option<f64>,
}

impl Rope {
    fn new(kind: &str, theta: f32, fraction: Option<f64>) -> Self {
        Self {
            rope_type: kind.into(),
            rope_theta: f64::from(theta),
            partial_rotary_factor: fraction,
            factor: None,
        }
    }
}
