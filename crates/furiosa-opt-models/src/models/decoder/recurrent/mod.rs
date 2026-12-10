//! Recurrent decoders: a token embedding, a stack of state-space mixer layers and a final norm,
//! whose rows a language-model head reads.
//!
//! - A family's published sizes implement [`Geometry`], and its classes are aliases of the roots
//!   here. Fields carry Hugging Face's names, so a checkpoint loads into a class by name.
//! - A layer's recurrent state, its convolution's and its scan's, is a call input, not a weight.

use std::{io, marker::PhantomData, num::NonZeroUsize};

use crate::load::{Checkpoint, Load, LoadError};
use crate::models::{Class, Family, Implements, config};
use crate::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;
use serde::{Deserialize, de};

pub mod mamba;
pub mod mamba2;

/// A published size of a recurrent decoder: its axes and the config values its type fixes.
pub trait Geometry {
    /// Features of a row: `hidden_size`.
    type Hidden: AxisName;
    /// Rows of the embedding and of the head as compiled: `vocab_size` tokens at most.
    type Vocabulary: AxisName;
    /// `num_hidden_layers` layers of `L`.
    type Layers<L>;
    /// A norm of `W` features of memory `X` with the size's `layer_norm_epsilon`.
    type Norm<W: AxisName, X: Memory>;

    /// The hub spelling of the size, as `"130m"`.
    const SIZE: &'static str;
    /// The family whose classes the size is of, as `"mamba"`.
    const FAMILY: &'static str;
    /// `num_hidden_layers`.
    const LAYERS: usize;
    /// `layer_norm_epsilon`, as the bits of the FP32 nearest to it.
    const EPSILON: usize;
    /// `tie_word_embeddings`: the head reads the embedding's table.
    const TIED_EMBEDDINGS: bool;
}

/// Checkpoint fields shared by every recurrent [`Geometry`] size, with family-specific fields in
/// `X`.
#[derive(Deserialize)]
#[serde(bound(deserialize = "G: Geometry, X: de::DeserializeOwned"))]
pub struct Config<G: Geometry, X = ()> {
    hidden_size: config::Size<G::Hidden>,
    num_hidden_layers: NonZeroUsize,
    vocab_size: config::AtMost<G::Vocabulary>,
    #[serde(default)]
    expand: config::Constant<2>,
    #[serde(default)]
    conv_kernel: config::Constant<4>,
    #[serde(default)]
    layer_norm_epsilon: Option<f32>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    hidden_act: config::Literal<"silu">,
    #[serde(default)]
    use_bias: config::Disabled,
    #[serde(default)]
    use_conv_bias: config::Enabled,
    #[serde(default)]
    residual_in_fp32: config::Enabled,
    #[serde(flatten, deserialize_with = "config::flattened")]
    pub extra: X,
}

impl<G: Geometry, X> Config<G, X> {
    pub fn check(&self, default_tied: bool) -> io::Result<()> {
        let Self {
            hidden_size: config::Size { .. },
            expand: config::Constant,
            conv_kernel: config::Constant,
            hidden_act: config::Literal,
            use_bias: config::Disabled,
            use_conv_bias: config::Enabled,
            residual_in_fp32: config::Enabled,
            ..
        } = self;
        let _ = self.vocab_size.get();
        config::compiled("num_hidden_layers", self.num_hidden_layers.get(), G::LAYERS)?;
        if let Some(eps) = self.layer_norm_epsilon {
            config::epsilon("layer_norm_epsilon", eps, G::EPSILON)?;
        }
        config::compiled(
            "tie_word_embeddings",
            self.tie_word_embeddings.unwrap_or(default_tied),
            G::TIED_EMBEDDINGS,
        )?;
        Ok(())
    }
}

/// A causal language model of size `G`: the backbone, then the head that reads its rows.
#[derive(DeviceSend, Load)]
pub struct ForCausalLM<G: Geometry, Backbone, Head> {
    pub size: PhantomData<G>,
    pub backbone: Backbone,
    #[load(tied = "backbone.embeddings", config = "tie_word_embeddings")]
    pub lm_head: Head,
}

/// A causal model reads a checkpoint at its root.
impl<G: Geometry + Family, Backbone, Head> Implements for ForCausalLM<G, Backbone, Head> {
    const SIZE: &'static str = G::SIZE;
    const CLASS: Class = Class {
        family: G::FAMILY,
        name: "ForCausalLM",
    };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        G::parse(source.config())
            .map(|_| "")
            .map_err(super::refusal)
    }
}
