//! CLIP patch features at the configured layer, followed by the learned image projector.

use super::language::Hidden;
use crate::Then;
use crate::models::config::{self, Literal, Size};
use crate::models::encoder::vision;
use crate::modules::{feedforward::Mlp, language::SelectRow};
use crate::ops::{
    index::gather::Gather,
    linear::Affine,
    pointwise::{activation::Gelu, cast::Convert as Cast},
};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::io;

/// Selected encoder depth with the class-token row removed.
pub type Encoder = Then<Body, SelectRow<Gather, Offsets>>;

type Body =
    vision::ClipBody<Channels, Height, Width, Patch, Embedding, Intermediate, Heads, SELECTED>;

type Offsets = HbmTensor<i32, m![1], m![Patches]>;

/// Two-layer GELU projector from image width to BF16 language features.
pub type Projector = Then<Mlp<Linear<Embedding, Hidden>, Gelu, Linear<Hidden, Hidden>>, Cast<bf16>>;

type Linear<I, O> = Affine<HbmTensor<f32, m![1], m![O, I]>, [HbmTensor<f32, m![1], m![O]>; 1]>;

/// RGB image in channel, row, column order.
pub type Pixels = vision::Pixels<Channels, Height, Width>;

/// Spatial patch count, excluding the class token.
pub type Patches = vision::Patches<Height, Width, Patch>;

/// Encoder rows, including the leading class token.
pub type Tokens = vision::Tokens<Height, Width, Patch>;

/// Selected image patch features before projection into language width.
pub type Features = vision::Rows<Embedding, Patches>;

/// Pixels and writable captures for the selected encoder depth.
pub type Context = vision::Context<Pixels, Embedding, Tokens, SELECTED>;

/// Projected image patch rows used to replace language placeholders.
pub type Rows = HbmTensor<bf16, m![1], m![Patches, Hidden]>;

/// Total layer count of the checkpoint's image encoder.
pub const LAYERS: usize = 24;

/// Layer count yielding hidden-state index -2, before the final encoder layer.
pub const SELECTED: usize = LAYERS - 1;

axes![
    Channels = 3,
    Height = 336,
    Width = 336,
    Patch = 14,
    Embedding = 1024,
    Intermediate = 4096,
    Heads = 16,
];

/// `layer_norm_eps` of the tower's norms.
const EPSILON: f32 = 1e-5;

/// Vision half of a LLaVA checkpoint; absent keys hold `CLIPVisionConfig`'s defaults.
#[derive(Deserialize)]
pub struct Hf {
    #[serde(default)]
    model_type: Literal<"clip_vision_model">,
    hidden_size: Option<usize>,
    intermediate_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    #[serde(default)]
    num_channels: Size<Channels>,
    image_size: Option<usize>,
    patch_size: Option<usize>,
    layer_norm_eps: Option<f32>,
    #[serde(default)]
    hidden_act: Literal<"quick_gelu">,
}

impl Hf {
    pub fn check(&self) -> io::Result<()> {
        let Self {
            model_type: Literal,
            num_channels: Size { .. },
            hidden_act: Literal,
            ..
        } = self;
        for (field, found, expected) in [
            (
                "hidden_size",
                self.hidden_size.unwrap_or(768),
                Embedding::SIZE,
            ),
            (
                "intermediate_size",
                self.intermediate_size.unwrap_or(3072),
                Intermediate::SIZE,
            ),
            (
                "num_hidden_layers",
                self.num_hidden_layers.unwrap_or(12),
                LAYERS,
            ),
            (
                "num_attention_heads",
                self.num_attention_heads.unwrap_or(12),
                Heads::SIZE,
            ),
            ("image_size", self.image_size.unwrap_or(224), Height::SIZE),
            ("patch_size", self.patch_size.unwrap_or(32), Patch::SIZE),
        ] {
            config::compiled(field, found, expected)?;
        }
        config::compiled(
            "layer_norm_eps",
            self.layer_norm_eps.unwrap_or(EPSILON),
            EPSILON,
        )?;
        Ok(())
    }
}
