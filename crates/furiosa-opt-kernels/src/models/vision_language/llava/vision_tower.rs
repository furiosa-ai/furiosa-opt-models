//! CLIP patch features at the configured layer, followed by the learned image projector.

use super::language_model::Hidden;
use crate::Module;
use crate::models::encoder::clip::vision_model;
use crate::modules::activation::Gelu;
use crate::modules::elementwise::Convert as Cast;
use crate::modules::feedforward::Mlp;
use crate::modules::indexing::Gather;
use crate::modules::language::SelectRow;
use crate::modules::linear;
use crate::tensor::{memory::Rows, prelude::*};

/// Selected encoder depth with the class-token row removed.
#[derive(DeviceSend)]
pub struct Encoder {
    pub body: Body,
    pub select: SelectRow<Gather, Offsets>,
}

impl<I, HiddenOut, Out> Module<I> for Encoder
where
    Body: Module<I, Output = HiddenOut>,
    SelectRow<Gather, Offsets>: for<'x> Module<&'x HiddenOut, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let hidden = self.body.forward(&mut *device, input);
        self.select.forward(device, &hidden)
    }
}

type Body = vision_model::ClipBody<
    Channels,
    Height,
    Width,
    Patch,
    Embedding,
    Intermediate,
    Heads,
    SELECTED,
>;

type Offsets = HbmTensor<i32, m![1], m![Patches]>;

/// Two-layer GELU projector from image width to BF16 language features.
#[derive(DeviceSend)]
pub struct Projector {
    pub mlp: Mlp<Linear<Embedding, Hidden>, Gelu, Linear<Hidden, Hidden>>,
    pub cast: Cast<bf16>,
}

impl<I, HiddenOut, Out> Module<I> for Projector
where
    Mlp<Linear<Embedding, Hidden>, Gelu, Linear<Hidden, Hidden>>: Module<I, Output = HiddenOut>,
    Cast<bf16>: for<'x> Module<&'x HiddenOut, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let hidden = self.mlp.forward(&mut *device, input);
        self.cast.forward(device, &hidden)
    }
}

type Linear<I, O> =
    linear::Linear<HbmTensor<f32, m![1], m![O, I]>, [HbmTensor<f32, m![1], m![O]>; 1]>;

/// RGB image in channel, row, column order.
pub type Pixels = vision_model::Pixels<Channels, Height, Width>;

/// Spatial patch count, excluding the class token.
pub type Patches = vision_model::Patches<Height, Width, Patch>;

/// Encoder rows, including the leading class token.
pub type Tokens = vision_model::Tokens<Height, Width, Patch>;

/// Selected image patch features before projection into language width.
pub type Features = Rows<f32, Patches, Embedding>;

/// Pixels and writable captures for the selected encoder depth.
pub type Context = vision_model::Context<Pixels, Embedding, Tokens, SELECTED>;

/// Projected image patch rows used to replace language placeholders.
pub type Projected = Rows<bf16, Patches, Hidden>;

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
