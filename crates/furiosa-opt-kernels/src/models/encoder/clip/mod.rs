//! CLIP: text and image encoders, and their pairwise logits.

use crate::Module;
use crate::functional::activation;
use crate::functional::attention::table::Offset;
use crate::modules::language::{FeatureHead, Readout};
use crate::modules::normalization::Normalize;
use crate::tensor::memory::Transfer;
use crate::tensor::prelude::*;
use crate::tensor::scalar::{Float, Scalar};
use text_model::{Encoder, Linear, Operands, Text};

pub mod text_model;
pub mod vision_model;

/// Independent text and image encoders followed by pairwise scaled logits plus `Bias`.
pub type Contrastive<Text, Image, Bias> = FeatureHead<Towers<Text, Image>, DotProduct<Bias>>;

/// The parameter is a logarithm: scores are exp(log_scale) * text @ image.T + bias.
#[derive(DeviceSend)]
pub struct DotProduct<Bias> {
    /// Logarithm of the multiplier applied to each dot product.
    pub log_scale: Scalar<f32>,
    /// The scalar added to each score, or `()` for none.
    pub bias: Bias,
}

/// Independent text and image towers applied to each input in their batches.
#[derive(Clone, DeviceSend)]
pub struct Towers<Text, Image> {
    pub text: Text,
    pub image: Image,
}

impl<TInput, IInput, TOut, IOut, Text, Image, const T: usize, const I: usize>
    Module<([TInput; T], [IInput; I])> for Towers<Text, Image>
where
    Text: Module<TInput, Output = TOut>,
    Image: Module<IInput, Output = IOut>,
{
    type Output = ([TOut; T], [IOut; I]);

    fn forward(
        &self,
        device: &mut Device,
        (texts, images): ([TInput; T], [IInput; I]),
    ) -> Self::Output {
        let texts = texts.map(|input| self.text.forward(&mut *device, input));
        let images = images.map(|input| self.image.forward(&mut *device, input));
        (texts, images)
    }
}

impl<
    's,
    TInput,
    IInput,
    TOut,
    IOut,
    TState,
    IState,
    Text,
    Image,
    const T: usize,
    const I: usize,
    Env: Copy,
>
    Module<(
        ([TInput; T], [IInput; I]),
        Env,
        &'s mut ([TState; T], [IState; I]),
    )> for Towers<Text, Image>
where
    Text: Module<(TInput, Env, &'s mut TState), Output = TOut>,
    Image: Module<(IInput, Env, &'s mut IState), Output = IOut>,
{
    type Output = ([TOut; T], [IOut; I]);

    fn forward(
        &self,
        device: &mut Device,
        ((texts, images), env, (text_states, image_states)): (
            ([TInput; T], [IInput; I]),
            Env,
            &'s mut ([TState; T], [IState; I]),
        ),
    ) -> Self::Output {
        let mut text_slots = text_states.iter_mut();
        let texts = texts.map(|input| {
            let slot = text_slots.next().expect("one slot for each text input");
            self.text.forward(&mut *device, (input, env, slot))
        });
        let mut image_slots = image_states.iter_mut();
        let images = images.map(|input| {
            let slot = image_slots.next().expect("one slot for each image input");
            self.image.forward(&mut *device, (input, env, slot))
        });
        (texts, images)
    }
}

/// Source: vLLM `vllm/model_executor/models/clip.py`.
pub type CLIPModel<
    V,
    P,
    W,
    I,
    H,
    C,
    Y,
    X,
    K,
    D,
    J,
    A,
    O,
    const TEXT_LAYERS: usize,
    const IMAGE_LAYERS: usize,
> = Contrastive<
    ClipText<V, P, W, I, H, O, TEXT_LAYERS>,
    ClipImage<C, Y, X, K, D, J, A, O, IMAGE_LAYERS>,
    (),
>;

/// Pooled, projected CLIP text features normalized per input.
pub type ClipText<V, P, W, I, H, O, const N: usize> =
    Readout<Encoder<Text<V, P, W, I, H, N>, Linear<W, O, 0>>, Normalize>;

/// CLIP class-token features projected and normalized per image.
pub type ClipImage<C, H, W, P, D, I, A, O, const N: usize> = Readout<
    Readout<vision_model::ClipBody<C, H, W, P, D, I, A, N>, vision_model::ProjectedHead<D, O>>,
    Normalize,
>;

/// CLIP text operands and the byte offset of the caller-selected pooling row.
pub type ClipInput<W, P, const N: usize> = (Operands<W, P, N>, Offset);

/// x * sigmoid(1.702 * x) on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct QuickGelu;

impl<D: Float, S: Cells, Chips: M + 'static> Module<&HbmTensor<D, Chips, S>> for QuickGelu {
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        activation::quick_gelu(device, input)
    }
}
