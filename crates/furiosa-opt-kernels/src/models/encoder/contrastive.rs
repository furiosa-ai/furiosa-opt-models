//! CLIP and SigLIP retrieval: independent normalized encoders followed by pairwise logits.
use super::{clip, vision};
use crate::Module;
use crate::modules::contrastive::{DotProduct, Factor};
use crate::modules::language::{FeatureHead, Readout, SelectRow};
use crate::ops::functional::activation::NewGelu;
use crate::ops::functional::attention::table::Offset;
use crate::ops::functional::embedding::gather::Gather;
use crate::ops::functional::linear::Coefficients;
use crate::ops::functional::normalization::Normalize;
use furiosa_opt_std::prelude::*;

/// Independent text and image encoders followed by pairwise scaled logits plus `Bias`.
pub type Model<Text, Image, Bias> = FeatureHead<Towers<Text, Image>, DotProduct<Bias>>;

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

/// Retrieval composition selected from the CLIP or SigLIP checkpoint family.
pub enum Loaded<
    V: AxisName,
    P: AxisName,
    W: AxisName,
    I: AxisName,
    H: AxisName,
    C: AxisName,
    Y: AxisName,
    X: AxisName,
    K: AxisName,
    D: AxisName,
    J: AxisName,
    A: AxisName,
    O: AxisName,
    const TEXT_LAYERS: usize,
    const IMAGE_LAYERS: usize,
> {
    /// Projected encoders with scaled pairwise logits and no logit bias.
    Clip(Clip<V, P, W, I, H, C, Y, X, K, D, J, A, O, TEXT_LAYERS, IMAGE_LAYERS>),
    /// Attention-pooled image encoder with scaled and biased pairwise logits.
    Siglip(Siglip<V, P, W, I, H, C, Y, X, K, D, J, A, TEXT_LAYERS, IMAGE_LAYERS>),
}

/// Source: vLLM `vllm/model_executor/models/clip.py`.
pub type Clip<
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
> = Model<
    ClipText<V, P, W, I, H, O, TEXT_LAYERS>,
    ClipImage<C, Y, X, K, D, J, A, O, IMAGE_LAYERS>,
    (),
>;

/// Source: vLLM `vllm/model_executor/models/siglip.py`.
pub type Siglip<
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
    const TEXT_LAYERS: usize,
    const IMAGE_LAYERS: usize,
> = Model<
    SiglipText<V, P, W, I, H, D, TEXT_LAYERS>,
    SiglipImage<C, Y, X, K, D, J, A, IMAGE_LAYERS>,
    Factor,
>;

/// Pooled, projected CLIP text features normalized per input.
pub type ClipText<V, P, W, I, H, O, const N: usize> =
    Readout<clip::Encoder<clip::Text<V, P, W, I, H, N>, Linear<W, O, 0>>, Normalize>;

pub type Linear<I, O, const B: usize> = Coefficients<f32, I, O, B>;

/// CLIP class-token features projected and normalized per image.
pub type ClipImage<C, H, W, P, D, I, A, O, const N: usize> = Readout<
    Readout<vision::ClipBody<C, H, W, P, D, I, A, N>, vision::ProjectedHead<D, O>>,
    Normalize,
>;

/// Final text row selection followed by linear projection.
#[derive(DeviceSend)]
pub struct SiglipTextHead<W: AxisName, O: AxisName> {
    pub select: SelectRow<Gather, Offset>,
    pub projection: Linear<W, O, 1>,
}

impl<I, Selected, Out, W: AxisName, O: AxisName> Module<I> for SiglipTextHead<W, O>
where
    SelectRow<Gather, Offset>: Module<I, Output = Selected>,
    Linear<W, O, 1>: for<'x> Module<&'x Selected, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let selected = self.select.forward(&mut *device, input);
        self.projection.forward(device, &selected)
    }
}

/// SigLIP's final text row projected and normalized per input.
pub type SiglipText<V, P, W, I, H, O, const N: usize> =
    Readout<Readout<clip::Text<V, P, W, I, H, N, NewGelu>, SiglipTextHead<W, O>>, Normalize>;

/// Attention-pooled SigLIP image features normalized per image.
pub type SiglipImage<C, H, W, P, D, I, A, const N: usize> = Readout<
    Readout<vision::SiglipBody<C, H, W, P, D, I, A, N>, vision::SiglipHead<D, I, A>>,
    Normalize,
>;

/// CLIP text operands and the byte offset of the caller-selected pooling row.
pub type ClipInput<W, P, const N: usize> = (clip::Operands<W, P, N>, Offset);

/// SigLIP text operands; its fixed final-row pooling needs no caller offset.
pub type SiglipInput<W, P, const N: usize> = clip::Operands<W, P, N>;
