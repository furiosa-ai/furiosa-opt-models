//! SigLIP: text and image encoders, their pairwise logits, and the image tower on its own.
use super::clip;
use super::clip::Linear;
use super::clip::vision::{Body, Layer, Mlp, NoNorm, Norm, Patches, RowNorm};
use crate::Module;
use crate::functional;
use crate::functional::activation::NewGelu;
use crate::functional::activation::elementwise::add::Add;
use crate::functional::attention::table::Offset;
use crate::functional::embedding::gather::Gather;
use crate::functional::normalization::Normalize;
use crate::modules::language::{self, Readout, SelectRow};
use crate::modules::residual::Residual;
use crate::modules::vision::{self, Patch};
use crate::primitives::hardware::layout::Single;
use crate::tensor::memory::Rows;
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Source: vLLM `vllm/model_executor/models/siglip.py`.
pub type SiglipModel<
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
> = clip::Contrastive<
    Text<V, P, W, I, H, D, TEXT_LAYERS>,
    Image<C, Y, X, K, D, J, A, IMAGE_LAYERS>,
    Scalar<f32>,
>;

/// SigLIP's final text row projected and normalized per input.
pub type Text<V, P, W, I, H, O, const N: usize> =
    Readout<Readout<clip::Text<V, P, W, I, H, N, NewGelu>, TextHead<W, O>>, Normalize>;

/// Final text row selection followed by linear projection.
#[derive(DeviceSend)]
pub struct TextHead<W: AxisName, O: AxisName> {
    pub select: SelectRow<Gather, Offset>,
    pub projection: Linear<W, O, 1>,
}

impl<I, Selected, Out, W: AxisName, O: AxisName> Module<I> for TextHead<W, O>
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

/// Attention-pooled SigLIP image features normalized per image.
pub type Image<C, H, W, P, D, I, A, const N: usize> =
    Readout<Readout<VisionBody<C, H, W, P, D, I, A, N>, VisionHead<D, I, A>>, Normalize>;

/// SigLIP text operands; its fixed final-row pooling needs no caller offset.
pub type Input<W, P, const N: usize> = clip::Operands<W, P, N>;

/// SigLIP patch features paired with their attention-pooled vector.
pub type Vision<C, H, W, P, D, I, A, const N: usize> =
    language::FeatureHead<VisionBody<C, H, W, P, D, I, A, N>, VisionHead<D, I, A>>;

/// SigLIP patch encoding with no class token and a final normalization.
pub type VisionBody<C, H, W, P, D, I, A, const N: usize> = Body<
    vision::Embedding<Patch<C, D, P, P>, NoPrefix, Rows<f32, Patches<H, W, P>, D>, NoNorm, Add>,
    [Layer<D, I, A, NewGelu>; N],
    RowNorm<D>,
>;

/// Learned-probe attention pooling followed by a residual feed-forward layer.
pub type VisionHead<D, I, A> = vision::Pool<
    Rows<f32, Single, D>,
    Linear<D, D>,
    Linear<D, D>,
    Linear<D, D>,
    functional::attention::Attention<PhantomData<A>, Scalar<f32>>,
    Linear<D, D>,
    Residual<Norm<D>, Mlp<D, I, NewGelu>, Add>,
>;

/// Leaves patch rows unchanged when an image tower has no class token.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct NoPrefix;

impl<X> Module<X> for NoPrefix {
    type Output = X;

    fn forward(&self, _: &mut Device, input: X) -> X {
        input
    }
}
