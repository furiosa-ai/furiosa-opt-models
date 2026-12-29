//! CLIP and SigLIP image encoders with independently callable feature readouts.
use crate::Module;
use crate::modules::vision::Patch;
use crate::modules::{attention, feedforward, language, residual::Residual, transformer, vision};
use crate::ops;
use crate::ops::image::{Grid, Image};
use crate::ops::{
    index::{
        gather::Gather,
        sequence::{Concat, Sum},
        table::Offset,
    },
    linear::Coefficients,
    normalization::LayerNorm,
    pointwise::{
        activation::{NewGelu, QuickGelu},
        add::Add,
    },
};
use crate::tensor::live::Single;
use crate::tensor::memory::Rows;
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Image features with the checkpoint's selected pooling and projection contract.
pub enum Model<
    C: AxisName,
    H: AxisName,
    W: AxisName,
    P: AxisName,
    D: AxisName,
    I: AxisName,
    A: AxisName,
    O: AxisName,
    const N: usize,
> {
    /// CLIP token features and unprojected class-token vector.
    Clip(Clip<C, H, W, P, D, I, A, N>),
    /// CLIP token features and projected class-token vector.
    Projected(Projected<C, H, W, P, D, I, A, O, N>),
    /// SigLIP patch features and attention-pooled vector.
    Siglip(Siglip<C, H, W, P, D, I, A, N>),
    /// SigLIP patch features without its attention-pooling head.
    Encoder(SiglipBody<C, H, W, P, D, I, A, N>),
}

/// CLIP token features paired with their pooled class-token vector.
pub type Clip<C, H, W, P, D, I, A, const N: usize> =
    language::FeatureHead<ClipBody<C, H, W, P, D, I, A, N>, ClipHead<D>>;

/// CLIP patch and class-token embedding followed by pre-normalized encoder layers.
pub type ClipBody<C, H, W, P, D, I, A, const N: usize> = Body<
    vision::Embedding<
        Patch<C, D, P, P, f32, ()>,
        Prefix<D>,
        Rows<f32, Tokens<H, W, P>, D>,
        RowNorm<D>,
        Add,
    >,
    [Layer<D, I, A, QuickGelu>; N],
    NoNorm,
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

/// Leaves image feature rows unnormalized where a tower omits normalization.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct NoNorm;

impl<X> Module<X> for NoNorm {
    type Output = X;

    fn forward(&self, _: &mut Device, input: X) -> X {
        input
    }
}

/// Layer normalization consuming owned image feature rows.
#[derive(DeviceSend)]
pub struct RowNorm<D: AxisName>(pub Norm<D>);

impl<D: AxisName, R: AxisName> Module<Rows<f32, R, D>> for RowNorm<D>
where
    Norm<D>: for<'x> Module<&'x Rows<f32, R, D>, Output = Rows<f32, R, D>>,
{
    type Output = Rows<f32, R, D>;

    fn forward(&self, device: &mut Device, input: Rows<f32, R, D>) -> Self::Output {
        self.0.forward(device, &input)
    }
}

type Body<E, L, N> = transformer::TappedStack<E, L, N>;

impl<I, Embedding, Layer, Norm, D: AxisName, R: AxisName, const N: usize>
    Module<&mut Context<I, D, R, N>> for Body<Embedding, [Layer; N], Norm>
where
    Embedding: for<'x> Module<&'x I, Output = Rows<f32, R, D>>,
    Layer: for<'x> Module<&'x Rows<f32, R, D>, Output = Rows<f32, R, D>>,
    Norm: Module<Rows<f32, R, D>, Output = Rows<f32, R, D>>,
{
    type Output = Rows<f32, R, D>;

    fn forward(&self, device: &mut Device, context: &mut Context<I, D, R, N>) -> Self::Output {
        self.forward(
            device,
            (&context.input, &mut context.features, &mut context.last),
        )
    }
}

type Prefix<W> = vision::Prepend<Rows<f32, Single, W>, Concat>;

pub type Norm<W> = LayerNorm<Vector<W>, Scalar<f32>>;

type Vector<W> = HbmTensor<f32, m![1], m![W]>;

pub type Layer<W, I, H, A> = transformer::PreNorm<Attention<W, H>, Mlp<W, I, A>, Norm<W>, Add>;

type Attention<W, H> = attention::Full<
    attention::Projection<Linear<W, W>>,
    ops::attention::Attention<PhantomData<H>, Scalar<f32>>,
    Linear<W, W>,
>;

pub type Linear<I, O, const B: usize = 1> = Coefficients<f32, I, O, B>;

type Mlp<W, I, A> = feedforward::Mlp<Linear<W, I>, A, Linear<I, W>>;

/// Class-token row selection followed by normalization.
#[derive(DeviceSend)]
pub struct ClipHead<D: AxisName> {
    pub select: language::SelectRow<Gather, Offset>,
    pub norm: Norm<D>,
}

impl<I, Selected, Out, D: AxisName> Module<I> for ClipHead<D>
where
    language::SelectRow<Gather, Offset>: Module<I, Output = Selected>,
    Norm<D>: for<'x> Module<&'x Selected, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let selected = self.select.forward(&mut *device, input);
        self.norm.forward(device, &selected)
    }
}

/// Class-token pooling and normalization followed by linear projection.
#[derive(DeviceSend)]
pub struct ProjectedHead<D: AxisName, O: AxisName> {
    pub head: ClipHead<D>,
    pub projection: Linear<D, O, 0>,
}

impl<I, Pooled, Out, D: AxisName, O: AxisName> Module<I> for ProjectedHead<D, O>
where
    ClipHead<D>: Module<I, Output = Pooled>,
    Linear<D, O, 0>: for<'x> Module<&'x Pooled, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let pooled = self.head.forward(&mut *device, input);
        self.projection.forward(device, &pooled)
    }
}

/// CLIP token features paired with a projected class-token vector.
pub type Projected<C, H, W, P, D, I, A, O, const N: usize> =
    language::FeatureHead<ClipBody<C, H, W, P, D, I, A, N>, ProjectedHead<D, O>>;

/// SigLIP patch features paired with their attention-pooled vector.
pub type Siglip<C, H, W, P, D, I, A, const N: usize> =
    language::FeatureHead<SiglipBody<C, H, W, P, D, I, A, N>, SiglipHead<D, I, A>>;

/// SigLIP patch encoding with no class token and a final normalization.
pub type SiglipBody<C, H, W, P, D, I, A, const N: usize> = Body<
    vision::Embedding<Patch<C, D, P, P>, NoPrefix, Rows<f32, Patches<H, W, P>, D>, NoNorm, Add>,
    [Layer<D, I, A, NewGelu>; N],
    RowNorm<D>,
>;

/// Learned-probe attention pooling followed by a residual feed-forward layer.
pub type SiglipHead<D, I, A> = vision::Pool<
    Rows<f32, Single, D>,
    Linear<D, D>,
    Linear<D, D>,
    Linear<D, D>,
    ops::attention::Attention<PhantomData<A>, Scalar<f32>>,
    Linear<D, D>,
    Residual<Norm<D>, Mlp<D, I, NewGelu>, Add>,
>;

/// F32 image pixels ordered by channel, height and width.
pub type Pixels<C, H, W> = Image<C, H, W>;

/// Number of non-overlapping square patches in an image.
pub type Patches<H, W, P> = Grid<H, W, P, P>;

/// CLIP patch rows plus one prepended class-token row.
pub type Tokens<H, W, P> = Sum<Single, Patches<H, W, P>>;

/// Image input with writable layer-input captures and a pre-normalization final capture.
#[derive(DeviceSend)]
pub struct Context<I, D: AxisName, R: AxisName, const N: usize> {
    /// Pixel input accepted by the selected image embedding.
    pub input: I,
    /// Input feature rows for each encoder layer.
    pub features: [Rows<f32, R, D>; N],
    /// Final layer output before the encoder's final normalization.
    pub last: Rows<f32, R, D>,
}

/// Image tower family and its embedding and pooling conventions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// Class-token image encoding.
    Clip,
    /// Patch-only encoding with optional attention pooling.
    Siglip,
}
