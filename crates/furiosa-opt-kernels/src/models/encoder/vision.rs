//! CLIP and SigLIP image encoders with independently callable feature readouts.
use crate::Module;
use crate::models::Scalar;
use crate::modules::vision::Patch;
use crate::modules::{attention, feedforward, language, residual::Residual, transformer, vision};
use crate::ops;
use crate::ops::functional::image::{self, Grid, Image};
use crate::ops::functional::{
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
use crate::tensor::axis::Single;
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
        Rows<D, Tokens<H, W, P>>,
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

impl<D: AxisName, R: AxisName> Module<Rows<D, R>> for RowNorm<D>
where
    Norm<D>: for<'x> Module<&'x Rows<D, R>, Output = Rows<D, R>>,
{
    type Output = Rows<D, R>;

    fn forward(&self, device: &mut Device, input: Rows<D, R>) -> Self::Output {
        self.0.forward(device, &input)
    }
}

type Body<E, L, N> = transformer::Encoder<E, L, N>;

/// Unmasked layers: the env is empty, the state the encoder's layer slots.
impl<'s, I, Embedding, Layer, Norm, LayerState, D: AxisName, R: AxisName, const N: usize>
    Module<(&mut Context<I, D, R, N>, (), &'s mut [LayerState; N])>
    for Body<Embedding, [Layer; N], Norm>
where
    Embedding: for<'x> Module<&'x I, Output = Rows<D, R>>,
    Layer: for<'t> Module<(Rows<D, R>, (), &'t mut LayerState), Output = Rows<D, R>>,
    Norm: Module<Rows<D, R>, Output = Rows<D, R>>,
{
    type Output = Rows<D, R>;

    fn forward(
        &self,
        device: &mut Device,
        (context, env, state): (&mut Context<I, D, R, N>, (), &'s mut [LayerState; N]),
    ) -> Self::Output {
        self.forward(
            device,
            (
                (&context.input, &mut context.features, &mut context.last),
                env,
                state,
            ),
        )
    }
}

impl<I, Embedding, Layer, Norm, D: AxisName, R: AxisName, const N: usize>
    Module<&mut Context<I, D, R, N>> for Body<Embedding, [Layer; N], Norm>
where
    Self:
        for<'c, 's> Module<(&'c mut Context<I, D, R, N>, (), &'s mut [(); N]), Output = Rows<D, R>>,
{
    type Output = Rows<D, R>;

    fn forward(&self, device: &mut Device, context: &mut Context<I, D, R, N>) -> Self::Output {
        self.forward(device, (context, (), &mut [(); N]))
    }
}

type Prefix<W> = vision::Prepend<Rows<W, Single>, Concat>;

pub type Norm<W> = LayerNorm<Vector<W>, Scalar>;

type Vector<W> = HbmTensor<f32, m![1], m![W]>;

pub type Layer<W, I, H, A> = transformer::PreNorm<Attention<W, H>, Mlp<W, I, A>, Norm<W>, Add>;

type Attention<W, H> = attention::Full<
    attention::Projection<Linear<W, W>>,
    ops::functional::attention::Attention<PhantomData<H>, Scalar>,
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
    vision::Embedding<Patch<C, D, P, P>, NoPrefix, Rows<D, Patches<H, W, P>>, NoNorm, Add>,
    [Layer<D, I, A, NewGelu>; N],
    RowNorm<D>,
>;

/// Learned-probe attention pooling followed by a residual feed-forward layer.
pub type SiglipHead<D, I, A> = vision::Pool<
    Rows<D, Single>,
    Linear<D, D>,
    Linear<D, D>,
    Linear<D, D>,
    ops::functional::attention::Attention<PhantomData<A>, Scalar>,
    Linear<D, D>,
    Residual<Norm<D>, Mlp<D, I, NewGelu>, Add>,
>;

/// F32 image pixels ordered by channel, height and width.
pub type Pixels<C, H, W> = Image<C, H, W>;

/// Number of non-overlapping square patches in an image.
pub type Patches<H, W, P> = Grid<H, W, P, P>;

/// CLIP patch rows plus one prepended class-token row.
pub type Tokens<H, W, P> = Sum<Single, Patches<H, W, P>>;

/// Row-major F32 image features.
pub type Rows<W, N> = image::Rows<W, N>;

/// Image input with writable layer-input captures and a pre-normalization final capture.
#[derive(DeviceSend)]
pub struct Context<I, D: AxisName, R: AxisName, const N: usize> {
    /// Pixel input accepted by the selected image embedding.
    pub input: I,
    /// Input feature rows for each encoder layer.
    pub features: [Rows<D, R>; N],
    /// Final layer output before the encoder's final normalization.
    pub last: Rows<D, R>,
}

/// Image tower family and its embedding and pooling conventions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// Class-token image encoding.
    Clip,
    /// Patch-only encoding with optional attention pooling.
    Siglip,
}
