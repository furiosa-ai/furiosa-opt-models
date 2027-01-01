//! The CLIP image encoder with independently callable feature readouts.
use super::QuickGelu;
use crate::Module;
use crate::functional::attention::table::Offset;
use crate::functional::convolution::image::{Grid, Image};
use crate::functional::embedding::embedding;
use crate::functional::linear::affine::{Inputs, Outputs};
use crate::functional::shape::Sum;
use crate::models::encoder::{FeatureHead, TappedStack};
use crate::modules::attention::dot_product;
use crate::modules::elementwise::Add;
use crate::modules::identity::Identity;
use crate::modules::linear;
use crate::modules::normalization::LayerNorm;
use crate::modules::vision::{self, Patch};
use crate::modules::{attention, feedforward, transformer};
use crate::tensor::{layout::Single, memory::Rows, prelude::*, scalar::Scalar};
use std::marker::PhantomData;

/// CLIP token features paired with their pooled class-token vector.
pub type Clip<C, H, W, P, D, I, A, const N: usize> =
    FeatureHead<ClipBody<C, H, W, P, D, I, A, N>, ClipHead<D>>;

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
    Identity,
>;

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

/// Image embedding, encoder layers and final normalization with feature captures.
pub type Body<E, L, N> = TappedStack<E, L, N>;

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

/// Prepends the learned class-token row to the patch sequence.
#[derive(DeviceSend)]
pub struct Prepend<W: AxisName> {
    pub prefix: Rows<f32, Single, W>,
}

impl<W: AxisName, R: AxisName> Module<Rows<f32, R, W>> for Prepend<W> {
    type Output = Rows<f32, Sum<Single, R>, W>;

    fn forward(&self, _: &mut Device, _: Rows<f32, R, W>) -> Self::Output {
        todo!("NPU concatenation of contiguous token rows, first input before second")
    }
}

type Prefix<W> = Prepend<W>;

pub type Norm<W> = LayerNorm<Vector<W>, Scalar<f32>>;

type Vector<W> = HbmTensor<f32, m![1], m![W]>;

pub type Layer<W, I, H, A> = transformer::PreNorm<Attention<W, H>, Mlp<W, I, A>, Norm<W>, Add>;

type Attention<W, H> = attention::Attention<
    attention::Projection<Linear<W, W>>,
    dot_product::DotProduct<PhantomData<H>, Scalar<f32>>,
    Linear<W, W>,
    "out_proj",
>;

pub type Linear<I, O, const B: usize = 1> = linear::Linear<
    HbmTensor<f32, m![1], m![{ Symbol<Outputs<O>> }, { Symbol<Inputs<I>> }]>,
    [HbmTensor<f32, m![1], m![{ Symbol<Outputs<O>> }]>; B],
>;

pub type Mlp<W, I, A> = feedforward::Mlp<Linear<W, I>, A, Linear<I, W>>;

/// Class-token row selection followed by normalization.
#[derive(DeviceSend)]
pub struct ClipHead<D: AxisName> {
    pub offset: Offset,
    pub norm: Norm<D>,
}

impl<R: AxisName, D: AxisName> Module<&Rows<f32, R, D>> for ClipHead<D> {
    type Output = Rows<f32, Single, D>;

    fn forward(&self, device: &mut Device, input: &Rows<f32, R, D>) -> Self::Output {
        let selected: Rows<f32, Single, D> = embedding(&mut *device, (input, &self.offset));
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
    FeatureHead<ClipBody<C, H, W, P, D, I, A, N>, ProjectedHead<D, O>>;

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
