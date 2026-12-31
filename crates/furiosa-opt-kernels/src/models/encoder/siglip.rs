//! SigLIP: text and image encoders, their pairwise logits, and the image tower on its own.
use super::clip;
use super::clip::Linear;
use super::clip::vision::{Body, Layer, Mlp, Norm, Patches, RowNorm};
use crate::Module;
use crate::functional::attention::table::Offset;
use crate::modules::activation::NewGelu;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::elementwise::Add;
use crate::modules::identity::Identity;
use crate::modules::indexing::Gather;
use crate::modules::language::{self, Readout, SelectRow};
use crate::modules::normalization::Normalize;
use crate::modules::residual::Residual;
use crate::modules::vision::{self, Patch};
use crate::tensor::layout::Single;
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
    vision::Embedding<Patch<C, D, P, P>, Identity, Rows<f32, Patches<H, W, P>, D>, Identity, Add>,
    [Layer<D, I, A, NewGelu>; N],
    RowNorm<D>,
>;

/// Learned-probe attention pooling followed by a residual feed-forward layer.
pub type VisionHead<D, I, A> = AttentionPool<
    Rows<f32, Single, D>,
    Linear<D, D>,
    Linear<D, D>,
    Linear<D, D>,
    DotProduct<PhantomData<A>, Scalar<f32>>,
    Linear<D, D>,
    Residual<Norm<D>, Mlp<D, I, NewGelu>, Add>,
>;

/// Pools hidden features with learned queries, then applies a residual transformation.
#[derive(DeviceSend)]
pub struct AttentionPool<Probe, Query, Key, Value, Attend, Project, Residual> {
    /// Learned input to the query projection.
    pub probe: Probe,
    /// Projects the learned probe into attention queries.
    pub query: Query,
    /// Projects hidden features into attention keys.
    pub key: Key,
    /// Projects hidden features into attention values.
    pub value: Value,
    /// Attention from learned queries to the hidden features.
    pub attend: Attend,
    /// Output projection of the attended values.
    pub project: Project,
    /// Residual transformation of the pooled output.
    pub residual: Residual,
}

impl<X, Probe, Q, K, V, A, Y, O, Query, Key, Value, Attend, Project, Residual> Module<&X>
    for AttentionPool<Probe, Query, Key, Value, Attend, Project, Residual>
where
    Query: for<'x> Module<&'x Probe, Output = Q>,
    Key: for<'x> Module<&'x X, Output = K>,
    Value: for<'x> Module<&'x X, Output = V>,
    Attend: for<'a, 'b, 'c> Module<(&'a Q, &'b K, &'c V), Output = A>,
    Project: for<'x> Module<&'x A, Output = Y>,
    Residual: for<'y> Module<&'y Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, hidden: &X) -> O {
        let query = self.query.forward(&mut *device, &self.probe);
        let key = self.key.forward(&mut *device, hidden);
        let value = self.value.forward(&mut *device, hidden);
        let attended = self.attend.forward(&mut *device, (&query, &key, &value));
        let pooled = self.project.forward(&mut *device, &attended);
        self.residual.forward(device, &pooled)
    }
}
