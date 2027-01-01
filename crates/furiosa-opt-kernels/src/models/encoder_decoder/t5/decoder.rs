//! Causal decoding appends self history and either creates or reads immutable encoder memory.

use super::{Embedding, Linear, Mask, Norm, Positions, RelativeBias, RelativeTable};
use crate::Module;
use crate::modules::attention;
use crate::modules::attention::dot_product;
use crate::modules::elementwise::Add;
use crate::modules::{language, transformer};
use crate::tensor::memory::{Ids, Rows};
use crate::tensor::{prelude::*, scalar::Scalar};
use std::marker::PhantomData;

/// Relative-position causal decoder with final normalization and vocabulary scores.
pub type Model<Vocabulary, Width, KvWidth, Heads, Buckets, F, S, const LAYERS: usize> =
    language::Readout<
        Body<
            Decoder<Vocabulary, Width, KvWidth, Heads, F, LAYERS>,
            RelativeBias<RelativeTable<Buckets, Heads>, false>,
        >,
        Head<Vocabulary, Width, S>,
    >;

/// Decoder body sharing one relative-position bias across its layers.
#[derive(DeviceSend)]
pub struct Body<Backbone, Bias> {
    /// Token embedding, self/cross-attention decoder layers, and final RMS normalization.
    pub backbone: Backbone,
    /// Causal relative-position table and bucket distance.
    pub bias: Bias,
}

/// Self attention takes the bias the step's positions and mask give, cross attention the source
/// mask beside the call's memory access; the state is the backbone's slot.
impl<
    's,
    'e,
    't,
    Backbone,
    Bias,
    A: Copy,
    BackboneState,
    W: AxisName,
    Q: AxisName,
    H: AxisName,
    S: AxisName,
    Heads: AxisName,
>
    Module<(
        &'t Ids<Q>,
        ((&'e Positions<Q, H>, &'e Mask<Q, H>, &'e Mask<Q, S>), A),
        &'s mut BackboneState,
    )> for Body<Backbone, Bias>
where
    Bias: Module<(&'e Positions<Q, H>, &'e Mask<Q, H>), Output = super::Bias<Heads, Q, H>>,
    Backbone: for<'b> Module<
            (
                &'t Ids<Q>,
                ((&'b (), &'b super::Bias<Heads, Q, H>), (&'e Mask<Q, S>, A)),
                &'s mut BackboneState,
            ),
            Output = Rows<f32, Q, W>,
        >,
{
    type Output = Rows<f32, Q, W>;

    fn forward(
        &self,
        device: &mut Device,
        (tokens, ((positions, mask, cross_mask), access), slot): (
            &'t Ids<Q>,
            ((&'e Positions<Q, H>, &'e Mask<Q, H>, &'e Mask<Q, S>), A),
            &'s mut BackboneState,
        ),
    ) -> Self::Output {
        let bias = self.bias.forward(&mut *device, (positions, mask));
        self.backbone
            .forward(device, (tokens, ((&(), &bias), (cross_mask, access)), slot))
    }
}

type Decoder<Vocabulary, Width, KvWidth, Heads, F, const LAYERS: usize> = language::Backbone<
    Embedding<Vocabulary, Width>,
    [Layer<Width, KvWidth, Heads, F>; LAYERS],
    Norm<Width>,
>;

/// Causal self attention, encoded-source attention, and feed-forward residuals.
pub type Layer<Width, KvWidth, Heads, F> = transformer::CrossLayer<
    Attention<Width, KvWidth, Heads>,
    CrossAttention<Width, KvWidth, Heads>,
    F,
    Norm<Width>,
    Add,
>;

type Attention<Width, KvWidth, Heads> = attention::Attention<
    attention::Projection<Linear<Width, KvWidth>>,
    dot_product::DotProduct<PhantomData<Heads>, Scalar<f32>>,
    Linear<KvWidth, Width>,
>;

type CrossAttention<Width, KvWidth, Heads> = attention::Attention<
    Linear<Width, KvWidth>,
    dot_product::DotProduct<PhantomData<Heads>, Scalar<f32>>,
    Linear<KvWidth, Width>,
    "o_proj",
    (),
    KeyValueProjection<Width, KvWidth>,
>;

/// Projects encoded source rows into cross-attention keys and values.
#[derive(DeviceSend)]
pub struct KeyValueProjection<Width: AxisName, KvWidth: AxisName> {
    pub key: Linear<Width, KvWidth>,
    pub value: Linear<Width, KvWidth>,
}

impl<'x, X, Y, Width: AxisName, KvWidth: AxisName> Module<&'x X>
    for KeyValueProjection<Width, KvWidth>
where
    Linear<Width, KvWidth>: Module<&'x X, Output = Y>,
{
    type Output = (Y, Y);

    fn forward(&self, device: &mut Device, input: &'x X) -> (Y, Y) {
        let key = self.key.forward(&mut *device, input);
        let value = self.value.forward(device, input);
        (key, value)
    }
}

/// The scaling `S` of a head that reads the token table, then the vocabulary projection.
#[derive(DeviceSend)]
pub struct Head<Vocabulary: AxisName, Width: AxisName, S = Scalar<f32>> {
    pub scale: S,
    pub projection: Linear<Width, Vocabulary>,
}

impl<R: AxisName, Vocabulary: AxisName, Width: AxisName> Module<&Rows<f32, R, Width>>
    for Head<Vocabulary, Width, Scalar<f32>>
{
    type Output = Rows<f32, R, Vocabulary>;

    fn forward(&self, _: &mut Device, _: &Rows<f32, R, Width>) -> Self::Output {
        todo!("NPU scaling by an unpadded scalar")
    }
}

impl<I, Out, Vocabulary: AxisName, Width: AxisName> Module<I> for Head<Vocabulary, Width, ()>
where
    Linear<Width, Vocabulary>: Module<I, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        self.projection.forward(device, input)
    }
}
