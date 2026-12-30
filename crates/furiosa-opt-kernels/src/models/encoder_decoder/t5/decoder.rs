//! Causal decoding appends self history and either creates or reads immutable encoder memory.

use super::{Embedding, Linear, Mask, Norm, Positions};
use crate::functional::activation::elementwise::add::Add;
use crate::functional::activation::elementwise::multiply::Scale;
use crate::functional::embedding::gather::Gather;
use crate::functional::embedding::scatter::Scatter;
use crate::models::encoder::Unpositioned;
use crate::modules::attention::{self, relative};
use crate::modules::{language, transformer};
use crate::tensor::memory::{Ids, Rows};
use crate::tensor::scalar::Scalar;
use crate::{Module, functional};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Relative-position causal decoder with final normalization and vocabulary scores.
pub type Model<Vocabulary, Width, KvWidth, Heads, Buckets, F, S, const LAYERS: usize> =
    language::Readout<
        Body<
            Decoder<Vocabulary, Width, KvWidth, Heads, F, LAYERS>,
            Norm<Width>,
            relative::Bias<relative::Table<Buckets, Heads>, false>,
        >,
        Head<Vocabulary, Width, S>,
    >;

/// Decoder body sharing one relative-position bias across its layers.
#[derive(DeviceSend)]
pub struct Body<Backbone, Norm, Bias> {
    /// Token embedding and self/cross-attention decoder layers.
    pub backbone: Backbone,
    /// Final RMS normalization.
    pub norm: Norm,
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
    Norm,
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
    )> for Body<Backbone, Norm, Bias>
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
    Norm: for<'x> Module<&'x Rows<f32, Q, W>, Output = Rows<f32, Q, W>>,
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
        let hidden = self.backbone.forward(
            &mut *device,
            (tokens, ((&(), &bias), (cross_mask, access)), slot),
        );
        self.norm.forward(device, &hidden)
    }
}

type Decoder<Vocabulary, Width, KvWidth, Heads, F, const LAYERS: usize> =
    language::Backbone<Embedding<Vocabulary, Width>, [Layer<Width, KvWidth, Heads, F>; LAYERS]>;

/// Causal self attention, encoded-source attention, and feed-forward residuals.
pub type Layer<Width, KvWidth, Heads, F> = transformer::CrossLayer<
    Attention<Width, KvWidth, Heads>,
    CrossAttention<Width, KvWidth, Heads>,
    F,
    Norm<Width>,
    Add,
>;

type Attention<Width, KvWidth, Heads> = attention::Cached<
    attention::Projection<Linear<Width, KvWidth>>,
    Unpositioned,
    Scatter,
    Gather,
    functional::attention::Attention<PhantomData<Heads>, Scalar<f32>>,
    Linear<KvWidth, Width>,
>;

type CrossAttention<Width, KvWidth, Heads> = attention::Cross<
    Linear<Width, KvWidth>,
    KeyValueProjection<Width, KvWidth>,
    Scatter,
    Gather,
    functional::attention::Attention<PhantomData<Heads>, Scalar<f32>>,
    Linear<KvWidth, Width>,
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
pub struct Head<Vocabulary: AxisName, Width: AxisName, S = Scale> {
    pub scale: S,
    pub projection: Linear<Width, Vocabulary>,
}

impl<I, Scaled, Out, Vocabulary: AxisName, Width: AxisName, S> Module<I>
    for Head<Vocabulary, Width, S>
where
    S: Module<I, Output = Scaled>,
    Linear<Width, Vocabulary>: Module<Scaled, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let scaled = self.scale.forward(&mut *device, input);
        self.projection.forward(device, scaled)
    }
}
