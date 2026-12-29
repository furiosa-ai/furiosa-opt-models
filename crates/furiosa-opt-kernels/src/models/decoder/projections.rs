//! The projections of a head-major decoder layer over a model's axes, by how a checkpoint stores
//! them.

use super::{Attention, Shape};
use crate::ops::linear::{Affine, Linear, fp8, nvfp4::tiled, output, query};
use crate::ops::swiglu::{self, spans};
use crate::tensor::memory::Transfer;
use crate::tensor::parallel::Chip;
use crate::tensor::quantization::fp8::Cancelled;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// The six projections of a layer, each its leaf in device memory.
pub struct Projections<Query, Key, Value, Output, GateUp, Down>(
    PhantomData<fn() -> (Query, Key, Value, Output, GateUp, Down)>,
);

/// The leaves of [`Projections`] by role; a layer holds each in its own memory.
pub trait Leaves {
    type Query: Transfer;
    type Key: Transfer;
    type Value: Transfer;
    /// Projects the attended query heads back to rows.
    type Output: Transfer;
    /// The packed gate and up projections.
    type GateUp: Transfer;
    type Down: Transfer;
}

impl<Query, Key, Value, Output, GateUp, Down> Leaves
    for Projections<Query, Key, Value, Output, GateUp, Down>
where
    Query: Transfer,
    Key: Transfer,
    Value: Transfer,
    Output: Transfer,
    GateUp: Transfer,
    Down: Transfer,
{
    type Query = Query;
    type Key = Key;
    type Value = Value;
    type Output = Output;
    type GateUp = GateUp;
    type Down = Down;
}

/// BF16 weights.
pub type Dense<S> = Projections<
    DenseHeads<Hidden<S>, QueryHeads<S>, Head<S>>,
    DenseHeads<Hidden<S>, KvHeads<S>, Head<S>>,
    DenseHeads<Hidden<S>, KvHeads<S>, Head<S>>,
    DenseOutput<QueryWidth<S>, Hidden<S>>,
    Linear<Hidden<S>, GateUp<S>, Chip>,
    Linear<Intermediate<S>, Hidden<S>, Chip>,
>;

/// E4M3 weights with one FP32 scale per output channel.
pub type ChannelScaled<S> = Projections<
    query::matrix::ChannelScaled<Hidden<S>, QueryHeads<S>, Head<S>>,
    query::matrix::ChannelScaled<Hidden<S>, KvHeads<S>, Head<S>>,
    query::matrix::ChannelScaled<Hidden<S>, KvHeads<S>, Head<S>>,
    output::matrix::ChannelScaled<QueryWidth<S>, Hidden<S>>,
    Linear<Hidden<S>, GateUp<S>, Chip, fp8::ChannelScaled<Hidden<S>, GateUp<S>>>,
    Linear<Intermediate<S>, Hidden<S>, Chip, fp8::ChannelScaled<Intermediate<S>, Hidden<S>>>,
>;

/// E4M3 weights with one BF16 scale per output channel, over activations that quantize per token
/// at run time.
pub type TokenScaled<S> = Projections<
    Affine<query::fp8::channel::WeightsIn<Hidden<S>, QueryHeads<S>, Head<S>>, ()>,
    Affine<query::fp8::channel::WeightsIn<Hidden<S>, KvHeads<S>, Head<S>>, ()>,
    Affine<query::fp8::channel::WeightsIn<Hidden<S>, KvHeads<S>, Head<S>>, ()>,
    output::fp8::channel::StoredIn<Hidden<S>, QueryWidth<S>>,
    spans::fp8::channel::GateUpWeights<Hidden<S>, Intermediate<S>>,
    spans::fp8::channel::DownWeights<Hidden<S>, Intermediate<S>>,
>;

/// E4M3 weights with one scale per 128 x 128 block, over activations that quantize per 128 inputs
/// at run time. The head norms cancel the queries' and keys' head scales, so only the values hold
/// theirs.
pub type BlockScaled<S> = Projections<
    Affine<query::fp8::WeightsIn<Hidden<S>, QueryHeads<S>, Head<S>, Cancelled>, ()>,
    Affine<query::fp8::WeightsIn<Hidden<S>, KvHeads<S>, Head<S>, Cancelled>, ()>,
    Affine<
        query::fp8::WeightsIn<
            Hidden<S>,
            KvHeads<S>,
            Head<S>,
            query::fp8::HeadScales<KvHeads<S>, Head<S>>,
        >,
        (),
    >,
    output::fp8::StoredIn<Hidden<S>, QueryWidth<S>>,
    spans::fp8::GateUpWeights<Hidden<S>, Intermediate<S>>,
    spans::fp8::DownWeights<Hidden<S>, Intermediate<S>>,
>;

/// E2M1 weights with one E4M3 scale per 16 inputs, packed as their tiled kernels read them, over
/// BF16 activations.
pub type Tiled<S> = Projections<
    tiled::qkv::QkvProjection<Hidden<S>, QueryWidth<S>>,
    tiled::qkv::QkvProjection<Hidden<S>, KvWidth<S>>,
    tiled::qkv::QkvProjection<Hidden<S>, KvWidth<S>>,
    tiled::output::Output<QueryWidth<S>, Hidden<S>>,
    tiled::mlp::GateUp<Hidden<S>, Intermediate<S>>,
    tiled::mlp::Down<Intermediate<S>, Hidden<S>>,
>;

type DenseHeads<In, Count, Width> = Affine<HbmTensor<bf16, Chip, m![Count, Width, In]>, ()>;
type DenseOutput<In, Out> = Affine<HbmTensor<bf16, Chip, m![Out, In]>, ()>;
type Hidden<S> = <S as Shape>::Hidden;
type Intermediate<S> = <S as Shape>::Intermediate;
type GateUp<S> = swiglu::GateUp<Intermediate<S>>;
type QueryHeads<S> = <S as Shape>::Queries;
type QueryWidth<S> = <<S as Shape>::First as Attention>::QueryWidth;
type KvWidth<S> = <<S as Shape>::First as Attention>::KvWidth;
type KvHeads<S> = <<S as Shape>::First as Attention>::Heads;
type Head<S> = <<S as Shape>::First as Attention>::Head;
