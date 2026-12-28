//! Self-attention decoding interleaved with gated reads of cached image features.
use super::encoder;
use super::*;
use crate::Module;
pub use crate::models::{Ids, ScalarTensor};
use crate::modules::attention;
use crate::modules::{feedforward::glu::Glu, language, multimodal, residual, transformer};
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::activation::elementwise::cast::Convert;
use crate::ops::functional::activation::elementwise::multiply::{Multiply, RowScale};
use crate::ops::functional::activation::{Silu, Tanh};
use crate::ops::functional::attention::Attention;
use crate::ops::functional::attention::full;
use crate::ops::functional::attention::table::{KeyValue, Read, Selection};
use crate::ops::functional::embedding::Lookup;
use crate::ops::functional::embedding::gather::RowStorage;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::linear::Affine;
use crate::ops::functional::normalization::Rms;
use crate::ops::functional::normalization::adaptive::gated;
use crate::ops::functional::rotary;
use std::marker::PhantomData;

/// The image encoder and the decoder whose cross-attention layers read its features.
pub type Model = multimodal::EncoderDecoder<vision::Model, Decoder>;

/// Normalized text body followed by its vocabulary head.
pub type Decoder = language::Readout<Body, Logits>;

/// Token decoder with interleaved gated image attention and final RMS normalization.
pub type Body = language::Normalized<language::Backbone<Embedding, Layers>, Norm>;

/// The self-attention and the gated cross-attention layers, each kind in checkpoint order.
#[derive(DeviceSend)]
pub struct Layers {
    pub text: [Layer; TEXT],
    pub cross: [CrossLayer; CROSS.len()],
}

/// Self-attention layers read the step's positions, cross layers the rows their gates keep; a
/// layer's slot holds its cache, writes and history read, or for a cross layer its memory read.
impl<Q: AxisName> Module<&mut Input<Q>> for Body {
    type Output = Rows<Hidden, Q>;

    fn forward(&self, device: &mut Device, input: &mut Input<Q>) -> Self::Output {
        let Input {
            tokens,
            step,
            states,
            memory,
        } = input;
        // Indexed borrows, since `each_ref` builds raw pointers that device code cannot lower.
        let mut cross = [0, 1, 2, 3, 4, 5, 6, 7].map(|index| {
            let (offsets, count) = &memory.read[index];
            let read = Read {
                count,
                offsets,
                bias: &memory.bias,
            };
            (read, &memory.caches[index])
        });
        let mut histories = states
            .each_mut()
            .map(|(cache, write, offsets)| (cache, &*write, step.read(offsets)));
        let mut text = histories
            .each_mut()
            .map(|(cache, write, read)| (&mut **cache, *write, &*read));
        let layers = &self.body.body;
        let mut hidden = self.body.embedding.forward(&mut *device, &*tokens);
        for (period, slot) in cross.iter_mut().enumerate() {
            let first = period * (PERIOD - 1);
            #[unroll]
            for offset in 0..PERIOD {
                if offset == CROSS[0] {
                    hidden = layers.cross[period]
                        .forward(&mut *device, (hidden, &memory.rows, &mut *slot));
                } else {
                    let layer = first + offset - (offset > CROSS[0]) as usize;
                    let env = (&step.positions, ());
                    hidden =
                        layers.text[layer].forward(&mut *device, (hidden, env, &mut text[layer]));
                }
            }
        }
        self.norm.forward(device, &hidden)
    }
}

/// Without image memory only the text layers run, so no cross layer's slot is lent.
impl<Q: AxisName> Module<&mut Input<Q, ()>> for Body {
    type Output = Rows<Hidden, Q>;

    fn forward(&self, device: &mut Device, input: &mut Input<Q, ()>) -> Self::Output {
        let Input {
            tokens,
            step,
            states,
            ..
        } = input;
        let mut histories = states
            .each_mut()
            .map(|(cache, write, offsets)| (cache, &*write, step.read(offsets)));
        let mut text = histories
            .each_mut()
            .map(|(cache, write, read)| (&mut **cache, *write, &*read));
        let mut hidden = self.body.embedding.forward(&mut *device, &*tokens);
        for (layer, slot) in text.iter_mut().enumerate() {
            hidden = self.body.body.text[layer]
                .forward(&mut *device, (hidden, (&step.positions, ()), slot));
        }
        self.norm.forward(device, &hidden)
    }
}

impl<Q: AxisName> Module<&mut Input<Q>> for encoder::Model {
    type Output = Rows<Hidden, Q>;

    fn forward(&self, device: &mut Device, input: &mut Input<Q>) -> Self::Output {
        Module::forward(&self.decoder, device, input)
    }
}

type Embedding = Lookup<HbmTensor<bf16, m![1], m![Embeddings, Hidden]>>;

pub type Layer = transformer::PreNorm<SelfAttention, Mlp, Norm, Add>;

type SelfAttention = attention::Cached<
    Projection,
    rotary::SplitHalf<Head>,
    Scatter,
    (),
    Attend,
    Linear<Hidden, Hidden>,
>;

type Projection =
    attention::Projection<Linear<Hidden, Hidden>, Linear<Hidden, KvWidth>, Linear<Hidden, KvWidth>>;

type Linear<I, O> = Affine<HbmTensor<bf16, m![1], m![O, I]>, [HbmTensor<bf16, m![1], m![O]>; 0]>;

pub type Attend = Attention<PhantomData<Heads>, ScalarTensor>;

pub type Mlp = Glu<
    Linear<Hidden, Intermediate>,
    Silu,
    Linear<Hidden, Intermediate>,
    Multiply,
    Linear<Intermediate, Hidden>,
>;

pub type Norm = Rms<HbmTensor<bf16, m![1], m![Hidden]>, ScalarTensor>;

pub type CrossLayer = transformer::Gated<
    transformer::PreNorm<
        CrossAttention,
        Mlp,
        Norm,
        residual::Gated<ScalarTensor, Tanh, RowScale, gated::Add>,
    >,
>;

/// Normalized text queries attending to cached projected image keys and values.
pub type CrossAttention =
    attention::Cross<Query, CrossKeyValue, Scatter, (), Attend, Linear<Hidden, Hidden>>;

/// Projects image features into normalized cross-attention keys and values.
#[derive(DeviceSend)]
pub struct CrossKeyValue {
    pub key: Key,
    pub value: Linear<Hidden, KvWidth>,
}

impl<'x, X, K, V> Module<&'x X> for CrossKeyValue
where
    Key: Module<&'x X, Output = K>,
    Linear<Hidden, KvWidth>: Module<&'x X, Output = V>,
{
    type Output = (K, V);

    fn forward(&self, device: &mut Device, input: &'x X) -> (K, V) {
        let key = self.key.forward(&mut *device, input);
        let value = self.value.forward(device, input);
        (key, value)
    }
}

/// Projects hidden rows and applies untiled per-head RMS normalization.
#[derive(DeviceSend)]
pub struct NormalizedProjection<Out: AxisName> {
    pub linear: Linear<Hidden, Out>,
    pub norm: full::Untiled<Head>,
}

impl<I, Projected, Res, Out: AxisName> Module<I> for NormalizedProjection<Out>
where
    Linear<Hidden, Out>: Module<I, Output = Projected>,
    full::Untiled<Head>: for<'x> Module<&'x Projected, Output = Res>,
{
    type Output = Res;

    fn forward(&self, device: &mut Device, input: I) -> Res {
        let projected = self.linear.forward(&mut *device, input);
        self.norm.forward(device, &projected)
    }
}

// A decoded row and the image rows come in no whole norm tile.
type Query = NormalizedProjection<Hidden>;
type Key = NormalizedProjection<KvWidth>;

/// Bias-free vocabulary projection returned as F32 scores.
#[derive(DeviceSend)]
pub struct Logits {
    pub linear: Linear<Hidden, Vocabulary>,
    pub cast: Convert<f32>,
}

impl<I, Projected, Out> Module<I> for Logits
where
    Linear<Hidden, Vocabulary>: Module<I, Output = Projected>,
    Convert<f32>: for<'x> Module<&'x Projected, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let projected = self.linear.forward(&mut *device, input);
        self.cast.forward(device, &projected)
    }
}

/// Query-major BF16 feature rows.
pub type Rows<W, Q> = HbmTensor<bf16, m![1], m![Q, W]>;

/// Opaque key/value row storage shared between image encoding and text decoding.
pub type Storage = KeyValue<RowStorage<KvWidth, bf16>>;

/// Key/value byte offsets for each query row.
pub type Offsets<Q> = KeyValue<Ids<Q>>;

/// Per-row key/value offsets and number of rows to write.
pub type Write<Q> = (Offsets<Q>, HbmTensor<i32, m![1], m![1]>);

/// Writable cache with its write destinations and the history rows it reads.
pub type State<Q> = (Storage, Write<Q>, Selection);

/// Rotary positions, attended length and query-major bias every self-attention layer reads.
#[derive(DeviceSend)]
pub struct Step<Q: AxisName> {
    /// Rotary position of each query row.
    pub positions: Ids<Q>,
    /// Number of history rows each layer reads.
    pub length: HbmTensor<i32, m![1], m![1]>,
    /// Query-major additive mask over the history rows.
    pub bias: Slice<ScalarTensor>,
}

impl<Q: AxisName> Step<Q> {
    /// A layer's read of its history rows at `offsets`.
    fn read<'a>(&'a self, offsets: &'a Selection) -> Read<'a> {
        Read {
            count: &self.length,
            offsets,
            bias: &self.bias,
        }
    }
}

/// Query-major vocabulary scores, excluding the eight image-only embedding entries.
pub type Scores<Q> = HbmTensor<f32, m![1], m![Q, Vocabulary]>;

/// Image cross-attention caches, row selection, and per-query residual mask.
#[derive(DeviceSend)]
pub struct Memory<Q: AxisName> {
    /// One key/value store per cross-attention layer.
    pub caches: [Storage; 8],
    /// Per-layer image-memory row selection and the number of rows read.
    pub read: [(Selection, HbmTensor<i32, m![1], m![1]>); 8],
    /// Query-major bias over the image-memory rows every cross-attention layer reads.
    pub bias: Slice<ScalarTensor>,
    /// Per-query multiplier masking gated image-attention residuals.
    pub rows: HbmTensor<bf16, m![1], m![Q]>,
}

/// Token rows, writable self-attention state, and optional cached image memory.
#[derive(DeviceSend)]
pub struct Input<Q: AxisName, M = Memory<Q>> {
    /// Token indices, including image-only entries in the embedding table.
    pub tokens: Ids<Q>,
    /// What every self-attention layer reads.
    pub step: Step<Q>,
    /// Writable state of each self-attention layer.
    pub states: [State<Q>; 32],
    /// Image caches and read mask, or unit for text-only execution.
    pub memory: M,
}

/// Decoder positions occupied by cross-attention rather than self-attention layers.
pub const CROSS: [usize; 8] = [3, 8, 13, 18, 23, 28, 33, 38];

/// Self-attention layers.
const TEXT: usize = 32;

/// One layer of every `PERIOD` reads the image memory.
const PERIOD: usize = CROSS[1] - CROSS[0];

const _: () = {
    let mut at = 0;
    while at < CROSS.len() {
        assert!(CROSS[at] == PERIOD * at + CROSS[0]);
        at += 1;
    }
    assert!(TEXT == CROSS.len() * (PERIOD - 1));
};
