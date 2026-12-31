//! Self-attention decoding interleaved with gated reads of cached image features.
use super::{encoder, *};
use crate::Module;
use crate::functional::attention::table::{KeyValue, Read, Selection};
use crate::functional::embedding::gather::RowStorage;
use crate::models::decoder;
use crate::modules::activation::{Silu, Tanh};
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::elementwise::{Add, Convert, Multiply, RowScale};
use crate::modules::feedforward::glu::Glu;
use crate::modules::indexing::Scatter;
use crate::modules::linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::normalization::head;
use crate::modules::rotary::SplitHalf;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, language, multimodal, transformer};
use crate::tensor::memory::Transfer;
use crate::tensor::memory::{Ids, Rows};
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::prelude::Device;
use furiosa_opt_std::prelude::DeviceSend;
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
    type Output = Rows<bf16, Q, Hidden>;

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
        let layers = &self.body.layers;
        let mut hidden = self.body.embed_tokens.forward(&mut *device, &*tokens);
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
    type Output = Rows<bf16, Q, Hidden>;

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
        let mut hidden = self.body.embed_tokens.forward(&mut *device, &*tokens);
        for (layer, slot) in text.iter_mut().enumerate() {
            hidden = self.body.layers.text[layer]
                .forward(&mut *device, (hidden, (&step.positions, ()), slot));
        }
        self.norm.forward(device, &hidden)
    }
}

impl<Q: AxisName> Module<&mut Input<Q>> for encoder::Model {
    type Output = Rows<bf16, Q, Hidden>;

    fn forward(&self, device: &mut Device, input: &mut Input<Q>) -> Self::Output {
        Module::forward(&self.decoder, device, input)
    }
}

type Embedding =
    language::Embedding<Embeddings, Hidden, m![1], HbmTensor<bf16, m![1], m![Embeddings, Hidden]>>;

pub type Layer = transformer::PreNorm<SelfAttention, Mlp, Norm, Add>;

type SelfAttention = attention::Attention<
    attention::Positioned<Projection, SplitHalf<Head>>,
    attention::KeyValue<Scatter, ()>,
    Attend,
    Linear<Hidden, Hidden>,
>;

type Projection =
    attention::Projection<Linear<Hidden, Hidden>, Linear<Hidden, KvWidth>, Linear<Hidden, KvWidth>>;

type Linear<I, O> =
    linear::Linear<HbmTensor<bf16, m![1], m![O, I]>, [HbmTensor<bf16, m![1], m![O]>; 0]>;

pub type Attend = DotProduct<PhantomData<Heads>, Scalar<f32>>;

pub type Mlp = Glu<
    Linear<Hidden, Intermediate>,
    Silu,
    Linear<Hidden, Intermediate>,
    Multiply,
    Linear<Intermediate, Hidden>,
>;

pub type Norm = RmsNorm<Hidden, Scalar<f32>, m![1], HbmTensor<bf16, m![1], m![Hidden]>>;

pub type CrossLayer = GatedLayer<
    transformer::PreNorm<CrossAttention, Mlp, Norm, Gated<Scalar<f32>, Tanh, RowScale, Add>>,
>;

/// Normalized text queries attending to cached projected image keys and values.
pub type CrossAttention = attention::Attention<
    Query,
    attention::Stored<CrossKeyValue, Scatter, ()>,
    Attend,
    Linear<Hidden, Hidden>,
>;

/// Projects image features into normalized cross-attention keys and values.
#[derive(DeviceSend)]
pub struct CrossKeyValue {
    pub k_proj: Key,
    pub v_proj: Linear<Hidden, KvWidth>,
}

impl<'x, X, K, V> Module<&'x X> for CrossKeyValue
where
    Key: Module<&'x X, Output = K>,
    Linear<Hidden, KvWidth>: Module<&'x X, Output = V>,
{
    type Output = (K, V);

    fn forward(&self, device: &mut Device, input: &'x X) -> (K, V) {
        let key = self.k_proj.forward(&mut *device, input);
        let value = self.v_proj.forward(device, input);
        (key, value)
    }
}

// A decoded row and the image rows come in no whole norm tile.
type Query = decoder::HeadNorm<Linear<Hidden, Hidden>, head::HeadNorm<Head>>;
type Key = decoder::HeadNorm<Linear<Hidden, KvWidth>, head::HeadNorm<Head>>;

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
    pub bias: Slice<Scalar<f32>>,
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
    pub bias: Slice<Scalar<f32>>,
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

/// Adds the branch output, masked to the live rows and scaled by the activated gate, to the input.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Gated<Weight, Activation, Mask, Add> {
    pub gate: Weight,
    pub activation: Activation,
    pub mask: Mask,
    pub add: Add,
}

/// The live rows the mask keeps accompany the residual and branch inputs.
impl<'e, X, Y, R, Weight, G, Activation, Mask, Add> Module<(&X, &Y, &'e R)>
    for Gated<Weight, Activation, Mask, Add>
where
    Activation: for<'w> Module<&'w Weight, Output = G>,
    Mask: for<'y> Module<(&'y Y, &'e R), Output = Y>,
    Add: for<'x, 'y, 'g> Module<(&'x X, &'y Y, &'g G), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (input, branch, rows): (&X, &Y, &'e R)) -> X {
        let branch = self.mask.forward(&mut *device, (branch, rows));
        let gate = self.activation.forward(&mut *device, &self.gate);
        self.add.forward(device, (input, &branch, &gate))
    }
}

/// Wraps a layer whose residual merges read the call's env (such as [`Gated`]).
#[derive(Clone, DeviceSend, Transfer)]
pub struct GatedLayer<L>(pub L);

impl<X, N1, A, H, N2, F, O, Attention, FeedForward, Norm, Add, Ctx: Copy> Module<(X, Ctx)>
    for GatedLayer<PreNorm<Attention, FeedForward, Norm, Add>>
where
    Norm: for<'x> Module<&'x X, Output = N1> + for<'h> Module<&'h H, Output = N2>,
    Attention: for<'y> Module<(&'y N1, Ctx), Output = A>,
    FeedForward: for<'y> Module<&'y N2, Output = F>,
    Add: for<'x, 'a> Module<(&'x X, &'a A, Ctx), Output = H>
        + for<'h, 'f> Module<(&'h H, &'f F, Ctx), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, ctx): (X, Ctx)) -> O {
        let normalized = self.0.input_layernorm.forward(&mut *device, &input);
        let branch = self.0.self_attn.forward(&mut *device, (&normalized, ctx));
        let hidden = self
            .0
            .attention_add
            .forward(&mut *device, (&input, &branch, ctx));
        let normalized = self
            .0
            .post_attention_layernorm
            .forward(&mut *device, &hidden);
        let branch = self.0.mlp.forward(&mut *device, &normalized);
        self.0.mlp_add.forward(device, (&hidden, &branch, ctx))
    }
}

impl<'s, X, N1, A, H, N2, F, O, AttentionState, Attention, FeedForward, Norm, Add, Env: Copy>
    Module<(X, Env, &'s mut AttentionState)>
    for GatedLayer<PreNorm<Attention, FeedForward, Norm, Add>>
where
    Norm: for<'x> Module<&'x X, Output = N1> + for<'h> Module<&'h H, Output = N2>,
    Attention: for<'y> Module<(&'y N1, Env, &'s mut AttentionState), Output = A>,
    FeedForward: for<'y> Module<&'y N2, Output = F>,
    Add: for<'x, 'a> Module<(&'x X, &'a A, Env), Output = H>
        + for<'h, 'f> Module<(&'h H, &'f F, Env), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, attention): (X, Env, &'s mut AttentionState),
    ) -> O {
        let normalized = self.0.input_layernorm.forward(&mut *device, &input);
        let branch = self
            .0
            .self_attn
            .forward(&mut *device, (&normalized, env, attention));
        let hidden = self
            .0
            .attention_add
            .forward(&mut *device, (&input, &branch, env));
        let normalized = self
            .0
            .post_attention_layernorm
            .forward(&mut *device, &hidden);
        let branch = self.0.mlp.forward(&mut *device, &normalized);
        self.0.mlp_add.forward(device, (&hidden, &branch, env))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    /// Each module records itself in the log it holds, so a test reads the order of the calls.
    struct Scale<'t>(i32, &'t RefCell<Vec<i32>>);

    impl Module<&i32> for Scale<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, input: &i32) -> i32 {
            self.1.borrow_mut().push(self.0);
            input * self.0
        }
    }

    struct Mask<'t>(&'t RefCell<Vec<i32>>);

    impl Module<(&i32, &i32)> for Mask<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (input, rows): (&i32, &i32)) -> i32 {
            self.0.borrow_mut().push(10);
            input * rows
        }
    }

    struct Add<'t>(&'t RefCell<Vec<i32>>);

    impl Module<(&i32, &i32, &i32)> for Add<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (input, branch, gate): (&i32, &i32, &i32)) -> i32 {
            self.0.borrow_mut().push(20);
            input + branch * gate
        }
    }

    /// Row masking precedes gate activation, and both apply only to the residual branch.
    #[test]
    fn masks_branch_before_gate() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let normalized = Scale(2, trace).forward(&mut *device, &7);
        let branch = Scale(3, trace).forward(&mut *device, &normalized);
        let merge = Gated {
            gate: 1,
            activation: Scale(2, trace),
            mask: Mask(trace),
            add: Add(trace),
        };
        let output = merge.forward(device, (&7, &branch, &3));
        assert_eq!(output, 259);
        assert_eq!(*trace.borrow(), [2, 3, 10, 2, 20]);
    }
}
