//! The encoder shares one relative-position bias across its layers and captures their inputs.

use super::{Bias, Embedding, Linear, Mask, Norm, RelativeBias, RelativePositions, RelativeTable};
use crate::Module;
use crate::models::encoder::NormalizedEncoder;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::elementwise::Add;
use crate::modules::identity::{First, Identity};
use crate::modules::indexing::Store;
use crate::modules::{attention, transformer};
use crate::tensor::memory::{Ids, Rows};
use crate::tensor::prelude::*;
use crate::tensor::scalar::Scalar;
use std::marker::PhantomData;

/// Encoder specialized to token width, attention geometry, and feed-forward form.
pub type Encoder<Vocabulary, Width, KvWidth, Heads, Buckets, F, const LAYERS: usize> = Body<
    Embedding<Vocabulary, Width>,
    [Layer<Width, KvWidth, Heads, F>; LAYERS],
    Norm<Width>,
    RelativeBias<RelativeTable<Buckets, Heads>>,
>;

/// Token encoder sharing one relative-position bias across all layers.
#[derive(DeviceSend)]
pub struct Body<Embedding, Layers, Norm, Bias> {
    /// Shared token embedding table.
    pub embedding: Embedding,
    /// Pre-normalized attention and feed-forward layers.
    pub layers: Layers,
    /// Final per-row RMS normalization.
    pub norm: Norm,
    /// Relative-position table and bucket-distance configuration.
    pub bias: Bias,
}

/// The layers' attention reads the masked relative-position bias in its context.
impl<
    'c,
    Embedding,
    Layer,
    Norm,
    B,
    Width: AxisName,
    Count: AxisName,
    Heads: AxisName,
    const LAYERS: usize,
> Module<&'c mut Context<Width, Count, LAYERS>> for Body<Embedding, [Layer; LAYERS], Norm, B>
where
    Embedding: Module<&'c Ids<Count>, Output = Rows<f32, Count, Width>>,
    B: for<'x> Module<
            (&'x RelativePositions<&'x Ids<Count>>, &'x Mask<Count>),
            Output = Bias<Heads, Count>,
        >,
    Layer: for<'b> Module<
            (
                Rows<f32, Count, Width>,
                &'b attention::Context<&'static (), (), &'b Bias<Heads, Count>>,
            ),
            Output = Rows<f32, Count, Width>,
        >,
    Norm: for<'x> Module<&'x Rows<f32, Count, Width>, Output = Rows<f32, Count, Width>>,
{
    type Output = Rows<f32, Count, Width>;

    fn forward(
        &self,
        device: &mut Device,
        context: &'c mut Context<Width, Count, LAYERS>,
    ) -> Self::Output {
        let Context {
            tokens,
            positions,
            mask,
            features,
        } = context;
        let relative = RelativePositions {
            query: &*positions,
            key: &*positions,
        };
        let bias = self.bias.forward(&mut *device, (&relative, &*mask));
        let attention = attention::Context {
            positions: &(),
            write: (),
            read: &bias,
        };
        let mut hidden = self.embedding.forward(&mut *device, &*tokens);
        #[expect(
            clippy::needless_range_loop,
            reason = "device unrolling requires indexed loops"
        )]
        #[unroll]
        for index in 0..LAYERS {
            Store.forward(&mut *device, (&hidden, &mut features[index]));
            hidden = self.layers[index].forward(&mut *device, (hidden, &attention));
        }
        self.norm.forward(device, &hidden)
    }
}

type Layer<Width, KvWidth, Heads, F> = transformer::PreNorm<
    attention::Attention<
        attention::Positioned<attention::Projection<Linear<Width, KvWidth>>, First>,
        Identity,
        DotProduct<PhantomData<Heads>, Scalar<f32>>,
        Linear<KvWidth, Width>,
        "out_proj",
    >,
    F,
    Norm<Width>,
    Add,
>;

/// Encoder tokens, relative positions, additive mask, and writable layer captures.
#[derive(DeviceSend)]
pub struct Context<Width: AxisName, Count: AxisName, const LAYERS: usize> {
    /// Token indices into the shared embedding table.
    pub tokens: Ids<Count>,
    /// Token positions, which the relative-position bias reads for both queries and keys.
    pub positions: Ids<Count>,
    /// Additive attention mask broadcast across heads.
    pub mask: Mask<Count>,
    /// Captures retain layer inputs; the final normalized output is returned.
    pub features: [Rows<f32, Count, Width>; LAYERS],
}

/// Source: Transformers `src/transformers/models/t5/modeling_t5.py`.
/// Relative position bias belongs to attention; the learned table is shared across encoder layers.
pub type T5EncoderModel<Embedding, Qkv, Attend, Project, Mlp, Norm, Add, const DEPTH: usize> =
    NormalizedEncoder<Embedding, Qkv, Attend, Project, Mlp, Norm, Add, DEPTH>;
