//! Gemma 4's language model: a scaled token embedding its head shares, sliding and full attention
//! layers interleaved in checkpoint order, and an NVFP4 feed-forward beside BF16 attention, up to
//! 64 rows a launch.
//!
//! - The two attention kinds are a geometry each, [`sliding`] and [`full`]; both and every default
//!   are the served checkpoint's.

use crate::Module;
use crate::functional::attention::geometry;
use crate::functional::attention::table::BlockIndex;
use crate::functional::elementwise::mul;
use crate::functional::normalization::EPSILON;
use crate::models::decoder::NormalizedHeads;
use crate::modules::activation::NewGelu;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::attention::{self, Projection};
use crate::modules::elementwise::{Add, Multiply};
use crate::modules::feedforward::Mlp;
use crate::modules::language::{self, Embedding, Readout};
use crate::modules::linear::Linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::{Rotary, Rotation};
use crate::modules::transformer::SandwichNorm;
use crate::tensor::quantization::{
    Activations, CodePanels, InputScales, Quantization, ScalePanels, ScalePoint, TensorScale,
};
use crate::tensor::{
    Chip, Ones, Parameter, Weight,
    cache::Blocks,
    live,
    memory::Transfer,
    prelude::*,
    quantization,
    scalar::{F32, Float, Repeated},
};
use std::marker::PhantomData;

mod schedule;

/// The checkpoint's language model.
// vLLM's `Gemma4ForCausalLM`, `vllm/model_executor/models/gemma4.py`.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Gemma4ForCausalLM<Tree = Model>(pub Tree);

/// The tree. The head's logits are not soft-capped: that keeps their order, and a launch returns
/// each row's greatest. Full layers project their values by the key weight.
pub type Model = language::Decoder<
    ScaledEmbedding<Embedding<Vocabulary, Hidden>, Scale>,
    Layers<[SlidingLayer; SLIDING], [FullLayer; FULL]>,
    RmsNorm<Hidden>,
    Readout<
        Linear<HbmTensor<bf16, Chip, m![Vocabulary, Hidden]>, HbmTensor<f32, Chip, m![Vocabulary]>>,
        HbmTensor<i32, Chip, m![Vocabulary]>,
    >,
>;

pub type SlidingLayer = Layer<
    Qkv<
        sliding::QueryWidth,
        sliding::Heads,
        sliding::KvWidth,
        sliding::Head,
        RmsNorm<sliding::Head>,
        Heads<sliding::Heads, sliding::KvWidth, sliding::Head, UnitNorm<sliding::Head>>,
    >,
    Rotary<sliding::Head, sliding::Head>,
    Attend<sliding::Heads, sliding::Groups, sliding::Head>,
    Project<sliding::QueryWidth, Hidden>,
>;

pub type FullLayer = Layer<
    Qkv<
        full::QueryWidth,
        full::Heads,
        full::KvWidth,
        full::Head,
        RmsNorm<full::Head>,
        ByKey<Heads<full::Heads, full::KvWidth, full::Head, UnitNorm<full::Head>>>,
    >,
    Rotary<full::Head, full::Rotated>,
    Attend<full::Heads, full::Groups, full::Head>,
    Project<full::QueryWidth, Hidden>,
>;

/// A layer: each branch normed before and after it, and the rows scaled by its `layer_scalar`.
pub type Layer<Qkv, Position, Attend, Output> = ScaledLayer<
    SandwichNorm<
        attention::Attention<Qkv, Attend, Output, "o_proj", Position>,
        Mlp<
            Quantized<Hidden, Intermediate>,
            NewGelu,
            Quantized<Intermediate, Hidden>,
            Quantized<Hidden, Intermediate>,
            Multiply,
            "up_proj",
            "down_proj",
        >,
        RmsNorm<Hidden>,
        Add,
    >,
    Scale,
>;

axes![
    Batch = 64, // the rows of a launch
    Hidden = 5376,
    Intermediate = 21504,
    Queries = 32,
    Keys = 512 // the cached keys of a window
];

/// The rows that attend in a pass of a sliding layer, and of a full one: as many as fill the slices
/// with their KV heads, each head's window split so that its keys fill half the tensor registers.
pub type SlidingPass = live::Rows<4>;
pub type FullPass = live::Rows<8>;

/// Layers whose rows attend [`WINDOW`] positions, and those that attend all of them.
pub const SLIDING: usize = 50;
pub const FULL: usize = 10;

/// Positions a row of a sliding layer attends, its own among them.
pub const WINDOW: usize = 1024;

/// The rotary bases of the sliding layers and of the full ones.
pub const THETA: [f32; 2] = [1e4, 1e6];

/// How the checkpoint stores the feed-forward's projections; the others are BF16.
pub const FEED_FORWARD: Quantization = Quantization::nvfp4(Activations::Fp4, ScalePoint::Late);

/// Sliding attention geometry: 256-wide heads and three cache windows.
pub mod sliding {
    use crate::functional::attention::geometry;
    use crate::tensor::prelude::*;

    axes![Heads = 16, QueryWidth = 8192, KvWidth = 4096];

    pub type Head = geometry::Head<256>;
    pub type Groups = geometry::QueryGroups<2>;
    pub type Windows = geometry::Windows<3>;
}

/// Full attention geometry: 512-wide heads, 128 rotated coordinates and 512 cache windows.
pub mod full {
    use crate::functional::attention::geometry;
    use crate::tensor::prelude::*;

    axes![Heads = 4, Groups = 8, QueryWidth = 16384, KvWidth = 2048];

    pub type Head = geometry::Head<512>;
    pub type Rotated = geometry::Rotated<128>;
    pub type Windows = geometry::Windows<512>;
}

pub type Vocabulary = geometry::Vocabulary<262144>;

/// Every sixth layer attends over its full history, the ones before it over a sliding window.
pub const PERIOD: usize = 6;

/// Each token's table row times the scale.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ScaledEmbedding<Table, Scale> {
    pub table: Table,
    pub scale: Scale,
}

impl<Args, D: Float, S: Cells, Chips: M + 'static, Table> Module<Args>
    for ScaledEmbedding<Table, HbmTensor<f32, Chips, m![1 # 8]>>
where
    Table: Module<Args, Output = HbmTensor<D, Chips, S>>,
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let embedded = self.table.forward(&mut *device, args);
        mul(device, (&embedded, Repeated(&self.scale)))
    }
}

/// The sliding and the full attention layers, each kind in checkpoint order: a full layer follows
/// each equal run of sliding ones.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Layers<Sliding, Full> {
    pub sliding: Sliding,
    pub full: Full,
}

impl<Sliding, Full, const S: usize, const F: usize> Layers<[Sliding; S], [Full; F]> {
    /// Where the checkpoint holds the layers of each kind.
    pub const POSITIONS: ([usize; S], [usize; F]) = {
        assert!(S.is_multiple_of(F));
        let run = S / F;
        let (mut sliding, mut full) = ([0; S], [0; F]);
        let mut at = 0;
        while at < S {
            sliding[at] = at + at / run;
            at += 1;
        }
        let mut at = 0;
        while at < F {
            full[at] = at * (run + 1) + run;
            at += 1;
        }
        (sliding, full)
    };
}

/// A layer whose rows `layer_scalar` scales.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ScaledLayer<Layer, Scale> {
    #[transfer(flatten)]
    pub layer: Layer,
    pub layer_scalar: Scale,
}

impl<Args, D: Float, S: Cells, Chips: M + 'static, Layer> Module<Args>
    for ScaledLayer<Layer, HbmTensor<f32, Chips, m![1 # 8]>>
where
    Layer: Module<Args, Output = HbmTensor<D, Chips, S>>,
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let hidden = self.layer.forward(&mut *device, args);
        mul(device, (&hidden, Repeated(&self.layer_scalar)))
    }
}

type Scale = HbmTensor<f32, Chip, m![1 # 8]>;

/// The unit-gain norm of the values.
type UnitNorm<W> = RmsNorm<W, F32<EPSILON>, Chip, Ones<Parameter<m![W]>>>;

type Project<I, O> = Linear<Weight<I, O>>;
type Quantized<I, O> = quantization::Scaled<
    HbmTensor<f4e2m1, Chip, CodePanels<I, O>>,
    HbmTensor<f8e4m3, Chip, ScalePanels<I, O>>,
    { FEED_FORWARD },
    (TensorScale, InputScales),
>;

/// `Count` heads a row, projected and normalized by `Norm`.
type Heads<Count, Width, Head, Norm> = NormalizedHeads<Project<Hidden, Width>, Count, Head, Norm>;

/// Values projected by the key weight, under which their projection loads.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ByKey<Heads>(pub Heads);

impl<Args, Heads: Module<Args>> Module<Args> for ByKey<Heads> {
    type Output = Heads::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        self.0.forward(device, args)
    }
}

/// Queries of `Width` features, normalized, keys of `KvWidth` normalized by `Key`, and values `Value`.
type Qkv<Width, KvHeads, KvWidth, Head, Key, Value> = Projection<
    Heads<Queries, Width, Head, RmsNorm<Head>>,
    Heads<KvHeads, KvWidth, Head, Key>,
    Value,
>;

/// Attention whose normalized queries and keys need no score multiplier.
type Attend<Heads, Groups, Head> =
    DotProduct<PhantomData<(Heads, Groups, Head)>, F32<{ 1.0_f32.to_bits() as usize }>>;

/// Each row's rotation in the sliding layers, then in the full ones.
#[derive(DeviceSend)]
pub struct Rotations {
    pub sliding: Rotation<sliding::Head, Chip, Batch>,
    pub full: Rotation<full::Rotated, Chip, Batch>,
}

/// What the attention of a launch's rows reads: requests' appended tokens, each request's in position
/// order.
#[derive(DeviceSend)]
pub struct Operands {
    pub rotation: Rotations,
    pub sliding: Reads<sliding::Windows, SlidingPass>,
    pub full: Reads<full::Windows, FullPass>,
}

/// Where each row of a launch stands in the cache of one kind of layer, whose rows attend `Pass` at a
/// time: the slot it writes and the blocks it attends over.
#[derive(DeviceSend)]
pub struct Reads<Windows: AxisName, Pass: AxisName> {
    /// The byte offset of the row's own key and value.
    pub slots: HbmTensor<i32, Chip, m![Batch]>,
    /// Block byte offsets in logical window order; every entry names a readable block.
    pub blocks: HbmTensor<i32, Chip, m![Batch, Windows, BlockIndex]>,
    /// Blocks each window reads.
    pub lengths: HbmTensor<i32, Chip, m![Batch, Windows]>,
    /// Additive mask of each key of each window.
    pub bias: HbmTensor<f32, Chip, m![Batch, Windows, Keys]>,
    /// The most windows after its first that a row of each pass attends.
    pub longest: HbmTensor<i32, Chip, m![Batch / Pass]>,
}

/// The sliding layers' caches and the full ones', each in layer order.
pub type Caches<'c> = (
    &'c mut [Blocks<sliding::Heads, sliding::Head>; SLIDING],
    &'c mut [Blocks<full::Heads, full::Head>; FULL],
);

/// Each row's next token; rows past the live ones are unspecified.
pub type Tokens = HbmTensor<i32, Chip, m![Batch]>;
