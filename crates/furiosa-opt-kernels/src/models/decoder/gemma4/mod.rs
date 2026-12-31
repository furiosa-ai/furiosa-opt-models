//! Gemma 4's language model: a scaled token embedding its head shares, sliding and full attention
//! layers interleaved in checkpoint order, and an NVFP4 feed-forward beside BF16 attention, up to
//! 64 rows a launch.
//!
//! - The two attention kinds are a geometry each, [`sliding`] and [`full`]; both and every default
//!   are the served checkpoint's.

use crate::Module;
use crate::functional::attention::{Strategy, geometry};
use crate::functional::normalization::EPSILON;
use crate::functional::rotary::Rotation;
use crate::models::decoder;
use crate::models::decoder::rows::{Capacity, Each, Every, Together};
use crate::models::decoder::{Input, ProjectedHeads, rows};
use crate::modules::activation::NewGelu;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::attention::{self, Projection};
use crate::modules::elementwise;
use crate::modules::elementwise::{Add, Multiply};
use crate::modules::feedforward::glu::Glu;
use crate::modules::indexing::Scatter;
use crate::modules::language::{self, Embedding, Greedy};
use crate::modules::linear::Linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::transformer::SandwichNorm;
use crate::primitives::{Transport, contramap};
use crate::tensor::cache::Blocks;
use crate::tensor::live::{self, Live};
use crate::tensor::memory::Transfer;
use crate::tensor::quantization::{
    Activations, CodePanels, InputScales, Quantization, ScalePanels, ScalePoint, TensorScale,
};
use crate::tensor::scalar::F32;
use crate::tensor::{Chip, quantization};
use crate::tensor::{Ones, Parameter, Weight};
use furiosa_opt_std::prelude::*;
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
    ScaledEmbedding<Together<Embedding<Vocabulary, Hidden>>, Scale>,
    Layers<[SlidingLayer; SLIDING], [FullLayer; FULL]>,
    RmsNorm<Hidden>,
    Together<Greedy<Hidden, Vocabulary>>,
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
    Each<Rotary<sliding::Head, sliding::Head>>,
    Attend<sliding::Heads, sliding::Groups, sliding::Head>,
    Project<sliding::QueryWidth, Hidden>,
>;

/// A launch's 32 keys do not fill a tile of the norm that streams rows, so these norm a row a time.
pub type FullLayer = Layer<
    Qkv<
        full::QueryWidth,
        full::Heads,
        full::KvWidth,
        full::Head,
        RmsNorm<full::Head>,
        ByKey<Heads<full::Heads, full::KvWidth, full::Head, UnitNorm<full::Head>>>,
    >,
    Each<Rotary<full::Head, full::Rotated>>,
    Attend<full::Heads, full::Groups, full::Head>,
    Project<full::QueryWidth, Hidden>,
>;

/// A layer: each branch normed before and after it, and the rows scaled by its `layer_scalar`.
pub type Layer<Qkv, Position, Attend, Output> = ScaledLayer<
    SandwichNorm<
        attention::Attention<
            attention::Positioned<Qkv, Position>,
            attention::KeyValue<Each<Scatter>, ()>,
            Attend,
            Output,
        >,
        Glu<
            Quantized<Hidden, Intermediate>,
            NewGelu,
            Quantized<Hidden, Intermediate>,
            Multiply,
            Quantized<Intermediate, Hidden>,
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
    Queries = 32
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
    use furiosa_opt_std::prelude::*;

    axes![Heads = 16, QueryWidth = 8192, KvWidth = 4096];

    pub type Head = geometry::Head<256>;
    pub type Groups = geometry::QueryGroups<2>;
    pub type Windows = geometry::Windows<3>;
}

/// Full attention geometry: 512-wide heads, 128 rotated coordinates and 512 cache windows.
pub mod full {
    use crate::functional::attention::geometry;
    use furiosa_opt_std::prelude::*;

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

impl<Args, Embedded, O, Table, Scale> Module<Args> for ScaledEmbedding<Table, Scale>
where
    Table: Module<Args, Output = Embedded>,
    Scale: for<'e> Module<&'e Embedded, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, args: Args) -> O {
        let embedded = self.table.forward(&mut *device, args);
        self.scale.forward(device, &embedded)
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

/// The env and the state hold one part for the sliding layers and one for the full.
impl<
    X,
    Sliding,
    Full,
    SlidingEnv: Copy,
    FullEnv: Copy,
    SlidingState,
    FullState,
    const S: usize,
    const F: usize,
>
    Module<(
        X,
        (SlidingEnv, FullEnv),
        &mut ([SlidingState; S], [FullState; F]),
    )> for Layers<[Sliding; S], [Full; F]>
where
    Sliding: for<'l> Module<(X, SlidingEnv, &'l mut SlidingState), Output = X>,
    Full: for<'l> Module<(X, FullEnv, &'l mut FullState), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (mut hidden, (sliding_env, full_env), (sliding, full)): (
            X,
            (SlidingEnv, FullEnv),
            &mut ([SlidingState; S], [FullState; F]),
        ),
    ) -> X {
        const { assert!(S.is_multiple_of(F)) };
        let run = const { S / F };
        #[expect(
            clippy::needless_range_loop,
            reason = "a device loop runs over an index"
        )]
        for period in 0..F {
            #[unroll]
            for offset in 0..run {
                let layer = period * run + offset;
                hidden = self.sliding[layer]
                    .forward(&mut *device, (hidden, sliding_env, &mut sliding[layer]));
            }
            hidden = self.full[period].forward(&mut *device, (hidden, full_env, &mut full[period]));
        }
        hidden
    }
}

/// A layer whose rows `layer_scalar` scales.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ScaledLayer<Layer, Scale> {
    #[transfer(flatten)]
    pub layer: Layer,
    pub layer_scalar: Scale,
}

impl<Args, Hidden, O, Layer, Scale> Module<Args> for ScaledLayer<Layer, Scale>
where
    Layer: Module<Args, Output = Hidden>,
    Scale: for<'h> Module<&'h Hidden, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, args: Args) -> O {
        let hidden = self.layer.forward(&mut *device, args);
        self.layer_scalar.forward(device, &hidden)
    }
}

type Scale = elementwise::Scale<HbmTensor<f32, Chip, m![1 # 8]>>;

/// The unit-gain norm of the values.
type UnitNorm<W> = RmsNorm<W, F32<EPSILON>, Chip, Ones<Parameter<m![W]>>>;

type Project<I, O> = Together<Linear<Weight<I, O>>>;
type Quantized<I, O> = Together<
    quantization::Scaled<
        HbmTensor<f4e2m1, Chip, CodePanels<I, O>>,
        HbmTensor<f8e4m3, Chip, ScalePanels<I, O>>,
        { FEED_FORWARD },
        (TensorScale, InputScales),
    >,
>;

/// `Count` heads a row, projected and normalized by `Norm`.
type Heads<Count, Width, Head, Norm> = decoder::HeadNorm<
    ProjectedHeads<Project<Hidden, Width>, m![{ Symbol<Every<Count>> }, Head]>,
    Norm,
>;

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
    Each<DotProduct<PhantomData<(Heads, Groups, Head)>, F32<{ UNSCALED }>, { Strategy::Windows }>>;

/// Normalized queries and keys make scores need no multiplier.
const UNSCALED: usize = 1.0_f32.to_bits() as usize;

/// A launch takes eight rows at a time through the tree. Rows of one prompt read the keys of those
/// before them, which an earlier tile has written.
impl<'i, 'c> Module<(&'i Input<Operands, Batch>, Caches<'c>)> for Gemma4ForCausalLM {
    type Output = Tokens;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (sliding, full)): (&'i Input<Operands, Batch>, Caches<'c>),
    ) -> Tokens {
        let live = Live::<(), Batch>::read(&input.live);
        let rows = &input.attention.rows;
        let mut chosen = Tokens::new();
        for tile in 0..live.count::<Capacity>() {
            let within = live.within::<Capacity>(tile);
            let (own, global) = (
                rows::turns(&rows.rotation.sliding, tile),
                rows::turns(&rows.rotation.full, tile),
            );
            let reads = (rows.sliding.tile(tile), rows.full.tile(tile));
            let contexts = (
                &reads.0.context(&own, within),
                &reads.1.context(&global, within),
            );
            let mut layers = (sliding.each_mut(), full.each_mut());
            let ids = rows::ids(&input.tokens, tile);
            let tokens = self.0.forward(&mut *device, (&ids, contexts, &mut layers));
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    // SAFETY: a tile's rows are eight of the launch's in order.
                    unsafe { tokens.view().reshape::<Chip, m![Batch % 8]>() },
                    chosen
                        .view_mut()
                        .tile::<m![Batch / 8], 1, m![Batch / 8 = 1 #{!} (Batch / 8), Batch % 8]>(
                            tile,
                        ),
                ),
            );
        }
        chosen
    }
}

/// Each row's rotation in the sliding layers, then in the full ones.
#[derive(DeviceSend)]
pub struct Rotations {
    pub sliding: Rotation<sliding::Head, Chip, Batch>,
    pub full: Rotation<full::Rotated, Chip, Batch>,
}

/// What the attention of a launch's rows reads, and the most windows after its first that a row of each pass attends: of
/// the sliding layers, then of the full ones.
#[derive(DeviceSend)]
pub struct Operands {
    pub rows: rows::Operands<Rotations, sliding::Windows, full::Windows, Batch>,
    pub longest: (
        HbmTensor<i32, Chip, m![Batch / SlidingPass]>,
        HbmTensor<i32, Chip, m![Batch / FullPass]>,
    ),
}

/// The sliding layers' caches and the full ones', each in layer order.
pub type Caches<'c> = (
    &'c mut [Blocks<sliding::Heads, sliding::Head>; SLIDING],
    &'c mut [Blocks<full::Heads, full::Head>; FULL],
);

/// Each row's next token; rows past the live ones are unspecified.
pub type Tokens = HbmTensor<i32, Chip, m![Batch]>;
