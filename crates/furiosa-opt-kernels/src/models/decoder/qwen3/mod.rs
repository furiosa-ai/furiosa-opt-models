//! Qwen3: the [`CatalogBody`] binding over a model's [`Config`] and its layer, whose roots a launch
//! runs.
//!
//! - [`CatalogBody`] is the one body of [`Qwen3ForCausalLM`] every checkpoint format instantiates:
//!   the format chooses only the six projections of its [`Layer`], [`Dense`], [`ChannelScaled`] or
//!   [`RowScaled`].
//! - Its layers normalize each query and key head by [`HeadNorm`]; Llama's take them as projected.
//! - Every model has eight key and value heads of 128 features, and its vocabulary compiles as
//!   152064 rows.

use crate::Module;
use crate::functional::activation::swiglu::GateUp;
use crate::functional::attention::full::head::Scale;
use crate::functional::attention::full::paged;
use crate::functional::attention::geometry::scale;
use crate::functional::elementwise::add::add_tile;
use crate::functional::linear::fp8;
use crate::functional::normalization::rms_norm_parts;
use crate::models::decoder;
use crate::models::decoder::launch::{self, ActInDm, Flow, HiddenHbm, NormGainDm, Reads, RowTile};
use crate::models::decoder::{
    Adapted, Capacity, Config, Groups, Head, Hidden, Intermediate, KvHeads, QueryHeads, QueryWidth,
    Reach, Vocabulary, Windows,
};
use crate::modules::activation::SwiGlu;
use crate::modules::attention::NormalizedQkv;
use crate::modules::attention::dot_product::Attention;
use crate::modules::elementwise::Add;
use crate::modules::feedforward::Mlp;
use crate::modules::indexing::{Gather, Scatter};
use crate::modules::language::{Embedding, Greedy};
use crate::modules::linear::{Affine, Linear};
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, language, linear};
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use crate::tensor::memory::{Depth, Dram, Transfer};
use crate::tensor::scalar::F32;
use crate::tensor::{Chip, Parameter};
use furiosa_opt_std::prelude::*;
pub use schedule::RowScaled;
use std::marker::PhantomData;

mod schedule;

/// Qwen3's causal model of dimensions `C` and `N` layers `L`, its head tied when `TIED`.
pub type Qwen3ForCausalLM<const C: Config, L, const N: usize, const TIED: bool> =
    decoder::Model<C, L, N, EPSILON, TIED>;

/// Qwen3's base model of dimensions `C` and `N` layers `L`.
pub type Qwen3Model<const C: Config, L, const N: usize> = decoder::Base<C, L, N, EPSILON>;

/// Qwen3's sequence classifier of dimensions `C` and `N` layers `L`.
pub type Qwen3ForSequenceClassification<const C: Config, L, const N: usize> =
    decoder::Classifier<C, L, N, EPSILON>;

/// The binding's body of dimensions `C` and `N` layers `L`: the embedding, the layers stacked leaf by
/// leaf and the final norm.
pub type CatalogBody<const C: Config, L, const N: usize, const E: usize> = language::Normalized<
    language::Backbone<
        Embedding<Vocabulary<C>, Hidden<C>, Chip>,
        <L as Transfer>::In<(Depth<N>, Dram)>,
    >,
    RmsNorm<Hidden<C>, E, Chip>,
>;

/// One layer of the binding, `model.layers.N`, a subtree that loads alone: its query, key, value,
/// output, packed gate/up and down projections. `H` norms each query and key head, or is `()` where
/// the family takes them as projected; `E` is its norms' epsilon, as FP32 bits.
pub type Layer<const C: Config, Query, Key, Value, Output, GateUp, Down, H, const E: usize> =
    PreNorm<
        attention::Cached<
            NormalizedQkv<attention::Projection<Query, Key, Value>, H, H>,
            Rotary<Head>,
            Scatter,
            Gather,
            Attention<PhantomData<(KvHeads, Groups<C>, Head)>, F32<SCALE>>,
            Output,
        >,
        Mlp<GateUp, SwiGlu, Down>,
        RmsNorm<Hidden<C>, E, Chip>,
        Add,
    >;

/// The layer of BF16 weights.
pub type Dense<const C: Config, H = HeadNorm, const E: usize = EPSILON> = Layer<
    C,
    DenseHeads<Hidden<C>, QueryHeads<C>>,
    DenseHeads<Hidden<C>, KvHeads>,
    DenseHeads<Hidden<C>, KvHeads>,
    Affine<HbmTensor<bf16, Chip, m![{ Symbol<Hidden<C>> }, { Symbol<QueryWidth<C>> }]>, ()>,
    Linear<Hidden<C>, GateUp<Intermediate<C>>, Chip>,
    Linear<Intermediate<C>, Hidden<C>, Chip>,
    H,
    E,
>;

/// The layer of E4M3 weights with one FP32 scale per output channel.
pub type ChannelScaled<const C: Config> = Layer<
    C,
    ScaledHeads<Hidden<C>, QueryHeads<C>>,
    ScaledHeads<Hidden<C>, KvHeads>,
    ScaledHeads<Hidden<C>, KvHeads>,
    Parameter<
        m![{ Symbol<Hidden<C>> }, { Symbol<QueryWidth<C>> }],
        Chip,
        fp8::ChannelScaled<QueryWidth<C>, Hidden<C>>,
    >,
    Linear<
        Hidden<C>,
        GateUp<Intermediate<C>>,
        Chip,
        fp8::ChannelScaled<Hidden<C>, GateUp<Intermediate<C>>>,
    >,
    Linear<Intermediate<C>, Hidden<C>, Chip, fp8::ChannelScaled<Intermediate<C>, Hidden<C>>>,
    HeadNorm,
    EPSILON,
>;

/// A projection's channel-scaled weight: `Count` heads of rows over `In` inputs.
type ScaledHeads<In, Count> =
    Parameter<m![Count, Head, In], Chip, fp8::ChannelScaled<In, linear::HeadWidth<Count, Head>>>;

/// The greedy head over the vocabulary rows: the projection whose bias lowers the padded rows, and
/// the first maximum of each row's scores.
pub type LmHead<const C: Config> = Greedy<Hidden<C>, Vocabulary<C>>;

/// The norm of each query and key head, its gain replicated over the slices.
pub type HeadNorm = launch::HeadNorm<EPSILON>;

pub const QWEN3_0_6B: Config = Config {
    hidden: 1024,
    intermediate: 3072,
    vocabulary: 151936,
    compiled_vocabulary: 152064,
    kv_heads: 8,
    head_dim: 128,
    groups: 2,
    rotated: 128,
    windows: 256,
    layers: 28,
    tempered: false,
};

pub const QWEN3_1_7B: Config = Config {
    hidden: 2048,
    intermediate: 6144,
    ..QWEN3_0_6B
};

pub const QWEN3_4B: Config = Config {
    hidden: 2560,
    intermediate: 9728,
    groups: 4,
    layers: 36,
    ..QWEN3_0_6B
};

pub const QWEN3_8B: Config = Config {
    hidden: 4096,
    intermediate: 12288,
    windows: 80,
    ..QWEN3_4B
};

/// `rms_norm_eps` 1e-6, as the bits of the FP32 nearest to it.
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;

type DenseHeads<In, Count> = Affine<HbmTensor<bf16, Chip, m![Count, Head, In]>, ()>;

/// The score multiplier of Qwen3's 128-feature heads.
const SCALE: usize = scale(Head::SIZE);

/// A tile of a launch's query heads, eight rows of a head a slice.
type QueryRows<const C: Config> = DmTensor<
    bf16,
    Chip,
    m![KvHeads / 4],
    m![KvHeads % 4, { Symbol<Groups<C>> } # 4, RowTile / 8],
    m![RowTile % 8, Head],
>;

/// The same of its key heads, or of its value heads.
type KeyRows = DmTensor<
    bf16,
    Chip,
    m![KvHeads / 4],
    m![KvHeads % 4, 1 # 4, RowTile / 8],
    m![RowTile % 8, Head],
>;

/// A launch's rows of `Width` features, and a tile of them.
type Rows<Width> = HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, Width]>;

type Lines<Width> = HbmTensor<bf16, Chip, m![RowTile, Width]>;

/// The features of `Count` heads together.
type HeadWidth<Count> = linear::HeadWidth<Count, Head>;

/// A projection of dense heads: the live rows of a tile.
impl<'x, In: AxisName, Count: AxisName>
    Module<(
        Live<(), Capacity>,
        &'x Rows<In>,
        &'x mut Lines<HeadWidth<Count>>,
    )> for DenseHeads<In, Count>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (tile, rows, heads): (
            Live<(), Capacity>,
            &'x Rows<In>,
            &'x mut Lines<HeadWidth<Count>>,
        ),
    ) {
        // SAFETY: the heads' features follow each other in head order; the alias ends with the call.
        let weight: HbmTensor<bf16, Chip, m![{ Symbol<HeadWidth<Count>> }, In]> =
            unsafe { self.weight.view().alias() };
        Affine::new(&weight, ()).forward(device, (tile, rows, heads));
    }
}

/// A projection of channel-scaled weights: the live rows of a tile.
impl<'x, Shape: M, R: AxisName, W, S, O> Module<(Live<(), R>, &'x S, &'x mut O)>
    for Parameter<Shape, Chip, W>
where
    for<'w> Affine<&'w W, ()>: Module<(Live<(), R>, &'x S, &'x mut O), Output = ()>,
{
    type Output = ();

    fn forward(&self, device: &mut Device, args: (Live<(), R>, &'x S, &'x mut O)) {
        Affine::new(&self.tensor, ()).forward(device, args);
    }
}

/// Heads that no norm of the family reads.
impl<S: M, E: M> Module<DmTensor<bf16, Chip, m![KvHeads / 4], S, E>> for () {
    type Output = DmTensor<bf16, Chip, m![KvHeads / 4], S, E>;

    fn forward(&self, _: &mut Device, heads: Self::Output) -> Self::Output {
        heads
    }
}

/// Heads normed by the gain that every slice holds.
impl<S: M> Module<DmTensor<bf16, Chip, m![KvHeads / 4], S, m![RowTile % 8, Head]>> for HeadNorm
where
    RmsNorm<Head, EPSILON, Chip, ()>: for<'a> Module<
            (
                &'a DmTensor<bf16, Chip, m![KvHeads / 4], S, m![RowTile % 8, Head]>,
                &'a DmTensor<bf16, Chip, m![KvHeads / 4], S, m![Head]>,
            ),
            Output = DmTensor<bf16, Chip, m![KvHeads / 4], S, m![RowTile % 8, Head]>,
        >,
{
    type Output = DmTensor<bf16, Chip, m![KvHeads / 4], S, m![RowTile % 8, Head]>;

    fn forward(&self, device: &mut Device, heads: Self::Output) -> Self::Output {
        let gain = &self.weight.tensor;
        let gain = contramap::<Scale<Head>, { Transport::Tdma }, (), _>(device, gain);
        // SAFETY: every slice holds the same gain, whatever its coordinates are called.
        let gain: DmTensor<bf16, Chip, m![KvHeads / 4], S, m![Head]> = unsafe { gain.reshape() };
        RmsNorm::<Head, EPSILON, Chip, ()>::new(()).forward(device, (&heads, &gain))
    }
}

/// A layer over a launch's rows, each projection adding the updates of the adapters its rows name:
/// every row's queries, keys and values are stored before any row attends, so the rows of one prompt
/// read each other, and what follows the attention runs a tile of rows at a time.
impl<
    'f,
    't,
    'l,
    const C: Config,
    Q,
    K,
    V,
    O,
    GateMatrix,
    DownMatrix,
    H,
    const E: usize,
    const ADAPTERS: usize,
>
    Module<(
        Flow<'f, C>,
        Reads<'f, C>,
        &'l mut decoder::Layer<Adapted<'t, C, ADAPTERS>>,
    )>
    for Layer<
        C,
        Q,
        K,
        V,
        O,
        Linear<Hidden<C>, GateUp<Intermediate<C>>, Chip, GateMatrix>,
        Linear<Intermediate<C>, Hidden<C>, Chip, DownMatrix>,
        H,
        E,
    >
where
    Q: for<'x> Module<
            (
                Live<(), Capacity>,
                &'x Rows<Hidden<C>>,
                &'x mut Lines<HeadWidth<QueryHeads<C>>>,
            ),
            Output = (),
        >,
    K: for<'x> Module<
            (
                Live<(), Capacity>,
                &'x Rows<Hidden<C>>,
                &'x mut Lines<HeadWidth<KvHeads>>,
            ),
            Output = (),
        >,
    V: for<'x> Module<
            (
                Live<(), Capacity>,
                &'x Rows<Hidden<C>>,
                &'x mut Lines<HeadWidth<KvHeads>>,
            ),
            Output = (),
        >,
    O: for<'x> Module<
            (
                Live<(), Reach>,
                &'x HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, { Symbol<QueryWidth<C>> }]>,
                &'x mut Lines<Hidden<C>>,
            ),
            Output = (),
        >,
    for<'w, 'x> Affine<&'w GateMatrix, ()>: Module<
            (
                Live<(), Capacity>,
                &'x Rows<Hidden<C>>,
                &'x mut Lines<GateUp<Intermediate<C>>>,
            ),
            Output = (),
        >,
    for<'w, 'x> Affine<&'w DownMatrix, ()>: Module<
            (
                Live<(), RowTile>,
                &'x Lines<Intermediate<C>>,
                &'x mut Lines<Hidden<C>>,
            ),
            Output = (),
        >,
    H: Module<QueryRows<C>, Output = QueryRows<C>> + Module<KeyRows, Output = KeyRows>,
{
    type Output = Flow<'f, C>;

    fn forward(
        &self,
        device: &mut Device,
        (flow, reads, (_, adapters)): (
            Flow<'f, C>,
            Reads<'f, C>,
            &'l mut decoder::Layer<Adapted<'t, C, ADAPTERS>>,
        ),
    ) -> Flow<'f, C> {
        let Flow {
            mut hidden,
            cache,
            layer,
        } = flow;
        let Reads {
            live,
            queries: (query_low, query_high),
            keys: (key_low, key_high),
            work,
        } = reads;
        let PreNorm {
            input_layernorm,
            self_attn: attention,
            post_attention_layernorm,
            mlp,
            ..
        } = self;
        let NormalizedQkv {
            projection:
                attention::Projection {
                    q_proj: query,
                    k_proj: key,
                    v_proj: value,
                },
            q_norm: query_norm,
            k_norm: key_norm,
        } = &attention.qkv.projection;
        let Mlp {
            fc1: gate_up,
            fc2: down,
            ..
        } = mlp;
        let mut normalized: HiddenHbm<C> = HbmTensor::new();
        let mut queries = HbmTensor::<
            bf16,
            Chip,
            m![{ Symbol<Reach> }, KvHeads, { Symbol<Groups<C>> }, Head],
        >::new();
        let mut keys = HbmTensor::<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Head]>::new();
        let mut values = HbmTensor::<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Head]>::new();

        let gain = &input_layernorm.weight.tensor;
        let gain = contramap::<NormGainDm<C>, { Transport::Tdma }, (), _>(device, gain);
        for at in 0..live.count::<RowTile>() {
            let tile = live.tile::<RowTile>(at);
            let rows = contramap::<ActInDm<C>, { Transport::Tdma }, (), _>(device, (&hidden, at));
            let rows =
                rms_norm_parts::<{ Tu::Main }, E, _, _, _, _, _, _, _, _>(device, &rows, &gain);
            normalized = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (normalized, at, &rows),
            );

            let mut heads = HbmTensor::new();
            query.forward(&mut *device, (tile, &normalized, &mut heads));
            let heads = adapters
                .q_proj
                .add(device, tile, &normalized, tile.start(), heads);
            // SAFETY: a row's features are its KV heads' query groups in order.
            let heads = unsafe {
                heads
                    .view()
                    .reshape::<Chip, m![RowTile, KvHeads, { Symbol<Groups<C>> }, Head]>()
            };
            let heads = contramap::<QueryRows<C>, { Transport::Tdma }, (), _>(device, heads);
            let heads = query_norm.forward(&mut *device, heads);
            let heads = Rotary::<Head, Head>::new()
                .forward(&mut *device, (&heads, query_low, query_high, at));
            queries = contramap::<_, { Transport::Tdma }, (), _>(device, (queries, at, &heads));

            let mut heads = HbmTensor::new();
            key.forward(&mut *device, (tile, &normalized, &mut heads));
            let heads = adapters
                .k_proj
                .add(device, tile, &normalized, tile.start(), heads);
            // SAFETY: a row's features are its KV heads in order.
            let heads = unsafe { heads.view().reshape::<Chip, m![RowTile, KvHeads, Head]>() };
            let heads = contramap::<KeyRows, { Transport::Tdma }, (), _>(device, heads);
            let heads = key_norm.forward(&mut *device, heads);
            let heads =
                Rotary::<Head, Head>::new().forward(&mut *device, (&heads, key_low, key_high, at));
            keys = contramap::<_, { Transport::Tdma }, (), _>(device, (keys, at, &heads));

            let mut heads = HbmTensor::new();
            value.forward(&mut *device, (tile, &normalized, &mut heads));
            let heads = adapters
                .v_proj
                .add(device, tile, &normalized, tile.start(), heads);
            // SAFETY: as for the keys.
            let heads = unsafe { heads.view().reshape::<Chip, m![RowTile, KvHeads, Head]>() };
            let heads = contramap::<KeyRows, { Transport::Tdma }, (), _>(device, heads);
            values = contramap::<_, { Transport::Tdma }, (), _>(device, (values, at, &heads));
        }

        let cache =
            (attention.cache.write).forward(&mut *device, (cache, (&keys, &values), work, layer));
        let attended = (attention.attend).forward(
            &mut *device,
            (&cache, (&queries, &keys, &values), work, layer),
        );
        // SAFETY: a row's query heads in turn are its features.
        let attended =
            unsafe { attended.reshape::<Chip, m![{ Symbol<Reach> }, { Symbol<QueryWidth<C>> }]>() };

        let gain = &post_attention_layernorm.weight.tensor;
        let gain = contramap::<NormGainDm<C>, { Transport::Tdma }, (), _>(device, gain);
        for at in 0..live.count::<RowTile>() {
            let tile = live.tile::<RowTile>(at);
            let own = Live::<(), RowTile>::all().subrange(0, tile.rows());
            let reach = Live::<(), Reach>::all().subrange(tile.start(), tile.rows());
            let mut projected = HbmTensor::new();
            (attention.o_proj).forward(&mut *device, (reach, &attended, &mut projected));
            let projected = adapters
                .o_proj
                .add(device, reach, &attended, tile.start(), projected);
            let projected = contramap::<ActInDm<C>, { Transport::Tdma }, (), _>(device, &projected);
            let rows = contramap::<ActInDm<C>, { Transport::Tdma }, (), _>(device, (&hidden, at));
            let residual =
                add_tile::<{ Tu::Main }, _, _, _, _, _>(device, rows.view(), projected.view());
            let rows =
                rms_norm_parts::<{ Tu::Main }, E, _, _, _, _, _, _, _, _>(device, &residual, &gain);
            normalized = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (normalized, at, &rows),
            );

            let mut projected = HbmTensor::new();
            Affine::new(&gate_up.affine.weight, ())
                .forward(&mut *device, (tile, &normalized, &mut projected));
            let projected =
                (adapters.gate_up).add(device, tile, &normalized, tile.start(), projected);
            let mut product = HbmTensor::new();
            SwiGlu.forward(&mut *device, (&projected, &mut product, tile));
            let mut fed = HbmTensor::new();
            Affine::new(&down.affine.weight, ()).forward(&mut *device, (own, &product, &mut fed));
            let fed = adapters
                .down_proj
                .add(device, own, &product, tile.start(), fed);
            let fed = contramap::<ActInDm<C>, { Transport::Tdma }, (), _>(device, &fed);
            let rows = add_tile::<{ Tu::Main }, _, _, _, _, _>(device, residual.view(), fed.view());
            hidden =
                contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (hidden, at, &rows));
        }
        Flow {
            hidden,
            cache,
            layer: layer + 1,
        }
    }
}

/// The wide tiles of the work of dimensions `C`: as many as a call of its rows takes when every row
/// attends the whole context `C` is compiled for, so its call's work holds whatever it admits.
pub(crate) const fn tiles<const C: Config>() -> usize {
    assert!(C.kv_heads == KvHeads::SIZE && C.head_dim == Head::SIZE && C.rotated == C.head_dim);
    paged::Packing::waves::<Groups<C>>(decoder::rows::<Windows<C>>(), decoder::Positions::<C>::SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::attention::table::FIELDS;
    use crate::tensor::live;

    /// A call of a model's rows, each attending its whole compiled context, plans within the tiles
    /// the model's launch work is compiled for, under either tiling.
    #[test]
    fn plans_every_row_over_the_whole_context() {
        fn rows<const C: Config>() -> Vec<[i32; FIELDS]> {
            let keys = decoder::Positions::<C>::SIZE;
            let row = |at: usize| [at, 1, keys - 1, 0, keys.div_ceil(16)].map(|f| f as i32);
            (0..decoder::rows::<Windows<C>>()).map(row).collect()
        }
        let ids = vec![1; 1 << 18];
        let small = rows::<QWEN3_0_6B>();
        let grouped = rows::<QWEN3_4B>();
        let large = rows::<QWEN3_8B>();
        for tiling in [paged::Tiling::Adaptive, paged::Tiling::Fixed] {
            decoder::Work::<QWEN3_0_6B>::sequential::<live::Rows<16>>(&small, &ids, tiling)
                .unwrap();
            decoder::Work::<QWEN3_4B>::sequential::<live::Rows<16>>(&grouped, &ids, tiling)
                .unwrap();
            decoder::Work::<QWEN3_8B>::sequential::<live::Rows<64>>(&large, &ids, tiling).unwrap();
        }
    }
}
