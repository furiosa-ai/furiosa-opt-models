//! H3's text-only Qwen3-VL encoder, read after layer 50 and before the final norm.
//!
//! The language subtree loads relative to `text_encoder.model.language_model`.
//! The pipeline accounts for the unused vision tower, later layers, final norm and head.
//! Every chip holds the embedding, norms and residual rows; projections partition attention
//! heads and MLP features, and row-parallel outputs sum those parts. Independent layer owners
//! support the pipeline's shared weight residency without changing the numerical composition.
//! Callers supply the prompt's rotary table and diagonal causal mask separately from the weight tree.
//!
//! A launch reads a prompt's rows for the embedding or one layer, a panel of 128 rows at a time.

use super::transformer::tile::{self, Columns, Heads, Keeps, Landed, Lines, Projected};
use super::transformer::{Chips, DEFAULT_MAX_TEXT};
use crate::Module;
use crate::functional::activation::swiglu;
use crate::functional::attention::geometry;
use crate::functional::collective::Part;
use crate::functional::elementwise::mul;
use crate::functional::embedding::Ids;
use crate::functional::normalization::{self, Chunk, FeatureSlices, Spread};
use crate::models::decoder;
pub use crate::models::decoder::{Head, KvHeads};
use crate::modules::activation::Silu;
use crate::modules::attention::NormalizedQkv;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::collective::AllReduce;
use crate::modules::elementwise::Add;
use crate::modules::identity::Identity;
use crate::modules::indexing::Store;
use crate::modules::language::Backbone;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::{attention, language, linear, transformer};
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::contramap::Fill;
use crate::primitives::order::{Lanes as _, Packets, Turned};
use crate::primitives::reduce::{Along, Down};
use crate::primitives::stage::Stash;
use crate::primitives::tag::{self, Guard};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{
    Contract, Map, Reduce, Transport, ZipWith, contract, contramap, map, reduce, zip_with,
};
use crate::tensor::cache::KeyValue;
use crate::tensor::live::{Live, Rows};
use crate::tensor::memory::{Dram, Memory, Transfer};
use crate::tensor::prelude::*;
use crate::tensor::scalar::{F32, Index};
use crate::tensor::{Parameter, dm, hbm, view};
use std::marker::PhantomData;

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/encoder.py>
/// The upstream encoder contract reads the first 50 language layers, before final normalization.
/// The encoder's language body, without final normalization or a vocabulary readout.
/// Arrays retain independently loadable layers; `N` also permits a one-layer launch.
pub type Body<X = Dram, const N: usize = LAYERS> = Backbone<Embedding<X>, [Layer<X>; N]>;

/// The complete token table, replicated on the four chips.
pub type Embedding<X = Dram> = language::Embedding<
    Vocabulary,
    Hidden,
    Chips,
    Parameter<
        m![Vocabulary, Hidden],
        Chips,
        <X as Memory>::Tensor<bf16, Chips, m![Vocabulary, Hidden]>,
    >,
>;

/// One pre-norm Qwen3 encoder layer over a full prompt.
pub type Layer<X = Dram> = transformer::PreNorm<Attention<X>, Mlp<X>, Norm<Hidden, X>, Add>;

/// Separate Q/K/V projections, per-head Q/K gains, rotary positions, and causal self-attention.
pub type Attention<X = Dram> = attention::Attention<
    attention::Positioned<
        NormalizedQkv<
            attention::Projection<
                Projection<Hidden, Local<QueryWidth>, Hidden, QueryWidth, X>,
                Projection<Hidden, Local<KvWidth>, Hidden, KvWidth, X>,
            >,
            Norm<Head, X>,
            Norm<Head, X>,
        >,
        Rotary<Head, Head, bf16, Chips>,
    >,
    Identity,
    DotProduct<PhantomData<(Local<KvHeads>, Groups, Head)>, F32<SCALE>>,
    Projection<Local<QueryWidth>, Hidden, QueryWidth, Hidden, X>,
    "out_proj",
>;

/// The checkpoint's separate gate/up matrices, BF16 SiLU/product, then a summed down projection.
pub type Mlp<X = Dram> = decoder::FeedForward<
    Projection<Hidden, Local<Intermediate>, Hidden, Intermediate, X>,
    Silu,
    Projection<Local<Intermediate>, Hidden, Intermediate, Hidden, X>,
>;

/// A chip's `In` inputs projected to its `Out` outputs, their weight stored over the whole axes.
type Projection<In, Out, WholeIn, WholeOut, X> =
    linear::Linear<Sharded<In, Out, WholeIn, WholeOut, Chips, X>, ()>;

/// A chip's part of a whole `[WholeOut, WholeIn]` matrix, held in memory `X`: an equal consecutive
/// share of exactly one axis.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Sharded<
    In: AxisName,
    Out: AxisName,
    WholeIn: AxisName,
    WholeOut: AxisName,
    C: M + 'static,
    X: Memory = Dram,
> {
    pub tensor: X::Tensor<bf16, C, m![Out, In]>,
    pub shape: PhantomData<fn() -> (In, Out, WholeIn, WholeOut, C)>,
}

type Local<W> = Part<W, 4>;
type Norm<W, X> = RmsNorm<
    W,
    F32<EPSILON>,
    Chips,
    Parameter<m![W], Chips, <X as Memory>::Tensor<bf16, Chips, m![W]>>,
>;

pub type Hidden = geometry::Hidden<5120>;
pub type Intermediate = swiglu::Intermediate<25600>;
pub type Groups = geometry::QueryGroups<8>;
pub type QueryWidth = geometry::QueryWidth<8192>;
pub type KvWidth = geometry::KvWidth<{ KvHeads::SIZE * Head::SIZE }>;

axes![
    Queries = 64,
    Vocabulary = 151936,
    KeyPanel = 128,
    Panels = 16,
    MaskTiles = 2,
    Summand = 2
];
pub const LAYERS: usize = 50;
/// `rms_norm_eps` 1e-6, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-6_f32.to_bits() as usize;
const SCALE: usize = geometry::scale(Head::SIZE);

// # A prompt's launches

/// Prompt capacity of one launch, independent of the SRAM key panel.
#[derive(Clone, Debug)]
pub struct ChunkRows;

impl AxisName for ChunkRows {
    const NAME: Ident = Ident::new("ChunkRows");
    const SIZE: usize = DEFAULT_MAX_TEXT;
}

/// The replicated vocabulary IDs and checked panel count shared by the prompt launches. The
/// count's chips broadcast, so every chip runs the same panels and their exchanges pair.
#[derive(Debug, DeviceSend)]
pub struct Tokens {
    pub ids: Ids<ChunkRows, Chips>,
    pub blocks: Index<m![4]>,
}

type Work = Live<(), ChunkRows, KeyPanel>;
type Features<W> = HbmTensor<bf16, Chips, m![ChunkRows, W]>;
pub type HiddenChunk = Features<Hidden>;
pub type RotationTable = (Features<Head>, Features<Head>);
/// The host's order of a [`DiagonalMask`].
pub type MaskRows = m![MaskTiles, ChunkRows % 64, KeyPanel];
/// The additive mask of the key panel a query's own row lies in, by query tile.
pub type DiagonalMask = HbmTensor<f32, Chips, MaskRows>;

/// Gathers the prompt's padded embedding panels; padding uses a valid vocabulary ID.
impl Module<&Tokens> for Embedding<&Dram> {
    type Output = HiddenChunk;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    #[inline]
    fn forward(&self, device: &mut Device, tokens: &Tokens) -> HiddenChunk {
        let work = Work::read_blocks(&tokens.blocks).interval();
        let mut output = hbm();
        for panel in 0..work.count::<KeyPanel>() {
            // SAFETY: token packets hold consecutive IDs, and the panel is packet aligned.
            let ids: Ids<KeyPanel, Chips> = unsafe {
                tokens
                    .ids
                    .view()
                    .reshape::<Chips, m![Panels, KeyPanel]>()
                    .tile::<m![Panels], 1, m![Panels = 1 # Panels, KeyPanel]>(panel)
                    .alias()
            };
            let rows = self.forward(device, (&ids, Live::all()));
            let stored = Store.forward(device, &rows);
            let panels = view::relabel::<HbmTensorViewMut<_, Chips, m![Panels, KeyPanel, Hidden]>, _>(
                HbmTensor::view_mut(&mut output),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    stored.view(),
                    view::tile::<m![Panels], 1, m![Panels = 1 #{!} Panels, KeyPanel, Hidden], _>(
                        panels, panel,
                    ),
                ),
            );
        }
        output
    }
}

/// Applies one streamed layer to all prompt rows.
impl Module<(HiddenChunk, &Tokens, (&RotationTable, &DiagonalMask))> for Layer<&Dram> {
    type Output = HiddenChunk;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        (input, tokens, (rotation, mask)): (HiddenChunk, &Tokens, (&RotationTable, &DiagonalMask)),
    ) -> HiddenChunk {
        let work = Work::read_blocks(&tokens.blocks);
        let qkv = &self.self_attn.qkv.projection.projection;

        let rows = normalize(device, &self.input_layernorm, &input, &work);
        type Query = Local<QueryWidth>;
        type Ordered = Heads<Hidden, Query, KeyPanel, Chunk<Head>>;
        let mut query: Blocks<Query, Chunk<Head>> = hbm();
        project::<Hidden, Query, _, Ordered>(
            device,
            &work,
            qkv.q_proj.weight.tensor,
            (
                |device: &mut Device, panel, landed: &mut _| land(device, &rows, panel, landed),
                |device: &mut Device, projected: &_, at| {
                    store::<Hidden, Query, _, Ordered>(device, projected, &mut query, at)
                },
            ),
        );
        let narrow = |device: &mut Device,
                      weight: &HbmTensor<bf16, Chips, m![{ Symbol<Local<KvWidth>> }, Hidden]>|
         -> KvRows {
            let mut output = hbm();
            project::<_, _, _, tile::Rows<Hidden, Local<KvWidth>, KeyPanel>>(
                device,
                &work,
                weight,
                (
                    |device: &mut Device, panel, landed: &mut _| land(device, &rows, panel, landed),
                    |device: &mut Device, projected: &_, at| {
                        lay(device, projected, &mut output, at)
                    },
                ),
            );
            view::relabel(output)
        };
        let key = narrow(device, qkv.k_proj.weight.tensor);
        let value = narrow(device, qkv.v_proj.weight.tensor);
        let (query, key) = self.turn(device, (&query, &key), rotation, &work);

        let attended = Self::attend(device, (&query, &key, &value), mask, &work);
        let attended: Features<Local<QueryWidth>> = view::relabel(attended);
        let mut branch = hbm();
        project::<_, _, _, tile::Rows<_, _, _>>(
            device,
            &work,
            self.self_attn.o_proj.weight.tensor,
            (
                |device: &mut Device,
                 panel,
                 landed: &mut Landed<_, _, _, _, Lines<Local<QueryWidth>, Hidden, KeyPanel>>| {
                    let rows = view::relabel::<
                        HbmTensorView<_, Chips, m![Panels, { Lined }, { Symbol<Local<QueryWidth>> }]>,
                        _,
                    >(attended.view());
                    let rows = view::tile::<
                        m![Panels],
                        1,
                        m![Panels = 1 # Panels, { Lined }, { Symbol<Local<QueryWidth>> }],
                        _,
                    >(rows, panel);
                    contramap::<_, { Transport::Tdma }, (), _>(device, (rows, landed.view_mut()));
                },
                |device: &mut Device, projected: &_, at| lay(device, projected, &mut branch, at),
            ),
        );
        let branch = AllReduce::<4>.forward(device, work.with(branch));
        let hidden = self
            .attention_add
            .forward(device, (&work.with(input), &branch));

        let rows = normalize(
            device,
            &self.post_attention_layernorm,
            hidden.value(),
            &work,
        );
        let gated = self.gate(device, &rows, &work);
        let mut branch = hbm();
        project::<_, _, _, tile::Rows<_, _, _>>(
            device,
            &work,
            self.mlp.down_proj.weight.tensor,
            (
                |device: &mut Device, panel, landed: &mut _| land(device, &gated, panel, landed),
                |device: &mut Device, projected: &_, at| lay(device, projected, &mut branch, at),
            ),
        );
        let branch = AllReduce::<4>.forward(device, work.with(branch));
        self.mlp_add
            .forward(device, (&hidden, &branch))
            .into_value()
    }
}

// # Panels of rows

/// A panel's rows as a projection's tile names them.
type Lined = Symbol<tile::Block<KeyPanel>>;
/// Each panel holds a block of `H` features of its rows after another.
type Blocks<W, H> =
    HbmTensor<bf16, Chips, m![Panels, W / ({ Symbol<H> }), { Lined }, W % ({ Symbol<H> })]>;

// # Heads over prompt panels

type Kv = Symbol<Local<KvHeads>>;
type QueryRows = HbmTensor<bf16, Chips, m![ChunkRows, { Kv }, Groups, Head]>;
type KvRows = HbmTensor<bf16, Chips, m![ChunkRows, { Kv }, Head]>;

/// The rows of a query tile a cluster attends, and a key panel in four shards: a slice holds one
/// query row of a key/value head and 32 keys.
type Cluster = m![ChunkRows % 64 / 32];
type Slices = m![{ Kv }, ChunkRows % 32, KeyPanel / 32];
type Agreed = m![{ Kv }, ChunkRows % 32, 4];
type Shards<D, E> = DmTensor<D, Chips, Cluster, Slices, E>;
type Operand<E> = VrfTensor<f32, Chips, Cluster, Slices, E>;
type Logits<D> = Shards<D, m![Groups, KeyPanel % 32]>;
/// A statistic of each query.
type Statistic = Shards<f32, m![Groups, 1 # 8]>;
type Scalars = Operand<m![Groups, 1 # 8]>;
type Keys = Packets<m![Groups, KeyPanel % 32 / 8], m![KeyPanel % 8]>;

/// The tag of a shard without a visible key, whose log-sum-exp is negative infinity.
const PRESENT: Guard = Guard::clear(0);
/// What the logits are divided by; its inverse is the score scale to the bit.
const DIVISOR: f32 = {
    let scale = f32::from_bits(SCALE as u32);
    assert!((1.0 / (1.0 / scale)).to_bits() == scale.to_bits());
    1.0 / scale
};

/// The attention of a query tile over some keys: each shard's values averaged over its own keys,
/// and the log-sum-exp of its logits.
type Share = (Shards<f32, m![Groups, Head]>, Statistic);

impl Layer<&Dram> {
    /// The live rows' queries and keys, each head normalized alone and turned by its row's rotation.
    fn turn(
        &self,
        device: &mut Device,
        (query, key): (&Blocks<Local<QueryWidth>, Chunk<Head>>, &KvRows),
        (low, high): &RotationTable,
        work: &Work,
    ) -> (QueryRows, KvRows) {
        let NormalizedQkv { q_norm, k_norm, .. } = &self.self_attn.qkv.projection;
        type Own = Symbol<Local<Queries>>;
        type C = Symbol<Chunk<Head>>;
        type Panel<N> = HbmTensor<bf16, Chips, m![KeyPanel, N, Head]>;
        type Normalized<N> = DmTensor<
            bf16,
            Chips,
            normalization::Cluster,
            FeatureSlices<Head>,
            m![N, KeyPanel, Head % ({ C })],
        >;
        /// Every head of a panel, `read` and normalized one at a time.
        fn heads<N: AxisName, P>(
            device: &mut Device,
            norm: &P,
            read: impl Fn(&mut Device, usize) -> Spread<Head, KeyPanel, Chips>,
        ) -> Normalized<N>
        where
            P: for<'x> Module<
                    &'x Spread<Head, KeyPanel, Chips>,
                    Output = Spread<Head, KeyPanel, Chips>,
                >,
        {
            let mut output = dm();
            for head in 0..N::SIZE {
                let rows = read(device, head);
                let normalized = norm.forward(device, &rows);
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        normalized.view(),
                        view::tile::<m![N], 1, m![N = 1 #{!} N, KeyPanel, Head % ({ C })], _>(
                            output.view_mut(),
                            head,
                        ),
                    ),
                );
            }
            output
        }
        /// Writes panel `panel`.
        fn write<N: AxisName>(
            device: &mut Device,
            rows: &Panel<N>,
            output: &mut HbmTensor<bf16, Chips, m![ChunkRows, N, Head]>,
            panel: usize,
        ) {
            let panels = view::relabel::<
                HbmTensorViewMut<_, Chips, m![Panels, KeyPanel, N, Head]>,
                _,
            >(output.view_mut());
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    rows.view(),
                    view::tile::<m![Panels], 1, m![Panels = 1 #{!} Panels, KeyPanel, N, Head], _>(
                        panels, panel,
                    ),
                ),
            );
        }
        let mut queries = hbm::<bf16, Chips, m![ChunkRows, { Own }, Head]>();
        let mut keys: KvRows = hbm();
        for panel in 0..work.blocks() {
            let query = heads::<Local<Queries>, _>(device, q_norm, |device: &mut Device, head| {
                type Read<H> = m![
                    Panels = 1 # Panels,
                    { H },
                    Head / ({ C }),
                    KeyPanel,
                    Head % ({ C })
                ];
                let blocks = view::relabel::<
                    HbmTensorView<
                        _,
                        Chips,
                        m![Panels, { Own }, Head / ({ C }), KeyPanel, Head % ({ C })],
                    >,
                    _,
                >(query.view());
                let blocks = view::tile::<m![Panels], 1, Read<m![{ Own }]>, _>(blocks, panel);
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    view::tile::<m![{ Own }], 1, Read<m![{ Own } = 1 # ({ Own })]>, _>(
                        blocks, head,
                    ),
                )
            });
            let key = heads::<Local<KvHeads>, _>(device, k_norm, |device: &mut Device, head| {
                let panels = view::relabel::<
                    HbmTensorView<_, Chips, m![Panels, KeyPanel, { Kv }, Head]>,
                    _,
                >(key.view());
                let rows = view::tile::<
                    m![Panels],
                    1,
                    m![Panels = 1 # Panels, KeyPanel, { Kv }, Head],
                    _,
                >(panels, panel);
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    view::tile::<
                        m![{ Kv }],
                        1,
                        m![Panels = 1 # Panels, KeyPanel, { Kv } = 1 # ({ Kv }), Head],
                        _,
                    >(rows, head),
                )
            });
            type Turns = m![KeyPanel, Head];
            let low = view::alias_tile::<m![Panels], 1, Turns, Turns, _, _, _>(low, panel);
            let high = view::alias_tile::<m![Panels], 1, Turns, Turns, _, _, _>(high, panel);
            let query: Panel<Local<Queries>> = mul(device, (&query, [&*low, &*high]));
            let key: Panel<Local<KvHeads>> = mul(device, (&key, [&*low, &*high]));
            write(device, &query, &mut queries, panel);
            write(device, &key, &mut keys, panel);
        }
        (view::relabel(queries), keys)
    }

    /// `softmax(SCALE * q kᵀ + mask) v` of each live query over the keys up to its own, a key panel at a
    /// time; logits, weights and partial sums stay FP32.
    fn attend(
        device: &mut Device,
        (query, key, value): (&QueryRows, &KvRows, &KvRows),
        mask: &DiagonalMask,
        work: &Work,
    ) -> QueryRows {
        type Tiled<P> = m![{ P }, ChunkRows % 64, { Kv }, Groups, Head];
        const { assert!(ChunkRows::SIZE == Panels::SIZE * KeyPanel::SIZE && KeyPanel::SIZE == 4 * 32) }
        let mut output: QueryRows = hbm();
        let mut visible: Logits<f32> = dm();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            (Fill::<0>, visible.view_mut()),
        );
        for tile in 0..work.interval().count::<Rows<64>>() {
            let diagonal = tile / MaskTiles::SIZE;
            let queries = contramap::<Shards<bf16, m![1, Groups, Head]>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<
                    m![ChunkRows / 64],
                    1,
                    Tiled<m![ChunkRows / 64 = 1 # (ChunkRows / 64)]>,
                    _,
                >(query.view(), tile),
            );
            let share = |device: &mut Device, panel: usize| {
                let mut tokens: Shards<bf16, m![1, KeyValue, KeyPanel % 32, Head]> = dm();
                #[unroll]
                for half in 0..2 {
                    let rows = view::relabel::<
                        HbmTensorView<_, Chips, m![Panels, KeyPanel, { Kv }, Head]>,
                        _,
                    >([key, value][half].view());
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            view::tile::<
                                m![Panels],
                                1,
                                m![Panels = 1 # Panels, KeyPanel, { Kv }, Head],
                                _,
                            >(rows, panel),
                            view::tile::<
                                m![KeyValue],
                                1,
                                m![1, KeyValue = 1 #{!} 2, KeyPanel % 32, Head],
                                _,
                            >(tokens.view_mut(), half),
                        ),
                    );
                }
                if panel == diagonal {
                    let bias = contramap::<Logits<f32>, { Transport::Tdma }, (), _>(
                        device,
                        view::tile::<
                            m![MaskTiles],
                            1,
                            m![MaskTiles = 1 # MaskTiles, ChunkRows % 64, KeyPanel],
                            _,
                        >(mask.view(), tile % MaskTiles::SIZE),
                    );
                    Self::weigh(device, &queries, &tokens, &bias)
                } else {
                    Self::weigh(device, &queries, &tokens, &visible)
                }
            };
            let mut attended = share(device, 0);
            for panel in 0..diagonal {
                let next = share(device, panel + 1);
                attended = Self::fold(device, attended, &next);
            }
            let rows = Self::merge(device, attended);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    rows.view(),
                    view::tile::<
                        m![ChunkRows / 64],
                        1,
                        Tiled<m![ChunkRows / 64 = 1 #{!} (ChunkRows / 64)]>,
                        _,
                    >(output.view_mut(), tile),
                ),
            );
        }
        output
    }

    /// Each query over the keys of its shard, `bias` zero or negative infinity.
    fn weigh(
        device: &mut Device,
        query: &Shards<bf16, m![1, Groups, Head]>,
        tokens: &Shards<bf16, m![1, KeyValue, KeyPanel % 32, Head]>,
        bias: &Logits<f32>,
    ) -> Share {
        type Half = m![1, KeyValue = 1 # 2, KeyPanel % 32, Head];
        // Both reads of the tokens come first, so the next may land in their place under the rest.
        let keys: TrfTensor<
            bf16,
            Chips,
            Cluster,
            Slices,
            m![KeyPanel % 8],
            m![1, KeyPanel % 32 / 8, Head],
        > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            view::tile::<m![KeyValue], 1, Half, _>(tokens.view(), 0),
        );
        // Four channel groups of the same keys in turn: the rows of consecutive keys start in one
        // bank, and 64 reads of it in a row would hold the pass behind every transfer in flight.
        type Turns = Packets<
            m![1, Head / 32, KeyPanel % 32 / 4, Head % 32 / 8, KeyPanel % 4],
            m![Head % 8 # 16],
            Turned<m![1, Head / 32, KeyPanel % 32 / 4, Head % 32 / 8, Head % 8], m![KeyPanel % 4]>,
        >;
        let values = contramap::<
            Shards<bf16, m![1, Head, KeyPanel % 32]>,
            { Transport::Te(Tu::Main) },
            Turns,
            _,
        >(
            device,
            view::tile::<m![KeyValue], 1, Half, _>(tokens.view(), 1),
        );
        let absent = map(
            device,
            Map::<Operand<m![Groups, KeyPanel % 32]>, Keys>::tagged([Cmp::Equal(0.0f32); 4], |x| {
                x.and(0.0f32)
                    .or(tag::imm(Guard::set(0), f32::from_bits(u32::MAX)))
            }),
            bias.view(),
        );
        let bias = map(
            device,
            Map::<Operand<m![Groups, KeyPanel % 32]>, Keys>::tagged([Cmp::Equal(0.0f32); 4], |x| {
                x.and(0.0f32)
                    .or(tag::imm(Guard::clear(0), f32::NEG_INFINITY))
            }),
            bias.view(),
        );
        let logits = contract(
            device,
            Contract::<
                Logits<f32>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![1, Groups, Head / 16], m![Head % 16]>,
                    Packets<m![1, Groups, Head / 32, KeyPanel % 32 / 8], m![Head % 32]>,
                    Packets<m![1, Groups, KeyPanel % 32 / 8], m![1]>,
                    Packets<m![1, Groups, KeyPanel % 32 / 8], m![KeyPanel % 8]>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain().and(&absent).fp(|x| x.div(DIVISOR)).plus(&bias)
            }),
            (query.view(), &keys, ()),
        );
        let top: Scalars = reduce(
            device,
            Reduce::<{ ReduceOp::Max }, Scalars, Along<KeyPanel, Keys, m![Groups]>>::on(
                |x| x.fours(),
                |m| m.pad(),
            ),
            logits.view(),
        );
        let weights: Logits<f32> = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, top| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .fp(|x| x.sub(tag::reg(PRESENT, top)).exp())
            }),
            (logits.view(), &top),
        );
        // A shard without a visible key needs a finite divisor before its mass is marked absent.
        let sum: Statistic = reduce(
            device,
            Reduce::<{ ReduceOp::Sum }, Statistic, Along<KeyPanel, Keys, m![Groups]>>::on(
                |x| x.fours(),
                |s| s.pad().plus(1e-6f32),
            ),
            weights.view(),
        );
        let total = operand(device, &sum);
        let mass = zip_with(
            device,
            ZipWith::<Statistic>::eights(|x, top| x.plain().first().ln().add(top).pad()),
            (sum.view(), &top),
        );
        // What the weights lose as they round enters through a second contraction.
        let high: Logits<bf16> = map(
            device,
            Map::<DmTensor<bf16, _, _, _, _>>::cast(),
            weights.view(),
        );
        let rounded = contramap::<
            Operand<m![Groups, KeyPanel % 32]>,
            { Transport::Direct(Tu::Sub) },
            Packets<
                m![Groups, KeyPanel % 32 / 8],
                m![KeyPanel % 8],
                m![KeyPanel % 8],
                m![Groups, KeyPanel % 32 / 16],
                m![KeyPanel % 16],
            >,
            _,
        >(device, high.view());
        let low: Logits<bf16> = zip_with(
            device,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, rounded| {
                x.plain().fp(|x| x.sub(rounded))
            }),
            (weights.view(), &rounded),
        );
        let values: TrfTensor<
            bf16,
            Chips,
            Cluster,
            Slices,
            m![Head % 8],
            m![1, Head / 8, KeyPanel % 32],
        > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            values.view(),
        );
        let weighted = |device: &mut Device, weights: &Logits<bf16>| {
            contract(
                device,
                Contract::<
                    Shards<f32, m![Groups, Head]>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<m![1, Groups, KeyPanel % 32 / 16], m![KeyPanel % 16]>,
                        Packets<m![1, Groups, KeyPanel % 32 / 16, Head / 8], m![KeyPanel % 16]>,
                        Packets<m![1, Groups, Head / 8], m![1]>,
                        Packets<m![1, Groups, Head / 8], m![Head % 8]>,
                    >,
                >::then(LaneMode::Interleaved, |x| x.plain().fp(|x| x.div(&total))),
                (weights.view(), &values, ()),
            )
        };
        let (high, low) = (weighted(device, &high), weighted(device, &low));
        let values = zip_with(
            device,
            ZipWith::<Shards<f32, m![Groups, Head]>, Interleave<m![Groups, Head / 8]>>::on(
                |pair| pair.zip_add(),
            ),
            (high.view(), low.view()),
        );
        (values, mass)
    }

    /// Both shares as one over all of their keys.
    fn fold(device: &mut Device, share: Share, other: &Share) -> Share {
        type Terms = Shards<f32, m![Groups, Head / 8, Summand, Head % 8]>;
        let held = operand(device, &share.1);
        let top = map(
            device,
            Map::<Scalars, Packets<m![Groups], m![1 # 8]>>::on(|x| x.first().pad().max(&held)),
            other.1.view(),
        );
        let shifted = |device: &mut Device, mass: &Statistic| -> Statistic {
            zip_with(
                device,
                ZipWith::<Statistic>::eights(|x, top| {
                    x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                        .first()
                        .sub(tag::reg(PRESENT, top))
                        .exp()
                        .pad()
                }),
                (mass.view(), &top),
            )
        };
        let (old, new) = (shifted(device, &share.1), shifted(device, &other.1));
        let added = operand(device, &new);
        let total: Statistic = zip_with(
            device,
            ZipWith::<Statistic>::eights(|x, added| {
                x.plain().first().pad().plus(added).max(1e-6f32)
            }),
            (old.view(), &added),
        );
        let divisor = operand(device, &total);
        let mut terms: Terms = dm();
        #[unroll]
        for at in 0..2 {
            let part = map(
                device,
                Map::<Scalars, Packets<m![Groups], m![1 # 8]>>::on(|x| {
                    x.first().div(&divisor).pad()
                }),
                [&old, &new][at].view(),
            );
            zip_with(
                device,
                ZipWith::<Shards<f32, m![Groups, Head]>>::eights(|x, part| {
                    x.plain().fp(|x| x.mul(part))
                }),
                (
                    [&share.0, &other.0][at].view(),
                    &part,
                    view::tile::<
                        m![Summand],
                        1,
                        m![Groups, Head / 8, Summand = 1 #{!} 2, Head % 8],
                        _,
                    >(terms.view_mut(), at),
                ),
            );
        }
        let values = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                Shards<f32, m![Groups, Head]>,
                Down<
                    Summand,
                    Packets<m![Groups, Head / 8, Summand], m![Head % 8]>,
                    m![Groups, Head / 8],
                    m![Head % 8],
                >,
            >::on(|x| x.fours(), |s| s.eights()),
            terms.view(),
        );
        let mass = zip_with(
            device,
            ZipWith::<Statistic>::eights(|x, top| x.plain().first().ln().add(top).pad()),
            (total.view(), &top),
        );
        (values, mass)
    }

    /// The share over the keys of every shard, each row rounded once to BF16.
    fn merge(
        device: &mut Device,
        (values, mass): Share,
    ) -> DmTensor<bf16, Chips, Cluster, m![{ Kv }, ChunkRows % 32, 1 # 4], m![1, Groups, Head]>
    {
        type Summed =
            Along<KeyPanel, Packets<m![Groups, 1], m![1 # 8]>, m![Groups], m![1 # 8], true>;
        type Shared = VrfTensor<f32, Chips, Cluster, Agreed, m![Groups, 1 # 8]>;
        /// A comparison with either infinity that failed.
        const BOUNDS: [Guard; 2] = [Guard::clear(0), Guard::clear(1)];
        let top = reduce(
            device,
            Reduce::<{ ReduceOp::Max }, Shared, Summed>::on(|x| x.first(), |largest| largest.pad()),
            mass.view(),
        );
        // The slices of a query's shards hold the same values.
        let top: Scalars = view::relabel(top);
        // Each of the four shards adds its part of the epsilon.
        let total = reduce(
            device,
            Reduce::<{ ReduceOp::Sum }, Shared, Summed>::on(
                |x| x.first().sub(tag::reg(PRESENT, &top)).exp(),
                |sum| sum.pad().plus(const { 1e-6f32 / 4.0 }),
            )
            .tagged([Cmp::Equal(f32::NEG_INFINITY); 4]),
            mass.view(),
        );
        let total: Scalars = view::relabel(total);
        let parts = map(
            device,
            Map::<Scalars, Packets<m![1, Groups], m![1 # 8]>>::tagged(
                [Cmp::Equal(f32::NEG_INFINITY); 4],
                |x| {
                    x.first()
                        .sub(tag::reg(PRESENT, &top))
                        .exp()
                        .div(&total)
                        .pad()
                },
            ),
            mass.view(),
        );
        // A shard without a visible key has no finite values, and zero times those is no zero.
        let weighted: Shards<f32, m![1, Groups, Head]> = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, parts| {
                x.compared([
                    Cmp::Less(f32::INFINITY),
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                ])
                .and(tag::two_imm((BOUNDS[0], 0.0f32), (BOUNDS[1], 0.0f32)))
                .fp(|x| x.mul(parts))
            }),
            (values.view(), &parts),
        );
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                DmTensor<bf16, _, _, _, _>,
                Down<
                    KeyPanel,
                    Packets<m![Groups, Head / 8, 1], m![Head % 8]>,
                    m![Groups, Head / 8],
                    m![Head % 8],
                    true,
                >,
            >::on(|x| x.fours(), |sum| sum.eights()),
            weighted.view(),
        )
    }

    /// `silu(gate) * up` of the live panels' two projections, which share a panel's register: each
    /// projection, the SiLU and the product round to BF16.
    fn gate(
        &self,
        device: &mut Device,
        input: &Blocks<Hidden, Chunk<Hidden>>,
        work: &Work,
    ) -> Blocks<Local<Intermediate>, Keeps<Hidden, Local<Intermediate>, KeyPanel>> {
        type I = Hidden;
        type O = Local<Intermediate>;
        let (gate, up) = (
            &self.mlp.gate_proj.weight.tensor,
            &self.mlp.up_proj.weight.tensor,
        );
        type Kept = Symbol<Keeps<I, O, KeyPanel>>;
        type Eights =
            Packets<m![{ Lined } % 8, { Symbol<O> } % ({ Kept }) / 8], m![{ Symbol<O> } % 8]>;
        type Output = Projected<bf16, I, O, KeyPanel, Chips, tile::Rows<I, O, KeyPanel>>;
        let mut output = hbm();
        #[unroll]
        for pass in 0..tile::Passes::<I, O, KeyPanel>::SIZE {
            tile::prefix::<I, O, KeyPanel, _, _, _, _>(
                device,
                work.blocks(),
                (
                    |device: &mut Device, panel, landed: &mut _| land(device, input, panel, landed),
                    |device: &mut Device| {
                        let gate = tile::slab::<I, O, KeyPanel, _>(device, gate, pass);
                        let up = tile::slab::<I, O, KeyPanel, _>(device, up, pass);
                        (gate, up, dm::<_, _, _, _, _>(), dm::<_, _, _, _, _>())
                    },
                    |device: &mut Device,
                     (gate, up, gates, ups): &mut (_, _, Output, Output),
                     register: &_,
                     output: &mut Output| {
                        tile::multiply::<I, O, KeyPanel, _, _, _>(device, gate, register, gates);
                        tile::multiply::<I, O, KeyPanel, _, _, _>(device, up, register, ups);
                        let active = map(
                            device,
                            Map::<Output, Eights>::fours(|x| x.stash().sigmoid().mul(Stash)),
                            gates.view(),
                        );
                        let ups = contramap::<
                            VrfTensor<f32, _, _, _, tile::Rows<I, O, KeyPanel>>,
                            { Transport::Direct(Tu::Sub) },
                            Eights,
                            _,
                        >(device, ups.view());
                        map(
                            device,
                            Map::<Output, Eights>::fours(|x| x.mul(&ups)),
                            (active.view(), output.view_mut()),
                        );
                    },
                    |device: &mut Device, projected: &_, panel| {
                        store::<I, _, _, _>(device, projected, &mut output, (panel, pass))
                    },
                ),
            );
        }
        output
    }
}

/// The live panels of `rows` normalized, in the feature blocks the norm computes them by.
fn normalize<W: AxisName, P>(
    device: &mut Device,
    norm: &P,
    rows: &Features<W>,
    work: &Work,
) -> Blocks<W, Chunk<W>>
where
    P: for<'x> Module<&'x Spread<W, KeyPanel, Chips>, Output = Spread<W, KeyPanel, Chips>>,
{
    type Source<W> = m![Panels = 1 # Panels, KeyPanel, W];
    type Target<W> = m![
        Panels = 1 #{!} Panels,
        W / ({ Symbol<Chunk<W>> }),
        KeyPanel,
        W % ({ Symbol<Chunk<W>> })
    ];
    let mut output: Blocks<W, Chunk<W>> = hbm();
    for panel in 0..work.blocks() {
        let rows =
            view::relabel::<HbmTensorView<_, Chips, m![Panels, KeyPanel, W]>, _>(rows.view());
        let rows = contramap::<Spread<W, KeyPanel, Chips>, { Transport::Tdma }, (), _>(
            device,
            view::tile::<m![Panels], 1, Source<W>, _>(rows, panel),
        );
        let normalized = norm.forward(device, &rows);
        let blocks = view::relabel::<
            HbmTensorViewMut<
                _,
                Chips,
                m![Panels, W / ({ Symbol<Chunk<W>> }), KeyPanel, W % ({ Symbol<Chunk<W>> })],
            >,
            _,
        >(output.view_mut());
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                normalized.view(),
                view::tile::<m![Panels], 1, Target<W>, _>(blocks, panel),
            ),
        );
    }
    output
}

/// The live panels through `weight`: `read` lands a panel's rows and `write` takes what a pass of the
/// weight makes of a panel, given `(panel, pass)`.
fn project<I: AxisName, O: AxisName, LE: M, RE: M>(
    device: &mut Device,
    work: &Work,
    weight: &HbmTensor<bf16, Chips, m![O, I]>,
    (read, mut write): (
        impl Fn(&mut Device, usize, &mut Landed<I, O, KeyPanel, Chips, LE>),
        impl FnMut(&mut Device, &Projected<bf16, I, O, KeyPanel, Chips, RE>, (usize, usize)),
    ),
) {
    #[unroll]
    for pass in 0..tile::Passes::<I, O, KeyPanel>::SIZE {
        tile::prefix::<I, O, KeyPanel, _, _, _, _>(
            device,
            work.blocks(),
            (
                &read,
                |device: &mut Device| tile::slab::<I, O, KeyPanel, _>(device, weight, pass),
                |device: &mut Device, slab: &mut _, register: &_, output: &mut _| {
                    tile::multiply::<I, O, KeyPanel, _, _, _>(device, slab, register, output)
                },
                |device: &mut Device, projected: &_, panel| write(device, projected, (panel, pass)),
            ),
        );
    }
}

/// Lands a panel of `input` in the order of its feature blocks.
fn land<I: AxisName, O: AxisName, H: AxisName>(
    device: &mut Device,
    input: &Blocks<I, H>,
    panel: usize,
    landed: &mut Landed<I, O, KeyPanel, Chips, Columns<I, O, KeyPanel, H>>,
) {
    type Source<I, H> = m![
        Panels = 1 # Panels,
        I / ({ Symbol<H> }),
        { Lined },
        I % ({ Symbol<H> })
    ];
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            view::tile::<m![Panels], 1, Source<I, H>, _>(input.view(), panel),
            landed.view_mut(),
        ),
    );
}

/// Stores a pass's outputs of a panel in blocks of `H` features.
fn store<I: AxisName, O: AxisName, H: AxisName, E: M>(
    device: &mut Device,
    projected: &Projected<bf16, I, O, KeyPanel, Chips, E>,
    output: &mut Blocks<O, H>,
    (panel, pass): (usize, usize),
) {
    type Passed<I, O> = tile::Pass<I, O, KeyPanel>;
    type Whole<I, O, H, P, Q> = m![
        { P },
        { Q },
        O % ({ Passed<I, O> }) / ({ Symbol<H> }),
        { Lined },
        O % ({ Symbol<H> })
    ];
    const { assert!(<Passed<I, O> as M>::SIZE.is_multiple_of(H::SIZE)) }
    let blocks = view::relabel::<
        HbmTensorViewMut<_, Chips, Whole<I, O, H, m![Panels], m![O / ({ Passed<I, O> })]>>,
        _,
    >(output.view_mut());
    let panels = view::tile::<
        m![Panels],
        1,
        Whole<I, O, H, m![Panels = 1 #{!} Panels], m![O / ({ Passed<I, O> })]>,
        _,
    >(blocks, panel);
    let target = view::tile::<
        m![O / ({ Passed<I, O> })],
        1,
        Whole<
            I,
            O,
            H,
            m![Panels = 1 #{!} Panels],
            m![O / ({ Passed<I, O> }) = 1 #{!} (O / ({ Passed<I, O> }))],
        >,
        _,
    >(panels, pass);
    contramap::<_, { Transport::Tdma }, (), _>(device, (projected.view(), target));
}

/// Stores a pass's outputs of a panel in rows.
fn lay<I: AxisName, O: AxisName>(
    device: &mut Device,
    projected: &Projected<bf16, I, O, KeyPanel, Chips, tile::Rows<I, O, KeyPanel>>,
    output: &mut Features<O>,
    (panel, pass): (usize, usize),
) {
    type Passed<I, O> = tile::Pass<I, O, KeyPanel>;
    type Target<I, O> = m![
        Panels = 1 #{!} Panels,
        { Lined },
        O / ({ Passed<I, O> }) = 1 #{!} (O / ({ Passed<I, O> })),
        O % ({ Passed<I, O> })
    ];
    let rows =
        view::relabel::<HbmTensorViewMut<_, Chips, m![Panels, { Lined }, O]>, _>(output.view_mut());
    let rows =
        view::tile::<m![Panels], 1, m![Panels = 1 #{!} Panels, { Lined }, O], _>(rows, panel);
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            projected.view(),
            view::tile::<m![O / ({ Passed<I, O> })], 1, Target<I, O>, _>(rows, pass),
        ),
    );
}

/// `statistic` in the register file.
fn operand(device: &mut Device, statistic: &Statistic) -> Scalars {
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        statistic.view(),
    )
}

#[cfg(test)]
mod tests {
    use super::Hidden as Width;
    use super::*;
    use crate::tensor::Parameter;
    use furiosa_opt_std::prelude::HbmBuffer;
    use furiosa_opt_std::prelude::HostBufferSlice;
    use furiosa_opt_std::runtime::launch;

    type LocalKv = Local<KvHeads>;

    #[device(chip = 4)]
    fn attend_prompt(
        device: &mut Device,
        mask: &DiagonalMask,
        queries: &HbmTensor<bf16, Chips, m![ChunkRows, LocalKv, Groups, Head]>,
        keys: &HbmTensor<bf16, Chips, m![ChunkRows, LocalKv, Head]>,
        values: &HbmTensor<bf16, Chips, m![ChunkRows, LocalKv, Head]>,
        count: &Index<m![4]>,
    ) -> HbmTensor<bf16, Chips, m![ChunkRows, LocalKv, Groups, Head]> {
        Layer::<&Dram>::attend(
            device,
            (queries, keys, values),
            mask,
            &Work::read_blocks(count),
        )
    }

    #[device(chip = 4)]
    fn embed_prompt(device: &mut Device, table: &Embedding<&Dram>, prompt: &Tokens) -> HiddenChunk {
        table.forward(device, prompt)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn embeds_a_prompt_across_panels_and_uses_token_zero_for_padding() {
        const TABLE_ROWS: usize = 7;
        const ROW_BYTES: usize = Width::SIZE * size_of::<bf16>();
        let mut device = crate::tests::open(embed_prompt.topology());

        let element = |id: usize, feature: usize| {
            bf16::from_f32((id * 23 + (feature * 7 + feature / 29) % 109) as f32 / 32.0)
        };
        // Only these seven rows are addressed. Allocate the production HBM table without
        // materializing the rest of its vocabulary on the host.
        let mut table = HbmBuffer::alloc(&device, Vocabulary::SIZE * ROW_BYTES).unwrap();
        let bytes: Vec<_> = (0..TABLE_ROWS * Width::SIZE)
            .flat_map(|at| {
                element(at / Width::SIZE, at % Width::SIZE)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        let bytes = bytes.repeat(Chips::SIZE);
        device
            .pdma
            .to_hbm([(
                HostBufferSlice::from(&bytes[..]),
                table.slice_mut(.., ..TABLE_ROWS * ROW_BYTES).unwrap(),
            )])
            .await
            .unwrap();

        let table = table.alias(..).unwrap().try_into().unwrap();
        let embedding = Embedding::<&Dram>::new(Parameter::new(&table));
        for count in [1, KeyPanel::SIZE, KeyPanel::SIZE + 1, ChunkRows::SIZE] {
            let ids: Vec<i32> = (0..count)
                .map(|row| ((row * 3 + 1) % (TABLE_ROWS - 1) + 1) as i32)
                .collect();
            let mut padded = ids.clone();
            padded.resize(ChunkRows::SIZE, 0);
            let blocks =
                HostTensor::<i32, m![1]>::from_vec([count.div_ceil(KeyPanel::SIZE) as i32]);
            let prompt = Tokens {
                ids: HostTensor::<i32, m![ChunkRows]>::from_vec(padded)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                blocks: blocks.to_hbm(&mut device.pdma).await.unwrap(),
            };

            let result = launch(embed_prompt, (&mut device, &embedding, &prompt))
                .await
                .unwrap();
            let padded_rows = count.div_ceil(KeyPanel::SIZE) * KeyPanel::SIZE;
            let actual = result
                .to_host::<m![{ Chips }, ChunkRows, Width]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let stride = ChunkRows::SIZE * Width::SIZE;
            for (chip, slice) in actual.chunks_exact(stride).enumerate() {
                let checked = [0, count - 1, padded_rows - 1];
                for &row in &checked {
                    let id = ids.get(row).copied().unwrap_or(0) as usize;
                    for feature in 0..Width::SIZE {
                        let got = slice[row * Width::SIZE + feature];
                        assert_eq!(
                            got.to_bits(),
                            element(id, feature).to_bits(),
                            "count {count}, chip {chip}, row {row}, feature {feature}"
                        );
                    }
                }
            }
        }
    }

    /// Each query's output is the FP64 softmax over the keys up to its own, over one panel and two;
    /// the rows of a panel past the count are never read.
    #[tokio::test(flavor = "current_thread")]
    async fn attends_the_keys_up_to_each_query_across_panels() {
        const VALID: usize = 141;
        let query = |row: usize, head: usize, group: usize, dim: usize| {
            ((row * 5 + head * 11 + group * 7 + dim * 3) % 29) as f32 / 32.0 - 0.4375
        };
        let key = |row: usize, head: usize, dim: usize| {
            if row >= VALID {
                2.0
            } else {
                ((row * 7 + head * 3 + dim * 5) % 23) as f32 / 32.0 - 0.375
            }
        };
        let value = |row: usize, head: usize, dim: usize| {
            if row >= VALID {
                32.0
            } else {
                ((row * 13 + head * 7 + dim * 3) % 31) as f32 / 32.0
            }
        };

        let mut device = crate::tests::open(attend_prompt.topology());
        let mask =
            HostTensor::<f32, MaskRows>::from_vec((0..KeyPanel::SIZE * KeyPanel::SIZE).map(|at| {
                match at % KeyPanel::SIZE <= at / KeyPanel::SIZE {
                    true => 0.0,
                    false => f32::NEG_INFINITY,
                }
            }))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let make_queries = |poison_second: bool| {
            HostTensor::<bf16, m![ChunkRows, LocalKv, Groups, Head]>::from_vec(
                (0..ChunkRows::SIZE * LocalKv::SIZE * Groups::SIZE * Head::SIZE).map(|at| {
                    let row = at / (LocalKv::SIZE * Groups::SIZE * Head::SIZE);
                    if poison_second && row >= KeyPanel::SIZE {
                        bf16::from_f32(f32::NAN)
                    } else {
                        let head = at / (Groups::SIZE * Head::SIZE) % LocalKv::SIZE;
                        let group = at / Head::SIZE % Groups::SIZE;
                        let dim = at % Head::SIZE;
                        bf16::from_f32(query(row, head, group, dim))
                    }
                }),
            )
        };
        let make_kv = |sample: &dyn Fn(usize, usize, usize) -> f32, poison_second: bool| {
            HostTensor::<bf16, m![ChunkRows, LocalKv, Head]>::from_vec(
                (0..ChunkRows::SIZE * LocalKv::SIZE * Head::SIZE).map(|at| {
                    let row = at / (Head::SIZE * LocalKv::SIZE);
                    if poison_second && row >= KeyPanel::SIZE {
                        bf16::from_f32(f32::NAN)
                    } else {
                        bf16::from_f32(sample(
                            row,
                            at / Head::SIZE % LocalKv::SIZE,
                            at % Head::SIZE,
                        ))
                    }
                }),
            )
        };

        let scale = f64::from(f32::from_bits(SCALE as u32));
        let check = |actual: &[bf16], rows: &[usize]| {
            for &row in rows {
                for head in 0..LocalKv::SIZE {
                    for group in 0..Groups::SIZE {
                        let logits: Vec<f64> = (0..=row)
                            .map(|at| {
                                (0..Head::SIZE)
                                    .map(|dim| {
                                        f64::from(
                                            bf16::from_f32(query(row, head, group, dim)).to_f32(),
                                        ) * f64::from(bf16::from_f32(key(at, head, dim)).to_f32())
                                    })
                                    .sum::<f64>()
                                    * scale
                            })
                            .collect();
                        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let weights: Vec<_> = logits.iter().map(|&x| (x - max).exp()).collect();
                        let total: f64 = weights.iter().sum();
                        for dim in 0..Head::SIZE {
                            let want = weights
                                .iter()
                                .enumerate()
                                .map(|(at, weight)| {
                                    weight
                                        * f64::from(bf16::from_f32(value(at, head, dim)).to_f32())
                                })
                                .sum::<f64>()
                                / total;
                            let index = ((row * LocalKv::SIZE + head) * Groups::SIZE + group)
                                * Head::SIZE
                                + dim;
                            let got = f64::from(actual[index].to_f32());
                            assert!(
                                got.is_finite() && (got - want).abs() <= 1.0 / 128.0,
                                "row {row}, head {head}, group {group}, feature {dim}: {got:?} != {want:?}"
                            );
                        }
                    }
                }
            }
        };

        // Two panels: exercises both off-diagonal zero_bias and diagonal causal mask.
        let queries = make_queries(false).to_hbm(&mut device.pdma).await.unwrap();
        let keys = make_kv(&key, false).to_hbm(&mut device.pdma).await.unwrap();
        let values = make_kv(&value, false)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let two = HostTensor::<i32, m![1]>::from_vec(vec![2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let actual = launch(
            attend_prompt,
            (&mut device, &mask, &queries, &keys, &values, &two),
        )
        .await
        .unwrap()
        .to_host::<m![{ Chips }, ChunkRows, LocalKv, Groups, Head]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
        check(&actual, &[0, 63, 64, 127, 128, VALID - 1]);

        // Single panel: NaN poison in unvisited panel 1 must not contaminate panel 0.
        let queries = make_queries(true).to_hbm(&mut device.pdma).await.unwrap();
        let keys = make_kv(&key, true).to_hbm(&mut device.pdma).await.unwrap();
        let values = make_kv(&value, true)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let one = HostTensor::<i32, m![1]>::from_vec(vec![1])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let actual = launch(
            attend_prompt,
            (&mut device, &mask, &queries, &keys, &values, &one),
        )
        .await
        .unwrap()
        .to_host::<m![{ Chips }, ChunkRows, LocalKv, Groups, Head]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
        check(&actual, &[0, 63, 64, 127]);
    }
}
