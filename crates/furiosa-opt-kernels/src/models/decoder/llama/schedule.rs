//! Llama's schedules: a launch over each number format its checkpoints store.
//!
//! - BF16 weights, and E4M3 ones of a scale an output channel, run the programs of the layer Llama
//!   shares with Qwen3, whose heads it takes as projected.
//! - NVFP4 weights land as stored, a weight tile of a slice at a time. A launch of at most eight rows
//!   multiplies the codes and block scales; a larger one restores a tile to BF16 on `Main` before
//!   its row tiles meet it, and one of more than 16 rows runs in tiles of `Wide` rows.
//! - A layer's gate, up and down weights together do not fit DM, so each comes in output tiles.
//!   They are most of its transfer time, so the next tile is always queued before the one in hand
//!   is multiplied.
//! - A straight layer's rows reach a projection's register through HBM, which lands one copy in
//!   every output group's slices.

use super::{
    CONFIG, DEPTH, Dense, EPSILON, Groups, Hidden, Intermediate, LlamaForCausalLM, QWidth,
};
use crate::functional::activation::swiglu::swiglu;
use crate::functional::attention::full::paged;
use crate::functional::linear::nvfp4::tiled::Weights;
use crate::functional::linear::restore;
use crate::functional::normalization::rms_norm_parts;
use crate::models::decoder::launch::{self, HiddenHbm, Launch, Norm, SCALE};
use crate::models::decoder::{self, Capacity, Head, KvHeads, Reach, channel_scaled, dense};
use crate::modules::activation::Silu;
use crate::modules::attention::dot_product::Attention;
use crate::modules::attention::{Cached, Projection};
use crate::modules::elementwise::{Add, Convert, Multiply};
use crate::modules::feedforward::glu::Glu;
use crate::modules::indexing::{Gather, Scatter};
use crate::modules::rotary::Rotary;
use crate::modules::transformer::PreNorm;
use crate::primitives::contract::Nest;
use crate::primitives::hardware::engine::VRF;
use crate::primitives::order::{Looked, Packets, Turned};
use crate::primitives::{Contract, Transport, contract, contramap};
use crate::tensor::Chip;
use crate::tensor::cache::Layer as Slot;
use crate::tensor::layout::Flat;
use crate::tensor::memory::{Depth, Dram, SliceLayer, Transfer};
use crate::tensor::scalar::F32;
use crate::{Module, Scheduled};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Rows that the lanes of a register hold.
const LANES: usize = 8;

/// Bytes of block scales a pass holds, beside a register file's cache.
const SCALES: usize = VRF - 1024;

/// Inputs under one block scale.
const BLOCK: usize = 16;

/// Outputs whose block scales fit the register together.
#[derive(Clone, Debug)]
struct Pass<Out, Chunk>(PhantomData<fn() -> (Out, Chunk)>);

impl<Out: M + 'static, Chunk: M + 'static> AxisName for Pass<Out, Chunk> {
    const NAME: Ident = Ident::new("Pass");
    const SIZE: usize = {
        let mut passes = 1;
        while !Out::SIZE.is_multiple_of(passes * LANES)
            || Out::SIZE / passes * (Chunk::SIZE / BLOCK) * size_of::<f32>() > SCALES
        {
            passes += 1;
            assert!(passes <= Out::SIZE, "a pass takes whole packets of outputs");
        }
        Out::SIZE / passes
    };
}

/// `Chunk` of the inputs `In`, those a slice multiplies.
type Inputs<In, Chunk> = m![In % ({ Chunk })];
type Passes<Out, Chunk> = m![{ Out } / ({ Symbol<Pass<Out, Chunk>> })];
type Outs<Out, Chunk> = m![{ Out } % ({ Symbol<Pass<Out, Chunk>> })];

/// A pass's block scales.
type Scales<Out, In, Chunk> = m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16];

axes![
    Rows8 = 8,
    Rows16 = 16,
    Wide = 64,
    KvWidth = 1024,
    Kinds = 8,
    Entry = 256
];

/// The output tiles that the gate's weights, and the up projection's, land in.
const GATE_TILES: usize = 2;

/// The layer of E4M3 weights with one scale per output channel, over activations that quantize per
/// token at run time.
pub type ChannelScaled =
    channel_scaled::Layer<CONFIG, channel_scaled::Projections<CONFIG>, EPSILON>;

/// The layer of E2M1 weights with one E4M3 scale per 16 inputs, packed as their tiled kernels read
/// them, over BF16 activations and cache.
///
/// A slice multiplies few inputs for many outputs, so that a row lands in few slices and fills
/// little of their registers.
pub type BlockScaled<X = Dram> = PreNorm<
    Cached<
        Projection<Query<X>, Key<X>, Key<X>>,
        Rotary<Head, Head, bf16>,
        Scatter,
        Gather,
        Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>,
        Output<X>,
    >,
    Glu<Gate<X>, Silu, Gate<X>, Multiply, Down<X>>,
    Norm<Hidden, EPSILON, X>,
    Add,
>;

/// BF16 weights.
impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, CONFIG>,
        decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<LlamaForCausalLM<CONFIG, Dense<CONFIG>, DEPTH>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), tokens)): (
            &'i mut decoder::Input<'a, CONFIG>,
            decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        let decoder::ForCausalLM { model, lm_head } = &self.0;
        let (rows, selected) = launch::run_body::<CONFIG, _, DEPTH, EPSILON>(
            device,
            (&model.body, &model.rotary_emb),
            (input, embedded, blocks),
            |device, stack, hidden, launch| {
                dense::forward::<CONFIG, Dense<CONFIG>, DEPTH, EPSILON>(
                    device, stack, None, hidden, launch,
                )
            },
        );
        lm_head.read(device, &rows, selected, tokens);
    }
}

/// FP8 weights: the checkpoint's codes and channel scales run unchanged.
impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, CONFIG>,
        decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<LlamaForCausalLM<CONFIG, ChannelScaled, DEPTH>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), tokens)): (
            &'i mut decoder::Input<'a, CONFIG>,
            decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        let decoder::ForCausalLM { model, lm_head } = &self.0;
        let (rows, selected) = launch::run_body::<CONFIG, _, DEPTH, EPSILON>(
            device,
            (&model.body, &model.rotary_emb),
            (input, embedded, blocks),
            |device, stack, hidden, launch| {
                let heads = (&stack.self_attn.qkv.projection, None);
                channel_scaled::forward::<CONFIG, channel_scaled::Shared<CONFIG>, _, DEPTH, EPSILON>(
                    device, stack, heads, hidden, launch,
                )
            },
        );
        lm_head.read(device, &rows, selected, tokens);
    }
}

/// NVFP4 weights.
impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, CONFIG>,
        decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<LlamaForCausalLM<CONFIG, BlockScaled, DEPTH>>
{
    type Output = ();

    #[inline]
    #[expect(
        clippy::redundant_closure,
        reason = "the device compiler takes a closure, not a function's name"
    )]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), tokens)): (
            &'i mut decoder::Input<'a, CONFIG>,
            decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        let decoder::ForCausalLM { model, lm_head } = &self.0;
        let (rows, selected) = launch::run_body::<CONFIG, _, DEPTH, EPSILON>(
            device,
            (&model.body, &model.rotary_emb),
            (input, embedded, blocks),
            |device, layers, hidden, launch| forward(device, layers, hidden, launch),
        );
        lm_head.read(device, &rows, selected, tokens);
    }
}

/// A projection's codes and block scales in HBM: each slice's weight tiles in turn.
type Stored<I, O, C, S, T, E, B, X> =
    Weights<I, O, m![{ C }, { S }, { T }, { E }], m![{ C }, { S }, { T }, { B }], X>;

// # The projections as stored: a row of each keeps the name of its outputs
type Query<X = Dram> = Stored<
    Hidden,
    QWidth,
    m![QWidth / 2048],
    m![QWidth % 2048 / 512, Hidden / 64],
    m![1],
    m![QWidth % 512, Hidden % 64],
    m![QWidth % 512, Hidden % 64 / 16],
    X,
>;

type Key<X = Dram> = Stored<
    Hidden,
    KvWidth,
    m![KvWidth / 512],
    m![KvWidth % 512 / 128, Hidden / 64],
    m![1],
    m![KvWidth % 128, Hidden % 64],
    m![KvWidth % 128, Hidden % 64 / 16],
    X,
>;

type Output<X = Dram> = Stored<QWidth, Hidden, ClO, OutputS, m![1], OutputE, OutputB, X>;

type Gate<X = Dram> = Stored<Hidden, Intermediate, ClInter, GateS, InterTiles, GateE, GateB, X>;

type Down<X = Dram> = Stored<Intermediate, Hidden, ClO, DownWS, DownTiles, DownE, DownB, X>;

/// The outputs of a slice's query head: every query head of a key head.
type QueryOut = m![Groups, Head];

type ClQ = m![KvHeads / 4];

type ClO = m![Hidden / 2048];

type ClInter = m![Intermediate / 7168];

type QueryS = m![KvHeads % 4, Hidden / 64];

type KeyS = m![KvHeads % 4, Hidden / 64];

type QueryE = m![{ QueryOut }, Hidden % 64];

type KeyE = m![Head, Hidden % 64];

type OutputS = m![Hidden % 2048 / 512, QWidth / 64];

type OutputE = m![Hidden % 512, QWidth % 64];

type GateS = m![Intermediate % 7168 / 896, Hidden / 128];

type GateE = m![Intermediate % 448, Hidden % 128];

type DownWS = m![Hidden % 2048 / 512, Intermediate / 224];

type DownE = m![Hidden % 512, Intermediate % 224];

type ActS<R> = m![R / 8 # 8, Hidden / 128];

type Act<R> = DmTensor<bf16, Chip, EachCluster, ActS<R>, m![R % 8, Hidden % 128]>;

/// The residual stream, which takes each branch without rounding.
type Residual<R> = DmTensor<f32, Chip, EachCluster, ActS<R>, m![R % 8, Hidden % 128]>;

type NormGain<R> = DmTensor<bf16, Chip, EachCluster, ActS<R>, m![Hidden % 128]>;

/// A tile's rows in every slice that multiplies `In` of their features, as its register holds them.
type Spread<R, C, S, In> = DmTensor<bf16, Chip, C, S, m![R % 8, R / 8, { In }]>;

type RowTrf<R, C, S, In> = TrfTensor<bf16, Chip, C, S, m![R % 8], m![R / 8, { In }]>;

/// The query heads as their projection leaves them.
type QProduct<R> = DmTensor<
    bf16,
    Chip,
    ClQ,
    m![
        KvHeads % 4,
        R / 8 # (Hidden / 64)
    ],
    m![R % 8, { QueryOut }],
>;

type QStoreS<R> = m![
    KvHeads % 4,
    Groups,
    R / 8 # 16
];

type KvStoreS<R> = m![
    KvHeads % 4,
    R / 8 # (Hidden / 64)
];

type QStore<R> = DmTensor<bf16, Chip, ClQ, QStoreS<R>, m![R % 8, Head]>;

type KvStore<R> = DmTensor<bf16, Chip, ClQ, KvStoreS<R>, m![R % 8, Head]>;

/// Rows of the hidden width as the output projection leaves them.
type Projected<R> = DmTensor<
    bf16,
    Chip,
    ClO,
    m![
        Hidden % 2048 / 512,
        R / 8 # (QWidth / 64)
    ],
    m![R % 8, Hidden % 512],
>;

type HeadsInput = m![Hidden % 64];

type OutputInput = m![QWidth % 64];

type GateInput = m![Hidden % 128];

type DownInput = m![Intermediate % 224];

type QueryRows<R> = Spread<R, ClQ, QueryS, HeadsInput>;

type OutputRows<R> = Spread<R, ClO, OutputS, OutputInput>;

type GateRows<R> = Spread<R, ClInter, GateS, GateInput>;

type DownRows<R> = Spread<R, ClO, DownWS, DownInput>;

type QueryTrf<R> = RowTrf<R, ClQ, QueryS, HeadsInput>;

type OutputTrf<R> = RowTrf<R, ClO, OutputS, OutputInput>;

type GateTrf<R> = RowTrf<R, ClInter, GateS, GateInput>;

type DownTrf<R> = RowTrf<R, ClO, DownWS, DownInput>;

/// `Tiles` row tiles of the gated product.
type InterHbm<R, Tiles> = HbmTensor<bf16, Chip, m![{ Tiles }, R, Intermediate]>;

/// A row tile of it to read, and one to write an output tile at a time.
type InterRead<R, Tiles> = m![{ Tiles } = 1 # ({ Tiles }), R, Intermediate];

type InterRow<R, Tiles> = m![{ Tiles } = 1 #{!} ({ Tiles }), R, Intermediate];

type InterTiles = m![Intermediate % 896 / 448];

type InterPlace<R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    R,
    Intermediate / 896,
    { InterTiles }
        = 1 #{!} (896 / 448),
    Intermediate % 448
];

/// One output tile of the gate, of the up projection, or of their gated product.
type MlpOut<R> = DmTensor<
    bf16,
    Chip,
    ClInter,
    m![
        Intermediate % 7168 / 896,
        R / 8 # (Hidden / 128)
    ],
    m![R % 8, Intermediate % 448],
>;

type DownS<R> = m![
    Hidden % 2048 / 512,
    R / 8 # (Intermediate / 224)
];

/// The down projection's rows, `Tiles` of them, whole once each output tile wrote its share.
type DownOut<R, Tiles> =
    DmTensor<bf16, Chip, ClO, DownS<R>, m![{ Tiles }, Hidden % 512 / 512, R % 8, Hidden % 512]>;

/// A row tile of them to read, and one to write an output tile at a time.
type LoweredRead<R, Tiles> = m![
    { Tiles } = 1 # ({ Tiles }),
    { DownTiles },
    R % 8,
    Hidden % 512
];

type LoweredRow<R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    { DownTiles },
    R % 8,
    Hidden % 512
];

type DownTiles = m![Hidden % 512 / 512];

type LoweredPlace<R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    { DownTiles }
        = 1 #{!} (512 / 512),
    R % 8,
    Hidden % 512
];

/// One output tile of the down projection's rows.
type Lowered<R> = DmTensor<bf16, Chip, ClO, DownS<R>, m![R % 8, Hidden % 512]>;

type AddedRows<R> = VrfTensor<f32, Chip, EachCluster, ActS<R>, m![R % 8, Hidden % 128]>;

/// The tiles of the capacity.
type WideTiles = m![{ Symbol<Capacity> } / ({ Symbol<Wide> })];

type ResidualHbm = HbmTensor<f32, Chip, m![{ Symbol<Capacity> }, Hidden]>;

type PagedAttn = Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>;

/// Both clusters hold a copy.
type EachCluster = m![2];

type QRowsHbm = HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Groups, Head]>;

type KvRowsHbm = HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Head]>;

// # The block scales of a slice's weight tile
type QueryB = m![{ QueryOut }, Hidden % 64 / 16];

type KeyB = m![Head, Hidden % 64 / 16];

type OutputB = m![Hidden % 512, QWidth % 64 / 16];

type GateB = m![Intermediate % 448, Hidden % 128 / 16];

type DownB = m![Hidden % 512, Intermediate % 224 / 16];

/// A weight tile whose transfer is queued.
struct Staged<C: M, S: M, E: M, B: M> {
    codes: DmTensor<f4e2m1, Chip, C, S, E>,
    scales: DmTensor<f8e4m3, Chip, C, S, B>,
}

type QueryWeight = Staged<ClQ, QueryS, QueryE, QueryB>;

type KeyWeight = Staged<ClQ, KeyS, KeyE, KeyB>;

type OutputWeight = Staged<ClO, OutputS, OutputE, OutputB>;

type GateWeight = Staged<ClInter, GateS, GateE, GateB>;

type DownWeight = Staged<ClO, DownWS, DownE, DownB>;

/// Every projection's tensor scale of every layer in every slice: a launch lands them once, as
/// a transfer into every slice takes as long for one scale as for a layer's weight tile.
type Factors = DmTensor<f32, Chip, m![2], m![256], m![Entry, 1 # 8]>;

/// A value repeated over one packet.
type OfValue = Packets<m![1], m![1 # 8]>;

/// A layer's projections, in the order a launch holds what restoring their weights reads.
#[derive(Clone, Copy)]
enum Kind {
    Query,
    Key,
    Value,
    Output,
    Gate,
    Up,
    Down,
}

/// The row tiles and one more, which the last down projection's last trip loads ahead in vain.
#[derive(Clone, Debug)]
struct TilesPlusOne;

impl AxisName for TilesPlusOne {
    const NAME: Ident = Ident::new("TilesPlusOne");
    const SIZE: usize = Capacity::SIZE / Wide::SIZE + 1;
}

type PaddedTiles = m![TilesPlusOne];

impl<C: M, S: M, E: M, B: M> Staged<C, S, E, B> {
    #[inline]
    fn unwritten() -> Self {
        Self {
            codes: DmTensor::new(),
            scales: DmTensor::new(),
        }
    }
}

/// The output projection's weights, which the attention before it loads into their place once its
/// last history read is in flight: the scores that follow need no transfer.
#[inline]
fn land_output(device: &mut Device, weight: &Output, place: &mut OutputWeight) {
    let codes = weight.codes.view();
    contramap::<_, { Transport::Tdma }, (), _>(device, (codes, place.codes.view_mut()));
    let scales = weight.scales.view();
    contramap::<_, { Transport::Tdma }, (), _>(device, (scales, place.scales.view_mut()));
}

/// Every layer over a launch's live rows: the last layer's rows.
#[inline]
fn forward(
    device: &mut Device,
    stack: &BlockScaled<(Depth<DEPTH>, Dram)>,
    input: HiddenHbm<CONFIG>,
    launch: Launch<'_, CONFIG>,
) -> HiddenHbm<CONFIG> {
    let Launch {
        rows,
        rotation: (low, high),
        mut cache,
        work,
        ..
    } = launch;
    if rows <= Rows8::SIZE {
        // # One tile of 8 rows, whose weights multiply as they are stored
        type R = Rows8;
        let factors = land_factors(device, stack);
        let t = 0;
        let x = contramap::<Act<R>, { Transport::Tdma }, (), _>(device, (&input, t));
        let mut x: Residual<R> = Convert::<f32>::new().forward(device, &x);
        let mut ahead = stage_heads(device, &layer(stack, 0));
        for l in 0..DEPTH {
            let this = layer(stack, l);
            let next = layer(stack, (l + 1) % DEPTH);
            // Where the launch holds what restoring this layer's weight of a kind reads.
            let entry = |kind: Kind| kind as usize * DEPTH + l;
            let (w_q, w_k, w_v) = ahead;
            let mut spread = HiddenHbm::<CONFIG>::new();

            // # Query, key and value heads
            let gain = contramap::<NormGain<R>, { Transport::Tdma }, (), _>(
                device,
                &this.input_layernorm.weight.tensor,
            );
            let rows =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            spread = contramap::<HiddenHbm<CONFIG>, { Transport::Tdma }, (), _>(
                device,
                (spread, t, &rows),
            );
            let query = contramap::<QueryRows<R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let gain = contramap::<NormGain<R>, { Transport::Tdma }, (), _>(
                device,
                &this.post_attention_layernorm.weight.tensor,
            );
            let query =
                contramap::<QueryTrf<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &query);
            let (q, k, v) = {
                let q: QProduct<R> =
                    multiply(device, &query, &w_q, factor(&factors, entry(Kind::Query)));
                let q = contramap::<QStore<R>, { Transport::Tdma }, (), _>(device, &q);
                let k: KvStore<R> =
                    multiply(device, &query, &w_k, factor(&factors, entry(Kind::Key)));
                let v: KvStore<R> =
                    multiply(device, &query, &w_v, factor(&factors, entry(Kind::Value)));
                let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                (q, k, v)
            };
            let q_hbm =
                contramap::<QRowsHbm, { Transport::Tdma }, (), _>(device, (QRowsHbm::new(), t, &q));
            let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(
                device,
                (KvRowsHbm::new(), t, &k),
            );
            let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(
                device,
                (KvRowsHbm::new(), t, &v),
            );

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let history = paged::Retained {
                pool: Slot {
                    blocks: &*cache.blocks,
                    entry: l * cache.stride,
                },
                key: &k_hbm,
                value: &v_hbm,
            };
            let mut w_o = OutputWeight::unwritten();
            let mut attended = QRowsHbm::new();
            PagedAttn::default().forward(
                device,
                (
                    &q_hbm,
                    &history,
                    work,
                    &mut |device: &mut Device| {
                        land_output(device, &this.self_attn.o_proj, &mut w_o)
                    },
                    &mut attended,
                ),
            );
            let attended = attended.relabel::<Chip, m![{ Symbol<Reach> }, QWidth]>();

            // # Output projection
            let rows =
                contramap::<OutputRows<R>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let mut pending = stage_gate_up(device, &this, 0);
            let rows =
                contramap::<OutputTrf<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let o = {
                let o: Projected<R> =
                    multiply(device, &rows, &w_o, factor(&factors, entry(Kind::Output)));
                contramap::<Act<R>, { Transport::Tdma }, (), _>(device, &o)
            };
            let middle = {
                let added =
                    contramap::<AddedRows<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &o);
                dense::add(device, &x, &added)
            };

            // # Gated feed-forward, an output tile at a time
            let rows = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                device, &middle, &gain,
            );
            spread = contramap::<HiddenHbm<CONFIG>, { Transport::Tdma }, (), _>(
                device,
                (spread, t, &rows),
            );
            let rows = contramap::<GateRows<R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let rows =
                contramap::<GateTrf<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let mut inter = InterHbm::<R, m![1]>::new();
            let last = GATE_TILES - 1;
            #[unroll]
            for tile in 0..GATE_TILES - 1 {
                let following = stage_gate_up(device, &this, tile + 1);
                let (w_gate, w_up) = pending;
                let product = {
                    let gate: MlpOut<R> =
                        multiply(device, &rows, &w_gate, factor(&factors, entry(Kind::Gate)));
                    let up: MlpOut<R> =
                        multiply(device, &rows, &w_up, factor(&factors, entry(Kind::Up)));
                    swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                };
                let place = inter
                    .view_mut()
                    .tile::<m![1], 1, InterRow<R, m![1]>>(0)
                    .tile::<InterTiles, 1, InterPlace<R, m![1]>>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                pending = following;
            }
            let lowering: DownWeight = stage(device, &this.mlp.down_proj, 0);
            let (w_gate, w_up) = pending;
            let product = {
                let gate: MlpOut<R> =
                    multiply(device, &rows, &w_gate, factor(&factors, entry(Kind::Gate)));
                let up: MlpOut<R> =
                    multiply(device, &rows, &w_up, factor(&factors, entry(Kind::Up)));
                swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
            };
            let place = inter
                .view_mut()
                .tile::<m![1], 1, InterRow<R, m![1]>>(0)
                .tile::<InterTiles, 1, InterPlace<R, m![1]>>(last);
            contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));

            // # Down projection, an output tile at a time
            let rows = contramap::<DownRows<R>, { Transport::Tdma }, (), _>(
                device,
                inter.view().tile::<m![1], 1, InterRead<R, m![1]>>(t),
            );
            let rows =
                contramap::<DownTrf<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let mut down = DownOut::<R, m![1]>::new();
            ahead = stage_heads(device, &next);
            let weight = lowering;
            let lowered: Lowered<R> =
                multiply(device, &rows, &weight, factor(&factors, entry(Kind::Down)));
            let place = down
                .view_mut()
                .tile::<m![1], 1, LoweredRow<R, m![1]>>(0)
                .tile::<DownTiles, 1, LoweredPlace<R, m![1]>>(0);
            contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
            let down = contramap::<Act<R>, { Transport::Tdma }, (), _>(device, &down);
            x = {
                let added =
                    contramap::<AddedRows<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &down);
                dense::add(device, &middle, &added)
            };
        }
        let x: Act<R> = Convert::<bf16>::new().forward(device, &x);
        contramap::<HiddenHbm<CONFIG>, { Transport::Tdma }, (), _>(device, (input, t, &x))
    } else if rows <= Rows16::SIZE {
        // # One tile of 16 rows
        type R = Rows16;
        let factors = land_factors(device, stack);
        let t = 0;
        let x = contramap::<Act<R>, { Transport::Tdma }, (), _>(device, (&input, t));
        let mut x: Residual<R> = Convert::<f32>::new().forward(device, &x);
        let mut ahead = stage_heads(device, &layer(stack, 0));
        for l in 0..DEPTH {
            let this = layer(stack, l);
            let next = layer(stack, (l + 1) % DEPTH);
            // Where the launch holds what restoring this layer's weight of a kind reads.
            let entry = |kind: Kind| kind as usize * DEPTH + l;
            let (w_q, w_k, w_v) = ahead;
            let mut spread = HiddenHbm::<CONFIG>::new();

            // # Query, key and value heads
            let gain = contramap::<NormGain<R>, { Transport::Tdma }, (), _>(
                device,
                &this.input_layernorm.weight.tensor,
            );
            let rows =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            spread = contramap::<HiddenHbm<CONFIG>, { Transport::Tdma }, (), _>(
                device,
                (spread, t, &rows),
            );
            let query = contramap::<QueryRows<R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let gain = contramap::<NormGain<R>, { Transport::Tdma }, (), _>(
                device,
                &this.post_attention_layernorm.weight.tensor,
            );
            let (w_q, w_k, w_v) = (
                restore(device, &factors, entry(Kind::Query), w_q),
                restore(device, &factors, entry(Kind::Key), w_k),
                restore(device, &factors, entry(Kind::Value), w_v),
            );
            let query =
                contramap::<QueryTrf<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &query);
            let (q, k, v) = {
                let q = contract(
                    device,
                    Contract::<QProduct<R>, { Transport::Direct(Tu::Main) }>::new(),
                    (&query, &w_q),
                );
                let q = contramap::<QStore<R>, { Transport::Tdma }, (), _>(device, &q);
                let k = contract(
                    device,
                    Contract::<KvStore<R>, { Transport::Direct(Tu::Main) }>::new(),
                    (&query, &w_k),
                );
                let v = contract(
                    device,
                    Contract::<KvStore<R>, { Transport::Direct(Tu::Main) }>::new(),
                    (&query, &w_v),
                );
                let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                (q, k, v)
            };
            let q_hbm =
                contramap::<QRowsHbm, { Transport::Tdma }, (), _>(device, (QRowsHbm::new(), t, &q));
            let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(
                device,
                (KvRowsHbm::new(), t, &k),
            );
            let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(
                device,
                (KvRowsHbm::new(), t, &v),
            );

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let history = paged::Retained {
                pool: Slot {
                    blocks: &*cache.blocks,
                    entry: l * cache.stride,
                },
                key: &k_hbm,
                value: &v_hbm,
            };
            let mut w_o = OutputWeight::unwritten();
            let mut attended = QRowsHbm::new();
            PagedAttn::default().forward(
                device,
                (
                    &q_hbm,
                    &history,
                    work,
                    &mut |device: &mut Device| {
                        land_output(device, &this.self_attn.o_proj, &mut w_o)
                    },
                    &mut attended,
                ),
            );
            let attended = attended.relabel::<Chip, m![{ Symbol<Reach> }, QWidth]>();

            // # Output projection
            let rows =
                contramap::<OutputRows<R>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let mut pending = stage_gate_up(device, &this, 0);
            let w_o = restore(device, &factors, entry(Kind::Output), w_o);
            let rows =
                contramap::<OutputTrf<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let o = {
                let o = contract(
                    device,
                    Contract::<Projected<R>, { Transport::Direct(Tu::Main) }>::new(),
                    (&rows, &w_o),
                );
                contramap::<Act<R>, { Transport::Tdma }, (), _>(device, &o)
            };
            let middle = {
                let added =
                    contramap::<AddedRows<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &o);
                dense::add(device, &x, &added)
            };

            // # Gated feed-forward, an output tile at a time
            let rows = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                device, &middle, &gain,
            );
            spread = contramap::<HiddenHbm<CONFIG>, { Transport::Tdma }, (), _>(
                device,
                (spread, t, &rows),
            );
            let rows = contramap::<GateRows<R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let rows =
                contramap::<GateTrf<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let mut inter = InterHbm::<R, m![1]>::new();
            let last = GATE_TILES - 1;
            #[unroll]
            for tile in 0..GATE_TILES - 1 {
                let following = stage_gate_up(device, &this, tile + 1);
                let (w_gate, w_up) = (
                    restore(device, &factors, entry(Kind::Gate), pending.0),
                    restore(device, &factors, entry(Kind::Up), pending.1),
                );
                let product = {
                    let gate = contract(
                        device,
                        Contract::<MlpOut<R>, { Transport::Direct(Tu::Main) }>::new(),
                        (&rows, &w_gate),
                    );
                    let up = contract(
                        device,
                        Contract::<MlpOut<R>, { Transport::Direct(Tu::Main) }>::new(),
                        (&rows, &w_up),
                    );
                    swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                };
                let place = inter
                    .view_mut()
                    .tile::<m![1], 1, InterRow<R, m![1]>>(0)
                    .tile::<InterTiles, 1, InterPlace<R, m![1]>>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                pending = following;
            }
            let lowering: DownWeight = stage(device, &this.mlp.down_proj, 0);
            let (w_gate, w_up) = (
                restore(device, &factors, entry(Kind::Gate), pending.0),
                restore(device, &factors, entry(Kind::Up), pending.1),
            );
            let product = {
                let gate = contract(
                    device,
                    Contract::<MlpOut<R>, { Transport::Direct(Tu::Main) }>::new(),
                    (&rows, &w_gate),
                );
                let up = contract(
                    device,
                    Contract::<MlpOut<R>, { Transport::Direct(Tu::Main) }>::new(),
                    (&rows, &w_up),
                );
                swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
            };
            let place = inter
                .view_mut()
                .tile::<m![1], 1, InterRow<R, m![1]>>(0)
                .tile::<InterTiles, 1, InterPlace<R, m![1]>>(last);
            contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));

            // # Down projection, an output tile at a time
            let rows = contramap::<DownRows<R>, { Transport::Tdma }, (), _>(
                device,
                inter.view().tile::<m![1], 1, InterRead<R, m![1]>>(t),
            );
            let rows =
                contramap::<DownTrf<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let mut down = DownOut::<R, m![1]>::new();
            ahead = stage_heads(device, &next);
            let weight = restore(device, &factors, entry(Kind::Down), lowering);
            let lowered = contract(
                device,
                Contract::<Lowered<R>, { Transport::Direct(Tu::Main) }>::new(),
                (&rows, &weight),
            );
            let place = down
                .view_mut()
                .tile::<m![1], 1, LoweredRow<R, m![1]>>(0)
                .tile::<DownTiles, 1, LoweredPlace<R, m![1]>>(0);
            contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
            let down = contramap::<Act<R>, { Transport::Tdma }, (), _>(device, &down);
            x = {
                let added =
                    contramap::<AddedRows<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &down);
                dense::add(device, &middle, &added)
            };
        }
        let x: Act<R> = Convert::<bf16>::new().forward(device, &x);
        contramap::<HiddenHbm<CONFIG>, { Transport::Tdma }, (), _>(device, (input, t, &x))
    } else {
        // # Tiles of `Wide` rows
        let factors = land_factors(device, stack);
        let tiles = rows.div_ceil(Wide::SIZE);
        let last_rows = tiles - 1;
        let first = layer(stack, 0);
        let gain = contramap::<NormGain<Wide>, { Transport::Tdma }, (), _>(
            device,
            &first.input_layernorm.weight.tensor,
        );
        let (mut x_hbm, mut spread) = (ResidualHbm::new(), HiddenHbm::<CONFIG>::new());
        for t in 0..tiles {
            let x = contramap::<Act<Wide>, { Transport::Tdma }, (), _>(device, (&input, t));
            let x: Residual<Wide> = Convert::<f32>::new().forward(device, &x);
            x_hbm = contramap::<ResidualHbm, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
            let x =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            spread =
                contramap::<HiddenHbm<CONFIG>, { Transport::Tdma }, (), _>(device, (spread, t, &x));
        }
        let mut ahead = stage_heads(device, &first);
        for l in 0..DEPTH {
            let this = layer(stack, l);
            let next = layer(stack, (l + 1) % DEPTH);
            // Where the launch holds what restoring this layer's weight of a kind reads.
            let entry = |kind: Kind| kind as usize * DEPTH + l;

            // # Query, key and value heads
            let (w_q, w_k, w_v) = ahead;
            let w_o: OutputWeight = stage(device, &this.self_attn.o_proj, 0);
            let (w_q, w_k, w_v) = (
                restore(device, &factors, entry(Kind::Query), w_q),
                restore(device, &factors, entry(Kind::Key), w_k),
                restore(device, &factors, entry(Kind::Value), w_v),
            );
            let (mut q_hbm, mut k_hbm, mut v_hbm) =
                (QRowsHbm::new(), KvRowsHbm::new(), KvRowsHbm::new());
            let mut query =
                contramap::<QueryRows<Wide>, { Transport::Tdma }, (), _>(device, (&spread, 0));
            for t in 0..last_rows {
                let query_trf = contramap::<QueryTrf<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &query,
                );
                query = contramap::<QueryRows<Wide>, { Transport::Tdma }, (), _>(
                    device,
                    (&spread, t + 1),
                );
                let (q, k, v) = {
                    let q = contract(
                        device,
                        Contract::<QProduct<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                        (&query_trf, &w_q),
                    );
                    let q = contramap::<QStore<Wide>, { Transport::Tdma }, (), _>(device, &q);
                    let k = contract(
                        device,
                        Contract::<KvStore<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                        (&query_trf, &w_k),
                    );
                    let v = contract(
                        device,
                        Contract::<KvStore<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                        (&query_trf, &w_v),
                    );
                    let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
                    let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                    (q, k, v)
                };
                q_hbm = contramap::<QRowsHbm, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
                k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
                v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));
            }
            let query_trf =
                contramap::<QueryTrf<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(device, &query);
            let (q, k, v) = {
                let q = contract(
                    device,
                    Contract::<QProduct<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                    (&query_trf, &w_q),
                );
                let q = contramap::<QStore<Wide>, { Transport::Tdma }, (), _>(device, &q);
                let k = contract(
                    device,
                    Contract::<KvStore<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                    (&query_trf, &w_k),
                );
                let v = contract(
                    device,
                    Contract::<KvStore<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                    (&query_trf, &w_v),
                );
                let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, last_rows));
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, last_rows));
                (q, k, v)
            };
            q_hbm =
                contramap::<QRowsHbm, { Transport::Tdma }, (), _>(device, (q_hbm, last_rows, &q));
            k_hbm =
                contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, last_rows, &k));
            v_hbm =
                contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, last_rows, &v));

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended =
                PagedAttn::default().forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));
            let attended = attended.relabel::<Chip, m![{ Symbol<Reach> }, QWidth]>();

            // # Output projection
            let gain = contramap::<NormGain<Wide>, { Transport::Tdma }, (), _>(
                device,
                &this.post_attention_layernorm.weight.tensor,
            );
            let mut pending = stage_gate_up(device, &this, 0);
            let w_o = restore(device, &factors, entry(Kind::Output), w_o);
            let mut middle = ResidualHbm::new();
            let mut rows =
                contramap::<OutputRows<Wide>, { Transport::Tdma }, (), _>(device, (&attended, 0));
            for t in 0..last_rows {
                let register = contramap::<OutputTrf<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
                let residual =
                    contramap::<Residual<Wide>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
                rows = contramap::<OutputRows<Wide>, { Transport::Tdma }, (), _>(
                    device,
                    (&attended, t + 1),
                );
                let o = {
                    let o = contract(
                        device,
                        Contract::<Projected<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                        (&register, &w_o),
                    );
                    contramap::<Act<Wide>, { Transport::Tdma }, (), _>(device, &o)
                };
                let m = {
                    let added = contramap::<AddedRows<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &o,
                    );
                    dense::add(device, &residual, &added)
                };
                middle =
                    contramap::<ResidualHbm, { Transport::Tdma }, (), _>(device, (middle, t, &m));
                let m = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                    device, &m, &gain,
                );
                spread = contramap::<HiddenHbm<CONFIG>, { Transport::Tdma }, (), _>(
                    device,
                    (spread, t, &m),
                );
            }
            let register =
                contramap::<OutputTrf<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let residual = contramap::<Residual<Wide>, { Transport::Tdma }, (), _>(
                device,
                (&x_hbm, last_rows),
            );
            let o = {
                let o = contract(
                    device,
                    Contract::<Projected<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                    (&register, &w_o),
                );
                contramap::<Act<Wide>, { Transport::Tdma }, (), _>(device, &o)
            };
            let m = {
                let added =
                    contramap::<AddedRows<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(device, &o);
                dense::add(device, &residual, &added)
            };
            middle = contramap::<ResidualHbm, { Transport::Tdma }, (), _>(
                device,
                (middle, last_rows, &m),
            );
            let m =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &m, &gain);
            spread = contramap::<HiddenHbm<CONFIG>, { Transport::Tdma }, (), _>(
                device,
                (spread, last_rows, &m),
            );

            // # Gated feed-forward
            let mut inter = InterHbm::<Wide, PaddedTiles>::new();
            #[unroll]
            for tile in 0..GATE_TILES - 1 {
                let following = stage_gate_up(device, &this, tile + 1);
                let (w_gate, w_up) = (
                    restore(device, &factors, entry(Kind::Gate), pending.0),
                    restore(device, &factors, entry(Kind::Up), pending.1),
                );
                {
                    let mut rows = contramap::<GateRows<Wide>, { Transport::Tdma }, (), _>(
                        device,
                        (&spread, 0),
                    );
                    for t in 0..last_rows {
                        let register =
                            contramap::<GateTrf<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(
                                device, &rows,
                            );
                        rows = contramap::<GateRows<Wide>, { Transport::Tdma }, (), _>(
                            device,
                            (&spread, t + 1),
                        );
                        let product = {
                            let gate = contract(
                                device,
                                Contract::<MlpOut<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                                (&register, &w_gate),
                            );
                            let up = contract(
                                device,
                                Contract::<MlpOut<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                                (&register, &w_up),
                            );
                            swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                        };
                        let place = inter
                            .view_mut()
                            .tile::<PaddedTiles, 1, InterRow<Wide, PaddedTiles>>(t)
                            .tile::<InterTiles, 1, InterPlace<Wide, PaddedTiles>>(tile);
                        contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                    }
                    let register = contramap::<GateTrf<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &rows,
                    );
                    let product = {
                        let gate = contract(
                            device,
                            Contract::<MlpOut<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                            (&register, &w_gate),
                        );
                        let up = contract(
                            device,
                            Contract::<MlpOut<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                            (&register, &w_up),
                        );
                        swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                    };
                    let place = inter
                        .view_mut()
                        .tile::<PaddedTiles, 1, InterRow<Wide, PaddedTiles>>(last_rows)
                        .tile::<InterTiles, 1, InterPlace<Wide, PaddedTiles>>(tile);
                    contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                }
                pending = following;
            }
            let lowering: DownWeight = stage(device, &this.mlp.down_proj, 0);
            let last = GATE_TILES - 1;
            let (w_gate, w_up) = (
                restore(device, &factors, entry(Kind::Gate), pending.0),
                restore(device, &factors, entry(Kind::Up), pending.1),
            );
            {
                let mut rows =
                    contramap::<GateRows<Wide>, { Transport::Tdma }, (), _>(device, (&spread, 0));
                for t in 0..last_rows {
                    let register = contramap::<GateTrf<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &rows,
                    );
                    rows = contramap::<GateRows<Wide>, { Transport::Tdma }, (), _>(
                        device,
                        (&spread, t + 1),
                    );
                    let product = {
                        let gate = contract(
                            device,
                            Contract::<MlpOut<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                            (&register, &w_gate),
                        );
                        let up = contract(
                            device,
                            Contract::<MlpOut<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                            (&register, &w_up),
                        );
                        swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                    };
                    let place = inter
                        .view_mut()
                        .tile::<PaddedTiles, 1, InterRow<Wide, PaddedTiles>>(t)
                        .tile::<InterTiles, 1, InterPlace<Wide, PaddedTiles>>(last);
                    contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                }
                let register = contramap::<GateTrf<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
                let product = {
                    let gate = contract(
                        device,
                        Contract::<MlpOut<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                        (&register, &w_gate),
                    );
                    let up = contract(
                        device,
                        Contract::<MlpOut<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                        (&register, &w_up),
                    );
                    swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                };
                let place = inter
                    .view_mut()
                    .tile::<PaddedTiles, 1, InterRow<Wide, PaddedTiles>>(last_rows)
                    .tile::<InterTiles, 1, InterPlace<Wide, PaddedTiles>>(last);
                contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
            }

            // # Down projection
            let mut down = DownOut::<Wide, WideTiles>::new();
            ahead = stage_heads(device, &next);
            let gain = contramap::<NormGain<Wide>, { Transport::Tdma }, (), _>(
                device,
                &next.input_layernorm.weight.tensor,
            );
            let weight = restore(device, &factors, entry(Kind::Down), lowering);
            let mut rows = contramap::<DownRows<Wide>, { Transport::Tdma }, (), _>(
                device,
                inter
                    .view()
                    .tile::<PaddedTiles, 1, InterRead<Wide, PaddedTiles>>(0),
            );
            let mut register =
                contramap::<DownTrf<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            rows = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                inter
                    .view()
                    .tile::<PaddedTiles, 1, InterRead<Wide, PaddedTiles>>(1),
            );
            let lowered = contract(
                device,
                Contract::<Lowered<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                (&register, &weight),
            );
            let place = down
                .view_mut()
                .tile::<WideTiles, 1, LoweredRow<Wide, WideTiles>>(0)
                .tile::<DownTiles, 1, LoweredPlace<Wide, WideTiles>>(0);
            contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
            register =
                contramap::<DownTrf<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            // The next layer's norm of a tile runs here too: its own loop would leave `Main`
            // idle.
            for t in 0..last_rows {
                rows = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    inter
                        .view()
                        .tile::<PaddedTiles, 1, InterRead<Wide, PaddedTiles>>(t + 2),
                );
                let lowered = contract(
                    device,
                    Contract::<Lowered<Wide>, { Transport::Direct(Tu::Main) }>::new(),
                    (&register, &weight),
                );
                let sum = {
                    let residual = contramap::<Residual<Wide>, { Transport::Tdma }, (), _>(
                        device,
                        (&middle, t),
                    );
                    let mut rows = Act::<Wide>::new();
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            down.view()
                                .tile::<WideTiles, 1, LoweredRead<Wide, WideTiles>>(t),
                            rows.view_mut(),
                        ),
                    );
                    let added = contramap::<AddedRows<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &rows,
                    );
                    dense::add(device, &residual, &added)
                };
                register = contramap::<DownTrf<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
                let normed = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                    device, &sum, &gain,
                );
                x_hbm =
                    contramap::<ResidualHbm, { Transport::Tdma }, (), _>(device, (x_hbm, t, &sum));
                spread = contramap::<HiddenHbm<CONFIG>, { Transport::Tdma }, (), _>(
                    device,
                    (spread, t, &normed),
                );
                let place = down
                    .view_mut()
                    .tile::<WideTiles, 1, LoweredRow<Wide, WideTiles>>(t + 1)
                    .tile::<DownTiles, 1, LoweredPlace<Wide, WideTiles>>(0);
                contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
            }
            let sum = {
                let residual = contramap::<Residual<Wide>, { Transport::Tdma }, (), _>(
                    device,
                    (&middle, last_rows),
                );
                let mut rows = Act::<Wide>::new();
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        down.view()
                            .tile::<WideTiles, 1, LoweredRead<Wide, WideTiles>>(last_rows),
                        rows.view_mut(),
                    ),
                );
                let added = contramap::<AddedRows<Wide>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
                dense::add(device, &residual, &added)
            };
            let normed = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                device, &sum, &gain,
            );
            x_hbm = contramap::<ResidualHbm, { Transport::Tdma }, (), _>(
                device,
                (x_hbm, last_rows, &sum),
            );
            spread = contramap::<HiddenHbm<CONFIG>, { Transport::Tdma }, (), _>(
                device,
                (spread, last_rows, &normed),
            );
        }

        // # The last layer's rows without their extra precision
        let mut output = input;
        for t in 0..tiles {
            let x = contramap::<Residual<Wide>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let x: Act<Wide> = Convert::<bf16>::new().forward(device, &x);
            output =
                contramap::<HiddenHbm<CONFIG>, { Transport::Tdma }, (), _>(device, (output, t, &x));
        }
        output
    }
}

#[inline]
fn layer(stack: &BlockScaled<(Depth<DEPTH>, Dram)>, index: usize) -> BlockScaled {
    let Ok(layer) = <BlockScaled as Transfer>::map::<(Depth<DEPTH>, Dram), Dram, _>(
        stack,
        &mut SliceLayer(index),
    );
    layer
}

/// The tensor scales of every projection of every layer.
#[inline]
fn land_factors(device: &mut Device, stack: &BlockScaled<(Depth<DEPTH>, Dram)>) -> Factors {
    const { assert!(Kinds::SIZE * DEPTH == Entry::SIZE) };
    type Held = DmTensor<f32, Chip, m![2], m![256], m![Kinds, { Symbol<Depth<DEPTH>> }, 1 # 8]>;
    let mut held: Held = DmTensor::new();
    let heads = &stack.self_attn.qkv.projection;
    let mut land =
        |kind: Kind, factors: &HbmTensor<f32, Chip, m![{ Symbol<Depth<DEPTH>> }, 1 # 8]>| {
            let place = held.view_mut().tile::<m![Kinds], 1, m![
                Kinds = 1 #{!} Kinds,
                { Symbol<Depth<DEPTH>> },
                1 # 8
            ]>(kind as usize);
            contramap::<_, { Transport::Tdma }, (), _>(device, (factors.view(), place));
        };
    land(Kind::Query, &heads.q_proj.extra.0);
    land(Kind::Key, &heads.k_proj.extra.0);
    land(Kind::Value, &heads.v_proj.extra.0);
    land(Kind::Output, &stack.self_attn.o_proj.extra.0);
    land(Kind::Gate, &stack.mlp.gate_proj.extra.0);
    land(Kind::Up, &stack.mlp.up_proj.extra.0);
    land(Kind::Down, &stack.mlp.down_proj.extra.0);
    held.relabel()
}

/// The weights of a layer's query, key and value projections.
#[inline]
fn stage_heads(device: &mut Device, layer: &BlockScaled) -> (QueryWeight, KeyWeight, KeyWeight) {
    let heads = &layer.self_attn.qkv.projection;
    (
        stage(device, &heads.q_proj, 0),
        stage(device, &heads.k_proj, 0),
        stage(device, &heads.v_proj, 0),
    )
}

/// Output tile `tile` of the gate's weights and of the up projection's.
#[inline]
fn stage_gate_up(
    device: &mut Device,
    layer: &BlockScaled,
    tile: usize,
) -> (GateWeight, GateWeight) {
    (
        stage(device, &layer.mlp.gate_proj, tile),
        stage(device, &layer.mlp.up_proj, tile),
    )
}

/// Eight rows by a weight tile as it is stored, times its tensor scale `factor`: the codes multiply as
/// they stream.
///
/// - A block's FP32 partial takes its scale, then the tensor's, and the row's blocks sum, so no
///   coefficient rounds; the output rounds once.
/// - The vector engine meets one partial a row and block where a restoration meets the block's 16
///   codes, so up to eight rows cost less than restoring the weight alone.
#[inline]
fn multiply<C: M, S: M, DstS: M, Lane: M, Group: M, Out: M + 'static, In: AxisName, Chunk>(
    device: &mut Device,
    rows: &TrfTensor<bf16, Chip, C, S, Lane, m![{ Group }, { Inputs<In, Chunk> }]>,
    weight: &Staged<
        C,
        S,
        m![{ Out }, { Inputs<In, Chunk> }],
        m![{ Out }, { Inputs<In, Chunk> } / 16],
    >,
    factor: DmTensorView<'_, f32, Chip, C, S, m![Entry = 1 # Entry, 1 # 8]>,
) -> DmTensor<bf16, Chip, C, DstS, m![{ Lane }, { Out }]>
where
    Chunk: M + Count + 'static,
{
    let factor = contramap::<
        DmTensor<f32, Chip, C, S, m![1 # 8]>,
        { Transport::Direct(Tu::Sub) },
        OfValue,
        _,
    >(&mut *device, factor);
    const {
        assert!(
            Lane::SIZE == LANES && Group::SIZE == 1 && Chunk::SIZE.is_multiple_of(2 * BLOCK),
            "a block contraction takes one group of eight rows and whole packets of codes"
        );
    }
    let mut output: DmTensor<bf16, Chip, C, DstS, m![{ Lane }, { Out }]> = DmTensor::new();
    let codes = (weight.codes.view()).relabel::<Chip, C, S, m![
        { Passes<Out, Chunk> },
        { Outs<Out, Chunk> },
        { Inputs<In, Chunk> }
    ]>();
    let scales = (weight.scales.view()).relabel::<Chip, C, S, m![
        { Passes<Out, Chunk> },
        { Outs<Out, Chunk> },
        { Inputs<In, Chunk> } / 16
    ]>();
    #[unroll]
    for pass in 0..<Passes<Out, Chunk> as M>::SIZE {
        let scales = scales.clone().tile::<Passes<Out, Chunk>, 1, m![
            { Passes<Out, Chunk> } = 1 # ({ Passes<Out, Chunk> }),
            { Scales<Out, In, Chunk> }
        ]>(pass);
        let scales = scales.relabel::<Chip, C, S, m![
            1 # ({ Passes<Out, Chunk> }),
            { Symbol<Flat<Scales<Out, In, Chunk>>> }
        ]>();
        let scales: VrfTensor<f32, Chip, C, S, Symbol<Flat<Scales<Out, In, Chunk>>>> =
            contramap::<
                VrfTensor<_, _, _, _, _>,
                { Transport::Direct(Tu::Sub) },
                Packets<
                    m![{ Symbol<Flat<Scales<Out, In, Chunk>>> } / 8],
                    m![{ Symbol<Flat<Scales<Out, In, Chunk>>> } % 8],
                >,
                _,
            >(device, scales);
        // SAFETY: inverse of the flattening above.
        let scales: VrfTensor<f32, Chip, C, S, Scales<Out, In, Chunk>> =
            unsafe { scales.reshape() };
        contract(
            &mut *device,
            Contract::<
                DmTensor<bf16, Chip, C, DstS, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<
                        bf16,
                        Packets<
                            m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16],
                            m![{ Inputs<In, Chunk> } % 16],
                            m![{ Inputs<In, Chunk> } % 16],
                            m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 32],
                            m![{ Inputs<In, Chunk> } % 32],
                        >,
                    >,
                    Packets<
                        m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16, { Group }],
                        m![{ Inputs<In, Chunk> } % 16],
                    >,
                    Packets<m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16, { Group }], m![1]>,
                    Packets<
                        m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16, { Group }],
                        Lane,
                        Turned<
                            m![{ Outs<Out, Chunk> } / 4, { Lane }],
                            m![{ Outs<Out, Chunk> } % 4],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain()
                    .narrow()
                    .mul(&scales)
                    .mul1(&factor)
                    .reduce::<
                        { ReduceOp::Sum },
                        In,
                        m![{ m![{ Outs<Out, Chunk> }, { Group }] }, { Lane } / 4],
                        m![{ Lane } % 4],
                    >()
                    .widen()
                    .reduce_slices::<{ ReduceOp::Sum }, _, Outs<Out, Chunk>>()
            }),
            (
                codes.clone().tile::<Passes<Out, Chunk>, 1, m![
                    { Passes<Out, Chunk> } = 1 # ({ Passes<Out, Chunk> }),
                    { Outs<Out, Chunk> },
                    { Inputs<In, Chunk> }
                ]>(pass),
                rows,
                output.view_mut().tile::<Passes<Out, Chunk>, 1, m![
                    { Lane },
                    { Passes<Out, Chunk> } = 1 #{!} ({ Passes<Out, Chunk> }),
                    { Outs<Out, Chunk> }
                ]>(pass),
            ),
        );
    }
    output
}

/// Weight tile `weight` in BF16, its tensor scale the `entry`-th of `factors`.
#[inline]
fn restore<C: M, S: M, E: M + 'static, B: M>(
    device: &mut Device,
    factors: &Factors,
    entry: usize,
    weight: Staged<C, S, E, B>,
) -> DmTensor<bf16, Chip, C, S, E> {
    let factor = contramap::<
        VrfTensor<f32, Chip, C, S, m![1 # 8]>,
        { Transport::Direct(Tu::Sub) },
        OfValue,
        _,
    >(&mut *device, factor::<C, S>(factors, entry));
    restore::restore(device, (weight.codes.view(), weight.scales.view()), &factor)
}

/// Queues weight tile `tile` of `weights`, whose slices `S` names as the contraction does.
#[inline]
fn stage<I, O, HC, HS, HE, HB, C, S, T, E, B>(
    device: &mut Device,
    weights: &Stored<I, O, HC, HS, T, HE, HB, Dram>,
    tile: usize,
) -> Staged<C, S, E, B>
where
    I: AxisName,
    O: AxisName,
    HC: M + 'static,
    HS: M + 'static,
    HE: M + 'static,
    HB: M + 'static,
    C: M,
    S: M,
    T: M + Count + 'static,
    E: M,
    B: M,
{
    let (codes, scales) = {
        let (codes, scales) = (weights.codes.view(), weights.scales.view());
        (
            codes.relabel::<Chip, m![{ C }, { S }, { T }, { E }]>(),
            scales.relabel::<Chip, m![{ C }, { S }, { T }, { B }]>(),
        )
    };
    Staged {
        codes: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            codes.tile::<T, 1, m![{ C }, { S }, { T } = 1 # ({ T }), { E }]>(tile),
        ),
        scales: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            scales.tile::<T, 1, m![{ C }, { S }, { T } = 1 # ({ T }), { B }]>(tile),
        ),
    }
}

/// The tensor scale `entry` in every slice of a projection.
#[inline]
fn factor<C: M, S: M>(
    factors: &Factors,
    entry: usize,
) -> DmTensorView<'_, f32, Chip, C, S, m![Entry = 1 # Entry, 1 # 8]> {
    let factors = factors.view().relabel::<Chip, C, S, m![Entry, 1 # 8]>();
    factors.tile::<m![Entry], 1, m![Entry = 1 # Entry, 1 # 8]>(entry)
}
