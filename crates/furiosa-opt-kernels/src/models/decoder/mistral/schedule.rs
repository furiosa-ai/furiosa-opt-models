//! Mistral's schedules: Mistral 7B in BF16, whose layer is Llama's, and the FP8 step of Mistral NeMo
//! on two chips, decode rows by tile and prompt chunks by fills of 256 rows.

use super::nemo::{
    AttnBlocks, AttnPages, AttnWindows, CachePool, Chips, DEPTH, DecodeItems, DecodeShape,
    DownBlocks, DownElem, DownOwner, DownSlices, EPSILON, ForCausalLM, HalfHidden, HalfRows, Input,
    Layers, LocalHidden, LocalIntermediate, LocalKvHeads, MaxRows, MlpBlocks, MlpCluster, MlpElem,
    MlpSlices, OBlocks, OCluster, OElem, OSlices, QkvBlocks, QkvCluster, QkvElem, QkvHeads,
    QkvSlices, RotRows, SCALE, ScaleScalar, SlotTable, Tokens, Wide,
};
use super::paged::{self, CONFIG, Dense, MistralForCausalLM};
use super::{Groups, Head, Hidden, Queries};
use crate::kernels::activation::elementwise::add::{add, add_carried};
use crate::kernels::activation::elementwise::{accumulate_sum, accumulate_tile};
use crate::kernels::activation::swiglu::swiglu;
use crate::kernels::attention::full::paged::causal::{
    land_positions, load_heads, resident, share_heads, streamed,
};
use crate::kernels::attention::full::paged::{causal, read_items_shape};
use crate::kernels::normalization::Spread;
use crate::kernels::normalization::moments::{inv_norm, square_sum};
use crate::kernels::quantization::{encode, encode_by_product, encode_chunks};
use crate::kernels::rotary::turn::{
    load_first_turns, load_turns, store_cluster, store_queries, turn,
};
use crate::models::decoder::{self, dense, launch};
use crate::modules::attention::items::PagedItems;
use crate::modules::collective;
use crate::modules::indexing::{Scatter, Store};
use crate::modules::language::Embedding;
use crate::primitives::contramap::{AllGather, Fill, Permute};
use crate::primitives::hardware::layout::Tile;
use crate::primitives::{Command, Contract, Contramap, Transport, contract, contramap};
use crate::tensor::cache::Layer;
use crate::tensor::live::Live;
use crate::tensor::memory::{Depth, Dram};
use crate::tensor::quantization::Quantization;
use crate::{Module, Scheduled};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

axes![
    Fills = 8,
    Narrow128 = 128,
    Narrow64 = 64,
    Narrow32 = 32,
    Narrow16 = 16,
    LocalQHeads = 16
];

/// One as BF16, whose sums beside the values are the softmax mass.
const ONE: bf16 = bf16::from_f32(1.0);

/// The other chip of two.
const PEER: &[usize] = &[1, 0];

/// One of the two places of an axis of chips or clusters, to read and to write.
type FromTwo<Two> = m![{ Two } = 1 # 2];
type IntoTwo<Two> = m![{ Two } = 1 #{!} 2];

/// Rows that one gather of the embedding, or one pass of the head, takes.
type Window = Tile<MaxRows, { Narrow64::SIZE }>;

/// A launch's rows, a chip's half of their features.
type HalfHiddenRows = HbmTensor<bf16, Chips, m![MaxRows, { Symbol<LocalHidden> }]>;

/// Mistral 7B's layers.
const LAYERS: usize = CONFIG.layers;

/// Mistral 7B in BF16.
impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, CONFIG>,
        decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; LAYERS]>>,
    )> for Scheduled<MistralForCausalLM<CONFIG, Dense<CONFIG>, LAYERS>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), tokens)): (
            &'i mut decoder::Input<'a, CONFIG>,
            decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; LAYERS]>>,
        ),
    ) {
        let decoder::ForCausalLM { model, lm_head } = &self.0;
        let (rows, selected) = launch::run_body::<CONFIG, _, LAYERS, { paged::EPSILON }>(
            device,
            (&model.body, &model.rotary_emb),
            (input, embedded, blocks),
            |device, stack, hidden, launch| {
                dense::forward::<CONFIG, Dense<CONFIG>, LAYERS, { paged::EPSILON }>(
                    device, stack, None, hidden, launch,
                )
            },
        );
        lm_head.read(device, &rows, selected, tokens);
    }
}

/// Mistral NeMo: a launch reads and writes a cache of every layer's blocks.
impl<'i, 'c> Module<(&'i Input, &'c mut AttnBlocks)> for Scheduled<ForCausalLM> {
    type Output = Tokens;

    const TOPOLOGY: Topology = Topology { chips: 2, pes: 8 };

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, cache): (&'i Input, &'c mut AttnBlocks),
    ) -> Tokens {
        let Self(model) = self;
        let live = Live::<(), MaxRows>::read(&input.live);
        let mut rows = HalfHiddenRows::new();
        for at in 0..live.count::<Window>() {
            let embedded = lookup(device, &model.embed_tokens, &input.tokens, at);
            let tile = Store.forward(device, &embedded);
            Store.forward(device, (&tile, (&mut rows, at)));
        }
        let stride = cache.tokens.len() / DEPTH;
        let cache = CachePool {
            blocks: cache,
            stride,
        };
        let causal = input.pages.rows.extent::<m![MaxRows]>();
        let hidden = run::<DEPTH>(
            device,
            WORK,
            live.rows(),
            causal,
            &model.layers,
            // SAFETY: a chip's half of the features under the name the layers give it.
            unsafe { rows.reshape() },
            &input.rotation.0,
            &input.rotation.1,
            cache,
            &input.slots,
            &input.items,
            &input.pages,
        );
        // SAFETY: the inverse of the relabel above.
        let hidden: HalfHiddenRows = unsafe { hidden.reshape() };
        let (count, selected) = &input.selected;
        let mut tokens = Tokens::new();
        for at in 0..Live::<(), MaxRows>::read(count).count::<Window>() {
            let half = lookup(device, &hidden, selected, at);
            let half = Store.forward(device, &half);
            let halves = collective::AllGather::<2>::default().forward(device, &half);
            // SAFETY: both chips hold the first half of every row, then the second one.
            let halves = unsafe {
                halves
                    .view()
                    .reshape::<Chips, m![Hidden / 2560, { Symbol<Window> }, Hidden % 2560]>()
            };
            // A row's features lie together before they spread, as their slices are padded.
            let mut whole: HbmTensor<bf16, Chips, m![{ Symbol<Window> }, Hidden]> =
                HbmTensor::new();
            contramap::<_, { Transport::Tdma }, (), _>(device, (halves, whole.view_mut()));
            let rows = contramap::<Spread<Hidden, Window, Chips>, { Transport::Tdma }, (), _>(
                device, &whole,
            );
            let rows = model.norm.forward(device, &rows);
            let head = model.lm_head.to_dm(device);
            let chosen = head.forward(device, &rows);
            let chosen = Store.forward(device, &chosen);
            // SAFETY: the destination's window supplies the outer offset of the window's rows.
            let chosen = unsafe {
                chosen
                    .view()
                    .reshape::<Chips, m![MaxRows % ({ Symbol<Window> })]>()
            };
            let window = tokens
                .view_mut()
                .tile::<m![MaxRows / ({ Symbol<Window> })], 1, m![
                    MaxRows / ({ Symbol<Window> }) = 1 #{!} (MaxRows / ({ Symbol<Window> })),
                    MaxRows % ({ Symbol<Window> })
                ]>(at);
            contramap::<_, { Transport::Tdma }, (), _>(device, (chosen, window));
        }
        tokens
    }
}

type HalfParts = m![Hidden % 2560 / 80];
type WideGainHbm = HbmTensor<bf16, Chips, HalfHidden>;

type QkvWeightDm = DmTensor<f8e4m3, Chips, QkvCluster, QkvSlices, QkvElem>;
type OWeightDm = DmTensor<f8e4m3, Chips, OCluster, OSlices, OElem>;
type MlpWeightDm = DmTensor<f8e4m3, Chips, MlpCluster, MlpSlices, MlpElem>;
type DownWeightDm = DmTensor<f8e4m3, Chips, DownOwner, DownSlices, DownElem>;

type TileSlice<T> = m![{ Symbol<T> } / 8 # 64];
type QkvRed<T> = m![{ QkvBlocks }, { TileSlice<T> }];
type ORed<T> = m![{ OBlocks }, { TileSlice<T> }];
type MlpRed<T> = m![{ MlpBlocks }, { TileSlice<T> }];
type DownRed<T> = m![{ DownBlocks }, { TileSlice<T> }];

type HiddenSpillTile<T> = HbmTensor<f8e4m3, Chips, m![Hidden / 80, T, Hidden % 80]>;
type QkvRepDm<T> = DmTensor<f8e4m3, Chips, QkvCluster, QkvSlices, m![T, Hidden % 80]>;

type QkvTrf<T> = TrfTensor<
    f8e4m3,
    Chips,
    QkvCluster,
    QkvSlices,
    m![T % 8],
    m![Hidden % 80 / 16, T / 8, Hidden % 16],
>;
type QkvScaleDm<T> = DmTensor<f32, Chips, QkvCluster, QkvRed<T>, m![QkvHeads % 3, Head]>;
type QkvScaleVrf<T> = VrfTensor<f32, Chips, QkvCluster, QkvRed<T>, m![QkvHeads % 3, Head]>;
type QkvProjDm<T> = DmTensor<bf16, Chips, QkvCluster, QkvRed<T>, m![T % 8, QkvHeads % 3, Head]>;

type QHbm<R> = HbmTensor<bf16, Chips, m![R, LocalQHeads, Head]>;
type KvHbm<R> = HbmTensor<bf16, Chips, m![R, { Symbol<LocalKvHeads> }, Head]>;

type OSpillTile<T> = HbmTensor<f8e4m3, Chips, m![Queries, Head / 64, T, Head % 64]>;
type ORepDm<T> = DmTensor<f8e4m3, Chips, OCluster, OSlices, m![T, Head % 64]>;

type OTrf<T> =
    TrfTensor<f8e4m3, Chips, OCluster, OSlices, m![T % 8], m![Head % 64 / 32, T / 8, Head % 32]>;
type OScaleDm<T> = DmTensor<f32, Chips, OCluster, ORed<T>, ScaleScalar>;
type OScaleVrf<T> = VrfTensor<f32, Chips, OCluster, ORed<T>, ScaleScalar>;
type OProjDm<T> = DmTensor<bf16, Chips, OCluster, ORed<T>, m![T % 8, Hidden % 320]>;
type OHbm<T> = HbmTensor<bf16, Chips, m![{ OCluster }, { OBlocks }, T / 8, T % 8, Hidden % 320]>;

type MlpRepDm<T> = DmTensor<f8e4m3, Chips, MlpCluster, MlpSlices, m![T, Hidden % 80]>;

type MlpTrf<T> = TrfTensor<
    f8e4m3,
    Chips,
    MlpCluster,
    MlpSlices,
    m![T % 8],
    m![Hidden % 80 / 16, T / 8, Hidden % 16],
>;
type MlpScaleDm<T> = DmTensor<f32, Chips, MlpCluster, MlpRed<T>, ScaleScalar>;
type MlpScaleVrf<T> = VrfTensor<f32, Chips, MlpCluster, MlpRed<T>, ScaleScalar>;

type MlpOutDm<T> =
    DmTensor<f32, Chips, MlpCluster, MlpRed<T>, m![T % 8, { Symbol<LocalIntermediate> } % 896]>;

type MlpProdDm<T> = DmTensor<
    f8e4m3,
    Chips,
    MlpCluster,
    MlpRed<T>,
    m![
        { Symbol<LocalIntermediate> } % 896 / 112,
        T % 8,
        { Symbol<LocalIntermediate> } % 112
    ],
>;

type MlpDownSpillTile<T> = HbmTensor<
    f8e4m3,
    Chips,
    m![
        { MlpCluster },
        { MlpBlocks },
        { Symbol<LocalIntermediate> } % 896 / 112,
        T / 8,
        T % 8,
        { Symbol<LocalIntermediate> } % 112
    ],
>;

type MlpDownSpillFull = HbmTensor<
    f8e4m3,
    Chips,
    m![
        Fills,
        { MlpCluster },
        { MlpBlocks },
        { Symbol<LocalIntermediate> } % 896 / 112,
        Wide / 8,
        Wide % 8,
        { Symbol<LocalIntermediate> } % 112
    ],
>;

type DownRepDm<T> =
    DmTensor<f8e4m3, Chips, DownOwner, DownSlices, m![T, { Symbol<LocalIntermediate> } % 112]>;

type DownTrf<T> = TrfTensor<
    f8e4m3,
    Chips,
    DownOwner,
    DownSlices,
    m![T % 8],
    m![{ Symbol<LocalIntermediate> } % 112 / 16, T / 8, { Symbol<LocalIntermediate> } % 16],
>;
type DownScaleDm<T> = DmTensor<f32, Chips, DownOwner, DownRed<T>, ScaleScalar>;
type DownScaleVrf<T> = VrfTensor<f32, Chips, DownOwner, DownRed<T>, ScaleScalar>;
type DownOutDm<T> = DmTensor<bf16, Chips, DownOwner, DownRed<T>, m![T % 8, Hidden % 640]>;
type DownOwnTile<T> = HbmTensor<bf16, Chips, m![{ DownBlocks }, T / 8, T % 8, Hidden % 640]>;

type DownPeerTile<T> =
    HbmTensor<bf16, Chips, m![{ DownOwner }, { DownBlocks }, T / 8, T % 8, Hidden % 640]>;

/// Hardware tile geometry for single-fill (`live <= 256`) paths; `Narrow16` keeps 2 row slices.
trait TileSpec: AxisName + 'static {
    type Cl: M + 'static;
    type RowSlices: M + 'static;
    type RowElem: M + 'static;
}

impl TileSpec for Narrow16 {
    type Cl = m![Narrow16 / 8];
    type RowSlices = m![Narrow16 % 8 / 4 # 8];
    type RowElem = m![Narrow16 % 4];
}

impl TileSpec for Narrow32 {
    type Cl = m![Narrow32 / 16];
    type RowSlices = m![Narrow32 % 16 / 4 # 8];
    type RowElem = m![Narrow32 % 4];
}

impl TileSpec for Narrow64 {
    type Cl = m![Narrow64 / 32];
    type RowSlices = m![Narrow64 % 32 / 4];
    type RowElem = m![Narrow64 % 4];
}

impl TileSpec for Narrow128 {
    type Cl = m![Narrow128 / 64];
    type RowSlices = m![Narrow128 % 64 / 8];
    type RowElem = m![Narrow128 % 8];
}

impl TileSpec for Wide {
    type Cl = m![Wide / 128];
    type RowSlices = m![Wide % 128 / 16];
    type RowElem = m![Wide % 16];
}

/// Every fill of a prompt chunk at once: a slice holds 16 rows of each.
impl TileSpec for MaxRows {
    type Cl = m![MaxRows % 256 / 128];
    type RowSlices = m![MaxRows % 128 / 16];
    type RowElem = m![MaxRows / 256, MaxRows % 16];
}

type NormDmT<D, T> = DmTensor<
    D,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![{ <T as TileSpec>::RowElem }, Hidden % 80],
>;

type NormVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![{ <T as TileSpec>::RowElem }, Hidden % 80],
>;

type RedDmT<T> = DmTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 1 # 32],
    m![{ <T as TileSpec>::RowElem }, 1 # 8],
>;

type BcastDmT<T> = DmTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 32],
    m![{ <T as TileSpec>::RowElem }, 1 # 8],
>;

type InvRmsVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![{ <T as TileSpec>::RowElem }, 1 # 8],
>;

type RedScaleDmT<T> = DmTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 1 # 32],
    ScaleScalar,
>;

type RedScaleVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 1 # 32],
    ScaleScalar,
>;

type GainDmT<T> = DmTensor<
    bf16,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![Hidden % 80],
>;

type GainVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![Hidden % 80],
>;

type AttnOutDmT<D, T> = DmTensor<
    D,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, LocalQHeads, Head / 64],
    m![{ <T as TileSpec>::RowElem }, Head % 64],
>;

type AttnInvDmT<T> = DmTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, LocalQHeads, Head / 64],
    ScaleScalar,
>;

type AttnInvVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, LocalQHeads, Head / 64],
    ScaleScalar,
>;

/// What a prompt chunk's step does besides its contractions, and where.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StepWork {
    /// Whether `Sub` activates the MLP product, not `Main`.
    sub_activation: bool,
    /// Whether the chunk's keys and values enter the cache, which every later step reads.
    cache_write: bool,
}

/// The work [`run`] is built with.
const WORK: StepWork = StepWork {
    sub_activation: false,
    cache_write: true,
};

/// Every fill's rows, or their codes, by the slices that normalize them.
type RowsAllDm<D, T> = DmTensor<
    D,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![Fills, { <T as TileSpec>::RowElem }, Hidden % 80],
>;

type AttendedAllHbm<T> =
    HbmTensor<bf16, Chips, m![Fills, { OCluster }, { OBlocks }, T / 8, T % 8, Hidden % 320]>;

/// A tensor of this chip in HBM, and the other chip's.
#[derive(DeviceSend)]
struct Halves<D: Scalar, E: M> {
    own: HbmTensor<D, Chips, E>,
    peer: HbmTensor<D, Chips, E>,
}

/// A coded tile in HBM: the half this chip normalized, and the other chip's.
type Coded = Halves<f8e4m3, m![{ HalfParts }, Wide, Hidden % 80]>;

/// The sums of one chip's half of the features: its own, and the other chip's.
type Sums = Halves<bf16, m![{ DownBlocks }, Wide / 8, Wide % 8, Hidden % 640]>;

/// Both chips' heads, by pair of fills.
type SharedSpill = causal::SharedSpill<Chips, MaxRows, LocalKvHeads, Groups, Head>;

/// The query, key and value rows of a launch.
struct HeadRows<R: AxisName> {
    query: QHbm<R>,
    key: KvHbm<R>,
    value: KvHbm<R>,
}

impl<R: AxisName> HeadRows<R> {
    fn new() -> Self {
        Self {
            query: HbmTensor::new(),
            key: HbmTensor::new(),
            value: HbmTensor::new(),
        }
    }
}

impl<R: AxisName> HeadRows<R> {
    /// Stores tile `at` of the turned queries and keys, and of the values as projected.
    fn store<T: AxisName>(
        mut self,
        device: &mut Device,
        work: StepWork,
        at: usize,
        (turned, plain): (&QkvProjDm<T>, &QkvProjDm<T>),
    ) -> Self {
        store_queries(device, turned, &mut self.query, at);
        if work.cache_write {
            store_cluster::<0, _, _, _, _, _, _, _, _, _>(device, turned, &mut self.key, at);
            store_cluster::<1, _, _, _, _, _, _, _, _, _>(device, plain, &mut self.value, at);
        }
        self
    }
}

// ---- causal attention of a prompt chunk ----

/// A chunk's attended rows as the output projection's codes: this chip's heads, or the other's.
type HeadSpill = causal::HeadSpill<Chips, MaxRows, LocalKvHeads, Groups, Head>;

/// What every span of a chunk's attention reads.
#[derive(Clone, Copy)]
struct Chunk<'a> {
    query: &'a HbmTensor<bf16, Chips, m![MaxRows, { Symbol<LocalKvHeads> }, Groups, Head]>,
    cache: Layer<&'a AttnBlocks>,
    pages: &'a AttnPages,
    /// Live rows of the chunk, and the cached rows before it.
    rows: usize,
    history: usize,
}

/// A chunk's attended rows as the output projection's codes.
///
/// `tail` holds the last pair of fills on its own, so that the output projection starts while
/// that pair is still on its way.
struct Attended {
    own: HeadSpill,
    all: SharedSpill,
    tail: SharedSpill,
}

impl Attended {
    fn new() -> Self {
        Self {
            own: HbmTensor::new(),
            all: HbmTensor::new(),
            tail: HbmTensor::new(),
        }
    }
}

type StreamedProduct = streamed::Product<Chips, LocalKvHeads, Groups, Head>;
type StreamedProducts = streamed::Products<Chips, MaxRows, LocalKvHeads, Groups, Head>;

/// What a chunk without history keeps in data memory between spans.
struct Streamed {
    queries: streamed::Queried<Chips, MaxRows, LocalKvHeads, Groups, Head>,
    keys: streamed::Key<Chips, LocalKvHeads, Head>,
    values: streamed::Values<Chips, LocalKvHeads, Head>,
    excess: streamed::Excess<Chips, LocalKvHeads>,
    peaks: streamed::Peaks<Chips, MaxRows, LocalKvHeads, Groups>,
    held: StreamedProducts,
}

impl Streamed {
    /// Adds the span in data memory to block `block`, then hands its products to `settle`.
    fn visit(
        &mut self,
        device: &mut Device,
        (span, block, limit): (usize, usize, usize),
        keep: bool,
        mut settle: impl FnMut(&mut Device, &StreamedProduct, &mut StreamedProducts),
    ) {
        use streamed::*;
        let scale = f32::from_bits(SCALE as u32);
        let hidden = hide_beyond::<Groups, _, _>(device, &self.excess, limit);
        let resident = register_queries(device, &self.queries, block);
        let raw = score(device, &self.keys, &resident);
        let peak = visible_peaks(device, scale, (&raw, &hidden));
        if span == 0 {
            let top = load_peaks(device, &peak);
            if keep {
                keep_peak(device, &peak, &mut self.peaks, block);
            }
            let weights = exponents(device, scale, &raw, &hidden, &top);
            let weights = register_weights(device, &weights);
            let product = weigh(device, &self.values, &weights);
            settle(device, &product, &mut self.held);
        } else {
            let before = held_peak(device, &self.peaks, block);
            let raised = raise_peak(device, &peak, &before);
            let top = load_peaks(device, &raised);
            let kept = decay_peak(device, &self.peaks, block, &top);
            if keep {
                keep_peak(device, &raised, &mut self.peaks, block);
            }
            let share = share_operand(device, &kept);
            let weights = exponents(device, scale, &raw, &hidden, &top);
            let weights = register_weights(device, &weights);
            let product = weigh(device, &self.values, &weights);
            let decayed = decay_product(device, &self.held, block, &share);
            let sum = add_products(device, &decayed, &product);
            settle(device, &sum, &mut self.held);
        }
    }
}

type SpanKeys = resident::Key<Chips, LocalKvHeads, Head>;
type SpanValues = resident::Value<Chips, LocalKvHeads, Head>;
type BlockQueries = resident::Query<Chips, LocalKvHeads, Groups, Head>;
type SpanTags = resident::Tags<Chips, LocalKvHeads>;

/// The running state of every query block between spans of 2048 keys.
struct Running {
    peaks: resident::Bases<Chips, MaxRows, LocalKvHeads, Groups>,
    products: resident::Products<Chips, MaxRows, LocalKvHeads, Groups, Head>,
}

/// One query block over one resident span.
struct Visit {
    span: usize,
    block: usize,
    history: usize,
    /// Whether this is the block's last span.
    ends: bool,
}

impl Visit {
    fn run(
        self,
        device: &mut Device,
        operands: SpanOperands<'_>,
        pages: &AttnPages,
        running: &mut Running,
        mut settle: impl FnMut(&mut Device, &SpanProduct, &mut SpanProducts),
    ) {
        use resident::*;
        let Self {
            span,
            block,
            history,
            ends,
        } = self;
        let start = history + block * resident::Queries::SIZE;
        let keys = span * resident::Keys::SIZE;
        // Whether every key of the span is before the block's first row.
        let whole = keys + resident::Keys::SIZE <= start;
        if span == 0 {
            if whole {
                let product = attend_sampled(device, operands, (block, ends), running);
                settle(device, &product, &mut running.products);
            } else {
                let limits = Limits::land(device, pages, (keys, start));
                let product = attend_first(device, operands, &limits, (block, ends), running);
                settle(device, &product, &mut running.products);
            }
        } else {
            if whole {
                let product = attend_whole(device, operands, block, running);
                let before = held_product(device, &running.products, block);
                let sum = add_products(device, &before, &product);
                settle(device, &sum, &mut running.products);
            } else {
                let limits = Limits::land(device, pages, (keys, start));
                let product = attend_later(device, operands, &limits, block, running);
                let before = held_product(device, &running.products, block);
                let sum = add_products(device, &before, &product);
                settle(device, &sum, &mut running.products);
            }
        }
    }
}

type SpanProducts = resident::Products<Chips, MaxRows, LocalKvHeads, Groups, Head>;

/// The positions of a span's keys and a block's rows, from the smaller of their starts.
struct Limits {
    keys: resident::KeyPos<Chips, LocalKvHeads>,
    rows: resident::RowPos<Chips, LocalKvHeads>,
    /// Whether each starts one after the even position it was loaded from.
    odd: (bool, bool),
}

impl Limits {
    #[inline]
    fn land(device: &mut Device, pages: &AttnPages, (keys, rows): (usize, usize)) -> Self {
        let base = keys.min(rows);
        let (keys, rows) = (keys - base, rows - base);
        Self {
            keys: land_positions::<resident::Keys, _, _, _, _, _>(
                device,
                &pages.positions,
                keys - keys % 2,
            ),
            rows: land_positions::<resident::Queries, _, _, _, _, _>(
                device,
                &pages.positions,
                rows - rows % 2,
            ),
            odd: (keys % 2 == 1, rows % 2 == 1),
        }
    }

    /// Tags the keys after each row.
    #[inline]
    fn tag(
        &self,
        device: &mut Device,
        zeros: &resident::ExcessI32<Chips, LocalKvHeads>,
    ) -> SpanTags {
        use resident::*;
        let (mut keys, mut rows) = (DmTensor::new(), DmTensor::new());
        if self.odd.0 {
            shift_positions::<1, _, _, _, _>(device, &self.keys, &mut keys);
        } else {
            shift_positions::<0, _, _, _, _>(device, &self.keys, &mut keys);
        }
        let keys = position_operand(device, &keys);
        if self.odd.1 {
            shift_positions::<1, _, _, _, _>(device, &self.rows, &mut rows);
        } else {
            shift_positions::<0, _, _, _, _>(device, &self.rows, &mut rows);
        }
        let bound = bound_rows(device, &rows);
        let grid = key_grid(device, zeros, &keys);
        let excess = past_bound(device, &grid, &bound);
        hidden_tags(device, &excess)
    }
}

type SpanOperands<'a> = (&'a SpanKeys, &'a SpanValues, &'a [BlockQueries; 2]);
type SpanProduct = resident::Output<Chips, LocalKvHeads, Groups, Head>;

/// Moves tensors by `Tdma` into the layout the caller names or infers.
fn dma<Dst, Args>(device: &mut Device, args: Args) -> Dst
where
    Contramap<Dst, { Transport::Tdma }>: Command<Args, Output = Dst>,
{
    contramap::<Dst, { Transport::Tdma }, (), _>(device, args)
}

/// Writes every chip's part of a tensor to all chips.
fn gather<Dst, Args>(device: &mut Device, args: Args) -> Dst
where
    Contramap<Dst, { Transport::Tdma }, AllGather>: Command<Args, Output = Dst>,
{
    contramap::<Dst, { Transport::Tdma }, AllGather, _>(device, args)
}

/// Fill `f` of the rows of every fill.
fn fill_of<D: MaterializableScalar, C: M, S: M, E: M>(
    rows: &DmTensor<D, Chips, C, S, m![Fills, { E }]>,
    f: usize,
) -> DmTensorView<'_, D, Chips, C, S, m![Fills = 1 # Fills, { E }]> {
    rows.view()
        .tile::<m![Fills], 1, m![Fills = 1 # Fills, { E }]>(f)
}

/// As [`fill_of`], to write.
fn fill_mut<D: MaterializableScalar, C: M, S: M, E: M>(
    rows: &mut DmTensor<D, Chips, C, S, m![Fills, { E }]>,
    f: usize,
) -> DmTensorViewMut<'_, D, Chips, C, S, m![Fills = 1 #{!} Fills, { E }]> {
    rows.view_mut()
        .tile::<m![Fills], 1, m![Fills = 1 #{!} Fills, { E }]>(f)
}

/// Fills a register file from DM on `Sub`.
fn register<Dst, Args>(device: &mut Device, args: Args) -> Dst
where
    Contramap<Dst, { Transport::Direct(Tu::Sub) }>: Command<Args, Output = Dst>,
{
    contramap::<Dst, { Transport::Direct(Tu::Sub) }, (), _>(device, args)
}

fn local_sq_tile<T: TileSpec>(device: &mut Device, res: &NormDmT<bf16, T>) -> RedDmT<T> {
    square_sum::<Hidden, _, _, _, _, _, _>(device, res)
}

fn rms_norm_encode<T: TileSpec>(
    device: &mut Device,
    res: &NormDmT<bf16, T>,
    gain_hbm: &WideGainHbm,
    inv_hbm: &HbmTensor<f32, Chips, ScaleScalar>,
) -> NormDmT<f8e4m3, T> {
    let gain_dm = dma::<GainDmT<T>, _>(device, gain_hbm);
    let inv_dm = dma::<RedScaleDmT<T>, _>(device, inv_hbm);
    let local_sq = local_sq_tile::<T>(device, res);
    let peer_sq = contramap::<RedDmT<T>, { Transport::Tdma }, Permute<PEER>, _>(device, &local_sq);
    let inv_vrf = register::<RedScaleVrfT<T>, _>(device, &inv_dm);
    let total_sq = add::<{ Tu::Main }, _, _, _, _, _>(device, local_sq.view(), peer_sq.view());
    let inv_bcast: BcastDmT<T> = inv_norm::<{ Hidden::SIZE }, _, _, _, _, _, _>(
        device,
        &total_sq,
        &inv_vrf,
        f32::from_bits(EPSILON as u32),
    );
    let gain_vrf = register::<GainVrfT<T>, _>(device, &gain_dm);
    let inv_rms_vrf = register::<InvRmsVrfT<T>, _>(device, &inv_bcast);
    encode_by_product(device, res, &inv_rms_vrf, &gain_vrf)
}

#[allow(clippy::too_many_arguments)]
fn run_tile_layer<'c, T: TileSpec, const L: usize>(
    device: &mut Device,
    rows: usize,
    causal_rows: usize,
    history: usize,
    l: usize,
    stack: &Layers<(Depth<L>, Dram)>,
    res: NormDmT<bf16, T>,
    coded: NormDmT<f8e4m3, T>,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: CachePool<'c>,
    slots: &SlotTable,
    items: &DecodeItems,
    shape: &DecodeShape,
    pages: &AttnPages,
) -> (NormDmT<bf16, T>, NormDmT<f8e4m3, T>, CachePool<'c>)
where
    T::RowElem: crate::kernels::rotary::RowAxis,
{
    let qkv_w_hbm = Depth::layer(&stack.qkv_codes, l);
    let qkv_sc_hbm = Depth::layer(&stack.qkv_scale, l);
    let qkv_spill = gather::<HiddenSpillTile<T>, _>(device, &coded);
    let qkv_sc_dm = dma::<QkvScaleDm<T>, _>(device, &qkv_sc_hbm);
    let qkv_w = dma::<QkvWeightDm, _>(device, &qkv_w_hbm);
    let qkv_rep = dma::<QkvRepDm<T>, _>(device, &qkv_spill);
    let qkv_sc = register::<QkvScaleVrf<T>, _>(device, &qkv_sc_dm);
    let qkv_trf = register::<QkvTrf<T>, _>(device, &qkv_rep);
    let qkv_dm = contract(
        device,
        Contract::<QkvProjDm<T>, { Transport::Direct(Tu::Main) }>::new(),
        (&qkv_trf, &qkv_w, &qkv_sc),
    );
    let low = load_first_turns::<T, QkvCluster, QkvRed<T>, _, _, _>(device, rot_low);
    let high = load_first_turns::<T, QkvCluster, QkvRed<T>, _, _, _>(device, rot_high);
    let o_sc_dm = dma::<OScaleDm<T>, _>(device, &Depth::layer(&stack.o_scale, l));
    let o_w = dma::<OWeightDm, _>(device, &Depth::layer(&stack.o_codes, l));
    let turned = turn(device, &qkv_dm, (&low, &high), 0);
    let heads = HeadRows::<MaxRows>::new().store::<T>(device, WORK, 0, (&turned, &qkv_dm));
    let cache = Scatter.forward(
        device,
        (cache, slots, (&heads.key, &heads.value), (l, 0..rows)),
    );

    let o_rep = if causal_rows == 0 {
        let out = PagedItems::<LocalKvHeads, Groups, Head, SCALE>::default().forward(
            device,
            (&first_fill(&heads.query), &cache, (items, shape), l),
        );
        let attn_dm = dma::<AttnOutDmT<bf16, T>, _>(device, (&out, 0usize));
        let o_inv_dm = dma::<AttnInvDmT<T>, _>(device, &Depth::layer(&stack.o_inv, l));
        let o_inv_vrf = register::<AttnInvVrfT<T>, _>(device, &o_inv_dm);
        let attn_fp8 = encode::<{ Tu::Main }, { Quantization::Fp8Tensor }, _, _, _, _, _, _>(
            device, &attn_dm, &o_inv_vrf,
        );
        let o_spill = gather::<OSpillTile<T>, _>(device, &attn_fp8);
        dma::<ORepDm<T>, _>(device, &o_spill)
    } else {
        let chunk = Chunk {
            query: &by_head(&heads.query),
            cache: Layer {
                blocks: &*cache.blocks,
                entry: l * cache.stride,
            },
            pages,
            rows: causal_rows,
            history,
        };
        let inv = Depth::layer(&stack.o_inv, l);
        let attended = if history == 0 {
            attend_streamed::<{ Wide::SIZE }, _>(device, chunk, &inv, |_| ()).0
        } else {
            attend_resident::<{ Wide::SIZE }>(device, chunk, &inv)
        };
        load_heads::<Queries, T, OCluster, OSlices, _, _, _, _, _>(device, &attended.tail, 0)
    };
    let o_sc = register::<OScaleVrf<T>, _>(device, &o_sc_dm);
    let o_trf = register::<OTrf<T>, _>(device, &o_rep);
    let o_dm = contract(
        device,
        Contract::<OProjDm<T>, { Transport::Direct(Tu::Main) }>::new(),
        (&o_trf, &o_w, &o_sc),
    );
    let o_hbm = dma::<OHbm<T>, _>(device, &o_dm);
    let o_res_dm = dma::<NormDmT<bf16, T>, _>(device, &o_hbm);
    let res1 = add::<{ Tu::Main }, _, _, _, _, _>(device, res.view(), o_res_dm.view());
    let post_w = Depth::layer(&stack.post_norm, l);
    let mlp_inv = Depth::layer(&stack.mlp_inv, l);
    let mlp_coded = rms_norm_encode::<T>(device, &res1, &post_w, &mlp_inv);

    let gate_sc_hbm = Depth::layer(&stack.gate_scale, l);
    let up_sc_hbm = Depth::layer(&stack.up_scale, l);
    let down_inv_hbm = Depth::layer(&stack.down_inv, l);
    let down_sc_hbm = Depth::layer(&stack.down_scale, l);
    let gate_hbm = Depth::layer(&stack.gate_codes, l);
    let up_hbm = Depth::layer(&stack.up_codes, l);
    let down_hbm = Depth::layer(&stack.down_codes, l);

    let mlp_spill = gather::<HiddenSpillTile<T>, _>(device, &mlp_coded);
    let gate_sc_dm = dma::<MlpScaleDm<T>, _>(device, &gate_sc_hbm);
    let up_sc_dm = dma::<MlpScaleDm<T>, _>(device, &up_sc_hbm);
    let down_inv_dm = dma::<MlpScaleDm<T>, _>(device, &down_inv_hbm);
    let gate_w = dma::<MlpWeightDm, _>(device, &gate_hbm);
    let mlp_rep = dma::<MlpRepDm<T>, _>(device, &mlp_spill);
    let gate_sc = register::<MlpScaleVrf<T>, _>(device, &gate_sc_dm);
    let mlp_trf = register::<MlpTrf<T>, _>(device, &mlp_rep);

    let g = contract(
        device,
        Contract::<MlpOutDm<T>, { Transport::Direct(Tu::Main) }>::new(),
        (&mlp_trf, &gate_w, &gate_sc),
    );
    let up_w = dma::<MlpWeightDm, _>(device, &up_hbm);
    let up_sc = register::<MlpScaleVrf<T>, _>(device, &up_sc_dm);
    let down_sc_dm = dma::<DownScaleDm<T>, _>(device, &down_sc_hbm);
    let u = contract(
        device,
        Contract::<MlpOutDm<T>, { Transport::Direct(Tu::Main) }>::new(),
        (&mlp_trf, &up_w, &up_sc),
    );
    let down_w = dma::<DownWeightDm, _>(device, &down_hbm);
    let sw = swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &g, &u);
    let down_inv_vrf = register::<MlpScaleVrf<T>, _>(device, &down_inv_dm);
    let q: MlpProdDm<T> =
        encode_chunks::<{ Tu::Main }, _, _, _, _, _, _, _, _>(device, &sw, &down_inv_vrf);
    let down_spill = dma::<MlpDownSpillTile<T>, _>(device, &q);

    let down_rep = dma::<DownRepDm<T>, _>(device, &down_spill);
    let down_sc = register::<DownScaleVrf<T>, _>(device, &down_sc_dm);
    let down_trf = register::<DownTrf<T>, _>(device, &down_rep);
    let d = contract(
        device,
        Contract::<DownOutDm<T>, { Transport::Direct(Tu::Main) }>::new(),
        (&down_trf, &down_w, &down_sc),
    );
    let down_own = keep_half::<T>(device, &d);
    let down_peer = send_half::<T>(device, &d);

    let s0 = dma::<NormDmT<bf16, T>, _>(device, &down_own);
    let s1 = land_half::<T>(device, &down_peer);
    let prev_vrf = register::<NormVrfT<T>, _>(device, &res1);
    let res2 = add_carried(device, &s0, &s1, &prev_vrf);

    let (res2, next_coded) = if l + 1 < L {
        let r = res2;

        let nw = Depth::layer(&stack.input_norm, l + 1);
        let ninv = Depth::layer(&stack.qkv_inv, l + 1);
        let nc = rms_norm_encode::<T>(device, &r, &nw, &ninv);
        (r, nc)
    } else {
        let r = res2;
        (r, NormDmT::<f8e4m3, T>::new())
    };
    (res2, next_coded, cache)
}

#[allow(clippy::too_many_arguments)]
fn run_tile<'c, T: TileSpec, const L: usize>(
    device: &mut Device,
    rows: usize,
    causal_rows: usize,
    stack: &Layers<(Depth<L>, Dram)>,
    input: HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: CachePool<'c>,
    slots: &SlotTable,
    items: &DecodeItems,
    shape: &DecodeShape,
    pages: &AttnPages,
) -> (HalfRows, CachePool<'c>)
where
    T::RowElem: crate::kernels::rotary::RowAxis,
{
    let history = pages
        .history
        .extent::<m![{ Symbol<causal::Reach<AttnWindows>> }]>();
    let res0 = dma::<NormDmT<bf16, T>, _>(device, (&input, 0usize));
    let norm0 = Depth::layer(&stack.input_norm, 0);
    let inv0 = Depth::layer(&stack.qkv_inv, 0);
    let coded0 = rms_norm_encode::<T>(device, &res0, &norm0, &inv0);

    let (res_final, _, cache) = {
        let mut res = res0;
        let mut coded = coded0;
        let mut c = cache;
        for l in 0..L {
            (res, coded, c) = run_tile_layer::<T, L>(
                device,
                rows,
                causal_rows,
                history,
                l,
                stack,
                res,
                coded,
                rot_low,
                rot_high,
                c,
                slots,
                items,
                shape,
                pages,
            );
        }
        (res, coded, c)
    };

    let out_init = HalfRows::new();
    let out = dma::<HalfRows, _>(device, (out_init, 0usize, &res_final));
    let _ = input;
    (out, cache)
}

/// Normalizes and encodes every fill of the running residual in one pass.
fn encode_all<T: TileSpec>(
    device: &mut Device,
    all: RowsAllDm<bf16, Wide>,
    gain: &WideGainHbm,
    inv: &HbmTensor<f32, Chips, ScaleScalar>,
) -> (RowsAllDm<bf16, Wide>, RowsAllDm<f8e4m3, Wide>) {
    // SAFETY: fill `f`'s row `r` is row `256 * f + r`, at the same place in both layouts.
    let rows: NormDmT<bf16, T> = unsafe { all.reshape() };
    let coded = rms_norm_encode::<T>(device, &rows, gain, inv);
    // SAFETY: inverse of the naming above.
    (unsafe { rows.reshape() }, unsafe { coded.reshape() })
}

/// A launch's queries by the key-value head they read.
fn by_head(
    rows: &QHbm<MaxRows>,
) -> HbmTensor<bf16, Chips, m![MaxRows, { Symbol<LocalKvHeads> }, Groups, Head]> {
    // SAFETY: a key-value head's groups are consecutive query heads, which the caller only reads.
    unsafe {
        rows.view()
            .reshape::<Chips, m![MaxRows, { Symbol<LocalKvHeads> }, Groups, Head]>()
            .alias()
    }
}

/// The first 256 rows of a launch's queries.
fn first_fill(rows: &QHbm<MaxRows>) -> QHbm<Wide> {
    // SAFETY: a fill is 256 consecutive rows, which the caller only reads.
    unsafe {
        rows.view()
            .reshape::<Chips, m![Fills, Wide, LocalQHeads, Head]>()
            .tile::<m![Fills], 1, m![Fills = 1 # Fills, Wide, LocalQHeads, Head]>(0)
            .alias()
    }
}

/// Stores the half of the sums each chip keeps: chip `c` keeps cluster `c`.
fn keep_half<T: TileSpec>(device: &mut Device, sums: &DownOutDm<T>) -> DownOwnTile<T> {
    let mut own = HbmTensor::new();
    // A call for each chip: the device compiler refuses these chip tiles in an unrolled loop.
    let mut copy = |chip: usize| {
        let from = sums
            .view()
            .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
            .cluster_tile::<DownOwner, 1, FromTwo<DownOwner>>(chip);
        let into = own.view_mut().chip_tile::<Chips, 1, IntoTwo<Chips>>(chip);
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, (from, into));
    };
    copy(0);
    copy(1);
    own
}

/// Stores the half each chip gives away on both chips, in the slot of its sender.
fn send_half<T: TileSpec>(device: &mut Device, sums: &DownOutDm<T>) -> DownPeerTile<T> {
    let mut sent: DmTensor<bf16, Chips, m![1 # 2], DownRed<T>, m![T % 8, Hidden % 640]> =
        DmTensor::new();
    let mut copy = |chip: usize| {
        let from = sums
            .view()
            .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
            .cluster_tile::<DownOwner, 1, FromTwo<DownOwner>>(1 - chip);
        let into = sent.view_mut().chip_tile::<Chips, 1, IntoTwo<Chips>>(chip);
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, (from, into));
    };
    copy(0);
    copy(1);
    let mut slots = DownPeerTile::<T>::new();
    // SAFETY: each sender writes only its own slot, on both chips.
    let every = unsafe {
        slots
            .view_mut()
            .reshape::<Broadcast<2>, m![{ Chips }, { DownBlocks }, T / 8, T % 8, Hidden % 640]>()
    };
    contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, (sent.view(), every));
    slots
}

/// Loads the half each chip's peer sent.
fn land_half<T: TileSpec>(device: &mut Device, slots: &DownPeerTile<T>) -> NormDmT<bf16, T> {
    let mut landed = NormDmT::<bf16, T>::new();
    let mut copy = |chip: usize| {
        let from = slots
            .view()
            .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
            .tile::<DownOwner, 1, m![
                { DownOwner } = 1 # 2,
                { DownBlocks },
                T / 8,
                T % 8,
                Hidden % 640
            ]>(1 - chip);
        let into = landed
            .view_mut()
            .chip_tile::<Chips, 1, IntoTwo<Chips>>(chip);
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, (from, into));
    };
    copy(0);
    copy(1);
    landed
}

/// Loads a chip's part of the sums as fill `f` of `rows`.
fn land(device: &mut Device, sums: &DownOwnTile<Wide>, rows: &mut RowsAllDm<bf16, Wide>, f: usize) {
    contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
        device,
        (sums.view(), fill_mut(rows, f)),
    );
}

#[inline]
fn send_coded(device: &mut Device, coded: &RowsAllDm<f8e4m3, Wide>, fill: usize) -> Coded {
    let mut own = HbmTensor::new();
    contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(
        device,
        (fill_of(coded, fill), own.view_mut()),
    );
    let peer = contramap::<HbmTensor<_, _, _>, { Transport::Pdma }, Permute<PEER>, _>(device, &own);
    Coded { own, peer }
}

fn land_hidden<C: M, B: M>(
    device: &mut Device,
    x: &Coded,
) -> DmTensor<f8e4m3, Chips, C, m![{ B }, Hidden / 80], m![Wide, Hidden % 80]> {
    let mut out: DmTensor<
        f8e4m3,
        Chips,
        C,
        m![{ B }, Hidden / 2560, { HalfParts }],
        m![Wide, Hidden % 80],
    > = DmTensor::new();
    #[unroll]
    for chip in 0..2 {
        #[unroll]
        for other in 0..2 {
            let half = if other == 0 { &x.own } else { &x.peer };
            let from = half.view().chip_tile::<Chips, 1, FromTwo<Chips>>(chip);
            let into = out
                .view_mut()
                .chip_tile::<Chips, 1, IntoTwo<Chips>>(chip)
                .slice_tile::<m![Hidden / 2560], 1, m![
                    { B },
                    Hidden / 2560 = 1 #{!} 2,
                    { HalfParts }
                ]>((chip + other) % 2);
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, (from, into));
        }
    }
    // SAFETY: `Hidden / 80` is the chip's half, then the part within it.
    unsafe { out.reshape() }
}

#[inline]
fn send_sums(device: &mut Device, y: &DownOutDm<Wide>) -> Sums {
    let (mut own, mut away) = (HbmTensor::new(), HbmTensor::new());
    #[unroll]
    for chip in 0..2 {
        #[unroll]
        for kept in 0..2 {
            let to = if kept == 0 { &mut away } else { &mut own };
            let from = y
                .view()
                .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
                .cluster_tile::<DownOwner, 1, FromTwo<DownOwner>>((chip + kept + 1) % 2);
            let into = to.view_mut().chip_tile::<Chips, 1, IntoTwo<Chips>>(chip);
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, (from, into));
        }
    }
    let peer =
        contramap::<HbmTensor<_, _, _>, { Transport::Pdma }, Permute<PEER>, _>(device, &away);
    Sums { own, peer }
}

/// Attends a chunk without history: spans of 512 keys stream past blocks of 512 rows.
///
/// Span `s` ends block `s`, whose diagonal it holds, and adds to every later block.
fn attend_streamed<const ROWS: usize, Beside>(
    device: &mut Device,
    chunk: Chunk<'_>,
    inv: &HbmTensor<f32, Chips, ScaleScalar>,
    beside: impl FnOnce(&mut Device) -> Beside,
) -> (Attended, Beside) {
    use streamed::*;
    type Kv = LocalKvHeads;
    const WIDTH: usize = streamed::Keys::<LocalKvHeads>::SIZE;
    const LAST: i32 = WIDTH as i32 - 1;
    const LAST_ODD: i32 = WIDTH as i32 - 2;
    let Chunk {
        query,
        cache,
        pages,
        rows,
        ..
    } = chunk;
    let blocks = rows.div_ceil(WIDTH).min(const { ROWS.div_ceil(WIDTH) });
    let partial = rows % WIDTH;
    let mut out = Attended::new();

    let mut state = Streamed {
        queries: DmTensor::new(),
        keys: DmTensor::new(),
        excess: DmTensor::new(),
        peaks: DmTensor::new(),
        held: DmTensor::new(),
        values: contramap::<streamed::Values<Chips, Kv, Head>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            Fill::<{ ONE.to_bits() as u32 }>,
        ),
    };
    let inv = dma::<DmTensor<f32, Chips, Cluster<Kv>, Slices<Kv>, ScaleScalar>, _>(device, inv);
    let spaced: Spaced<Chips, Kv> =
        land_positions::<streamed::Keys<Kv>, _, _, _, _, _>(device, &pages.positions, 0);
    let placed: Placed<Chips, Kv> =
        land_positions::<streamed::Queries<Kv>, _, _, _, _, _>(device, &pages.positions, 0);
    let mut landed = land_span(device, (&pages.blocks, cache), 0);
    land_queries(device, query, &mut state.queries, 0);
    let beside = beside(device);
    let mut positions = Positions::<Chips, Kv>::new();
    spread_positions(device, &spaced, &mut positions);
    limit_none(device, &positions, &mut state.excess);
    let bound = bound_rows::<0, _, _>(device, &placed);
    limit_at(device, &positions, &bound, &mut state.excess, DIAGONAL);

    let finish =
        |device: &mut Device, product: &StreamedProduct, own: &mut HeadSpill, block: usize| {
            let mass = mass(device, product);
            let inv = register::<VrfTensor<f32, Chips, Cluster<Kv>, Slices<Kv>, ScaleScalar>, _>(
                device, &inv,
            );
            let coded = normalize_coded(device, product, &mass, &inv);
            let rows = regroup_rows(device, &coded);
            store_rows(device, &rows, own, block);
        };
    for span in 0..(blocks - 1).min(const { ROWS.div_ceil(WIDTH) - 1 }) {
        decode_keys(device, &landed, &mut state.keys);
        decode_values(device, &landed, &mut state.values);
        state.visit(
            device,
            (span, span, DIAGONAL),
            false,
            |device, product, _| {
                finish(device, product, &mut out.own, span);
            },
        );
        share_heads(device, &out.own, &mut out.all, span);
        for at in 0..(blocks - 1 - span).min(const { ROWS.div_ceil(WIDTH) - 1 }) {
            let block = span + 1 + at;
            if span == 0 {
                land_queries(device, query, &mut state.queries, block);
            }
            state.visit(
                device,
                (span, block, NONE),
                true,
                |device, product, held| {
                    keep_product(device, product, held, block);
                },
            );
        }
        // A load by index holds the command stream until `beside` has landed, so it comes last.
        landed = land_span(device, (&pages.blocks, cache), span + 1);
    }
    let last = blocks - 1;
    decode_keys(device, &landed, &mut state.keys);
    if partial == 0 {
        decode_values(device, &landed, &mut state.values);
    } else {
        // Keys after the last live row hold whatever the cache held.
        let at = WIDTH - partial;
        let odd = at % 2;
        let shifted: Spaced<Chips, Kv> =
            land_positions::<streamed::Keys<Kv>, _, _, _, _, _>(device, &pages.positions, at - odd);
        let mut grid = Channelled::<Chips, Kv, Head>::new();
        if odd == 0 {
            let distance = dead_distance::<LAST, _, _>(device, &shifted);
            dead_grid(device, &distance, &mut grid);
        } else {
            let distance = dead_distance::<LAST_ODD, _, _>(device, &shifted);
            dead_grid(device, &distance, &mut grid);
        }
        let dead = dead_tags(device, &grid);
        decode_live_values(device, &landed, &mut state.values, &dead);
    }
    state.visit(
        device,
        (last, last, DIAGONAL),
        false,
        |device, product, _| {
            finish(device, product, &mut out.own, last);
        },
    );
    share_heads(device, &out.own, &mut out.tail, last);
    (out, beside)
}

/// Projects a chunk's attended rows and adds them to the residual.
#[inline]
fn project_heads(
    device: &mut Device,
    attended: &Attended,
    (weight, scale): (&OWeightDm, &HbmTensor<f32, Chips, ScaleScalar>),
    pairs: usize,
    mut residual: RowsAllDm<bf16, Wide>,
) -> RowsAllDm<bf16, Wide> {
    let last = 2 * pairs - 1;
    let scale = dma::<OScaleDm<Wide>, _>(device, scale);
    let scale = register::<OScaleVrf<Wide>, _>(device, &scale);
    let mut stored = AttendedAllHbm::<Wide>::new();
    let mut landed = RowsAllDm::<bf16, Wide>::new();
    // Projects fill `f` while `.0` brings in the next, then adds the fill two before it.
    let mut step = |device: &mut Device,
                    f: usize,
                    heads: &ORepDm<Wide>,
                    coming: Option<(&SharedSpill, usize)>|
     -> Option<ORepDm<Wide>> {
        let trf = register::<OTrf<Wide>, _>(device, heads);
        if f >= 2 {
            accumulate_tile(device, &mut residual, f - 2, &landed);
        }
        let y = contract(
            device,
            Contract::<OProjDm<Wide>>::new(),
            (&trf, weight, &scale),
        );
        let next = coming.map(|(from, at)| {
            load_heads::<Queries, Wide, OCluster, OSlices, _, _, _, _, _>(device, from, at)
        });
        let into = stored.view_mut().tile::<m![Fills], 1, m![
            Fills = 1 #{!} Fills,
            { OCluster },
            { OBlocks },
            Wide / 8,
            Wide % 8,
            Hidden % 320
        ]>(f);
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, (y.view(), into));
        let from = stored.view().tile::<m![Fills], 1, m![
            Fills = 1 # Fills,
            { OCluster },
            { OBlocks },
            Wide / 8,
            Wide % 8,
            Hidden % 320
        ]>(f);
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            (from, fill_mut(&mut landed, f)),
        );
        next
    };
    if pairs > 1 {
        let all = &attended.all;
        let mut next =
            load_heads::<Queries, Wide, OCluster, OSlices, _, _, _, _, _>(device, all, 0);
        for p in 0..pairs - 1 {
            #[unroll]
            for h in 0..2 {
                let f = 2 * p + h;
                if let Some(x) = step(device, f, &next, Some((all, (f + 1).min(last - 2)))) {
                    next = x;
                }
            }
        }
    }
    let tail = &attended.tail;
    let next =
        load_heads::<Queries, Wide, OCluster, OSlices, _, _, _, _, _>(device, tail, last - 1);
    if let Some(next) = step(device, last - 1, &next, Some((tail, last))) {
        let _ = step(device, last, &next, None);
    }
    accumulate_tile(device, &mut residual, last - 1, &landed);
    accumulate_tile(device, &mut residual, last, &landed);
    residual
}

/// Attends a chunk with history: blocks of 1024 rows stream past spans of 2048 resident keys.
fn attend_resident<const ROWS: usize>(
    device: &mut Device,
    chunk: Chunk<'_>,
    inv: &HbmTensor<f32, Chips, ScaleScalar>,
) -> Attended {
    use resident::*;
    type Kv = LocalKvHeads;
    const SPAN: usize = resident::Keys::SIZE;
    const BLOCK: usize = resident::Queries::SIZE;
    let Chunk {
        query,
        cache,
        pages,
        rows,
        history,
    } = chunk;
    let pairs = rows.div_ceil(2 * Wide::SIZE);
    let blocks = rows.div_ceil(BLOCK).min(const { ROWS.div_ceil(BLOCK) });
    let spans = (history + rows)
        .div_ceil(SPAN)
        .min(causal::Reach::<AttnWindows>::SIZE / SPAN);
    let ahead = history.div_ceil(BLOCK);
    let mut out = Attended::new();

    let inv =
        dma::<DmTensor<f32, Chips, Cluster<Kv>, QuerySlices<Groups>, ScaleScalar>, _>(device, inv);
    let mut landed = Landed::<Chips, Kv, Head>::new();
    land_span(device, (&pages.blocks, cache), 0, &mut landed);
    let mut keys = SpanKeys::new();
    let mut values = contramap::<SpanValues, { Transport::Direct(Tu::Sub) }, (), _>(
        &mut *device,
        Fill::<{ ONE.to_bits() as u32 }>,
    );
    let mut running = Running {
        peaks: DmTensor::new(),
        products: DmTensor::new(),
    };

    let finish = |device: &mut Device, product: &SpanProduct, own: &mut HeadSpill, block: usize| {
        let mass = mass(device, product);
        let inv = register::<VrfTensor<f32, Chips, Cluster<Kv>, QuerySlices<Groups>, ScaleScalar>, _>(
            device, &inv,
        );
        let coded = normalize_coded(device, product, &mass, &inv);
        let rows = regroup_rows(device, &coded);
        store_rows(device, &rows, own, block);
    };
    let decode = |device: &mut Device, landed: &_, keys: &mut SpanKeys, values: &mut SpanValues| {
        let turned = transpose_values(device, landed);
        decode_keys(device, landed, keys);
        decode_values(device, &turned, values);
    };
    let ends = |block: usize| ((block + ahead) / (SPAN / BLOCK)).min(spans - 1);
    let from = |span: usize| {
        let reach = span * (SPAN / BLOCK);
        reach - reach.min(ahead)
    };

    for span in 0..spans - 1 {
        for at in 0..(blocks - from(span)).min(const { ROWS.div_ceil(BLOCK) }) {
            let block = from(span) + at;
            if at == 0 {
                decode(device, &landed, &mut keys, &mut values);
            }
            let queries = land_block(device, query, block);
            if at == 0 {
                land_span(device, (&pages.blocks, cache), span + 1, &mut landed);
            }
            let at = Visit {
                span,
                block,
                history,
                ends: ends(block) == span,
            };
            at.run(
                device,
                (&keys, &values, &queries),
                pages,
                &mut running,
                |device, product, held| {
                    if ends(block) == span {
                        finish(device, product, &mut out.own, block);
                    } else {
                        keep_product(device, product, held, block);
                    }
                },
            );
        }
    }
    let span = spans - 1;
    let ended = from(span);
    for block in 0..ended.min(const { ROWS.div_ceil(BLOCK) - 1 }) {
        share_heads(device, &out.own, &mut out.all, 2 * block);
        share_heads(device, &out.own, &mut out.all, 2 * block + 1);
    }
    let mut last = |device: &mut Device, block: usize, first: bool, out: &mut Attended| {
        if first {
            decode(device, &landed, &mut keys, &mut values);
        }
        let queries = land_block(device, query, block);
        let at = Visit {
            span,
            block,
            history,
            ends: true,
        };
        at.run(
            device,
            (&keys, &values, &queries),
            pages,
            &mut running,
            |device, product, _| {
                finish(device, product, &mut out.own, block);
            },
        );
    };
    for at in 0..(blocks - 1 - ended).min(const { ROWS.div_ceil(BLOCK) - 1 }) {
        let block = ended + at;
        last(device, block, at == 0, &mut out);
        share_heads(device, &out.own, &mut out.all, 2 * block);
        share_heads(device, &out.own, &mut out.all, 2 * block + 1);
    }
    let block = blocks - 1;
    last(device, block, block == ended, &mut out);
    if const { ROWS > 2 * Wide::SIZE } {
        share_heads(device, &out.own, &mut out.all, 2 * block);
    }
    share_heads(device, &out.own, &mut out.tail, pairs - 1);
    out
}

#[inline]
fn land_block(
    device: &mut Device,
    query: &HbmTensor<bf16, Chips, m![MaxRows, { Symbol<LocalKvHeads> }, Groups, Head]>,
    block: usize,
) -> [BlockQueries; 2] {
    [
        resident::land_queries(device, query, block, 0),
        resident::land_queries(device, query, block, 1),
    ]
}

/// A block's first span, all of whose keys it sees: a sample of them sets the softmax base.
#[inline]
fn attend_sampled(
    device: &mut Device,
    (keys, values, queries): SpanOperands<'_>,
    (block, last): (usize, bool),
    running: &mut Running,
) -> SpanProduct {
    use resident::*;
    let scale = f32::from_bits(SCALE as u32);
    let mut weights = Weights::<Chips, LocalKvHeads, Groups>::new();
    let mut product = SpanProduct::new();
    #[expect(
        clippy::needless_range_loop,
        reason = "device unrolling requires indexed loops"
    )]
    #[unroll]
    for head in 0..2 {
        let sample = register_sample(device, keys, head);
        let raw = sample_score(device, scale, (&queries[head], &sample));
        let value = register_values(device, values, head);
        let key = register_keys(device, keys, head);
        let peak = sample_peak(device, &raw);
        let peak = span_peak(device, &peak);
        if !last {
            keep_peak(device, &peak, &mut running.peaks, (block, head));
        }
        let base = load_peaks(device, &peak);
        score_exponents(
            device,
            scale,
            &queries[head],
            &key,
            &base,
            &mut weights,
            head,
        );
        weigh(device, (&weights, head), value, &mut product);
    }
    product
}

/// A block's later span, all of whose keys it sees.
#[inline]
fn attend_whole(
    device: &mut Device,
    (keys, values, queries): SpanOperands<'_>,
    block: usize,
    running: &Running,
) -> SpanProduct {
    use resident::*;
    let scale = f32::from_bits(SCALE as u32);
    let mut weights = Weights::<Chips, LocalKvHeads, Groups>::new();
    let mut product = SpanProduct::new();
    let key = register_keys(device, keys, 0);
    let base = held_peak(device, &running.peaks, (block, 0));
    let value = register_values(device, values, 0);
    score_exponents(device, scale, &queries[0], &key, &base, &mut weights, 0);
    let key = register_keys(device, keys, 1);
    weigh(device, (&weights, 0), value, &mut product);
    let base = held_peak(device, &running.peaks, (block, 1));
    let value = register_values(device, values, 1);
    score_exponents(device, scale, &queries[1], &key, &base, &mut weights, 1);
    weigh(device, (&weights, 1), value, &mut product);
    product
}

/// A block's first span when it holds keys the block must not see.
#[inline]
fn attend_first(
    device: &mut Device,
    (keys, values, queries): SpanOperands<'_>,
    limits: &Limits,
    (block, last): (usize, bool),
    running: &mut Running,
) -> SpanProduct {
    use resident::*;
    let scale = f32::from_bits(SCALE as u32);
    let mut weights = Weights::<Chips, LocalKvHeads, Groups>::new();
    let mut product = SpanProduct::new();
    let key = register_keys(device, keys, 0);
    let value = register_values(device, values, 0);
    let zeros = contramap::<ExcessI32<Chips, LocalKvHeads>, { Transport::Direct(Tu::Sub) }, (), _>(
        &mut *device,
        Fill::<0>,
    );
    let raw = score(device, scale, &queries[0], &key);
    let tags = limits.tag(device, &zeros);
    let key = register_keys(device, keys, 1);
    let mut exponentiate = |device: &mut Device,
                            raw: &Scores<_, _, _>,
                            weights: &mut Weights<_, _, _>,
                            head: usize| {
        let peak = visible_peak(device, raw, &tags);
        let peak = span_peak(device, &peak);
        visible_exponents(device, (raw, &tags, &peak), (weights, head));
        if !last {
            keep_peak(device, &peak, &mut running.peaks, (block, head));
        }
    };
    exponentiate(device, &raw, &mut weights, 0);
    weigh(device, (&weights, 0), value, &mut product);
    let value = register_values(device, values, 1);
    let raw = score(device, scale, &queries[1], &key);
    exponentiate(device, &raw, &mut weights, 1);
    weigh(device, (&weights, 1), value, &mut product);
    product
}

/// A block's later span when it holds keys the block must not see.
#[inline]
fn attend_later(
    device: &mut Device,
    (keys, values, queries): SpanOperands<'_>,
    limits: &Limits,
    block: usize,
    running: &Running,
) -> SpanProduct {
    use resident::*;
    let scale = f32::from_bits(SCALE as u32);
    let mut weights = Weights::<Chips, LocalKvHeads, Groups>::new();
    let mut product = SpanProduct::new();
    let key = register_keys(device, keys, 0);
    let base = held_peak(device, &running.peaks, (block, 0));
    let value = register_values(device, values, 0);
    let zeros = contramap::<ExcessI32<Chips, LocalKvHeads>, { Transport::Direct(Tu::Sub) }, (), _>(
        &mut *device,
        Fill::<0>,
    );
    let raw = score_shifted(device, scale, &queries[0], &key, &base);
    let tags = limits.tag(device, &zeros);
    let key = register_keys(device, keys, 1);
    clear_hidden(device, (&raw, &tags), (&mut weights, 0));
    weigh(device, (&weights, 0), value, &mut product);
    let base = held_peak(device, &running.peaks, (block, 1));
    let value = register_values(device, values, 1);
    let raw = score_shifted(device, scale, &queries[1], &key, &base);
    clear_hidden(device, (&raw, &tags), (&mut weights, 1));
    weigh(device, (&weights, 1), value, &mut product);
    product
}

/// Runs fills `1..2 * pairs` of a projection, each beside the exchange of a later fill.
///
/// `begin` issues a fill's contraction. `send` then starts the exchange of the fill two after it,
/// before `finish` issues what waits for the exchange of the next one.
fn walk<Carry, Begun, Fill>(
    device: &mut Device,
    pairs: usize,
    mut carry: Carry,
    begin: impl Fn(&mut Device, usize, &Carry) -> Begun,
    send: impl Fn(&mut Device, usize) -> Fill,
    finish: impl Fn(&mut Device, usize, Carry, Begun, Option<&Fill>) -> Carry,
) -> Carry {
    if pairs > 1 {
        let begun = begin(device, 1, &carry);
        let mut even = send(device, 2);
        let mut odd = send(device, 3);
        carry = finish(device, 1, carry, begun, Some(&even));
        for p in 1..pairs - 1 {
            let begun = begin(device, 2 * p, &carry);
            even = send(device, 2 * p + 2);
            carry = finish(device, 2 * p, carry, begun, Some(&odd));
            let begun = begin(device, 2 * p + 1, &carry);
            odd = send(device, 2 * p + 3);
            carry = finish(device, 2 * p + 1, carry, begun, Some(&even));
        }
        let begun = begin(device, 2 * pairs - 2, &carry);
        carry = finish(device, 2 * pairs - 2, carry, begun, Some(&odd));
    }
    let begun = begin(device, 2 * pairs - 1, &carry);
    finish(device, 2 * pairs - 1, carry, begun, None)
}

/// Runs a prompt chunk of more than one fill of 256 rows.
#[allow(clippy::too_many_arguments)]
fn run_prefill<'c, const L: usize>(
    device: &mut Device,
    work: StepWork,
    rows: usize,
    stack: &Layers<(Depth<L>, Dram)>,
    input: HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    mut cache: CachePool<'c>,
    slots: &SlotTable,
    pages: &AttnPages,
) -> (HalfRows, CachePool<'c>) {
    let pairs = rows.div_ceil(2 * Wide::SIZE);
    let fills = 2 * pairs;
    let last = fills - 1;
    let whole = rows.div_ceil(Wide::SIZE) - 1;
    let history = pages
        .history
        .extent::<m![{ Symbol<causal::Reach<AttnWindows>> }]>();

    let mut qkv_w = dma::<QkvWeightDm, _>(device, &Depth::layer(&stack.qkv_codes, 0));
    let mut residual = RowsAllDm::<bf16, Wide>::new();
    for f in 0..fills {
        let x = dma::<NormDmT<bf16, Wide>, _>(device, (&input, f));
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            (x.view(), fill_mut(&mut residual, f)),
        );
    }
    let mut coded;
    (residual, coded) = encode_all::<MaxRows>(
        device,
        residual,
        &Depth::layer(&stack.input_norm, 0),
        &Depth::layer(&stack.qkv_inv, 0),
    );

    for l in 0..L {
        let after = (l + 1).min(L - 1);

        // Queries, keys and values.
        let scale = dma::<QkvScaleDm<Wide>, _>(device, &Depth::layer(&stack.qkv_scale, l));
        let scale = register::<QkvScaleVrf<Wide>, _>(device, &scale);
        let mut heads = HeadRows::<MaxRows>::new();
        let first = send_coded(device, &coded, 0);
        let second = send_coded(device, &coded, 1);
        let low = load_turns::<Fills, Wide, _, QkvCluster, QkvRed<Wide>, _, _>(device, rot_low);
        let high = load_turns::<Fills, Wide, _, QkvCluster, QkvRed<Wide>, _, _>(device, rot_high);
        let turns = (&low, &high);
        let next: QkvRepDm<Wide> = land_hidden(device, &first);
        let trf = register::<QkvTrf<Wide>, _>(device, &next);
        let mut y = contract(
            device,
            Contract::<QkvProjDm<Wide>>::new(),
            (&trf, &qkv_w, &scale),
        );
        let mut next: QkvRepDm<Wide> = land_hidden(device, &second);
        (next, y, heads, cache) = walk(
            device,
            pairs,
            (next, y, heads, cache),
            |device,
             f,
             (next, y, _, _): &(
                QkvRepDm<Wide>,
                QkvProjDm<Wide>,
                HeadRows<MaxRows>,
                CachePool<'c>,
            )| {
                let trf = register::<QkvTrf<Wide>, _>(device, next);
                let turned = turn(device, y, turns, f - 1);
                (
                    turned,
                    contract(
                        device,
                        Contract::<QkvProjDm<Wide>>::new(),
                        (&trf, &qkv_w, &scale),
                    ),
                )
            },
            |device, f| send_coded(device, &coded, f),
            |device, f, (mut next, mut y, mut heads, mut cache), (turned, latest), coming| {
                if let Some(coming) = coming {
                    next = land_hidden(device, coming);
                }
                heads = heads.store::<Wide>(device, work, f - 1, (&turned, &y));
                y = latest;
                if work.cache_write && f >= 2 && f < whole + 2 {
                    let rows = (&heads.key, &heads.value);
                    cache = Scatter.forward(device, (cache, slots, rows, (l, f - 2)));
                }
                (next, y, heads, cache)
            },
        );
        let turned = turn(device, &y, turns, last);
        heads = heads.store::<Wide>(device, work, last, (&turned, &y));
        if work.cache_write {
            if whole == last {
                let rows = (&heads.key, &heads.value);
                cache = Scatter.forward(device, (cache, slots, rows, (l, last - 1)));
            }
            let live = whole * Wide::SIZE..rows;
            cache = Scatter.forward(
                device,
                (cache, slots, (&heads.key, &heads.value), (l, live)),
            );
        }

        // Attention.
        let chunk = Chunk {
            query: &by_head(&heads.query),
            cache: Layer {
                blocks: &*cache.blocks,
                entry: l * cache.stride,
            },
            pages,
            rows,
            history,
        };
        let (inv, scale) = (
            Depth::layer(&stack.o_inv, l),
            Depth::layer(&stack.o_scale, l),
        );
        let (gate_w, up_w);
        if history == 0 {
            let weight = dma::<OWeightDm, _>(device, &Depth::layer(&stack.o_codes, l));
            let attended;
            (attended, (gate_w, up_w)) =
                attend_streamed::<{ MaxRows::SIZE }, _>(device, chunk, &inv, |device| {
                    (
                        dma::<MlpWeightDm, _>(device, &Depth::layer(&stack.gate_codes, l)),
                        dma::<MlpWeightDm, _>(device, &Depth::layer(&stack.up_codes, l)),
                    )
                });
            residual = project_heads(device, &attended, (&weight, &scale), pairs, residual);
        } else {
            let attended = attend_resident::<{ MaxRows::SIZE }>(device, chunk, &inv);
            let weight = dma::<OWeightDm, _>(device, &Depth::layer(&stack.o_codes, l));
            gate_w = dma::<MlpWeightDm, _>(device, &Depth::layer(&stack.gate_codes, l));
            up_w = dma::<MlpWeightDm, _>(device, &Depth::layer(&stack.up_codes, l));
            residual = project_heads(device, &attended, (&weight, &scale), pairs, residual);
        }
        (residual, coded) = encode_all::<MaxRows>(
            device,
            residual,
            &Depth::layer(&stack.post_norm, l),
            &Depth::layer(&stack.mlp_inv, l),
        );

        // Gate and up, and their product as the down projection's activation codes.
        let gate_scale = dma::<MlpScaleDm<Wide>, _>(device, &Depth::layer(&stack.gate_scale, l));
        let gate_scale = register::<MlpScaleVrf<Wide>, _>(device, &gate_scale);
        let up_scale = dma::<MlpScaleDm<Wide>, _>(device, &Depth::layer(&stack.up_scale, l));
        let up_scale = register::<MlpScaleVrf<Wide>, _>(device, &up_scale);
        let inv = dma::<MlpScaleDm<Wide>, _>(device, &Depth::layer(&stack.down_inv, l));
        let inv = register::<MlpScaleVrf<Wide>, _>(device, &inv);
        let mut products = MlpDownSpillFull::new();
        let first = send_coded(device, &coded, 0);
        let second = send_coded(device, &coded, 1);
        let next: MlpRepDm<Wide> = land_hidden(device, &first);
        let trf = register::<MlpTrf<Wide>, _>(device, &next);
        let down_w = dma::<DownWeightDm, _>(device, &Depth::layer(&stack.down_codes, l));
        let mut gate = contract(
            device,
            Contract::<MlpOutDm<Wide>>::new(),
            (&trf, &gate_w, &gate_scale),
        );
        let mut next: MlpRepDm<Wide> = land_hidden(device, &second);
        let mut up = contract(
            device,
            Contract::<MlpOutDm<Wide>>::new(),
            (&trf, &up_w, &up_scale),
        );
        (next, gate, up, products) = walk(
            device,
            pairs,
            (next, gate, up, products),
            |device,
             _,
             (next, _, _, _): &(
                MlpRepDm<Wide>,
                MlpOutDm<Wide>,
                MlpOutDm<Wide>,
                MlpDownSpillFull,
            )| {
                let trf = register::<MlpTrf<Wide>, _>(device, next);
                let gated = contract(
                    device,
                    Contract::<MlpOutDm<Wide>>::new(),
                    (&trf, &gate_w, &gate_scale),
                );
                (trf, gated)
            },
            |device, f| send_coded(device, &coded, f),
            |device, f, (mut next, gate, up, mut products), (trf, gated), coming| {
                if let Some(coming) = coming {
                    next = land_hidden(device, coming);
                }
                products = activate::<Wide>(device, work, products, f - 1, (&gate, &up), &inv);
                let upped = contract(
                    device,
                    Contract::<MlpOutDm<Wide>>::new(),
                    (&trf, &up_w, &up_scale),
                );
                (next, gated, upped, products)
            },
        );
        products = activate::<Wide>(device, work, products, last, (&gate, &up), &inv);

        // Down, the exchange of its halves, and the next layer's normalized input.
        let scale = dma::<DownScaleDm<Wide>, _>(device, &Depth::layer(&stack.down_scale, l));
        let mut next = dma::<DownRepDm<Wide>, _>(device, (&products, 0usize));
        qkv_w = dma(device, &Depth::layer(&stack.qkv_codes, after));
        let scale = register::<DownScaleVrf<Wide>, _>(device, &scale);
        let mut landed = (
            RowsAllDm::<bf16, Wide>::new(),
            RowsAllDm::<bf16, Wide>::new(),
        );
        let mut sums = Sums {
            own: HbmTensor::new(),
            peer: HbmTensor::new(),
        };
        for p in 0..pairs {
            #[unroll]
            for h in 0..2 {
                let f = 2 * p + h;
                let trf = register::<DownTrf<Wide>, _>(device, &next);
                let y = contract(
                    device,
                    Contract::<DownOutDm<Wide>>::new(),
                    (&trf, &down_w, &scale),
                );
                next = dma(device, (&products, (f + 1).min(last)));
                if h == 1 || p > 0 {
                    land(device, &sums.own, &mut landed.0, 2 * p + h - 1);
                    land(device, &sums.peer, &mut landed.1, 2 * p + h - 1);
                }
                sums = send_sums(device, &y);
                if p > 0 {
                    accumulate_sum(device, &mut residual, 2 * p + h - 2, (&landed.0, &landed.1));
                }
            }
        }
        land(device, &sums.own, &mut landed.0, last);
        land(device, &sums.peer, &mut landed.1, last);
        accumulate_sum(device, &mut residual, last - 1, (&landed.0, &landed.1));
        accumulate_sum(device, &mut residual, last, (&landed.0, &landed.1));
        (residual, coded) = encode_all::<MaxRows>(
            device,
            residual,
            &Depth::layer(&stack.input_norm, after),
            &Depth::layer(&stack.qkv_inv, after),
        );
    }

    let mut out = HalfRows::new();
    for f in 0..fills {
        let x = dma::<NormDmT<bf16, Wide>, _>(device, fill_of(&residual, f));
        out = dma(device, (out, f, &x));
    }
    (out, cache)
}

/// Writes a fill of `silu(gate) * up` as the down projection's activation codes.
fn activate<T: TileSpec>(
    device: &mut Device,
    work: StepWork,
    products: MlpDownSpillFull,
    fill: usize,
    (gate, up): (&MlpOutDm<T>, &MlpOutDm<T>),
    inv: &MlpScaleVrf<T>,
) -> MlpDownSpillFull {
    let coded: MlpProdDm<T> = if work.sub_activation {
        let product = swiglu::<{ Tu::Sub }, _, _, _, _, _>(device, gate, up);
        encode_chunks::<{ Tu::Sub }, _, _, _, _, _, _, _, _>(device, &product, inv)
    } else {
        let product = swiglu::<{ Tu::Main }, _, _, _, _, _>(device, gate, up);
        encode_chunks::<{ Tu::Main }, _, _, _, _, _, _, _, _>(device, &product, inv)
    };
    dma::<MlpDownSpillFull, _>(device, (products, fill, &coded))
}

/// Runs `L` layers over `rows` live rows; `causal_rows > 0` attends one causal prompt chunk.
///
/// The row tile follows the smallest tile whose slices hold the live rows, because a wider tile
/// spreads the same weights over a longer register.
#[allow(clippy::too_many_arguments)]
fn run<const L: usize>(
    device: &mut Device,
    work: StepWork,
    rows: usize,
    causal_rows: usize,
    stack: &Layers<(Depth<L>, Dram)>,
    input: HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: CachePool<'_>,
    slots: &SlotTable,
    items: &DecodeItems,
    pages: &AttnPages,
) -> HalfRows {
    let shape = read_items_shape(device, items);
    let (out, _) = if rows <= Narrow16::SIZE {
        run_tile::<Narrow16, L>(
            device,
            rows,
            causal_rows,
            stack,
            input,
            rot_low,
            rot_high,
            cache,
            slots,
            items,
            &shape,
            pages,
        )
    } else if rows <= Narrow64::SIZE {
        if rows <= Narrow32::SIZE {
            run_tile::<Narrow32, L>(
                device,
                rows,
                causal_rows,
                stack,
                input,
                rot_low,
                rot_high,
                cache,
                slots,
                items,
                &shape,
                pages,
            )
        } else {
            run_tile::<Narrow64, L>(
                device,
                rows,
                causal_rows,
                stack,
                input,
                rot_low,
                rot_high,
                cache,
                slots,
                items,
                &shape,
                pages,
            )
        }
    } else if rows <= Wide::SIZE {
        if rows <= Narrow128::SIZE {
            run_tile::<Narrow128, L>(
                device,
                rows,
                causal_rows,
                stack,
                input,
                rot_low,
                rot_high,
                cache,
                slots,
                items,
                &shape,
                pages,
            )
        } else {
            run_tile::<Wide, L>(
                device,
                rows,
                causal_rows,
                stack,
                input,
                rot_low,
                rot_high,
                cache,
                slots,
                items,
                &shape,
                pages,
            )
        }
    } else {
        run_prefill::<L>(
            device, work, rows, stack, input, rot_low, rot_high, cache, slots, pages,
        )
    };
    out
}

/// The rows of `table` that window `at` of `ids` names, a chip's half of their features.
fn lookup<Table: AxisName>(
    device: &mut Device,
    table: &HbmTensor<bf16, Chips, m![Table, { Symbol<LocalHidden> }]>,
    ids: &HbmTensor<i32, Chips, m![MaxRows]>,
    at: usize,
) -> Spread<LocalHidden, Window, Chips> {
    type T = Symbol<Window>;
    let mut window: HbmTensor<i32, Chips, m![MaxRows % ({ T })]> = HbmTensor::new();
    let named = ids.view().tile::<m![MaxRows / ({ T })], 1, m![
        MaxRows / ({ T }) = 1 # (MaxRows / ({ T })),
        MaxRows % ({ T })
    ]>(at);
    contramap::<_, { Transport::Tdma }, (), _>(device, (named, window.view_mut()));
    // SAFETY: a window's rows are whole packets of eight.
    let window = unsafe { window.reshape() };
    let rows = Embedding::<Table, LocalHidden, Chips, _> {
        weight: table,
        features: PhantomData,
    }
    .forward(device, (&window, Live::<(), Window>::all()));
    rows.into_value()
}
