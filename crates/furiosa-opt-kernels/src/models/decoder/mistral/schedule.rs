//! Mistral's schedules: Mistral 7B in BF16, whose layer is Llama's, and the FP8 step of Mistral NeMo
//! on two chips, decode rows by tile and prompt chunks by fills of 256 rows.

use super::nemo::{
    AttnBlocks, AttnPages, AttnWindows, CachePool, Chips, DEPTH, DecodeItems, DecodeShape,
    DownBlocks, DownElem, DownOwner, DownSlices, EPSILON, ForCausalLM, HalfHidden, HalfRows,
    Layers, LocalHidden, LocalIntermediate, LocalKvHeads, MaxRows, MlpBlocks, MlpCluster, MlpElem,
    MlpSlices, OBlocks, OCluster, OElem, OSlices, Operands, QkvBlocks, QkvCluster, QkvElem,
    QkvHeads, QkvSlices, RotRows, SCALE, ScaleScalar, SlotTable, Tokens, Wide,
};
use super::paged::{self, CONFIG, Dense, MistralForCausalLM};
use super::{Groups, Head, Hidden, Queries};
use crate::functional::On;
use crate::functional::activation::swiglu;
use crate::functional::attention::full::Pieces;
use crate::functional::attention::full::paged::causal;
use crate::functional::elementwise::add;
use crate::functional::embedding::Ids;
use crate::functional::normalization::Spread;
use crate::functional::rotary::{rotate, turn::Turns};
use crate::functional::shape::Tiles;
use crate::models::decoder::{self, Input, dense, launch};
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::collective;
use crate::modules::indexing::{Scatter, Store};
use crate::modules::language::Embedding;
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::contramap::{AllGather, Columns, Fill, Permute, SwitchConfig};
use crate::primitives::order::{Lanes as _, Packets, Routed};
use crate::primitives::reduce::Along;
use crate::primitives::tag::{self, Guard};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{
    Command, Contract, Contramap, Entry, Map, Reduce, Transport, ZipWith, contract, contramap,
    flat_map, map, reduce, zip_with,
};
use crate::tensor::cache::{Block, KeyValue, Layer};
use crate::tensor::layout::{Flat, Tile};
use crate::tensor::memory::{Depth, Dram};
use crate::tensor::{alloc, dm, hbm, live::Live, prelude::*, scalar::F32, view};
use crate::{Module, Scheduled};
use core::marker::PhantomData;

axes![
    Fills = 8,
    Narrow128 = 128,
    Narrow64 = 64,
    Narrow32 = 32,
    Narrow16 = 16,
    LocalQHeads = 16,
    OneFill = 1,
    FillPair = 2,
    // The query heads that a slice projects.
    SliceQueries = 2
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
        &'i mut decoder::Input<&'a decoder::Operands<CONFIG>>,
        decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; LAYERS]>>,
    )> for Scheduled<MistralForCausalLM<CONFIG, Dense<CONFIG>, LAYERS>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), tokens)): (
            &'i mut decoder::Input<&'a decoder::Operands<CONFIG>>,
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
impl<'i, 'c> Module<(&'i Input<Operands, MaxRows, Chips>, &'c mut AttnBlocks)>
    for Scheduled<ForCausalLM>
{
    type Output = Tokens;

    const TOPOLOGY: Topology = Topology { chips: 2, pes: 8 };

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, cache): (&'i Input<Operands, MaxRows, Chips>, &'c mut AttnBlocks),
    ) -> Tokens {
        let Self(model) = self;
        let live = Live::<(), MaxRows>::read(&input.live);
        let mut rows = alloc::<HalfHiddenRows>();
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
        let causal = input.attention.pages.rows.extent::<m![MaxRows]>();
        let hidden = WORK.run::<DEPTH>(
            device,
            live.rows(),
            causal,
            &model.layers,
            // SAFETY: a chip's half of the features under the name the layers give it.
            unsafe { rows.reshape() },
            &input.attention.rotation.0,
            &input.attention.rotation.1,
            cache,
            &input.attention.slots,
            &input.attention.items,
            &input.attention.pages,
        );
        // SAFETY: the inverse of the relabel above.
        let hidden: HalfHiddenRows = unsafe { hidden.reshape() };
        let (count, selected) = &input.attention.selected;
        let mut tokens = alloc::<Tokens>();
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
            let mut whole: HbmTensor<bf16, Chips, m![{ Symbol<Window> }, Hidden]> = hbm();
            contramap::<_, { Transport::Tdma }, (), _>(device, (halves, whole.view_mut()));
            let rows = contramap::<Spread<Hidden, Window, Chips>, { Transport::Tdma }, (), _>(
                device, &whole,
            );
            let rows = model.norm.forward(device, &rows);
            let head = model.lm_head.stage(device);
            let chosen = head.forward(device, &rows);
            let chosen = Store.forward(device, &chosen);
            let chosen = chosen
                .view()
                .relabel::<Chips, m![MaxRows % ({ Symbol<Window> })]>();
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

/// The rows of one fill of `T`, whose fills a slice holds one after another.
#[derive(Clone, Debug)]
struct FillOf<T>(PhantomData<T>);

impl<T: AxisName> AxisName for FillOf<T> {
    const NAME: Ident = Ident::new("FillRows");
    const SIZE: usize = if T::SIZE < Wide::SIZE {
        T::SIZE
    } else {
        Wide::SIZE
    };
}

/// The rows of a fill that one slice holds: eight slices of either cluster share a fill, unless that
/// is fewer than four rows a slice.
#[derive(Clone, Debug)]
struct SliceRows<T>(PhantomData<T>);

impl<T: AxisName> AxisName for SliceRows<T> {
    const NAME: Ident = Ident::new("SliceRows");
    const SIZE: usize = if FillOf::<T>::SIZE < 64 {
        4
    } else {
        FillOf::<T>::SIZE / 16
    };
}

type FillRows<T> = Symbol<FillOf<T>>;
type RowCluster<T> = m![T % ({ FillRows<T> }) / ({ FillRows<T> } / 2)];
type RowSlices<T> = m![T % ({ FillRows<T> } / 2) / ({ Symbol<SliceRows<T>> }) # 8];
/// A slice's rows of every fill.
type RowElem<T> = m![T / ({ FillRows<T> }), T % ({ Symbol<SliceRows<T>> })];

type NormDmT<D, T> = DmTensor<
    D,
    Chips,
    RowCluster<T>,
    m![{ RowSlices<T> }, { HalfParts }],
    m![{ RowElem<T> }, Hidden % 80],
>;

type NormVrfT<T> = VrfTensor<
    f32,
    Chips,
    RowCluster<T>,
    m![{ RowSlices<T> }, { HalfParts }],
    m![{ RowElem<T> }, Hidden % 80],
>;

type RedDmT<T> =
    DmTensor<f32, Chips, RowCluster<T>, m![{ RowSlices<T> }, 1 # 32], m![{ RowElem<T> }, 1 # 8]>;

type BcastDmT<T> =
    DmTensor<f32, Chips, RowCluster<T>, m![{ RowSlices<T> }, 32], m![{ RowElem<T> }, 1 # 8]>;

type InvRmsVrfT<T> = VrfTensor<
    f32,
    Chips,
    RowCluster<T>,
    m![{ RowSlices<T> }, { HalfParts }],
    m![{ RowElem<T> }, 1 # 8],
>;

type RedScaleDmT<T> =
    DmTensor<f32, Chips, RowCluster<T>, m![{ RowSlices<T> }, 1 # 32], ScaleScalar>;

type RedScaleVrfT<T> =
    VrfTensor<f32, Chips, RowCluster<T>, m![{ RowSlices<T> }, 1 # 32], ScaleScalar>;

type GainDmT<T> =
    DmTensor<bf16, Chips, RowCluster<T>, m![{ RowSlices<T> }, { HalfParts }], m![Hidden % 80]>;

type GainVrfT<T> =
    VrfTensor<f32, Chips, RowCluster<T>, m![{ RowSlices<T> }, { HalfParts }], m![Hidden % 80]>;

type AttnOutDmT<D, T> = DmTensor<
    D,
    Chips,
    RowCluster<T>,
    m![{ RowSlices<T> }, LocalQHeads, Head / 64],
    m![{ RowElem<T> }, Head % 64],
>;

type AttnInvDmT<T> =
    DmTensor<f32, Chips, RowCluster<T>, m![{ RowSlices<T> }, LocalQHeads, Head / 64], ScaleScalar>;

type AttnInvVrfT<T> =
    VrfTensor<f32, Chips, RowCluster<T>, m![{ RowSlices<T> }, LocalQHeads, Head / 64], ScaleScalar>;

/// What a prompt chunk's step does besides its contractions, and where.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StepWork {
    /// Whether `Sub` activates the MLP product, not `Main`.
    sub_activation: bool,
    /// Whether the chunk's keys and values enter the cache, which every later step reads.
    cache_write: bool,
}

impl StepWork {
    /// Runs `L` layers over `rows` live rows; `causal_rows > 0` attends one causal prompt chunk.
    ///
    /// The row tile follows the smallest tile whose slices hold the live rows, because a wider tile
    /// spreads the same weights over a longer register.
    #[allow(clippy::too_many_arguments)]
    fn run<const L: usize>(
        self,
        device: &mut Device,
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
        let shape = items.shape();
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
            self.prefill::<L>(
                device, rows, stack, input, rot_low, rot_high, cache, slots, pages,
            )
        };
        out
    }

    /// Runs a prompt chunk of more than one fill of 256 rows.
    #[allow(clippy::too_many_arguments)]
    fn prefill<'c, const L: usize>(
        self,
        device: &mut Device,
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
        let mut residual = alloc::<RowsAllDm<bf16, Wide>>();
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
            let turns = |device: &mut Device, rows: &RotRows| {
                dma::<Turns<Chips, QkvCluster, QkvRed<Wide>, Symbol<Fills>, Wide, Head>, _>(
                    device,
                    rows.view().relabel::<Chips, m![Fills, Wide, Head]>(),
                )
            };
            let low = turns(device, rot_low);
            let high = turns(device, rot_high);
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
                    let turned = rotate(device, (y, turns, f - 1));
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
                    heads = heads.store::<Wide>(device, self, f - 1, (&turned, &y));
                    y = latest;
                    if self.cache_write && f >= 2 && f < whole + 2 {
                        let rows = (&heads.key, &heads.value);
                        cache = Scatter.forward(device, (cache, slots, rows, (l, f - 2)));
                    }
                    (next, y, heads, cache)
                },
            );
            let turned = rotate(device, (&y, turns, last));
            heads = heads.store::<Wide>(device, self, last, (&turned, &y));
            if self.cache_write {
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
                    streamed::attend::<{ MaxRows::SIZE }, _>(device, chunk, &inv, |device| {
                        (
                            dma::<MlpWeightDm, _>(device, &Depth::layer(&stack.gate_codes, l)),
                            dma::<MlpWeightDm, _>(device, &Depth::layer(&stack.up_codes, l)),
                        )
                    });
                residual = project_heads(device, &attended, (&weight, &scale), pairs, residual);
            } else {
                let attended = resident::attend::<{ MaxRows::SIZE }>(device, chunk, &inv);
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
            let gate_scale =
                dma::<MlpScaleDm<Wide>, _>(device, &Depth::layer(&stack.gate_scale, l));
            let gate_scale = register::<MlpScaleVrf<Wide>, _>(device, &gate_scale);
            let up_scale = dma::<MlpScaleDm<Wide>, _>(device, &Depth::layer(&stack.up_scale, l));
            let up_scale = register::<MlpScaleVrf<Wide>, _>(device, &up_scale);
            let inv = dma::<MlpScaleDm<Wide>, _>(device, &Depth::layer(&stack.down_inv, l));
            let inv = register::<MlpScaleVrf<Wide>, _>(device, &inv);
            let mut products = alloc::<MlpDownSpillFull>();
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
                    products = activate::<Wide>(device, self, products, f - 1, (&gate, &up), &inv);
                    let upped = contract(
                        device,
                        Contract::<MlpOutDm<Wide>>::new(),
                        (&trf, &up_w, &up_scale),
                    );
                    (next, gated, upped, products)
                },
            );
            products = activate::<Wide>(device, self, products, last, (&gate, &up), &inv);

            // Down, the exchange of its halves, and the next layer's normalized input.
            let scale = dma::<DownScaleDm<Wide>, _>(device, &Depth::layer(&stack.down_scale, l));
            let mut next = dma::<DownRepDm<Wide>, _>(device, (&products, 0usize));
            qkv_w = dma(device, &Depth::layer(&stack.qkv_codes, after));
            let scale = register::<DownScaleVrf<Wide>, _>(device, &scale);
            let mut landed = (
                alloc::<RowsAllDm<bf16, Wide>>(),
                alloc::<RowsAllDm<bf16, Wide>>(),
            );
            let mut sums = Sums {
                own: hbm(),
                peer: hbm(),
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
                    sums = Sums::exchange(device, &y);
                    if p > 0 {
                        add_fills(device, &mut residual, 2 * p + h - 2, (&landed.0, &landed.1));
                    }
                }
            }
            land(device, &sums.own, &mut landed.0, last);
            land(device, &sums.peer, &mut landed.1, last);
            add_fills(device, &mut residual, last - 1, (&landed.0, &landed.1));
            add_fills(device, &mut residual, last, (&landed.0, &landed.1));
            (residual, coded) = encode_all::<MaxRows>(
                device,
                residual,
                &Depth::layer(&stack.input_norm, after),
                &Depth::layer(&stack.qkv_inv, after),
            );
        }

        let mut out = alloc::<HalfRows>();
        for f in 0..fills {
            let x = dma::<NormDmT<bf16, Wide>, _>(device, fill_of(&residual, f));
            out = dma(device, (out, f, &x));
        }
        (out, cache)
    }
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
    RowCluster<T>,
    m![{ RowSlices<T> }, { HalfParts }],
    m![Fills, { RowElem<T> }, Hidden % 80],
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

impl Sums {
    /// The sums that each chip keeps, and those that its peer sends it.
    #[inline]
    fn exchange(device: &mut Device, y: &DownOutDm<Wide>) -> Self {
        let (mut own, mut away) = (hbm(), hbm());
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
}

/// The query, key and value rows of a launch.
struct HeadRows<R: AxisName> {
    query: QHbm<R>,
    key: KvHbm<R>,
    value: KvHbm<R>,
}

impl HeadRows<MaxRows> {
    /// The first 256 rows' queries.
    fn first(&self) -> QHbm<Wide> {
        // SAFETY: a fill is 256 consecutive rows, which the caller only reads.
        unsafe {
            self.query
                .view()
                .relabel::<Chips, m![Fills, Wide, LocalQHeads, Head]>()
                .tile::<m![Fills], 1, m![Fills = 1 # Fills, Wide, LocalQHeads, Head]>(0)
                .alias()
        }
    }
}

impl<R: AxisName> HeadRows<R> {
    fn new() -> Self {
        Self {
            query: hbm(),
            key: hbm(),
            value: hbm(),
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
        type All<R, T> = Symbol<Tiles<R, T>>;
        let into = self
            .query
            .view_mut()
            .relabel::<Chips, m![{ All<R, T> }, T, { QkvCluster }, { QkvBlocks }, SliceQueries, Head]>()
            .tile::<All<R, T>, 1, m![
                { All<R, T> } = 1 #{!} ({ All<R, T> }),
                T,
                { QkvCluster },
                { QkvBlocks },
                SliceQueries,
                Head
            ]>(at);
        // The first two of a slice's three heads are queries.
        // SAFETY: the selected heads are the first two of three.
        let from = unsafe {
            turned
                .view()
                .tile::<m![QkvHeads % 3], 2, m![T % 8, QkvHeads % 3 = 2 # 3, Head]>(0)
                .reshape::<Chips, QkvCluster, QkvRed<T>, m![T % 8, SliceQueries # 3, Head]>()
        };
        contramap::<_, { Transport::Tdma }, (), _>(device, (from, into));
        // The last one is a key in the first cluster and a value in the second.
        let last = |device: &mut Device, from: &QkvProjDm<T>, to: &mut KvHbm<R>, cluster: usize| {
            let into = to
                .view_mut()
                .relabel::<Chips, m![{ All<R, T> }, T, { QkvBlocks }, Head]>()
                .tile::<All<R, T>, 1, m![
                    { All<R, T> } = 1 #{!} ({ All<R, T> }),
                    T,
                    { QkvBlocks },
                    Head
                ]>(at);
            let from = from
                .view()
                .cluster_tile::<QkvCluster, 1, FromTwo<QkvCluster>>(cluster)
                .tile::<m![QkvHeads % 3], 1, m![T % 8, QkvHeads % 3 = 1 # 3, Head]>(2);
            contramap::<_, { Transport::Tdma }, (), _>(device, (from, into));
        };
        if work.cache_write {
            last(device, turned, &mut self.key, 0);
            last(device, plain, &mut self.value, 1);
        }
        self
    }
}

/// This chip's attended rows as the output projection's codes: fills of 256 rows, by half head.
type HeadSpill = HbmTensor<
    f8e4m3,
    Chips,
    m![
        MaxRows / 256,
        { Symbol<LocalKvHeads> },
        Groups,
        Head / 64,
        MaxRows % 256,
        Head % 64
    ],
>;

/// Both chips' heads, by pair of fills.
type SharedSpill = HbmTensor<f8e4m3, Chips, m![MaxRows / 512, { Chips }, { PairHeads }]>;

/// The heads that one chip attended of a pair of fills.
type PairHeads = m![
    MaxRows % 512 / 256,
    { Symbol<LocalKvHeads> },
    Groups,
    Head / 64,
    MaxRows % 256,
    Head % 64
];

/// The bits of the lowest finite FP32 that BF16 holds, the score of a hidden key.
const LOWEST: u32 = 0xff7f_0000;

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

impl Chunk<'_> {
    /// The blocks of span `at` of `Keys` keys, read in place.
    fn span<Keys: AxisName>(
        &self,
        at: usize,
    ) -> HbmTensor<i32, Chips, m![{ Symbol<Keys> } / Block]> {
        type Spans<Keys> = m![{ Symbol<Pieces<causal::Reach<AttnWindows>, Keys>> }];
        // SAFETY: nothing writes the table.
        unsafe {
            self.pages
                .blocks
                .view()
                .relabel::<Chips, m![{ Spans<Keys> }, { Symbol<Keys> } / Block]>()
                .tile::<Spans<Keys>, 1, m![
                    { Spans<Keys> } = 1 # ({ Spans<Keys> }),
                    { Symbol<Keys> } / Block
                ]>(at)
                .alias()
        }
    }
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
            own: hbm(),
            all: hbm(),
            tail: hbm(),
        }
    }
}

/// The packets of a slice's rows of one fill, fetched two by two.
type FillPackets = Packets<
    m![{ RowElem<Wide> }, Hidden % 80 / 8],
    m![Hidden % 8],
    m![Hidden % 8],
    m![{ RowElem<Wide> }, Hidden % 80 / 16],
    m![Hidden % 16],
>;

/// A chunk without history: a block of queries waits in registers while keys and values stream
/// past it, which visits half as many pairs above the diagonal.
///
/// A slice holds four rows of one key-value head.
mod streamed {
    use super::LocalKvHeads as KvHeads;
    use super::*;

    axes![
        Blocks = 4,
        Queries = 512,
        Keys = 512,
        Limits = 3,
        // A head's channels, then 32 of ones, whose products carry the softmax mass.
        Channels = 160
    ];

    /// The planes of [`Excess`]: every key is visible, or those up to each row's own.
    const NONE: usize = 0;
    const DIAGONAL: usize = 1;

    const HIDDEN: Guard = Guard::set(0);

    type Cluster = m![KvHeads / 2];
    type Slices = m![KvHeads % 2, Queries / 4];
    type KeySlices = m![KvHeads % 2, Keys / 4];
    /// The rows of a block that a slice holds, as a contraction leaves them.
    type Rows = m![Queries % 2, Groups, Queries % 4 / 2];

    type Landed = DmTensor<f8e4m3, Chips, Cluster, KeySlices, m![Keys % 4, KeyValue, Head]>;
    type Key = DmTensor<bf16, Chips, Cluster, KeySlices, m![Head / 8, Keys % 4, Head % 8]>;
    type Values = DmTensor<bf16, Chips, Cluster, KeySlices, m![Keys % 4, Channels]>;
    type Scores = DmTensor<f32, Chips, Cluster, Slices, m![{ Rows }, Keys]>;
    type Tags = VrfTensor<i4, Chips, Cluster, Slices, m![{ Rows }, Keys]>;
    type Peak = DmTensor<f32, Chips, Cluster, Slices, m![{ Rows }, 1 # 2]>;
    type Top = VrfTensor<f32, Chips, Cluster, Slices, m![{ Rows }, 1 # 2]>;
    type Weights = DmTensor<bf16, Chips, Cluster, Slices, m![{ Rows }, Keys]>;
    type Product = DmTensor<f32, Chips, Cluster, Slices, m![Queries % 4, Groups, Channels]>;
    type Products =
        DmTensor<f32, Chips, Cluster, Slices, m![Blocks, Queries % 4, Groups, Channels]>;
    /// How far each key is past each row's bound.
    type Excess = DmTensor<i32, Chips, Cluster, Slices, m![Limits, Queries % 4, Keys]>;
    type Spaced = DmTensor<i32, Chips, Cluster, KeySlices, m![Keys % 4]>;
    type Spread = DmTensor<i32, Chips, Cluster, KeySlices, m![Keys % 4, Head]>;

    /// What stays in data memory between spans.
    struct State {
        queries: DmTensor<
            bf16,
            Chips,
            Cluster,
            Slices,
            m![Blocks, Queries % 2, Groups, Queries % 4 / 2, Head],
        >,
        keys: Key,
        values: Values,
        excess: Excess,
        peaks: DmTensor<f32, Chips, Cluster, Slices, m![Blocks, { Rows }, 1 # 2]>,
        products: Products,
    }

    impl State {
        fn load_queries(&mut self, device: &mut Device, chunk: &Chunk<'_>, block: usize) {
            let from = chunk
                .query
                .view()
                .relabel::<Chips, m![Blocks, Queries, KvHeads, Groups, Head]>()
                .tile::<m![Blocks], 1, m![Blocks = 1 # Blocks, Queries, KvHeads, Groups, Head]>(
                    block,
                );
            let into = self.queries.view_mut().tile::<m![Blocks], 1, m![
                Blocks = 1 #{!} Blocks,
                Queries % 2,
                Groups,
                Queries % 4 / 2,
                Head
            ]>(block);
            contramap::<_, { Transport::Tdma }, (), _>(device, (from, into));
        }

        fn decode_keys(&mut self, device: &mut Device, landed: &Landed) {
            map(
                device,
                Map::<DmTensor<bf16, _, _, _, m![Keys % 4, Head]>>::cast(),
                (tokens(landed, 0), self.keys.view_mut()),
            );
        }

        fn decode_values(&mut self, device: &mut Device, landed: &Landed) {
            map(
                device,
                Map::<DmTensor<bf16, _, _, _, m![Keys % 4, Head]>>::cast(),
                (tokens(landed, 1), channels(&mut self.values)),
            );
        }

        /// Keeps the peaks of a block as its running ones.
        fn keep(&mut self, device: &mut Device, peak: &Peak, block: usize) {
            let into = self
                .peaks
                .view_mut()
                .tile::<m![Blocks], 1, m![Blocks = 1 #{!} Blocks, { Rows }, 1 # 2]>(block);
            contramap::<
                DmTensor<_, _, _, _, m![{ Rows }, 1 # 2]>,
                { Transport::Direct(Tu::Main) },
                (),
                _,
            >(device, (peak.view(), into));
        }

        /// Sums the span's values and ones by `exp(scale * score - top)` of the keys each row sees.
        fn weigh(
            &self,
            device: &mut Device,
            scale: f32,
            (raw, hidden, top): (&Scores, &Tags, &Top),
        ) -> Product {
            type Order = m![Channels / 32, Keys / 4, Keys % 4];
            let weights = zip_with(
                device,
                ZipWith::<Weights>::eights(|x, (hidden, top)| {
                    let seen = x
                        .tagged(hidden)
                        .select(HIDDEN.into(), const { f32::from_bits(LOWEST) });
                    seen.fp(|seen| seen.mul_add(-scale, top).neg_exp())
                }),
                (raw.view(), (hidden, top)),
            );
            let weights = register::<
                TrfTensor<
                    bf16,
                    Chips,
                    Cluster,
                    Slices,
                    m![Queries % 2, Groups],
                    m![Queries % 4 / 2, Keys],
                >,
                _,
            >(device, weights.view());
            contract(
                device,
                Contract::<
                    Product,
                    { Transport::Switch(Tu::Main) },
                    Nest<
                        Routed<
                            Order,
                            Packets<
                                m![{ Order }, Channels % 32 / 16],
                                m![Channels % 16],
                                m![Channels % 16],
                                m![Channels / 32, Keys % 4],
                                m![Channels % 32],
                            >,
                        >,
                        Packets<m![{ Order }, Queries % 4 / 2], m![Channels % 32]>,
                        Packets<m![Channels / 32, Queries % 4 / 2], m![Channels % 32]>,
                        Packets<
                            m![
                                Channels / 32,
                                Queries % 4 / 2,
                                Queries % 2,
                                Groups,
                                Channels % 32 / 8
                            ],
                            m![Channels % 8],
                        >,
                    >,
                >::new(LaneMode::Sequential),
                (
                    (
                        self.values.view(),
                        SwitchConfig::Broadcast01 {
                            slice1: Keys::SIZE / 4,
                            slice0: 1,
                            time0: 4,
                        },
                    ),
                    &weights,
                    (),
                ),
            )
        }

        /// Adds the span in data memory to block `block`, then hands its products to `settle`.
        fn visit(
            &mut self,
            device: &mut Device,
            (span, block, limit): (usize, usize, usize),
            keep: bool,
            mut settle: impl FnMut(&mut Device, &Product, &mut Products),
        ) {
            let scale = f32::from_bits(SCALE as u32);
            let hidden: Tags = map(
                device,
                Map::<VrfTensor<i4, _, _, _, _>>::tags([
                    Cmp::Greater(0i32),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]),
                self.excess
                    .view()
                    .tile::<m![Limits], 1, m![Limits = 1 # Limits, Queries % 4, Keys]>(limit),
            );
            let queries = register::<
                TrfTensor<
                    bf16,
                    Chips,
                    Cluster,
                    Slices,
                    m![Queries % 2, Groups],
                    m![Queries % 4 / 2, Head],
                >,
                _,
            >(
                device,
                self.queries.view().tile::<m![Blocks], 1, m![
                    Blocks = 1 # Blocks,
                    Queries % 2,
                    Groups,
                    Queries % 4 / 2,
                    Head
                ]>(block),
            );
            let raw: Scores = contract(
                device,
                Contract::<
                    DmTensor<f32, _, _, _, _>,
                    { Transport::Switch(Tu::Main) },
                    Nest<
                        Routed<
                            m![Keys / 4, Head / 8],
                            Packets<
                                m![Keys / 4, Head / 8, Keys % 4 / 2],
                                m![Keys % 2, Head % 8],
                                m![Keys % 2, Head % 8],
                                m![Head / 8],
                                m![Keys % 4, Head % 8],
                            >,
                        >,
                        Packets<m![Keys / 4, Head / 8, Queries % 4 / 2], m![Keys % 4, Head % 8]>,
                        Packets<m![Keys / 4, Queries % 4 / 2], m![Keys % 4]>,
                        Packets<
                            m![Keys / 4, Queries % 4 / 2, Queries % 2, Groups],
                            m![Keys % 4 # 8],
                            m![Keys % 4],
                        >,
                    >,
                >::new(LaneMode::Sequential),
                (
                    (
                        self.keys.view(),
                        SwitchConfig::Broadcast01 {
                            slice1: Keys::SIZE / 4,
                            slice0: 1,
                            time0: Head::SIZE / 8,
                        },
                    ),
                    &queries,
                    (),
                ),
            );
            let peak: Peak = reduce(
                device,
                Reduce::<
                    { ReduceOp::Max },
                    DmTensor<f32, _, _, _, _>,
                    Along<Keys, Packets<m![{ Rows }, Keys / 8], m![Keys % 8]>, Rows, m![1 # 2]>,
                >::untagged(
                    |x| {
                        x.tagged(&hidden)
                            .select(HIDDEN.into(), const { f32::from_bits(LOWEST) })
                            .fours()
                            .mul(scale)
                    },
                    |peak| peak.pad(),
                ),
                raw.view(),
            );
            if span == 0 {
                let top = register::<Top, _>(device, peak.view());
                if keep {
                    self.keep(device, &peak, block);
                }
                let product = self.weigh(device, scale, (&raw, &hidden, &top));
                settle(device, &product, &mut self.products);
            } else {
                type Of = m![Blocks = 1 # Blocks, { Rows }, 1 # 2];
                let before =
                    register::<Top, _>(device, self.peaks.view().tile::<m![Blocks], 1, Of>(block));
                let raised = zip_with(
                    device,
                    ZipWith::<Peak>::eights(|x, before| x.plain().max(before)),
                    (peak.view(), &before),
                );
                let top = register::<Top, _>(device, raised.view());
                // What the block summed so far shrinks as its peak rises.
                let kept = zip_with(
                    device,
                    ZipWith::<Peak>::on(|x, top| x.sub(top).exp()),
                    (self.peaks.view().tile::<m![Blocks], 1, Of>(block), &top),
                );
                if keep {
                    self.keep(device, &raised, block);
                }
                let share = register::<
                    VrfTensor<f32, Chips, Cluster, Slices, m![Queries % 4, Groups, 1 # 8]>,
                    _,
                >(device, kept.view());
                let product = self.weigh(device, scale, (&raw, &hidden, &top));
                let decayed = zip_with(
                    device,
                    ZipWith::<Product>::on(|x, share| x.mul(share)),
                    (
                        self.products.view().tile::<m![Blocks], 1, m![
                            Blocks = 1 # Blocks,
                            Queries % 4,
                            Groups,
                            Channels
                        ]>(block),
                        &share,
                    ),
                );
                let sum = add_products(device, &decayed, &product);
                settle(device, &sum, &mut self.products);
            }
        }
    }

    /// The keys, or the values, of a span.
    fn tokens(
        landed: &Landed,
        kv: usize,
    ) -> DmTensorView<'_, f8e4m3, Chips, Cluster, KeySlices, m![Keys % 4, KeyValue = 1 # 2, Head]>
    {
        landed
            .view()
            .tile::<m![KeyValue], 1, m![Keys % 4, KeyValue = 1 # 2, Head]>(kv)
    }

    /// The channels of the values, without the ones after them.
    fn channels(
        values: &mut Values,
    ) -> DmTensorViewMut<'_, bf16, Chips, Cluster, KeySlices, m![Keys % 4, Head #{!} Channels]>
    {
        // SAFETY: a head's channels precede the ones.
        unsafe {
            values
                .view_mut()
                .reshape::<Chips, Cluster, KeySlices, m![Keys % 4, Head #{!} Channels]>()
        }
    }

    /// Loads the keys and values of span `span`.
    fn load_span(device: &mut Device, chunk: &Chunk<'_>, span: usize) -> Landed {
        let landed: DmTensor<
            f8e4m3,
            Chips,
            Cluster,
            m![KvHeads % 2, Keys / 16, Block / 4],
            m![Block % 4, KeyValue, Head],
        > = flat_map::<DmTensor<_, _, _, _, _>, (), _>(
            device,
            (
                // SAFETY: the host names each span's keys by blocks of the cache.
                unsafe { Entry::from_layer(chunk.cache) },
                &chunk.span::<Keys>(span),
            ),
        );
        // SAFETY: a block's 16 tokens are 4 slices x 4 tokens in `KeySlices`.
        unsafe { landed.reshape() }
    }

    /// How far each key is past the last live one, over its value channels, given positions `LAST`
    /// ahead.
    fn spread_dead<const LAST: i32>(device: &mut Device, shifted: &Spaced, grid: &mut Spread) {
        let distance = map(
            device,
            Map::<
                VrfTensor<i32, Chips, Cluster, KeySlices, m![Keys % 4, 1 # 8]>,
                Packets<m![Keys % 4], m![1 # 8]>,
            >::words(|x| x.sub_sat(LAST)),
            shifted.view(),
        );
        let mut zeros = alloc::<Spread>();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            (Fill::<0>, zeros.view_mut()),
        );
        zip_with(
            device,
            ZipWith::<DmTensor<i32, _, _, _, m![Keys % 4, Head]>>::words(|x, distance| {
                x.add_sat(distance)
            }),
            (zeros.view(), &distance, grid.view_mut()),
        );
    }

    /// Attends the chunk: span `s` ends block `s`, whose diagonal it holds, and adds to every later
    /// block. `beside` runs once the first span is on its way.
    pub(super) fn attend<const ROWS: usize, Beside>(
        device: &mut Device,
        chunk: Chunk<'_>,
        inv: &HbmTensor<f32, Chips, ScaleScalar>,
        beside: impl FnOnce(&mut Device) -> Beside,
    ) -> (Attended, Beside) {
        const WIDTH: usize = Keys::SIZE;
        const LAST: i32 = WIDTH as i32 - 1;
        const LAST_ODD: i32 = WIDTH as i32 - 2;
        type Plane = m![Limits = 1 #{!} Limits, Queries % 4, Keys];
        let positions = &chunk.pages.positions;
        let blocks = chunk
            .rows
            .div_ceil(WIDTH)
            .min(const { ROWS.div_ceil(WIDTH) });
        let partial = chunk.rows % WIDTH;
        let mut out = Attended::new();

        let mut state = State {
            queries: dm(),
            keys: dm(),
            excess: dm(),
            peaks: dm(),
            products: dm(),
            values: contramap::<Values, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                Fill::<{ ONE.to_bits() as u32 }>,
            ),
        };
        let inv = dma::<DmTensor<f32, Chips, Cluster, Slices, ScaleScalar>, _>(device, inv);
        let spaced = dma::<Spaced, _>(device, window::<Keys, WIDTH>(positions, 0));
        let placed = dma::<DmTensor<i32, Chips, Cluster, Slices, m![Queries % 4]>, _>(
            device,
            window::<Queries, WIDTH>(positions, 0),
        );
        let mut landed = load_span(device, &chunk, 0);
        state.load_queries(device, &chunk, 0);
        let beside = beside(device);
        let mut spread = dm::<i32, Chips, Cluster, Slices, m![Keys]>();
        contramap::<
            DmTensor<_, _, _, Slices, m![1]>,
            { Transport::Switch(Tu::Main) },
            Packets<m![Keys / 4], m![Keys % 4 # 8], m![Keys % 4], m![1], m![Keys % 4]>,
            _,
        >(
            device,
            (
                spaced.view(),
                SwitchConfig::Broadcast01 {
                    slice1: Keys::SIZE / 4,
                    slice0: 1,
                    time0: 1,
                },
                spread.view_mut(),
            ),
        );
        zip_with(
            device,
            ZipWith::<DmTensor<i32, _, _, _, m![Queries % 4, Keys]>>::words(|x, width| {
                x.sub_sat(width)
            }),
            (
                spread.view(),
                LAST,
                state.excess.view_mut().tile::<m![Limits], 1, Plane>(NONE),
            ),
        );
        let bound = map(
            device,
            Map::<
                VrfTensor<i32, Chips, Cluster, Slices, m![Queries % 4, 1 # 8]>,
                Packets<m![Queries % 4], m![1 # 8]>,
            >::words(|x| x.add(0)),
            placed.view(),
        );
        zip_with(
            device,
            ZipWith::<DmTensor<i32, _, _, _, m![Queries % 4, Keys]>>::words(|x, rows| {
                x.sub_sat(rows)
            }),
            (
                spread.view(),
                &bound,
                state
                    .excess
                    .view_mut()
                    .tile::<m![Limits], 1, Plane>(DIAGONAL),
            ),
        );

        let finish = |device: &mut Device, product: &Product, own: &mut HeadSpill, block: usize| {
            store_heads::<
                Blocks,
                Queries,
                Channels,
                _,
                _,
                _,
                _,
                m![Groups, Head / 64, Queries % 4, Head % 64],
            >(device, product, &inv, own, block);
        };
        for span in 0..(blocks - 1).min(const { ROWS.div_ceil(WIDTH) - 1 }) {
            state.decode_keys(device, &landed);
            state.decode_values(device, &landed);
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
                    state.load_queries(device, &chunk, block);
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
            landed = load_span(device, &chunk, span + 1);
        }
        let last = blocks - 1;
        state.decode_keys(device, &landed);
        if partial == 0 {
            state.decode_values(device, &landed);
        } else {
            // Keys after the last live row hold whatever the cache held.
            let at = WIDTH - partial;
            let odd = at % 2;
            let shifted = dma::<Spaced, _>(device, window::<Keys, WIDTH>(positions, at - odd));
            let mut grid = alloc::<Spread>();
            if odd == 0 {
                spread_dead::<LAST>(device, &shifted, &mut grid);
            } else {
                spread_dead::<LAST_ODD>(device, &shifted, &mut grid);
            }
            let dead = map(
                device,
                Map::<VrfTensor<i4, Chips, Cluster, KeySlices, m![Keys % 4, Head]>>::tags([
                    Cmp::Greater(0i32),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]),
                grid.view(),
            );
            zip_with(
                device,
                ZipWith::<DmTensor<bf16, _, _, _, m![Keys % 4, Head]>>::eights(|x, dead| {
                    x.tagged(dead).and(tag::imm(HIDDEN, 0.0f32))
                }),
                (tokens(&landed, 1), &dead, channels(&mut state.values)),
            );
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
}

/// A chunk with history: a span of keys and values waits in registers while blocks of queries stream
/// past it, which loads each key once for every query of the chunk.
///
/// A slice holds 64 keys of two key-value heads, one head in registers at a time.
mod resident {
    use super::LocalKvHeads as KvHeads;
    use super::*;

    axes![
        Blocks = 2,
        Queries = 1024,
        Keys = 2048,
        // A head's channels, then 16 of ones, whose sums are the softmax mass.
        Channels = 144
    ];

    /// The largest weight, so that a base sampled from a few keys cannot overflow the sums.
    const CEILING: f32 = 2.5e30;

    /// The levels of the slice tree that the slices of one span of keys fill.
    const KEY_LEVELS: usize = 5;

    const HIDDEN: Guard = Guard::set(0);
    const CLEARED: Guard = Guard::clear(0);
    const SECOND_CLEARED: Guard = Guard::clear(1);

    /// Gives every slice of a span the rows that its row slices hold.
    const SPREAD: SwitchConfig = SwitchConfig::Broadcast01 {
        slice1: Keys::SIZE / 64,
        slice0: 1,
        time0: 8,
    };

    type Cluster = m![KvHeads / 2];
    type Slices = m![Queries / 128, Keys / 64];
    type RowSlices = m![Queries / 128, Queries % 128 / 16, Groups];

    type Landed = DmTensor<
        f8e4m3,
        Chips,
        Cluster,
        m![8, Keys / 64],
        m![Keys % 64 / Block, Block, KeyValue, KvHeads % 2, Head],
    >;
    type Key = DmTensor<bf16, Chips, Cluster, Slices, m![KvHeads % 2, Keys % 64, Head]>;
    type Values = DmTensor<bf16, Chips, Cluster, Slices, m![KvHeads % 2, Channels, Keys % 64]>;
    type KeyRegister = TrfTensor<
        bf16,
        Chips,
        Cluster,
        Slices,
        m![Keys % 8],
        m![Keys % 64 / 16, Head / 16, Keys % 16 / 8, Head % 16],
    >;
    type ValueRegister = TrfTensor<
        bf16,
        Chips,
        Cluster,
        Slices,
        m![Channels % 8],
        m![Channels / 16, Keys % 64 / 16, Channels % 16 / 8, Keys % 16],
    >;
    type Query = DmTensor<bf16, Chips, Cluster, RowSlices, m![Queries % 16, Head]>;
    type Scores = DmTensor<bf16, Chips, Cluster, Slices, m![Groups, Queries % 128, Keys % 64]>;
    type Excess = DmTensor<i32, Chips, Cluster, Slices, m![Queries % 128, Keys % 64]>;
    type Tags = VrfTensor<i4, Chips, Cluster, Slices, m![Queries % 128, Keys % 64]>;
    type Peak = DmTensor<f32, Chips, Cluster, Slices, m![Groups, Queries % 128, 1 # 2]>;
    type Base = VrfTensor<f32, Chips, Cluster, Slices, m![Groups, Queries % 128, 1 # 2]>;
    type Weights =
        DmTensor<bf16, Chips, Cluster, Slices, m![KvHeads % 2, Groups, Queries % 128, Keys % 64]>;
    type Product =
        DmTensor<f32, Chips, Cluster, RowSlices, m![KvHeads % 2, Queries % 16, Channels]>;
    type Products =
        DmTensor<f32, Chips, Cluster, RowSlices, m![Blocks, KvHeads % 2, Queries % 16, Channels]>;

    /// The keys and values of a span.
    struct Span {
        keys: Key,
        values: Values,
    }

    impl Span {
        /// Loads the keys and values of span `at` as the cache holds them.
        fn load(device: &mut Device, chunk: &Chunk<'_>, at: usize, landed: &mut Landed) {
            flat_map::<DmTensor<_, _, _, _, _>, (), _>(
                device,
                (
                    // SAFETY: the host names each span's keys by blocks of the cache.
                    unsafe { Entry::from_layer(chunk.cache) },
                    &chunk.span::<Keys>(at),
                    landed.view_mut(),
                ),
            );
        }

        /// Casts a loaded span to BF16; what was never written reads as zero.
        fn decode(&mut self, device: &mut Device, landed: &Landed) {
            let turned = contramap::<
                DmTensor<f8e4m3, Chips, Cluster, Slices, m![KvHeads % 2, Head, Keys % 64]>,
                { Transport::Te(Tu::Main) },
                Columns<f8e4m3, m![KvHeads % 2], m![Head], m![Keys % 64]>,
                _,
            >(device, tokens(landed, 1));
            zip_with(
                device,
                ZipWith::<DmTensor<bf16, _, _, _, m![KvHeads % 2, Keys % 64, Head]>>::eights(
                    |x, ()| {
                        x.compared([
                            Cmp::Less(f32::INFINITY),
                            Cmp::Greater(f32::NEG_INFINITY),
                            Cmp::False,
                            Cmp::False,
                        ])
                        .and(tag::two_imm((CLEARED, 0.0f32), (SECOND_CLEARED, 0.0f32)))
                    },
                ),
                (tokens(landed, 0), (), self.keys.view_mut()),
            );
            // SAFETY: a head's channels precede the ones.
            let channels = unsafe {
                self.values.view_mut().reshape::<Chips, Cluster, Slices, m![
                    KvHeads % 2,
                    Head #{!} Channels,
                    Keys % 64
                ]>()
            };
            zip_with(
                device,
                ZipWith::<DmTensor<bf16, _, _, _, m![KvHeads % 2, Head, Keys % 64]>>::eights(
                    |x, ()| {
                        x.compared([
                            Cmp::Less(f32::INFINITY),
                            Cmp::Greater(f32::NEG_INFINITY),
                            Cmp::False,
                            Cmp::False,
                        ])
                        .and(tag::two_imm((CLEARED, 0.0f32), (SECOND_CLEARED, 0.0f32)))
                    },
                ),
                (turned.view(), (), channels),
            );
        }

        fn register_keys(&self, device: &mut Device, head: usize) -> KeyRegister {
            let keys = self.keys.view();
            register(
                device,
                keys.tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Keys % 64, Head]>(head),
            )
        }

        fn register_values(&self, device: &mut Device, head: usize) -> ValueRegister {
            let values = self.values.view();
            register(
                device,
                values
                    .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Channels, Keys % 64]>(head),
            )
        }
    }

    /// The running state of every query block between spans.
    struct Running {
        peaks: DmTensor<
            f32,
            Chips,
            Cluster,
            Slices,
            m![Blocks, KvHeads % 2, Groups, Queries % 128, 1 # 2],
        >,
        products: Products,
    }

    impl Running {
        /// Keeps the peaks of a block's head as the base of its later spans.
        fn keep(&mut self, device: &mut Device, peak: &Peak, (block, head): (usize, usize)) {
            let into = self
                .peaks
                .view_mut()
                .tile::<m![Blocks], 1, m![
                    Blocks = 1 #{!} Blocks,
                    KvHeads % 2,
                    Groups,
                    Queries % 128,
                    1 # 2
                ]>(block)
                .tile::<m![KvHeads % 2], 1, m![
                    Blocks = 1 #{!} Blocks,
                    KvHeads % 2 = 1 #{!} 2,
                    Groups,
                    Queries % 128,
                    1 # 2
                ]>(head);
            contramap::<
                DmTensor<_, _, _, _, m![Groups, Queries % 128, 1 # 2]>,
                { Transport::Direct(Tu::Main) },
                (),
                _,
            >(device, (peak.view(), into));
        }

        /// The base that a block's head kept.
        fn base(&self, device: &mut Device, (block, head): (usize, usize)) -> Base {
            let from = self
                .peaks
                .view()
                .tile::<m![Blocks], 1, m![
                    Blocks = 1 # Blocks,
                    KvHeads % 2,
                    Groups,
                    Queries % 128,
                    1 # 2
                ]>(block)
                .tile::<m![KvHeads % 2], 1, m![
                    Blocks = 1 # Blocks,
                    KvHeads % 2 = 1 # 2,
                    Groups,
                    Queries % 128,
                    1 # 2
                ]>(head);
            register(device, from)
        }

        /// Adds a later span's products to those of the block before it.
        fn add(&self, device: &mut Device, block: usize, product: &Product) -> Product {
            let before = contramap::<Product, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                self.products.view().tile::<m![Blocks], 1, m![
                    Blocks = 1 # Blocks,
                    KvHeads % 2,
                    Queries % 16,
                    Channels
                ]>(block),
            );
            add_products(device, &before, product)
        }
    }

    /// The positions of a span's keys and a block's rows, from the smaller of their starts.
    struct Limits {
        keys: DmTensor<i32, Chips, Cluster, Slices, m![Keys % 64]>,
        rows: DmTensor<i32, Chips, Cluster, Slices, m![Queries % 128]>,
        /// Whether each starts one after the even position it was loaded from.
        odd: (bool, bool),
    }

    impl Limits {
        #[inline]
        fn land(device: &mut Device, pages: &AttnPages, (keys, rows): (usize, usize)) -> Self {
            let base = keys.min(rows);
            let (keys, rows) = (keys - base, rows - base);
            Self {
                keys: dma(
                    device,
                    window::<Keys, { Keys::SIZE }>(&pages.positions, keys - keys % 2),
                ),
                rows: dma(
                    device,
                    window::<Queries, { Queries::SIZE }>(&pages.positions, rows - rows % 2),
                ),
                odd: (keys % 2 == 1, rows % 2 == 1),
            }
        }

        /// Tags the keys after each row.
        #[inline]
        fn tag(&self, device: &mut Device, zeros: &Excess) -> Tags {
            let (mut keys, mut rows) = (dm(), dm());
            shift(device, &self.keys, self.odd.0, &mut keys);
            let keys = register::<VrfTensor<i32, Chips, Cluster, Slices, m![Keys % 64]>, _>(
                device,
                keys.view(),
            );
            shift(device, &self.rows, self.odd.1, &mut rows);
            let bound = register::<
                VrfTensor<i32, Chips, Cluster, Slices, m![Queries % 128, 1 # 8]>,
                _,
            >(device, rows.view());
            let grid = zip_with(
                device,
                ZipWith::<Excess>::words(|x, keys| x.add(keys)),
                (zeros.view(), &keys),
            );
            let excess = zip_with(
                device,
                ZipWith::<Excess>::words(|x, rows| x.sub_sat(rows)),
                (grid.view(), &bound),
            );
            map(
                device,
                Map::<Tags>::tags([Cmp::Greater(0i32), Cmp::False, Cmp::False, Cmp::False]),
                excess.view(),
            )
        }
    }

    /// A row pair, once for each quarter of the keys, in every slice that holds keys.
    type Stream = m![
        Queries % 16 / 2,
        Keys % 64 / 16,
        Queries % 128 / 16,
        Groups,
        Head / 16
    ];
    type Sums = m![
        Queries % 16 / 2,
        Keys % 64 / 16,
        Queries % 128 / 16,
        Groups,
        Keys % 16 / 8
    ];

    /// The product of every query of a block with the keys in registers, stored in `Dst`.
    type Scoring<Dst> = Contract<
        Dst,
        { Transport::Switch(Tu::Main) },
        Nest<
            Routed<
                Stream,
                Packets<
                    m![{ Stream }, Queries % 2],
                    m![Head % 16],
                    m![Head % 16],
                    m![Queries % 16 / 2, Keys % 64 / 16, Head / 16],
                    m![Queries % 2, Head % 16],
                >,
            >,
            Packets<m![{ Stream }, Keys % 16 / 8], m![Queries % 2, Head % 16]>,
            Packets<Sums, m![Queries % 2]>,
            Packets<m![{ Sums }, Queries % 2], m![Keys % 8]>,
        >,
    >;

    /// One query block over one span.
    struct Visit<'a> {
        span: &'a Span,
        /// The block's rows by head.
        queries: [Query; 2],
        at: usize,
        block: usize,
        /// Whether this is the block's last span.
        ends: bool,
    }

    impl Visit<'_> {
        fn run(
            &self,
            device: &mut Device,
            chunk: &Chunk<'_>,
            running: &mut Running,
            mut settle: impl FnMut(&mut Device, &Product, &mut Products),
        ) {
            let start = chunk.history + self.block * Queries::SIZE;
            let keys = self.at * Keys::SIZE;
            // Whether every key of the span is before the block's first row.
            let whole = keys + Keys::SIZE <= start;
            if self.at == 0 {
                if whole {
                    let product = self.attend_sampled(device, running);
                    settle(device, &product, &mut running.products);
                } else {
                    let limits = Limits::land(device, chunk.pages, (keys, start));
                    let product = self.attend_first(device, &limits, running);
                    settle(device, &product, &mut running.products);
                }
            } else {
                if whole {
                    let product = self.attend_whole(device, running);
                    let sum = running.add(device, self.block, &product);
                    settle(device, &sum, &mut running.products);
                } else {
                    let limits = Limits::land(device, chunk.pages, (keys, start));
                    let product = self.attend_later(device, &limits, running);
                    let sum = running.add(device, self.block, &product);
                    settle(device, &sum, &mut running.products);
                }
            }
        }

        /// A block's first span, all of whose keys it sees: a sample of them sets the softmax base.
        #[inline]
        fn attend_sampled(&self, device: &mut Device, running: &mut Running) -> Product {
            type Sampled =
                DmTensor<bf16, Chips, Cluster, Slices, m![Groups, Queries % 128, Keys % 16]>;
            type Stream = m![Queries % 16 / 2, Queries % 128 / 16, Groups, Head / 16];
            type Sums = m![Queries % 16 / 2, Queries % 128 / 16, Groups, Keys % 16 / 8];
            let scale = f32::from_bits(SCALE as u32);
            let mut weights = alloc::<Weights>();
            let mut product = alloc::<Product>();
            #[unroll]
            for head in 0..2 {
                // The first sixteen keys that a slice holds.
                let sample = register::<
                    TrfTensor<
                        bf16,
                        Chips,
                        Cluster,
                        Slices,
                        m![Keys % 8],
                        m![Head / 16, Keys % 16 / 8, Head % 16],
                    >,
                    _,
                >(
                    device,
                    self.span
                        .keys
                        .view()
                        .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Keys % 64, Head]>(head)
                        .tile::<m![Keys % 64 / 16], 1, m![
                            KvHeads % 2 = 1 # 2,
                            Keys % 64 / 16 = 1 # 4,
                            Keys % 16,
                            Head
                        ]>(0),
                );
                let raw = contract(
                    device,
                    Contract::<
                        Sampled,
                        { Transport::Switch(Tu::Main) },
                        Nest<
                            Routed<
                                Stream,
                                Packets<
                                    m![{ Stream }, Queries % 2],
                                    m![Head % 16],
                                    m![Head % 16],
                                    m![Queries % 16 / 2, Head / 16],
                                    m![Queries % 2, Head % 16],
                                >,
                            >,
                            Packets<m![{ Stream }, Keys % 16 / 8], m![Queries % 2, Head % 16]>,
                            Packets<Sums, m![Queries % 2]>,
                            Packets<m![{ Sums }, Queries % 2], m![Keys % 8]>,
                        >,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain().fp(|x| x.mul(scale))
                    }),
                    ((self.queries[head].view(), SPREAD), &sample, ()),
                );
                let values = self.span.register_values(device, head);
                let key = self.span.register_keys(device, head);
                let peak = reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Max },
                        Peak,
                        Along<
                            Keys,
                            Packets<m![Groups, Queries % 128, Keys % 16 / 8], m![Keys % 8]>,
                            m![Groups, Queries % 128],
                            m![1 # 2],
                        >,
                    >::on(|x| x.fours(), |x| x.pad()),
                    raw.view(),
                );
                let peak = span_peak(device, &peak);
                if !self.ends {
                    running.keep(device, &peak, (self.block, head));
                }
                let base = register::<Base, _>(device, peak.view());
                let operands = (&self.queries[head], &key, &base);
                score_visible(device, scale, operands, (&mut weights, head));
                weigh(device, (&weights, head), values, &mut product);
            }
            product
        }

        /// A block's later span, all of whose keys it sees.
        #[inline]
        fn attend_whole(&self, device: &mut Device, running: &Running) -> Product {
            let Self {
                span,
                queries,
                block,
                ..
            } = self;
            let scale = f32::from_bits(SCALE as u32);
            let mut weights = alloc::<Weights>();
            let mut product = alloc::<Product>();
            let key = span.register_keys(device, 0);
            let base = running.base(device, (*block, 0));
            let values = span.register_values(device, 0);
            let operands = (&queries[0], &key, &base);
            score_visible(device, scale, operands, (&mut weights, 0));
            let key = span.register_keys(device, 1);
            weigh(device, (&weights, 0), values, &mut product);
            let base = running.base(device, (*block, 1));
            let values = span.register_values(device, 1);
            let operands = (&queries[1], &key, &base);
            score_visible(device, scale, operands, (&mut weights, 1));
            weigh(device, (&weights, 1), values, &mut product);
            product
        }

        /// A block's first span when it holds keys the block must not see.
        #[inline]
        fn attend_first(
            &self,
            device: &mut Device,
            limits: &Limits,
            running: &mut Running,
        ) -> Product {
            let Self { span, queries, .. } = self;
            let scale = f32::from_bits(SCALE as u32);
            let mut weights = alloc::<Weights>();
            let mut product = alloc::<Product>();
            let key = span.register_keys(device, 0);
            let values = span.register_values(device, 0);
            let zeros = register::<Excess, _>(device, Fill::<0>);
            let raw = score(device, scale, &queries[0], &key);
            let tags = limits.tag(device, &zeros);
            let key = span.register_keys(device, 1);
            let mut exponentiate =
                |device: &mut Device, raw: &Scores, weights: &mut Weights, head: usize| {
                    let peak = visible_peak(device, raw, &tags);
                    let peak = span_peak(device, &peak);
                    visible_exponents(device, (raw, &tags, &peak), (weights, head));
                    if !self.ends {
                        running.keep(device, &peak, (self.block, head));
                    }
                };
            exponentiate(device, &raw, &mut weights, 0);
            weigh(device, (&weights, 0), values, &mut product);
            let values = span.register_values(device, 1);
            let raw = score(device, scale, &queries[1], &key);
            exponentiate(device, &raw, &mut weights, 1);
            weigh(device, (&weights, 1), values, &mut product);
            product
        }

        /// A block's later span when it holds keys the block must not see.
        #[inline]
        fn attend_later(&self, device: &mut Device, limits: &Limits, running: &Running) -> Product {
            let Self {
                span,
                queries,
                block,
                ..
            } = self;
            let scale = f32::from_bits(SCALE as u32);
            let mut weights = alloc::<Weights>();
            let mut product = alloc::<Product>();
            let key = span.register_keys(device, 0);
            let base = running.base(device, (*block, 0));
            let values = span.register_values(device, 0);
            let zeros = register::<Excess, _>(device, Fill::<0>);
            let raw = score_hidden(device, scale, (&queries[0], &key, &base));
            let tags = limits.tag(device, &zeros);
            let key = span.register_keys(device, 1);
            clear_hidden(device, (&raw, &tags), (&mut weights, 0));
            weigh(device, (&weights, 0), values, &mut product);
            let base = running.base(device, (*block, 1));
            let values = span.register_values(device, 1);
            let raw = score_hidden(device, scale, (&queries[1], &key, &base));
            clear_hidden(device, (&raw, &tags), (&mut weights, 1));
            weigh(device, (&weights, 1), values, &mut product);
            product
        }
    }

    /// Copies positions, each one later where `odd`.
    #[inline]
    fn shift<E: M>(
        device: &mut Device,
        positions: &DmTensor<i32, Chips, Cluster, Slices, E>,
        odd: bool,
        moved: &mut DmTensor<i32, Chips, Cluster, Slices, E>,
    ) {
        if odd {
            zip_with(
                device,
                ZipWith::<DmTensor<i32, _, _, _, E>>::words(|x, ()| x.add(1)),
                (positions.view(), (), moved.view_mut()),
            );
        } else {
            contramap::<DmTensor<_, _, _, _, E>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                (positions.view(), moved.view_mut()),
            );
        }
    }

    /// The keys, or the values, of a span.
    fn tokens(
        landed: &Landed,
        kv: usize,
    ) -> DmTensorView<
        '_,
        f8e4m3,
        Chips,
        Cluster,
        Slices,
        m![Keys % 64, KeyValue = 1 # 2, KvHeads % 2, Head],
    > {
        // SAFETY: the blocks of a slice's 64 keys lie together.
        unsafe {
            landed
                .view()
                .reshape::<Chips, Cluster, Slices, m![Keys % 64, KeyValue, KvHeads % 2, Head]>()
        }
        .tile::<m![KeyValue], 1, m![Keys % 64, KeyValue = 1 # 2, KvHeads % 2, Head]>(kv)
    }

    fn score(device: &mut Device, scale: f32, query: &Query, key: &KeyRegister) -> Scores {
        contract(
            device,
            Scoring::<Scores>::then(LaneMode::Interleaved, |x| x.plain().fp(|x| x.mul(scale))),
            ((query.view(), SPREAD), key, ()),
        )
    }

    /// Writes `exp(scale * score - base)` as the weights of head `head`, all of whose keys are
    /// visible.
    fn score_visible(
        device: &mut Device,
        scale: f32,
        (query, key, base): (&Query, &KeyRegister, &Base),
        (weights, head): (&mut Weights, usize),
    ) {
        contract(
            device,
            Scoring::<Weights>::then(LaneMode::Interleaved, |x| {
                let weights = x.plain().fp(|x| x.mul_add(-scale, base).neg_exp());
                weights.min(CEILING)
            }),
            ((query.view(), SPREAD), key, head_mut(weights, head)),
        );
    }

    /// `exp(scale * score - base)` of every key, before [`clear_hidden`] zeroes those a query must not
    /// see.
    fn score_hidden(
        device: &mut Device,
        scale: f32,
        (query, key, base): (&Query, &KeyRegister, &Base),
    ) -> Scores {
        contract(
            device,
            Scoring::<Scores>::then(LaneMode::Interleaved, |x| {
                let weights = x.plain().fp(|x| x.mul_add(-scale, base).neg_exp());
                weights.min(CEILING)
            }),
            ((query.view(), SPREAD), key, ()),
        )
    }

    /// Largest of the slices' peaks, in every slice of the span.
    fn span_peak(device: &mut Device, local: &Peak) -> Peak {
        reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                Peak,
                reduce::Slices<Packets<m![Groups, Queries % 128 / 4], m![Queries % 4, 1 # 2]>>,
            >::new()
            .within(KEY_LEVELS),
            local.view(),
        )
    }

    /// Largest score of each query over the keys it sees in a slice.
    fn visible_peak(device: &mut Device, scores: &Scores, tags: &Tags) -> Peak {
        let mut local = alloc::<Peak>();
        #[unroll]
        for at in 0..4 {
            let into = local
                .view_mut()
                .tile::<m![Groups], 1, m![Groups = 1 #{!} 4, Queries % 128, 1 # 2]>(at);
            reduce(
                device,
                Reduce::<
                    { ReduceOp::Max },
                    Peak,
                    Along<
                        Keys,
                        Packets<m![Queries % 128, Keys % 64 / 8], m![Keys % 8]>,
                        m![Queries % 128],
                        m![1 # 2],
                    >,
                >::untagged(
                    |x| {
                        x.tagged(tags)
                            .select(HIDDEN.into(), f32::from_bits(LOWEST))
                            .fours()
                    },
                    |m| m.pad(),
                ),
                (group(scores, at), into),
            );
        }
        local
    }

    /// Writes `exp(score - peak)` of the keys each query sees as the weights of head `head`.
    fn visible_exponents(
        device: &mut Device,
        (scores, tags, peak): (&Scores, &Tags, &Peak),
        (weights, head): (&mut Weights, usize),
    ) {
        let top_of = |device: &mut Device, at: usize| {
            register::<VrfTensor<f32, Chips, Cluster, Slices, m![Queries % 128, 1 # 2]>, _>(
                device,
                peak.view()
                    .tile::<m![Groups], 1, m![Groups = 1 # 4, Queries % 128, 1 # 2]>(at),
            )
        };
        let tops = [
            top_of(device, 0),
            top_of(device, 1),
            top_of(device, 2),
            top_of(device, 3),
        ];
        #[expect(
            clippy::needless_range_loop,
            reason = "device unrolling requires indexed loops"
        )]
        #[unroll]
        for at in 0..4 {
            zip_with(
                device,
                ZipWith::<DmTensor<bf16, Chips, Cluster, Slices, m![Queries % 128, Keys % 64]>>::eights(
                    |x, (tags, top)| {
                        x.tagged(tags)
                            .select(HIDDEN.into(), f32::from_bits(LOWEST)).fp(|x| x
                            .sub(top)
                            .exp())
                            .min(CEILING)
                    },
                ),
                (
                    group(scores, at),
                    (tags, &tops[at]),
                    group_mut(weights, (head, at)),
                ),
            );
        }
    }

    /// Writes the weights of head `head` with those of hidden keys zeroed.
    fn clear_hidden(
        device: &mut Device,
        (raw, tags): (&Scores, &Tags),
        (weights, head): (&mut Weights, usize),
    ) {
        #[unroll]
        for at in 0..4 {
            zip_with(
                device,
                ZipWith::<DmTensor<bf16, Chips, Cluster, Slices, m![Queries % 128, Keys % 64]>>::eights(
                    |x, tags| x.tagged(tags).select(HIDDEN.into(), 0.0f32),
                ),
                (group(raw, at), tags, group_mut(weights, (head, at))),
            );
        }
    }

    /// Sums a span's values and ones by the weights of head `head`.
    fn weigh(
        device: &mut Device,
        (weights, head): (&Weights, usize),
        values: ValueRegister,
        product: &mut Product,
    ) {
        type Fetch = m![
            Queries % 16,
            Channels / 16,
            Queries % 128 / 16,
            Groups / 2,
            Keys % 64 / 16
        ];
        type Totals = m![
            Queries % 16,
            Channels / 16,
            Queries % 128 / 16,
            Groups / 2,
            Channels % 16 / 8
        ];
        let weights = weights.view().tile::<m![KvHeads % 2], 1, m![
            KvHeads % 2 = 1 # 2,
            Groups,
            Queries % 128,
            Keys % 64
        ]>(head);
        let product = product
            .view_mut()
            .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 #{!} 2, Queries % 16, Channels]>(head);
        contract(
            device,
            Contract::<
                Product,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![{ Fetch }, Groups % 2],
                        m![Keys % 16],
                        m![Keys % 16],
                        Fetch,
                        m![Groups % 2, Keys % 16],
                    >,
                    Packets<m![{ Fetch }, Channels % 16 / 8], m![Groups % 2, Keys % 16]>,
                    Packets<Totals, m![Groups % 2]>,
                    Packets<m![{ Totals }, Groups % 2], m![Channels % 8]>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.reduce_slices::<{ ReduceOp::Sum }, _, m![Queries % 16, Channels / 8]>()
            }),
            (weights, &values, product),
        );
    }

    fn head_mut(
        weights: &mut Weights,
        head: usize,
    ) -> DmTensorViewMut<
        '_,
        bf16,
        Chips,
        Cluster,
        Slices,
        m![KvHeads % 2 = 1 #{!} 2, Groups, Queries % 128, Keys % 64],
    > {
        weights.view_mut().tile::<m![KvHeads % 2], 1, m![
            KvHeads % 2 = 1 #{!} 2,
            Groups,
            Queries % 128,
            Keys % 64
        ]>(head)
    }

    fn group(
        scores: &Scores,
        at: usize,
    ) -> DmTensorView<'_, bf16, Chips, Cluster, Slices, m![Groups = 1 # 4, Queries % 128, Keys % 64]>
    {
        scores
            .view()
            .tile::<m![Groups], 1, m![Groups = 1 # 4, Queries % 128, Keys % 64]>(at)
    }

    fn group_mut(
        weights: &mut Weights,
        (head, group): (usize, usize),
    ) -> DmTensorViewMut<
        '_,
        bf16,
        Chips,
        Cluster,
        Slices,
        m![KvHeads % 2 = 1 #{!} 2, Groups = 1 #{!} 4, Queries % 128, Keys % 64],
    > {
        head_mut(weights, head).tile::<m![Groups], 1, m![
            KvHeads % 2 = 1 #{!} 2,
            Groups = 1 #{!} 4,
            Queries % 128,
            Keys % 64
        ]>(group)
    }

    /// Loads a block's rows by head.
    #[inline]
    fn load_queries(device: &mut Device, chunk: &Chunk<'_>, block: usize) -> [Query; 2] {
        let load = |device: &mut Device, head: usize| {
            dma::<Query, _>(
                device,
                chunk
                    .query
                    .view()
                    .tile::<m![MaxRows], { Queries::SIZE }, m![
                        MaxRows = 1024 # MaxRows,
                        KvHeads,
                        Groups,
                        Head
                    ]>(block * Queries::SIZE)
                    .relabel::<Chips, m![Queries # MaxRows, KvHeads, Groups, Head]>()
                    .tile::<m![KvHeads % 2], 1, m![
                        Queries # MaxRows,
                        KvHeads / 2,
                        KvHeads % 2 = 1 # 2,
                        Groups,
                        Head
                    ]>(head),
            )
        };
        [load(device, 0), load(device, 1)]
    }

    /// Attends the chunk, every block over each span up to the one that holds its last row.
    pub(super) fn attend<const ROWS: usize>(
        device: &mut Device,
        chunk: Chunk<'_>,
        inv: &HbmTensor<f32, Chips, ScaleScalar>,
    ) -> Attended {
        const SPAN: usize = Keys::SIZE;
        const BLOCK: usize = Queries::SIZE;
        let Chunk { rows, history, .. } = chunk;
        let pairs = rows.div_ceil(2 * Wide::SIZE);
        let blocks = rows.div_ceil(BLOCK).min(const { ROWS.div_ceil(BLOCK) });
        let spans = (history + rows)
            .div_ceil(SPAN)
            .min(causal::Reach::<AttnWindows>::SIZE / SPAN);
        let ahead = history.div_ceil(BLOCK);
        let mut out = Attended::new();

        let inv = dma::<DmTensor<f32, Chips, Cluster, RowSlices, ScaleScalar>, _>(device, inv);
        let mut landed = alloc::<Landed>();
        Span::load(device, &chunk, 0, &mut landed);
        let mut loaded = Span {
            keys: alloc::<Key>(),
            values: register(device, Fill::<{ ONE.to_bits() as u32 }>),
        };
        let mut running = Running {
            peaks: dm(),
            products: dm(),
        };

        let finish = |device: &mut Device, product: &Product, own: &mut HeadSpill, block: usize| {
            store_heads::<
                Blocks,
                Queries,
                Channels,
                _,
                _,
                _,
                _,
                m![KvHeads % 2, Head / 64, Queries % 16, Head % 64],
            >(device, product, &inv, own, block);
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
                    loaded.decode(device, &landed);
                }
                let queries = load_queries(device, &chunk, block);
                if at == 0 {
                    Span::load(device, &chunk, span + 1, &mut landed);
                }
                let visit = Visit {
                    span: &loaded,
                    queries,
                    at: span,
                    block,
                    ends: ends(block) == span,
                };
                visit.run(device, &chunk, &mut running, |device, product, held| {
                    if ends(block) == span {
                        finish(device, product, &mut out.own, block);
                    } else {
                        keep_product(device, product, held, block);
                    }
                });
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
                loaded.decode(device, &landed);
            }
            let visit = Visit {
                span: &loaded,
                queries: load_queries(device, &chunk, block),
                at: span,
                block,
                ends: true,
            };
            visit.run(device, &chunk, &mut running, |device, product, _| {
                finish(device, product, &mut out.own, block);
            });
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
}

impl<const L: usize> Layers<(Depth<L>, Dram)> {
    /// Layer `l` of a launch of one tile.
    #[allow(clippy::too_many_arguments)]
    fn run<'c, T: AxisName>(
        &self,
        device: &mut Device,
        rows: usize,
        causal_rows: usize,
        history: usize,
        l: usize,
        res: NormDmT<bf16, T>,
        coded: NormDmT<f8e4m3, T>,
        rot_low: &RotRows,
        rot_high: &RotRows,
        cache: CachePool<'c>,
        slots: &SlotTable,
        items: &DecodeItems,
        shape: &DecodeShape,
        pages: &AttnPages,
    ) -> (NormDmT<bf16, T>, NormDmT<f8e4m3, T>, CachePool<'c>) {
        let qkv_w_hbm = Depth::layer(&self.qkv_codes, l);
        let qkv_sc_hbm = Depth::layer(&self.qkv_scale, l);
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
        let turns = |device: &mut Device, rows: &RotRows| {
            type All<T> = Symbol<Tiles<MaxRows, T>>;
            dma::<Turns<Chips, QkvCluster, QkvRed<T>, Symbol<OneFill>, T, Head>, _>(
                device,
                rows.view()
                    .relabel::<Chips, m![{ All<T> }, T, Head]>()
                    .tile::<All<T>, 1, m![{ All<T> } = 1 # ({ All<T> }), T, Head]>(0)
                    .relabel::<Chips, m![OneFill # ({ All<T> }), T, Head]>(),
            )
        };
        let low = turns(device, rot_low);
        let high = turns(device, rot_high);
        let o_sc_dm = dma::<OScaleDm<T>, _>(device, &Depth::layer(&self.o_scale, l));
        let o_w = dma::<OWeightDm, _>(device, &Depth::layer(&self.o_codes, l));
        let turned = rotate(device, (&qkv_dm, (&low, &high), 0));
        let heads = HeadRows::<MaxRows>::new().store::<T>(device, WORK, 0, (&turned, &qkv_dm));
        let cache = Scatter.forward(
            device,
            (cache, slots, (&heads.key, &heads.value), (l, 0..rows)),
        );

        let o_rep = if causal_rows == 0 {
            let out =
                DotProduct::<PhantomData<(LocalKvHeads, Groups, Head)>, F32<SCALE>>::default()
                    .forward(device, (&heads.first(), &cache, (items, shape), l));
            let attn_dm = dma::<AttnOutDmT<bf16, T>, _>(device, (&out, 0usize));
            let o_inv_dm = dma::<AttnInvDmT<T>, _>(device, &Depth::layer(&self.o_inv, l));
            let o_inv_vrf = register::<AttnInvVrfT<T>, _>(device, &o_inv_dm);
            let attn_fp8 = map(
                device,
                Map::<
                    AttnOutDmT<f8e4m3, T>,
                    Packets<
                        m![{ RowElem<T> }, Head % 64 / 8],
                        m![Head % 8],
                        m![Head % 8],
                        m![{ RowElem<T> }, Head % 64 / 16],
                        m![Head % 16],
                    >,
                >::on(|x| x.fp(|x| x.mul(&o_inv_vrf))),
                attn_dm.view(),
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
            let inv = Depth::layer(&self.o_inv, l);
            let attended = if history == 0 {
                streamed::attend::<{ Wide::SIZE }, _>(device, chunk, &inv, |_| ()).0
            } else {
                resident::attend::<{ Wide::SIZE }>(device, chunk, &inv)
            };
            load_heads::<T>(device, &attended.tail, 0)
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
        let res1 = add(device, (res.view(), o_res_dm.view()));
        let post_w = Depth::layer(&self.post_norm, l);
        let mlp_inv = Depth::layer(&self.mlp_inv, l);
        let mlp_coded = rms_norm_encode::<T>(device, &res1, &post_w, &mlp_inv);

        let gate_sc_hbm = Depth::layer(&self.gate_scale, l);
        let up_sc_hbm = Depth::layer(&self.up_scale, l);
        let down_inv_hbm = Depth::layer(&self.down_inv, l);
        let down_sc_hbm = Depth::layer(&self.down_scale, l);
        let gate_hbm = Depth::layer(&self.gate_codes, l);
        let up_hbm = Depth::layer(&self.up_codes, l);
        let down_hbm = Depth::layer(&self.down_codes, l);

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
        let sw = swiglu(device, (&g, &u));
        let down_inv_vrf = register::<MlpScaleVrf<T>, _>(device, &down_inv_dm);
        let q: MlpProdDm<T> = encode_product::<{ Tu::Main }, T>(device, &sw, &down_inv_vrf);
        let down_spill = dma::<MlpDownSpillTile<T>, _>(device, &q);

        let down_rep = dma::<DownRepDm<T>, _>(device, &down_spill);
        let down_sc = register::<DownScaleVrf<T>, _>(device, &down_sc_dm);
        let down_trf = register::<DownTrf<T>, _>(device, &down_rep);
        let d = contract(
            device,
            Contract::<DownOutDm<T>, { Transport::Direct(Tu::Main) }>::new(),
            (&down_trf, &down_w, &down_sc),
        );
        // The half of the sums each chip keeps: chip `c` keeps cluster `c`.
        let down_own: DownOwnTile<T> = {
            let mut own = hbm();
            // A call for each chip: the device compiler refuses these chip tiles in an unrolled loop.
            let mut copy = |chip: usize| {
                let from = d
                    .view()
                    .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
                    .cluster_tile::<DownOwner, 1, FromTwo<DownOwner>>(chip);
                let into = own.view_mut().chip_tile::<Chips, 1, IntoTwo<Chips>>(chip);
                contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, (from, into));
            };
            copy(0);
            copy(1);
            own
        };
        // The half each chip gives away, on both chips, in the slot of its sender.
        let down_peer = {
            let mut sent: DmTensor<bf16, Chips, m![1 # 2], DownRed<T>, m![T % 8, Hidden % 640]> =
                dm();
            let mut copy = |chip: usize| {
                let from = d
                    .view()
                    .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
                    .cluster_tile::<DownOwner, 1, FromTwo<DownOwner>>(1 - chip);
                let into = sent.view_mut().chip_tile::<Chips, 1, IntoTwo<Chips>>(chip);
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    (from, into),
                );
            };
            copy(0);
            copy(1);
            let mut slots = alloc::<DownPeerTile<T>>();
            // SAFETY: each sender writes only its own slot, on both chips.
            let every = unsafe {
                slots
            .view_mut()
            .reshape::<Broadcast<2>, m![{ Chips }, { DownBlocks }, T / 8, T % 8, Hidden % 640]>()
            };
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(
                device,
                (sent.view(), every),
            );
            slots
        };

        let s0 = dma::<NormDmT<bf16, T>, _>(device, &down_own);
        // The half each chip's peer sent.
        let s1 = {
            let mut landed = alloc::<NormDmT<bf16, T>>();
            let mut copy = |chip: usize| {
                let from = down_peer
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
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    (from, into),
                );
            };
            copy(0);
            copy(1);
            landed
        };
        let prev_vrf = register::<NormVrfT<T>, _>(device, &res1);
        let res2 = zip_with(
            device,
            ZipWith::<NormDmT<bf16, T>, Interleave<m![{ RowElem<T> }, Hidden % 80 / 8]>>::eights(
                |pair| pair.fp(|pair| pair.zip_add()).plus(&prev_vrf),
            ),
            (s0.view(), s1.view()),
        );

        let (res2, next_coded) = if l + 1 < L {
            let r = res2;

            let nw = Depth::layer(&self.input_norm, l + 1);
            let ninv = Depth::layer(&self.qkv_inv, l + 1);
            let nc = rms_norm_encode::<T>(device, &r, &nw, &ninv);
            (r, nc)
        } else {
            let r = res2;
            (r, alloc::<NormDmT<f8e4m3, T>>())
        };
        (res2, next_coded, cache)
    }
}

/// The `N` positions from `at`, by `X`.
fn window<X: AxisName, const N: usize>(
    table: &causal::PositionTable<AttnWindows, Chips>,
    at: usize,
) -> HbmTensorView<'_, i32, Chips, m![{ Symbol<X> } # ({ Symbol<causal::Reach<AttnWindows>> })]> {
    type All = m![{ Symbol<causal::Reach<AttnWindows>> }];
    view::relabel(
        table
            .view()
            .tile::<All, N, m![{ All } = { N } # ({ All })]>(at),
    )
}

/// Sum of two unnormalized products.
fn add_products<C: M, S: M, R1: M + 'static, R2: M + 'static, Channels: AxisName>(
    device: &mut Device,
    earlier: &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, Channels]>,
    product: &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, Channels]>,
) -> DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, Channels]> {
    zip_with(
        device,
        ZipWith::<
            DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, Channels]>,
            Interleave<m![{ R1 }, { R2 }], m![Channels / 8]>,
        >::eights(|pair| pair.zip_add()),
        (earlier.view(), product.view()),
    )
}

/// Keeps a block's unnormalized products as its running ones.
fn keep_product<C: M, S: M, Blocks: AxisName, R1: M, R2: M, Channels: AxisName>(
    device: &mut Device,
    product: &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, Channels]>,
    sums: &mut DmTensor<f32, Chips, C, S, m![Blocks, { R1 }, { R2 }, Channels]>,
    block: usize,
) {
    let into = sums
        .view_mut()
        .tile::<m![Blocks], 1, m![Blocks = 1 #{!} Blocks, { R1 }, { R2 }, Channels]>(block);
    contramap::<
        DmTensor<_, _, _, _, m![{ R1 }, { R2 }, Channels]>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(device, (product.view(), into));
}

/// Divides a block's products by their softmax mass and stores them as codes under `inv`, the rows of
/// each half head side by side as `Grouped`.
fn store_heads<
    Blocks: AxisName,
    Queries: AxisName,
    Channels: AxisName,
    C: M,
    S: M,
    R1: M + 'static,
    R2: M + 'static,
    Grouped: M,
>(
    device: &mut Device,
    product: &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, Channels]>,
    inv: &DmTensor<f32, Chips, C, S, ScaleScalar>,
    own: &mut HeadSpill,
    block: usize,
) {
    let ones = product
        .view()
        .tile::<m![Channels], 8, m![{ R1 }, { R2 }, Channels = 8 # Channels]>(Head::SIZE);
    // SAFETY: every ones channel carries the row's softmax mass.
    let mass = unsafe { ones.reshape::<Chips, C, S, m![{ R1 }, { R2 }, [1 # 8] # Channels]>() };
    let mass = register::<VrfTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, 1 # 8]>, _>(device, mass);
    let inv = register::<VrfTensor<f32, Chips, C, S, ScaleScalar>, _>(device, inv);
    // SAFETY: a head's channels precede the ones.
    let values = unsafe {
        product
            .view()
            .reshape::<Chips, C, S, m![{ R1 }, { R2 }, Head # Channels]>()
    };
    let coded = zip_with(
        device,
        ZipWith::<DmTensor<f8e4m3, Chips, C, S, m![{ R1 }, { R2 }, Head]>>::on(|x, (inv, mass)| {
            x.mul(inv).div(mass)
        }),
        (values, (&inv, &mass)),
    );
    let grouped = contramap::<
        DmTensor<f8e4m3, Chips, C, S, Grouped>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(device, coded.view());
    let into = own
        .view_mut()
        .relabel::<Chips, m![
            Blocks,
            Queries / 256,
            { Symbol<LocalKvHeads> },
            Groups,
            Head / 64,
            Queries % 256,
            Head % 64
        ]>()
        .tile::<m![Blocks], 1, m![
            Blocks = 1 #{!} Blocks,
            Queries / 256,
            { Symbol<LocalKvHeads> },
            Groups,
            Head / 64,
            Queries % 256,
            Head % 64
        ]>(block);
    contramap::<_, { Transport::Tdma }, (), _>(device, (grouped.view(), into));
}

/// Copies pair `at` of this chip's heads to both chips with one broadcast.
fn share_heads(device: &mut Device, own: &HeadSpill, all: &mut SharedSpill, at: usize) {
    type Pairs = m![MaxRows / 512];
    // SAFETY: every chip receives both halves, and pairs are disjoint.
    let into = unsafe {
        all.view_mut()
            .reshape::<Broadcast<2>, m![{ Pairs }, { Chips }, { PairHeads }]>()
    }
    .tile::<Pairs, 1, m![{ Pairs } = 1 #{!} ({ Pairs }), { Chips }, { PairHeads }]>(at);
    let from = own
        .view()
        .relabel::<Chips, m![{ Pairs }, { PairHeads }]>()
        .tile::<Pairs, 1, m![{ Pairs } = 1 # ({ Pairs }), { PairHeads }]>(at);
    contramap::<_, { Transport::Pdma }, (), _>(device, (from, into));
}

/// Loads the first `T` rows of fill `fill` of every head, by half head.
fn load_heads<T: AxisName>(device: &mut Device, all: &SharedSpill, fill: usize) -> ORepDm<T> {
    type Pairs = m![MaxRows / 512];
    type Part<T> = Symbol<Tiles<Wide, T>>;
    type Rows<T> = m![Queries % 16, Head / 64, { Part<T> }, T, Head % 64];
    // SAFETY: `Queries` is the chip's half, then its key-value heads and their groups.
    let pairs = unsafe {
        all.view()
            .reshape::<Chips, m![{ Pairs }, Queries / 16, FillPair, { Rows<T> }]>()
    };
    dma(
        device,
        pairs
            .tile::<Pairs, 1, m![{ Pairs } = 1 # ({ Pairs }), Queries / 16, FillPair, { Rows<T> }]>(
                fill / 2,
            )
            .tile::<m![FillPair], 1, m![
                { Pairs } = 1 # ({ Pairs }),
                Queries / 16,
                FillPair = 1 # 2,
                { Rows<T> }
            ]>(fill % 2)
            .tile::<Part<T>, 1, m![
                { Pairs } = 1 # ({ Pairs }),
                Queries / 16,
                FillPair = 1 # 2,
                Queries % 16,
                Head / 64,
                { Part<T> } = 1 # ({ Part<T> }),
                T,
                Head % 64
            ]>(0),
    )
}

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

/// Fill `f` of the running residual in FP32.
fn register_fill(
    device: &mut Device,
    residual: &RowsAllDm<bf16, Wide>,
    f: usize,
) -> NormVrfT<Wide> {
    contramap::<NormVrfT<Wide>, { Transport::Direct(Tu::Sub) }, FillPackets, _>(
        device,
        fill_of(residual, f),
    )
}

/// Adds fill `f` of `x` to that of the residual.
fn add_fill(
    device: &mut Device,
    residual: &mut RowsAllDm<bf16, Wide>,
    f: usize,
    x: &RowsAllDm<bf16, Wide>,
) {
    let before = register_fill(device, residual, f);
    map(
        device,
        Map::<
            DmTensor<bf16, _, _, _, m![Fills = 1 #{!} Fills, { RowElem<Wide> }, Hidden % 80]>,
            FillPackets,
        >::on(|x| x.plus(&before)),
        (fill_of(x, f), fill_mut(residual, f)),
    );
}

/// Adds fill `f` of `x` and of `y` to that of the residual, rounded once.
fn add_fills(
    device: &mut Device,
    residual: &mut RowsAllDm<bf16, Wide>,
    f: usize,
    (x, y): (&RowsAllDm<bf16, Wide>, &RowsAllDm<bf16, Wide>),
) {
    let before = register_fill(device, residual, f);
    zip_with(
        device,
        ZipWith::<
            DmTensor<bf16, _, _, _, m![Fills = 1 #{!} Fills, { RowElem<Wide> }, Hidden % 80]>,
            Interleave<m![{ RowElem<Wide> }, Hidden % 80 / 8]>,
        >::eights(|pair| pair.fp(|pair| pair.zip_add()).plus(&before)),
        (fill_of(x, f), fill_of(y, f), fill_mut(residual, f)),
    );
}

/// Fills a register file from DM on `Sub`.
fn register<Dst, Args>(device: &mut Device, args: Args) -> Dst
where
    Contramap<Dst, { Transport::Direct(Tu::Sub) }>: Command<Args, Output = Dst>,
{
    contramap::<Dst, { Transport::Direct(Tu::Sub) }, (), _>(device, args)
}

fn rms_norm_encode<T: AxisName>(
    device: &mut Device,
    res: &NormDmT<bf16, T>,
    gain_hbm: &WideGainHbm,
    inv_hbm: &HbmTensor<f32, Chips, ScaleScalar>,
) -> NormDmT<f8e4m3, T> {
    let gain_dm = dma::<GainDmT<T>, _>(device, gain_hbm);
    let inv_dm = dma::<RedScaleDmT<T>, _>(device, inv_hbm);
    let local_sq = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            RedDmT<T>,
            Along<
                Hidden,
                Packets<m![{ RowElem<T> }, Hidden % 80 / 8], m![Hidden % 8]>,
                RowElem<T>,
                m![1 # 8],
                true,
            >,
        >::on(|x| x.fours().square(), |sum| sum.pad()),
        res.view(),
    );
    let peer_sq = contramap::<RedDmT<T>, { Transport::Tdma }, Permute<PEER>, _>(device, &local_sq);
    let inv_vrf = register::<RedScaleVrfT<T>, _>(device, &inv_dm);
    let total_sq = add(device, (local_sq.view(), peer_sq.view()));
    type Sums<T> = m![{ Symbol<Flat<m![{ RowElem<T> }, 1 # 8]>> }];
    // SAFETY: flattening keeps every sum in its slice and drops the padding between them.
    let sums = unsafe {
        total_sq
            .view()
            .reshape::<Chips, RowCluster<T>, m![{ RowSlices<T> }, 1 # 32], Sums<T>>()
    };
    let inv_rms = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            DmTensor<f32, Chips, RowCluster<T>, m![{ RowSlices<T> }, 32], Sums<T>>,
            reduce::Slices<Packets<m![{ Sums<T> } / 8], m![{ Sums<T> } % 8]>>,
        >::before(|x| {
            x.fp(|x| {
                x.mul(const { 1.0 / Hidden::SIZE as f32 })
                    .add(f32::from_bits(EPSILON as u32))
                    .sqrt()
                    .rdiv(&inv_vrf)
            })
        }),
        sums,
    );
    // SAFETY: the inverse of the flattening above.
    let inv_bcast: BcastDmT<T> = unsafe { inv_rms.reshape() };
    let gain_vrf = register::<GainVrfT<T>, _>(device, &gain_dm);
    let inv_rms_vrf = register::<InvRmsVrfT<T>, _>(device, &inv_bcast);
    zip_with(
        device,
        ZipWith::<NormDmT<f8e4m3, T>>::on(|x, (inv_rms, gain)| x.mul(inv_rms).mul1(gain)),
        (res.view(), (&inv_rms_vrf, &gain_vrf)),
    )
}

/// Codes of the MLP product under the down projection's reciprocal scale, whose rows lie together in
/// each part that a slice of the down projection reads.
fn encode_product<const UNIT: Tu, T: AxisName>(
    device: &mut Device,
    product: &MlpOutDm<T>,
    inv: &MlpScaleVrf<T>,
) -> MlpProdDm<T>
where
    Device: AsMut<TuContext<UNIT>>,
{
    type Features = Symbol<LocalIntermediate>;
    map(
        device,
        Map::<
            MlpProdDm<T>,
            Packets<
                m![{ Features } % 896 / 112, T % 8, { Features } % 112 / 8],
                m![{ Features } % 112 % 8],
            >,
            UNIT,
        >::fours(|x| x.mul(inv)),
        product.view().relabel::<Chips, MlpCluster, MlpRed<T>, m![
            T % 8,
            { Features } % 896 / 112,
            { Features } % 112
        ]>(),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_tile<'c, T: AxisName, const L: usize>(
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
) -> (HalfRows, CachePool<'c>) {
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
            (res, coded, c) = stack.run::<T>(
                device,
                rows,
                causal_rows,
                history,
                l,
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

    let out_init = alloc::<HalfRows>();
    let out = dma::<HalfRows, _>(device, (out_init, 0usize, &res_final));
    let _ = input;
    (out, cache)
}

/// Normalizes and encodes every fill of the running residual in one pass.
fn encode_all<T: AxisName>(
    device: &mut Device,
    all: RowsAllDm<bf16, Wide>,
    gain: &WideGainHbm,
    inv: &HbmTensor<f32, Chips, ScaleScalar>,
) -> (RowsAllDm<bf16, Wide>, RowsAllDm<f8e4m3, Wide>) {
    let rows: NormDmT<bf16, T> = all.relabel();
    let coded = rms_norm_encode::<T>(device, &rows, gain, inv);
    (rows.relabel(), coded.relabel())
}

/// A launch's queries by the key-value head they read.
fn by_head(
    rows: &QHbm<MaxRows>,
) -> HbmTensor<bf16, Chips, m![MaxRows, { Symbol<LocalKvHeads> }, Groups, Head]> {
    // SAFETY: a key-value head's groups are consecutive query heads, which the caller only reads.
    unsafe {
        rows.view()
            .relabel::<Chips, m![MaxRows, { Symbol<LocalKvHeads> }, Groups, Head]>()
            .alias()
    }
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
    let mut own = hbm();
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
    > = dm();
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
    out.relabel()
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
    let mut stored = alloc::<AttendedAllHbm<Wide>>();
    let mut landed = alloc::<RowsAllDm<bf16, Wide>>();
    // Projects fill `f` while `.0` brings in the next, then adds the fill two before it.
    let mut step = |device: &mut Device,
                    f: usize,
                    heads: &ORepDm<Wide>,
                    coming: Option<(&SharedSpill, usize)>|
     -> Option<ORepDm<Wide>> {
        let trf = register::<OTrf<Wide>, _>(device, heads);
        if f >= 2 {
            add_fill(device, &mut residual, f - 2, &landed);
        }
        let y = contract(
            device,
            Contract::<OProjDm<Wide>>::new(),
            (&trf, weight, &scale),
        );
        let next = coming.map(|(from, at)| load_heads::<Wide>(device, from, at));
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
        let mut next = load_heads::<Wide>(device, all, 0);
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
    let next = load_heads::<Wide>(device, tail, last - 1);
    if let Some(next) = step(device, last - 1, &next, Some((tail, last))) {
        let _ = step(device, last, &next, None);
    }
    add_fill(device, &mut residual, last - 1, &landed);
    add_fill(device, &mut residual, last, &landed);
    residual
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

/// Writes a fill of `silu(gate) * up` as the down projection's activation codes.
fn activate<T: AxisName>(
    device: &mut Device,
    work: StepWork,
    products: MlpDownSpillFull,
    fill: usize,
    (gate, up): (&MlpOutDm<T>, &MlpOutDm<T>),
    inv: &MlpScaleVrf<T>,
) -> MlpDownSpillFull {
    let coded: MlpProdDm<T> = if work.sub_activation {
        let product = swiglu(device, On::<{ Tu::Sub }, _>((gate, up)));
        encode_product::<{ Tu::Sub }, T>(device, &product, inv)
    } else {
        let product = swiglu(device, (gate, up));
        encode_product::<{ Tu::Main }, T>(device, &product, inv)
    };
    dma::<MlpDownSpillFull, _>(device, (products, fill, &coded))
}

/// The rows of `table` that window `at` of `ids` names, a chip's half of their features.
fn lookup<Table: AxisName>(
    device: &mut Device,
    table: &HbmTensor<bf16, Chips, m![Table, { Symbol<LocalHidden> }]>,
    ids: &Ids<MaxRows, Chips>,
    at: usize,
) -> Spread<LocalHidden, Window, Chips> {
    type T = Symbol<Window>;
    let mut window: HbmTensor<i32, Chips, m![MaxRows % ({ T })]> = hbm();
    let named = ids
        .view()
        .relabel::<Chips, m![MaxRows]>()
        .tile::<m![MaxRows / ({ T })], 1, m![
            MaxRows / ({ T }) = 1 # (MaxRows / ({ T })),
            MaxRows % ({ T })
        ]>(at);
    contramap::<_, { Transport::Tdma }, (), _>(device, (named, window.view_mut()));
    let window = window.relabel();
    let rows = Embedding::<Table, LocalHidden, Chips, _> {
        weight: table,
        features: PhantomData,
    }
    .forward(device, (&window, Live::<(), Window>::all()));
    rows.into_value()
}
