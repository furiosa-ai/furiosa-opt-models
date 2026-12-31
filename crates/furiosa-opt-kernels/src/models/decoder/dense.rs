//! Weights multiplied as they are stored, by a launch's BF16 rows.
//!
//! - [`Stored`] is the form of a layer's weights: BF16 values, or E4M3 codes under one scale an
//!   output that multiply the rows unrestored.
//! - A tile's rows cost a contraction and the copies its registers take what the whole tile does. A
//!   launch's code is one task's at most, which holds two straight layers beside the tiled one; more
//!   than 16 rows take the tiled one, whose loops also run once.
//! - A layer's gate, up and down weights together do not fit DM, so each comes in output tiles.
//!   They are most of its transfer time, so the next tile is always queued before the one in hand
//!   is multiplied.
//! - A straight layer's rows reach a projection's register through HBM, which lands one copy in
//!   every output group's slices.
//! - A stage of the tiled layer runs over the live tiles of `Wide` rows, which fill at most one
//!   register bank, and each weight tile meets all of them before the next takes its place. A
//!   tile's rows load while the tile before multiplies, once its register holds that tile's.

use crate::Module;
use crate::functional::activation::swiglu::swiglu;
use crate::functional::attention::full::head::Scale;
use crate::functional::attention::full::paged;
use crate::functional::normalization::rms_norm_parts;
use crate::models::decoder::launch::{
    ClQ, HeadGainDm, HeadNorm, HiddenHbm, Launch, LayerWork, SCALE, normalize,
};
use crate::models::decoder::{
    Capacity, Config, Groups, Head, Hidden, Intermediate, KvHeads, QueryWidth, Reach,
};
use crate::modules::attention::dot_product::Attention;
use crate::modules::elementwise::Convert;
use crate::modules::indexing::Scatter;
use crate::modules::rotary::Rotary;
use crate::primitives::order::Packets;
use crate::primitives::{Map, Transport, contramap, map};
use crate::tensor::Chip;
use crate::tensor::cache::Layer as Slot;
use crate::tensor::layout::AxisFactor;
use crate::tensor::memory::{Depth, Dram, SliceLayer, Transfer};
use crate::tensor::quantization::{Quantization, Scaled};
use crate::tensor::scalar::F32;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;
use std::marker::ConstParamTy;

axes![Rows8 = 8, Rows16 = 16, Term = 2];

/// A share of a width that a group of slices, a slice or a weight tile holds.
#[derive(Clone, Copy, PartialEq, Eq, ConstParamTy)]
pub(in crate::models::decoder) enum Part {
    /// The outputs a group of slices puts out of the output, down and gate projections, and those
    /// of them that one weight tile holds.
    Output,
    Down,
    DownTile,
    Inter,
    InterTile,
    /// The features of a row one slice holds between two projections.
    Rows,
    /// The inputs of the key and value projections one slice multiplies.
    Keys,
    /// The inputs of the query, output, gate and down projections one slice multiplies.
    Heads,
    Attended,
    Mlp,
    Gated,
    /// The slices such shares of a row take: as many, up to the next power of two.
    RowsParts,
    KeysParts,
    HeadsParts,
    MlpParts,
    GatedParts,
    /// The copies that spread rows, or a projection of few slices, over the cluster.
    RowsCopies,
    HeadsCopies,
    KeysCopies,
    OutputCopies,
    GateCopies,
    DownCopies,
}

/// The slices of a cluster.
const SLICES: usize = 256;

/// Bytes of a slice's data memory that one tensor of at least that takes whole.
const PAGE: usize = 32 * 1024;

/// The inputs of the output projection one slice multiplies.
const ATTENDED: usize = 256;

/// How much of a width, or how many slices, one [`Part`] is for a model of dimensions `C`.
pub(in crate::models::decoder) struct PartSize<const C: Config, const PART: Part>;

impl<const C: Config, const PART: Part> AxisName for PartSize<C, PART> {
    const NAME: Ident = Ident::new("PartSize");
    const SIZE: usize = share(C, PART);
}

/// The rows of a tile of a launch of more than 16: they fill at most one register bank.
#[derive(Clone, Debug)]
struct Wide<const C: Config>;

impl<const C: Config> AxisName for Wide<C> {
    const NAME: Ident = Ident::new("Wide");
    const SIZE: usize = 32;
}

type OPart<const C: Config> = PartSize<C, { Part::Output }>;

type DownPart<const C: Config> = PartSize<C, { Part::Down }>;

type DownTile<const C: Config> = PartSize<C, { Part::DownTile }>;

type InterPart<const C: Config> = PartSize<C, { Part::Inter }>;

type InterTile<const C: Config> = PartSize<C, { Part::InterTile }>;

type RowsIn<const C: Config> = Symbol<PartSize<C, { Part::Rows }>>;

type HeadsIn<const C: Config> = Symbol<PartSize<C, { Part::Heads }>>;

type KeysIn<const C: Config> = Symbol<PartSize<C, { Part::Keys }>>;

type OutputIn<const C: Config> = Symbol<PartSize<C, { Part::Attended }>>;

type MlpIn<const C: Config> = Symbol<PartSize<C, { Part::Mlp }>>;

type DownIn<const C: Config> = Symbol<PartSize<C, { Part::Gated }>>;

type RowsPad<const C: Config> = Symbol<PartSize<C, { Part::RowsCopies }>>;

type HeadsPad<const C: Config> = Symbol<PartSize<C, { Part::HeadsCopies }>>;

type KeysPad<const C: Config> = Symbol<PartSize<C, { Part::KeysCopies }>>;

type OutputPad<const C: Config> = Symbol<PartSize<C, { Part::OutputCopies }>>;

type GatePad<const C: Config> = Symbol<PartSize<C, { Part::GateCopies }>>;

type DownPad<const C: Config> = Symbol<PartSize<C, { Part::DownCopies }>>;

// # The slices that share a row's features, by what each multiplies or holds
type RowParts<const C: Config> =
    m![{ Symbol<Hidden<C>> } / ({ RowsIn<C> }) # ({ Symbol<PartSize<C, { Part::RowsParts }>> })];

type KeyParts<const C: Config> =
    m![{ Symbol<Hidden<C>> } / ({ KeysIn<C> }) # ({ Symbol<PartSize<C, { Part::KeysParts }>> })];

type HeadParts<const C: Config> =
    m![{ Symbol<Hidden<C>> } / ({ HeadsIn<C> }) # ({ Symbol<PartSize<C, { Part::HeadsParts }>> })];

type MlpParts<const C: Config> =
    m![{ Symbol<Hidden<C>> } / ({ MlpIn<C> }) # ({ Symbol<PartSize<C, { Part::MlpParts }>> })];

type DownParts<const C: Config> = m![
    { Symbol<Intermediate<C>> } / ({ DownIn<C> })
        # ({ Symbol<PartSize<C, { Part::GatedParts }>> })
];

type QuerySplit<const C: Config> = m![KvHeads % 4, { Symbol<Groups<C>> }];

type QueryOut = m![Head];

type ClO<const C: Config> = m![{ Symbol<Hidden<C>> } / ({ Symbol<Hidden<C>> } / 2)];

type ClInter<const C: Config> = m![{ Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 2)];

type QueryS<const C: Config> = m![
    1 # ({ HeadsPad<C> }),
    { QuerySplit<C> },
    { HeadParts<C> }
];

type KeyS<const C: Config> = m![
    1 # ({ KeysPad<C> }),
    KvHeads % 4,
    { KeyParts<C> }
];

type OutputS<const C: Config> = m![
    1 # ({ OutputPad<C> }),
    { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2) / ({ Symbol<OPart<C>> }),
    { Symbol<QueryWidth<C>> } / ({ OutputIn<C> })
];

type GateS<const C: Config> = m![
    1 # ({ GatePad<C> }),
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<InterPart<C>> }),
    { MlpParts<C> }
];

type DownWS<const C: Config> = m![
    1 # ({ DownPad<C> }),
    { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2) / ({ Symbol<DownPart<C>> }),
    { DownParts<C> }
];

type ActS<const C: Config, R> = m![R / 8 # ({ RowsPad<C> }), { RowParts<C> }];

type Act<const C: Config, R> = DmTensor<
    bf16,
    Chip,
    EachCluster,
    ActS<C, R>,
    m![R % 8, { Symbol<Hidden<C>> } % ({ RowsIn<C> })],
>;

/// The residual stream, which takes each branch without rounding.
type Residual<const C: Config, R> = DmTensor<
    f32,
    Chip,
    EachCluster,
    ActS<C, R>,
    m![R % 8, { Symbol<Hidden<C>> } % ({ RowsIn<C> })],
>;

type NormGain<const C: Config, R> =
    DmTensor<bf16, Chip, EachCluster, ActS<C, R>, m![{ Symbol<Hidden<C>> } % ({ RowsIn<C> })]>;

/// A tile's rows in every slice that multiplies `In` of their features, as its register holds them.
type Spread<R, C, S, In> = DmTensor<bf16, Chip, C, S, m![R % 8, R / 8, { In }]>;

type RowTrf<R, C, S, In> = TrfTensor<bf16, Chip, C, S, m![R % 8], m![R / 8, { In }]>;

/// The query heads as their projection leaves them.
type QProduct<const C: Config, R> = DmTensor<
    bf16,
    Chip,
    ClQ,
    m![
        1 # ({ HeadsPad<C> }),
        { QuerySplit<C> },
        R / 8 # ({ Symbol<PartSize<C, { Part::HeadsParts }>> })
    ],
    m![R % 8, { QueryOut }],
>;

type QStoreS<const C: Config, R> = m![
    1 # ({ HeadsPad<C> }),
    KvHeads % 4,
    { Symbol<Groups<C>> },
    R / 8 # ({ Symbol<PartSize<C, { Part::HeadsParts }>> })
];

type KvStoreS<const C: Config, R> = m![
    1 # ({ KeysPad<C> }),
    KvHeads % 4,
    R / 8 # ({ Symbol<PartSize<C, { Part::KeysParts }>> })
];

type QStore<const C: Config, R> = DmTensor<bf16, Chip, ClQ, QStoreS<C, R>, m![R % 8, Head]>;

type KvStore<const C: Config, R> = DmTensor<bf16, Chip, ClQ, KvStoreS<C, R>, m![R % 8, Head]>;

/// Rows of the hidden width as the output projection leaves them.
type Projected<const C: Config, R> = DmTensor<
    bf16,
    Chip,
    ClO<C>,
    m![
        1 # ({ OutputPad<C> }),
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2) / ({ Symbol<OPart<C>> }),
        R / 8 # ({ Symbol<QueryWidth<C>> } / ({ OutputIn<C> }))
    ],
    m![R % 8, { Symbol<Hidden<C>> } % ({ Symbol<OPart<C>> })],
>;

type HeadsInput<const C: Config> = m![{ Symbol<Hidden<C>> } % ({ HeadsIn<C> })];

type KeysInput<const C: Config> = m![{ Symbol<Hidden<C>> } % ({ KeysIn<C> })];

type OutputInput<const C: Config> = m![{ Symbol<QueryWidth<C>> } % ({ OutputIn<C> })];

type GateInput<const C: Config> = m![{ Symbol<Hidden<C>> } % ({ MlpIn<C> })];

type DownInput<const C: Config> = m![{ Symbol<Intermediate<C>> } % ({ DownIn<C> })];

type QueryRows<const C: Config, R> = Spread<R, ClQ, QueryS<C>, HeadsInput<C>>;

type KeyRows<const C: Config, R> = Spread<R, ClQ, KeyS<C>, KeysInput<C>>;

type OutputRows<const C: Config, R> = Spread<R, ClO<C>, OutputS<C>, OutputInput<C>>;

type GateRows<const C: Config, R> = Spread<R, ClInter<C>, GateS<C>, GateInput<C>>;

type DownRows<const C: Config, R> = Spread<R, ClO<C>, DownWS<C>, DownInput<C>>;

type QueryTrf<const C: Config, R> = RowTrf<R, ClQ, QueryS<C>, HeadsInput<C>>;

type KeyTrf<const C: Config, R> = RowTrf<R, ClQ, KeyS<C>, KeysInput<C>>;

type OutputTrf<const C: Config, R> = RowTrf<R, ClO<C>, OutputS<C>, OutputInput<C>>;

type GateTrf<const C: Config, R> = RowTrf<R, ClInter<C>, GateS<C>, GateInput<C>>;

type DownTrf<const C: Config, R> = RowTrf<R, ClO<C>, DownWS<C>, DownInput<C>>;

/// `Tiles` row tiles of the gated product.
type InterHbm<const C: Config, R, Tiles> =
    HbmTensor<bf16, Chip, m![{ Tiles }, R, { Symbol<Intermediate<C>> }]>;

/// A row tile of it to read, and one to write an output tile at a time.
type InterRead<const C: Config, R, Tiles> =
    m![{ Tiles } = 1 # ({ Tiles }), R, { Symbol<Intermediate<C>> }];

type InterRow<const C: Config, R, Tiles> =
    m![{ Tiles } = 1 #{!} ({ Tiles }), R, { Symbol<Intermediate<C>> }];

type InterTiles<const C: Config> = m![
    { Symbol<Intermediate<C>> } % ({ Symbol<InterPart<C>> })
        / ({ Symbol<InterTile<C>> })
];

type InterPlace<const C: Config, R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    R,
    { Symbol<Intermediate<C>> } / ({ Symbol<InterPart<C>> }),
    { InterTiles<C> }
        = 1 #{!} ({ Symbol<InterPart<C>> } / ({ Symbol<InterTile<C>> })),
    { Symbol<Intermediate<C>> } % ({ Symbol<InterTile<C>> })
];

/// One output tile of the gate, of the up projection, or of their gated product.
type MlpOut<const C: Config, R> = DmTensor<
    bf16,
    Chip,
    ClInter<C>,
    m![
        1 # ({ GatePad<C> }),
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<InterPart<C>> }),
        R / 8 # ({ Symbol<PartSize<C, { Part::MlpParts }>> })
    ],
    m![R % 8, { Symbol<Intermediate<C>> } % ({ Symbol<InterTile<C>> })],
>;

type DownS<const C: Config, R> = m![
    1 # ({ DownPad<C> }),
    { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2) / ({ Symbol<DownPart<C>> }),
    R / 8 # ({ Symbol<PartSize<C, { Part::GatedParts }>> })
];

/// The down projection's rows, `Tiles` of them, whole once each output tile wrote its share.
type DownOut<const C: Config, R, Tiles> = DmTensor<
    bf16,
    Chip,
    ClO<C>,
    DownS<C, R>,
    m![
        { Tiles },
        { Symbol<Hidden<C>> } % ({ Symbol<DownPart<C>> }) / ({ Symbol<DownTile<C>> }),
        R % 8,
        { Symbol<Hidden<C>> } % ({ Symbol<DownTile<C>> })
    ],
>;

/// A row tile of them to read, and one to write an output tile at a time.
type LoweredRead<const C: Config, R, Tiles> = m![
    { Tiles } = 1 # ({ Tiles }),
    { DownTiles<C> },
    R % 8,
    { Symbol<Hidden<C>> } % ({ Symbol<DownTile<C>> })
];

type LoweredRow<const C: Config, R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    { DownTiles<C> },
    R % 8,
    { Symbol<Hidden<C>> } % ({ Symbol<DownTile<C>> })
];

pub(in crate::models::decoder) type DownTiles<const C: Config> = m![
    { Symbol<Hidden<C>> } % ({ Symbol<DownPart<C>> })
        / ({ Symbol<DownTile<C>> })
];

type LoweredPlace<const C: Config, R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    { DownTiles<C> }
        = 1 #{!} ({ Symbol<DownPart<C>> } / ({ Symbol<DownTile<C>> })),
    R % 8,
    { Symbol<Hidden<C>> } % ({ Symbol<DownTile<C>> })
];

/// One output tile of the down projection's rows.
type Lowered<const C: Config, R> = DmTensor<
    bf16,
    Chip,
    ClO<C>,
    DownS<C, R>,
    m![R % 8, { Symbol<Hidden<C>> } % ({ Symbol<DownTile<C>> })],
>;

type AddedRows<const C: Config, R> = VrfTensor<
    f32,
    Chip,
    EachCluster,
    ActS<C, R>,
    m![R % 8, { Symbol<Hidden<C>> } % ({ RowsIn<C> })],
>;

/// The tiles of the capacity.
type WideTiles<const C: Config> = m![{ Symbol<Capacity> } / ({ Symbol<Wide<C>> })];

/// The row tiles and one more, which the last down projection's last trip loads ahead in vain.
#[derive(Clone, Debug)]
struct TilesPlusOne<C, W>(PhantomData<fn() -> (C, W)>);

impl<C: AxisName, W: AxisName> AxisName for TilesPlusOne<C, W> {
    const NAME: Ident = Ident::new("TilesPlusOne");
    const SIZE: usize = C::SIZE / W::SIZE + 1;
}

type PaddedTiles<const C: Config> = m![{ Symbol<TilesPlusOne<Capacity, Wide<C>>> }];

type ResidualHbm<const C: Config> =
    HbmTensor<f32, Chip, m![{ Symbol<Capacity> }, { Symbol<Hidden<C>> }]>;

type PagedAttn<const C: Config> = Attention<PhantomData<(KvHeads, Groups<C>, Head)>, F32<SCALE>>;

/// Both clusters hold a copy.
type EachCluster = m![2];

type QRowsHbm<const C: Config> =
    HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, { Symbol<Groups<C>> }, Head]>;

type KvRowsHbm = HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Head]>;

pub(in crate::models::decoder) type QueryWeight<const C: Config, W> =
    <W as Stored<C>>::Tile<ClQ, QueryS<C>, QueryOut, HeadsInput<C>>;

pub(in crate::models::decoder) type KeyWeight<const C: Config, W> =
    <W as Stored<C>>::Tile<ClQ, KeyS<C>, m![Head], KeysInput<C>>;

pub(in crate::models::decoder) type OutputWeight<const C: Config, W> = <W as Stored<C>>::Tile<
    ClO<C>,
    OutputS<C>,
    m![{ Symbol<Hidden<C>> } % ({ Symbol<OPart<C>> })],
    OutputInput<C>,
>;

pub(in crate::models::decoder) type GateWeight<const C: Config, W> = <W as Stored<C>>::Tile<
    ClInter<C>,
    GateS<C>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<InterTile<C>> })],
    GateInput<C>,
>;

pub(in crate::models::decoder) type DownWeight<const C: Config, W> = <W as Stored<C>>::Tile<
    ClO<C>,
    DownWS<C>,
    m![{ Symbol<Hidden<C>> } % ({ Symbol<DownTile<C>> })],
    DownInput<C>,
>;

/// The gain of a layer's norm.
pub(in crate::models::decoder) type Gain<const C: Config> =
    HbmTensor<bf16, Chip, m![{ Symbol<Hidden<C>> }]>;

/// A layer as its weights are stored: how a launch lands each of them, and multiplies rows by them.
pub(in crate::models::decoder) trait Stored<const C: Config>:
    Transfer<In<Dram> = Self>
{
    /// `Out` outputs of `In` inputs in each slice.
    type Tile<Cl: M, S: M, Out: M + 'static, In: M + 'static>;

    /// The norms before the attention and before the feed-forward.
    fn norms(&self) -> [&Gain<C>; 2];

    /// The query, key and value weights.
    fn heads(
        &self,
        device: &mut Device,
    ) -> (QueryWeight<C, Self>, KeyWeight<C, Self>, KeyWeight<C, Self>);

    /// The place of the output projection's weights.
    fn unlanded() -> OutputWeight<C, Self>;

    /// The output projection's weights, which the attention before it loads into their place once
    /// its last history read is in flight: the scores that follow need no transfer.
    fn land_output(&self, device: &mut Device, place: &mut OutputWeight<C, Self>);

    /// Output tile `tile` of the gate's weights, then of the up projection's.
    fn gate_up(
        &self,
        device: &mut Device,
        tile: usize,
    ) -> (GateWeight<C, Self>, GateWeight<C, Self>);

    /// Output tile `tile` of the down projection's weights.
    fn down(&self, device: &mut Device, tile: usize) -> DownWeight<C, Self>;

    /// `rows` by the weights of a tile, the slices' sums added into the slices `To`.
    fn multiply<Cl, S, To, Lane, Group, Out, In>(
        device: &mut Device,
        rows: &TrfTensor<bf16, Chip, Cl, S, Lane, Pair<Group, In>>,
        weight: &Self::Tile<Cl, S, Out, In>,
    ) -> DmTensor<bf16, Chip, Cl, To, Pair<Lane, Out>>
    where
        Cl: M,
        S: M + 'static,
        To: M + 'static,
        Lane: M + 'static,
        Group: M + 'static,
        Out: M + 'static,
        In: AxisFactor + 'static;
}

/// The layers `W` of a launch, stacked leaf by leaf.
pub(in crate::models::decoder) type Layers<W, const DEPTH: usize> =
    <W as Transfer>::In<(Depth<DEPTH>, Dram)>;

/// The norms of every layer's query and key heads.
pub(in crate::models::decoder) type HeadNorms<'a, const DEPTH: usize, const EPSILON: usize> =
    [&'a <HeadNorm<EPSILON> as Transfer>::In<(Depth<DEPTH>, Dram)>; 2];

/// The rows of the query weight, a query head its group of its KV head.
pub(in crate::models::decoder) type QuerySource<const C: Config, Row> =
    m![KvHeads, { Symbol<Groups<C>> }, Head, { Row }];

/// The gate's rows, then the up projection's.
pub(in crate::models::decoder) type GateUpSource<const C: Config, Row> =
    m![Term, { Symbol<Intermediate<C>> }, { Row }];

/// Output tile `tile` of them.
type GateUpTile<const C: Config, Row> = m![
    Term = 1 # Term,
    { Symbol<Intermediate<C>> } / ({ Symbol<InterPart<C>> }),
    { InterTiles<C> } = 1 # ({ Symbol<InterPart<C>> } / ({ Symbol<InterTile<C>> })),
    { Symbol<Intermediate<C>> } % ({ Symbol<InterTile<C>> }),
    { Row }
];

/// Output tile `tile` of the down projection's rows.
pub(in crate::models::decoder) type DownRowsTile<const C: Config, Row> = m![
    { Symbol<Hidden<C>> } / ({ Symbol<DownPart<C>> }),
    { DownTiles<C> } = 1 # ({ Symbol<DownPart<C>> } / ({ Symbol<DownTile<C>> })),
    { Symbol<Hidden<C>> } % ({ Symbol<DownTile<C>> }),
    { Row }
];

/// `Out` outputs of `In` inputs in each slice as codes, and one scale an output beside them.
pub(in crate::models::decoder) type Coded<Cl, S, Out, In> = Scaled<
    DmTensor<f8e4m3, Chip, Cl, S, Pair<Out, In>>,
    DmTensor<f32, Chip, Cl, S, Pair<Out, m![1 # 8]>>,
    { Quantization::Fp8Channel },
>;

/// How a size's projections divide over the slices of a cluster.
const fn share(config: Config, part: Part) -> usize {
    // Memory moves bursts of 256 bytes, and reads a slice the rest of one that it takes a part of:
    // the widest weights go in runs of whole bursts, or of two at least, in either form.
    let (output, down, down_tile, inter, inter_tile, rows, keys, heads, mlp, gated) =
        match (config.hidden, config.intermediate) {
            (1024, 3072) => (32, 64, 64, 192, 192, 128, 128, 128, 128, 96),
            (2048, 6144) => (64, 128, 128, 192, 192, 128, 128, 256, 256, 192),
            (2560, 9728) => (80, 160, 80, 304, 152, 128, 256, 512, 256, 512),
            (4096, 12288) => (128, 256, 64, 384, 128, 128, 128, 256, 256, 384),
            (4096, 14336) => (128, 256, 64, 448, 112, 128, 128, 256, 256, 448),
            (5120, 16384) => (160, 320, 64, 512, 128, 128, 256, 320, 320, 512),
            _ => panic!("no division over the slices is written for these widths"),
        };
    let (hidden, intermediate) = (config.hidden, config.intermediate);
    match part {
        Part::Output => output,
        Part::Down => down,
        Part::DownTile => down_tile,
        Part::Inter => inter,
        Part::InterTile => inter_tile,
        Part::Rows => rows,
        Part::Keys => keys,
        Part::Heads => heads,
        Part::Attended => ATTENDED,
        Part::Mlp => mlp,
        Part::Gated => gated,
        Part::RowsParts => (hidden / rows).next_power_of_two(),
        Part::KeysParts => (hidden / keys).next_power_of_two(),
        Part::HeadsParts => (hidden / heads).next_power_of_two(),
        Part::MlpParts => (hidden / mlp).next_power_of_two(),
        Part::GatedParts => (intermediate / gated).next_power_of_two(),
        Part::RowsCopies => SLICES / share(config, Part::RowsParts),
        Part::HeadsCopies => SLICES / (4 * config.groups * share(config, Part::HeadsParts)),
        Part::KeysCopies => SLICES / (4 * share(config, Part::KeysParts)),
        Part::OutputCopies => 2 * SLICES * output * ATTENDED / (hidden * config.query_width()),
        Part::GateCopies => 2 * SLICES * inter / (intermediate * share(config, Part::MlpParts)),
        Part::DownCopies => 2 * SLICES * down / (hidden * share(config, Part::GatedParts)),
    }
}

/// Every layer over a launch's live rows: the last layer's rows. A family without `norms` takes its
/// query and key heads as projected.
#[inline]
pub(in crate::models::decoder) fn forward<
    const C: Config,
    W: Stored<C>,
    const DEPTH: usize,
    const EPSILON: usize,
>(
    device: &mut Device,
    stack: &Layers<W, DEPTH>,
    norms: Option<HeadNorms<'_, DEPTH, EPSILON>>,
    input: HiddenHbm<C>,
    launch: Launch<'_, C>,
) -> HiddenHbm<C> {
    let layer = |index: usize| -> W {
        let Ok(layer) = W::map::<(Depth<DEPTH>, Dram), Dram, _>(stack, &mut SliceLayer(index));
        layer
    };
    let (query_low, query_high) = launch.queries();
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
        let t = 0;
        let x = contramap::<Act<C, R>, { Transport::Tdma }, (), _>(device, (&input, t));
        let mut x: Residual<C, R> = Convert::<f32>::new().forward(device, &x);
        let mut ahead = layer(0).heads(device);
        for l in 0..DEPTH {
            let this = layer(l);
            let next = layer((l + 1) % DEPTH);
            let (w_q, w_k, w_v) = ahead;
            let mut spread = HiddenHbm::<C>::new();

            // # Query, key and value heads
            let gain =
                contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(device, this.norms()[0]);
            let (gain_q, gain_k) = head_gains(device, norms, l);
            let rows =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            spread =
                contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (spread, t, &rows));
            let query =
                contramap::<QueryRows<C, R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let key = contramap::<KeyRows<C, R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let gain =
                contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(device, this.norms()[1]);
            let query =
                contramap::<QueryTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &query);
            let key =
                contramap::<KeyTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &key);
            let (q, k, v) = {
                let key = &key;
                let q: QProduct<C, R> = W::multiply(device, &query, &w_q);
                let q: QStore<C, R> = q.relabel();
                let k: KvStore<C, R> = W::multiply(device, key, &w_k);
                let v: KvStore<C, R> = W::multiply(device, key, &w_v);
                let q = normalize::<_, _, EPSILON>(device, q, &gain_q);
                let q = Rotary::<Head, Head>::new().forward(device, (&q, query_low, query_high, t));
                let k = normalize::<_, _, EPSILON>(device, k, &gain_k);
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                (q, k, v)
            };
            let q_hbm = contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (QRowsHbm::<C>::new(), t, &q),
            );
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
            let (attended, w_o) = attend(device, &this, (&q_hbm, &history, work));
            let attended =
                attended.relabel::<Chip, m![{ Symbol<Reach> }, { Symbol<QueryWidth<C>> }]>();

            // # Output projection
            let rows =
                contramap::<OutputRows<C, R>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let mut pending = this.gate_up(device, 0);
            let rows =
                contramap::<OutputTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let o = {
                let o: Projected<C, R> = W::multiply(device, &rows, &w_o);
                contramap::<Act<C, R>, { Transport::Tdma }, (), _>(device, &o)
            };
            let middle = {
                let added =
                    contramap::<AddedRows<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &o);
                add(device, &x, &added)
            };

            // # Gated feed-forward, an output tile at a time
            let rows = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                device, &middle, &gain,
            );
            spread =
                contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (spread, t, &rows));
            let rows =
                contramap::<GateRows<C, R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let rows =
                contramap::<GateTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let mut inter = InterHbm::<C, R, m![1]>::new();
            let last = const { InterPart::<C>::SIZE / InterTile::<C>::SIZE - 1 };
            #[unroll]
            for tile in 0..const { InterPart::<C>::SIZE / InterTile::<C>::SIZE - 1 } {
                let following = this.gate_up(device, tile + 1);
                let (w_gate, w_up) = pending;
                let product = {
                    let gate: MlpOut<C, R> = W::multiply(device, &rows, &w_gate);
                    let up: MlpOut<C, R> = W::multiply(device, &rows, &w_up);
                    swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                };
                let place = inter
                    .view_mut()
                    .tile::<m![1], 1, InterRow<C, R, m![1]>>(0)
                    .tile::<InterTiles<C>, 1, InterPlace<C, R, m![1]>>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                pending = following;
            }
            let mut lowering = this.down(device, 0);
            let (w_gate, w_up) = pending;
            let product = {
                let gate: MlpOut<C, R> = W::multiply(device, &rows, &w_gate);
                let up: MlpOut<C, R> = W::multiply(device, &rows, &w_up);
                swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
            };
            let place = inter
                .view_mut()
                .tile::<m![1], 1, InterRow<C, R, m![1]>>(0)
                .tile::<InterTiles<C>, 1, InterPlace<C, R, m![1]>>(last);
            contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));

            // # Down projection, an output tile at a time
            let rows = contramap::<DownRows<C, R>, { Transport::Tdma }, (), _>(
                device,
                inter.view().tile::<m![1], 1, InterRead<C, R, m![1]>>(t),
            );
            let rows =
                contramap::<DownTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let mut down = DownOut::<C, R, m![1]>::new();
            let last = const { DownPart::<C>::SIZE / DownTile::<C>::SIZE - 1 };
            #[unroll]
            for tile in 0..const { DownPart::<C>::SIZE / DownTile::<C>::SIZE - 1 } {
                let following = this.down(device, tile + 1);
                let weight = lowering;
                let lowered: Lowered<C, R> = W::multiply(device, &rows, &weight);
                let place = down
                    .view_mut()
                    .tile::<m![1], 1, LoweredRow<C, R, m![1]>>(0)
                    .tile::<DownTiles<C>, 1, LoweredPlace<C, R, m![1]>>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
                lowering = following;
            }
            ahead = next.heads(device);
            let weight = lowering;
            let lowered: Lowered<C, R> = W::multiply(device, &rows, &weight);
            let place = down
                .view_mut()
                .tile::<m![1], 1, LoweredRow<C, R, m![1]>>(0)
                .tile::<DownTiles<C>, 1, LoweredPlace<C, R, m![1]>>(last);
            contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
            let down = contramap::<Act<C, R>, { Transport::Tdma }, (), _>(device, &down);
            x = {
                let added = contramap::<AddedRows<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &down,
                );
                add(device, &middle, &added)
            };
        }
        let x: Act<C, R> = Convert::<bf16>::new().forward(device, &x);
        contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (input, t, &x))
    } else if rows <= Rows16::SIZE {
        // # One tile of 16 rows
        type R = Rows16;
        let t = 0;
        let x = contramap::<Act<C, R>, { Transport::Tdma }, (), _>(device, (&input, t));
        let mut x: Residual<C, R> = Convert::<f32>::new().forward(device, &x);
        let mut ahead = layer(0).heads(device);
        for l in 0..DEPTH {
            let this = layer(l);
            let next = layer((l + 1) % DEPTH);
            let (w_q, w_k, w_v) = ahead;
            let mut spread = HiddenHbm::<C>::new();

            // # Query, key and value heads
            let gain =
                contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(device, this.norms()[0]);
            let (gain_q, gain_k) = head_gains(device, norms, l);
            let rows =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            spread =
                contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (spread, t, &rows));
            let query =
                contramap::<QueryRows<C, R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let key = contramap::<KeyRows<C, R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let gain =
                contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(device, this.norms()[1]);
            let query =
                contramap::<QueryTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &query);
            let key =
                contramap::<KeyTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &key);
            let (q, k, v) = {
                let key = &key;
                let q: QProduct<C, R> = W::multiply(device, &query, &w_q);
                let q: QStore<C, R> = q.relabel();
                let k: KvStore<C, R> = W::multiply(device, key, &w_k);
                let v: KvStore<C, R> = W::multiply(device, key, &w_v);
                let q = normalize::<_, _, EPSILON>(device, q, &gain_q);
                let q = Rotary::<Head, Head>::new().forward(device, (&q, query_low, query_high, t));
                let k = normalize::<_, _, EPSILON>(device, k, &gain_k);
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                (q, k, v)
            };
            let q_hbm = contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (QRowsHbm::<C>::new(), t, &q),
            );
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
            let (attended, w_o) = attend(device, &this, (&q_hbm, &history, work));
            let attended =
                attended.relabel::<Chip, m![{ Symbol<Reach> }, { Symbol<QueryWidth<C>> }]>();

            // # Output projection
            let rows =
                contramap::<OutputRows<C, R>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let mut pending = this.gate_up(device, 0);
            let rows =
                contramap::<OutputTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let o = {
                let o: Projected<C, R> = W::multiply(device, &rows, &w_o);
                contramap::<Act<C, R>, { Transport::Tdma }, (), _>(device, &o)
            };
            let middle = {
                let added =
                    contramap::<AddedRows<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &o);
                add(device, &x, &added)
            };

            // # Gated feed-forward, an output tile at a time
            let rows = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                device, &middle, &gain,
            );
            spread =
                contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (spread, t, &rows));
            let rows =
                contramap::<GateRows<C, R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let rows =
                contramap::<GateTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let mut inter = InterHbm::<C, R, m![1]>::new();
            let last = const { InterPart::<C>::SIZE / InterTile::<C>::SIZE - 1 };
            #[unroll]
            for tile in 0..const { InterPart::<C>::SIZE / InterTile::<C>::SIZE - 1 } {
                let following = this.gate_up(device, tile + 1);
                let (w_gate, w_up) = pending;
                let product = {
                    let gate: MlpOut<C, R> = W::multiply(device, &rows, &w_gate);
                    let up: MlpOut<C, R> = W::multiply(device, &rows, &w_up);
                    swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                };
                let place = inter
                    .view_mut()
                    .tile::<m![1], 1, InterRow<C, R, m![1]>>(0)
                    .tile::<InterTiles<C>, 1, InterPlace<C, R, m![1]>>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                pending = following;
            }
            let mut lowering = this.down(device, 0);
            let (w_gate, w_up) = pending;
            let product = {
                let gate: MlpOut<C, R> = W::multiply(device, &rows, &w_gate);
                let up: MlpOut<C, R> = W::multiply(device, &rows, &w_up);
                swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
            };
            let place = inter
                .view_mut()
                .tile::<m![1], 1, InterRow<C, R, m![1]>>(0)
                .tile::<InterTiles<C>, 1, InterPlace<C, R, m![1]>>(last);
            contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));

            // # Down projection, an output tile at a time
            let rows = contramap::<DownRows<C, R>, { Transport::Tdma }, (), _>(
                device,
                inter.view().tile::<m![1], 1, InterRead<C, R, m![1]>>(t),
            );
            let rows =
                contramap::<DownTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let mut down = DownOut::<C, R, m![1]>::new();
            let last = const { DownPart::<C>::SIZE / DownTile::<C>::SIZE - 1 };
            #[unroll]
            for tile in 0..const { DownPart::<C>::SIZE / DownTile::<C>::SIZE - 1 } {
                let following = this.down(device, tile + 1);
                let weight = lowering;
                let lowered: Lowered<C, R> = W::multiply(device, &rows, &weight);
                let place = down
                    .view_mut()
                    .tile::<m![1], 1, LoweredRow<C, R, m![1]>>(0)
                    .tile::<DownTiles<C>, 1, LoweredPlace<C, R, m![1]>>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
                lowering = following;
            }
            ahead = next.heads(device);
            let weight = lowering;
            let lowered: Lowered<C, R> = W::multiply(device, &rows, &weight);
            let place = down
                .view_mut()
                .tile::<m![1], 1, LoweredRow<C, R, m![1]>>(0)
                .tile::<DownTiles<C>, 1, LoweredPlace<C, R, m![1]>>(last);
            contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
            let down = contramap::<Act<C, R>, { Transport::Tdma }, (), _>(device, &down);
            x = {
                let added = contramap::<AddedRows<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &down,
                );
                add(device, &middle, &added)
            };
        }
        let x: Act<C, R> = Convert::<bf16>::new().forward(device, &x);
        contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (input, t, &x))
    } else {
        // # Tiles of `Wide` rows
        let tiles = rows.div_ceil(Wide::<C>::SIZE);
        let last_rows = tiles - 1;
        let first = layer(0);
        let gain =
            contramap::<NormGain<C, Wide<C>>, { Transport::Tdma }, (), _>(device, first.norms()[0]);
        let (mut x_hbm, mut spread) = (ResidualHbm::<C>::new(), HiddenHbm::<C>::new());
        for t in 0..tiles {
            let x = contramap::<Act<C, Wide<C>>, { Transport::Tdma }, (), _>(device, (&input, t));
            let x: Residual<C, Wide<C>> = Convert::<f32>::new().forward(device, &x);
            x_hbm = contramap::<ResidualHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
            let x =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            spread = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (spread, t, &x));
        }
        let mut ahead = first.heads(device);
        for l in 0..DEPTH {
            let this = layer(l);
            let next = layer((l + 1) % DEPTH);

            // # Query, key and value heads
            let (w_q, w_k, w_v) = ahead;
            let (gain_q, gain_k) = head_gains(device, norms, l);
            let early = const { lands_early::<C>() }.then(|| landed(device, &this));
            let (mut q_hbm, mut k_hbm, mut v_hbm) =
                (QRowsHbm::<C>::new(), KvRowsHbm::new(), KvRowsHbm::new());
            let mut query = contramap::<QueryRows<C, Wide<C>>, { Transport::Tdma }, (), _>(
                device,
                (&spread, 0),
            );
            let mut key =
                contramap::<KeyRows<C, Wide<C>>, { Transport::Tdma }, (), _>(device, (&spread, 0));
            for t in 0..last_rows {
                let query_trf =
                    contramap::<QueryTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &query,
                    );
                let key_trf = contramap::<KeyTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &key,
                );
                query = contramap::<QueryRows<C, Wide<C>>, { Transport::Tdma }, (), _>(
                    device,
                    (&spread, t + 1),
                );
                key = contramap::<KeyRows<C, Wide<C>>, { Transport::Tdma }, (), _>(
                    device,
                    (&spread, t + 1),
                );
                let (q, k, v) = {
                    let key = &key_trf;
                    let q: QProduct<C, Wide<C>> = W::multiply(device, &query_trf, &w_q);
                    let q: QStore<C, Wide<C>> = q.relabel();
                    let k: KvStore<C, Wide<C>> = W::multiply(device, key, &w_k);
                    let v: KvStore<C, Wide<C>> = W::multiply(device, key, &w_v);
                    let q = normalize::<_, _, EPSILON>(device, q, &gain_q);
                    let q =
                        Rotary::<Head, Head>::new().forward(device, (&q, query_low, query_high, t));
                    let k = normalize::<_, _, EPSILON>(device, k, &gain_k);
                    let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                    (q, k, v)
                };
                q_hbm =
                    contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
                k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
                v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));
            }
            let query_trf = contramap::<QueryTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &query,
            );
            let key_trf = contramap::<KeyTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &key,
            );
            let (q, k, v) = {
                let key = &key_trf;
                let q: QProduct<C, Wide<C>> = W::multiply(device, &query_trf, &w_q);
                let q: QStore<C, Wide<C>> = q.relabel();
                let k: KvStore<C, Wide<C>> = W::multiply(device, key, &w_k);
                let v: KvStore<C, Wide<C>> = W::multiply(device, key, &w_v);
                let q = normalize::<_, _, EPSILON>(device, q, &gain_q);
                let q = Rotary::<Head, Head>::new()
                    .forward(device, (&q, query_low, query_high, last_rows));
                let k = normalize::<_, _, EPSILON>(device, k, &gain_k);
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, last_rows));
                (q, k, v)
            };
            q_hbm = contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (q_hbm, last_rows, &q),
            );
            k_hbm =
                contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, last_rows, &k));
            v_hbm =
                contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, last_rows, &v));

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended = PagedAttn::<C>::default()
                .forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));
            let w_o = early.unwrap_or_else(|| landed(device, &this));
            let attended =
                attended.relabel::<Chip, m![{ Symbol<Reach> }, { Symbol<QueryWidth<C>> }]>();

            // # Output projection
            let gain = contramap::<NormGain<C, Wide<C>>, { Transport::Tdma }, (), _>(
                device,
                this.norms()[1],
            );
            let mut pending = this.gate_up(device, 0);
            let mut middle = ResidualHbm::<C>::new();
            let mut rows = contramap::<OutputRows<C, Wide<C>>, { Transport::Tdma }, (), _>(
                device,
                (&attended, 0),
            );
            for t in 0..last_rows {
                let register =
                    contramap::<OutputTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &rows,
                    );
                let residual = contramap::<Residual<C, Wide<C>>, { Transport::Tdma }, (), _>(
                    device,
                    (&x_hbm, t),
                );
                rows = contramap::<OutputRows<C, Wide<C>>, { Transport::Tdma }, (), _>(
                    device,
                    (&attended, t + 1),
                );
                let o = {
                    let o: Projected<C, Wide<C>> = W::multiply(device, &register, &w_o);
                    contramap::<Act<C, Wide<C>>, { Transport::Tdma }, (), _>(device, &o)
                };
                let m = {
                    let added =
                        contramap::<AddedRows<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, &o,
                        );
                    add(device, &residual, &added)
                };
                middle = contramap::<ResidualHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (middle, t, &m),
                );
                let m = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                    device, &m, &gain,
                );
                spread =
                    contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (spread, t, &m));
            }
            let register = contramap::<OutputTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &rows,
            );
            let residual = contramap::<Residual<C, Wide<C>>, { Transport::Tdma }, (), _>(
                device,
                (&x_hbm, last_rows),
            );
            let o = {
                let o: Projected<C, Wide<C>> = W::multiply(device, &register, &w_o);
                contramap::<Act<C, Wide<C>>, { Transport::Tdma }, (), _>(device, &o)
            };
            let m = {
                let added = contramap::<AddedRows<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &o,
                );
                add(device, &residual, &added)
            };
            middle = contramap::<ResidualHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, last_rows, &m),
            );
            let m =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &m, &gain);
            spread = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (spread, last_rows, &m),
            );

            // # Gated feed-forward
            let mut inter = InterHbm::<C, Wide<C>, PaddedTiles<C>>::new();
            #[unroll]
            for tile in 0..const { InterPart::<C>::SIZE / InterTile::<C>::SIZE - 1 } {
                let following = this.gate_up(device, tile + 1);
                let (w_gate, w_up) = pending;
                {
                    let mut rows = contramap::<GateRows<C, Wide<C>>, { Transport::Tdma }, (), _>(
                        device,
                        (&spread, 0),
                    );
                    for t in 0..last_rows {
                        let register = contramap::<
                            GateTrf<C, Wide<C>>,
                            { Transport::Direct(Tu::Sub) },
                            (),
                            _,
                        >(device, &rows);
                        rows = contramap::<GateRows<C, Wide<C>>, { Transport::Tdma }, (), _>(
                            device,
                            (&spread, t + 1),
                        );
                        let product = {
                            let gate: MlpOut<C, Wide<C>> = W::multiply(device, &register, &w_gate);
                            let up: MlpOut<C, Wide<C>> = W::multiply(device, &register, &w_up);
                            swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                        };
                        let place = inter
                            .view_mut()
                            .tile::<PaddedTiles<C>, 1, InterRow<C, Wide<C>, PaddedTiles<C>>>(t)
                            .tile::<InterTiles<C>, 1, InterPlace<C, Wide<C>, PaddedTiles<C>>>(tile);
                        contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                    }
                    let register =
                        contramap::<GateTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, &rows,
                        );
                    let product = {
                        let gate: MlpOut<C, Wide<C>> = W::multiply(device, &register, &w_gate);
                        let up: MlpOut<C, Wide<C>> = W::multiply(device, &register, &w_up);
                        swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                    };
                    let place = inter
                        .view_mut()
                        .tile::<PaddedTiles<C>, 1, InterRow<C, Wide<C>, PaddedTiles<C>>>(last_rows)
                        .tile::<InterTiles<C>, 1, InterPlace<C, Wide<C>, PaddedTiles<C>>>(tile);
                    contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                }
                pending = following;
            }
            let mut lowering = this.down(device, 0);
            let last = const { InterPart::<C>::SIZE / InterTile::<C>::SIZE - 1 };
            let (w_gate, w_up) = pending;
            {
                let mut rows = contramap::<GateRows<C, Wide<C>>, { Transport::Tdma }, (), _>(
                    device,
                    (&spread, 0),
                );
                for t in 0..last_rows {
                    let register =
                        contramap::<GateTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, &rows,
                        );
                    rows = contramap::<GateRows<C, Wide<C>>, { Transport::Tdma }, (), _>(
                        device,
                        (&spread, t + 1),
                    );
                    let product = {
                        let gate: MlpOut<C, Wide<C>> = W::multiply(device, &register, &w_gate);
                        let up: MlpOut<C, Wide<C>> = W::multiply(device, &register, &w_up);
                        swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                    };
                    let place = inter
                        .view_mut()
                        .tile::<PaddedTiles<C>, 1, InterRow<C, Wide<C>, PaddedTiles<C>>>(t)
                        .tile::<InterTiles<C>, 1, InterPlace<C, Wide<C>, PaddedTiles<C>>>(last);
                    contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                }
                let register =
                    contramap::<GateTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &rows,
                    );
                let product = {
                    let gate: MlpOut<C, Wide<C>> = W::multiply(device, &register, &w_gate);
                    let up: MlpOut<C, Wide<C>> = W::multiply(device, &register, &w_up);
                    swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                };
                let place = inter
                    .view_mut()
                    .tile::<PaddedTiles<C>, 1, InterRow<C, Wide<C>, PaddedTiles<C>>>(last_rows)
                    .tile::<InterTiles<C>, 1, InterPlace<C, Wide<C>, PaddedTiles<C>>>(last);
                contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
            }

            // # Down projection
            let mut down = DownOut::<C, Wide<C>, WideTiles<C>>::new();
            #[unroll]
            for tile in 0..const { DownPart::<C>::SIZE / DownTile::<C>::SIZE - 1 } {
                let following = this.down(device, tile + 1);
                let weight = lowering;
                let mut rows = contramap::<DownRows<C, Wide<C>>, { Transport::Tdma }, (), _>(
                    device,
                    inter
                        .view()
                        .tile::<PaddedTiles<C>, 1, InterRead<C, Wide<C>, PaddedTiles<C>>>(0),
                );
                for t in 0..last_rows {
                    let register =
                        contramap::<DownTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, &rows,
                        );
                    rows = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                        device,
                        inter
                            .view()
                            .tile::<PaddedTiles<C>, 1, InterRead<C, Wide<C>, PaddedTiles<C>>>(
                                t + 1,
                            ),
                    );
                    let lowered: Lowered<C, Wide<C>> = W::multiply(device, &register, &weight);
                    let place = down
                        .view_mut()
                        .tile::<WideTiles<C>, 1, LoweredRow<C, Wide<C>, WideTiles<C>>>(t)
                        .tile::<DownTiles<C>, 1, LoweredPlace<C, Wide<C>, WideTiles<C>>>(tile);
                    contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
                }
                let register =
                    contramap::<DownTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &rows,
                    );
                let lowered: Lowered<C, Wide<C>> = W::multiply(device, &register, &weight);
                let place = down
                    .view_mut()
                    .tile::<WideTiles<C>, 1, LoweredRow<C, Wide<C>, WideTiles<C>>>(last_rows)
                    .tile::<DownTiles<C>, 1, LoweredPlace<C, Wide<C>, WideTiles<C>>>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
                lowering = following;
            }
            ahead = next.heads(device);
            let gain = contramap::<NormGain<C, Wide<C>>, { Transport::Tdma }, (), _>(
                device,
                next.norms()[0],
            );
            let last = const { DownPart::<C>::SIZE / DownTile::<C>::SIZE - 1 };
            let weight = lowering;
            let mut rows = contramap::<DownRows<C, Wide<C>>, { Transport::Tdma }, (), _>(
                device,
                inter
                    .view()
                    .tile::<PaddedTiles<C>, 1, InterRead<C, Wide<C>, PaddedTiles<C>>>(0),
            );
            let mut register =
                contramap::<DownTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
            rows = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                inter
                    .view()
                    .tile::<PaddedTiles<C>, 1, InterRead<C, Wide<C>, PaddedTiles<C>>>(1),
            );
            let lowered: Lowered<C, Wide<C>> = W::multiply(device, &register, &weight);
            let place = down
                .view_mut()
                .tile::<WideTiles<C>, 1, LoweredRow<C, Wide<C>, WideTiles<C>>>(0)
                .tile::<DownTiles<C>, 1, LoweredPlace<C, Wide<C>, WideTiles<C>>>(last);
            contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
            register = contramap::<DownTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &rows,
            );
            // The next layer's norm of a tile runs here too: its own loop would leave `Main`
            // idle.
            for t in 0..last_rows {
                rows = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    inter
                        .view()
                        .tile::<PaddedTiles<C>, 1, InterRead<C, Wide<C>, PaddedTiles<C>>>(t + 2),
                );
                let lowered: Lowered<C, Wide<C>> = W::multiply(device, &register, &weight);
                let sum = {
                    let residual = contramap::<Residual<C, Wide<C>>, { Transport::Tdma }, (), _>(
                        device,
                        (&middle, t),
                    );
                    let mut rows = Act::<C, Wide<C>>::new();
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            down.view()
                                .tile::<WideTiles<C>, 1, LoweredRead<C, Wide<C>, WideTiles<C>>>(t),
                            rows.view_mut(),
                        ),
                    );
                    let added =
                        contramap::<AddedRows<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, &rows,
                        );
                    add(device, &residual, &added)
                };
                register = contramap::<DownTrf<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
                let normed = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                    device, &sum, &gain,
                );
                x_hbm = contramap::<ResidualHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (x_hbm, t, &sum),
                );
                spread = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (spread, t, &normed),
                );
                let place = down
                    .view_mut()
                    .tile::<WideTiles<C>, 1, LoweredRow<C, Wide<C>, WideTiles<C>>>(t + 1)
                    .tile::<DownTiles<C>, 1, LoweredPlace<C, Wide<C>, WideTiles<C>>>(last);
                contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
            }
            let sum = {
                let residual = contramap::<Residual<C, Wide<C>>, { Transport::Tdma }, (), _>(
                    device,
                    (&middle, last_rows),
                );
                let mut rows = Act::<C, Wide<C>>::new();
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        down.view()
                            .tile::<WideTiles<C>, 1, LoweredRead<C, Wide<C>, WideTiles<C>>>(
                                last_rows,
                            ),
                        rows.view_mut(),
                    ),
                );
                let added = contramap::<AddedRows<C, Wide<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
                add(device, &residual, &added)
            };
            let normed = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                device, &sum, &gain,
            );
            x_hbm = contramap::<ResidualHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (x_hbm, last_rows, &sum),
            );
            spread = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (spread, last_rows, &normed),
            );
        }

        // # The last layer's rows without their extra precision
        let mut output = input;
        for t in 0..tiles {
            let x =
                contramap::<Residual<C, Wide<C>>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let x: Act<C, Wide<C>> = Convert::<bf16>::new().forward(device, &x);
            output = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (output, t, &x));
        }
        output
    }
}

/// Whether the output projection's weights land before the scores of the attention before it: those
/// of a prompt chunk leave a slice two pages for them.
const fn lands_early<const C: Config>() -> bool {
    OPart::<C>::SIZE * ATTENDED * size_of::<bf16>() <= 2 * PAGE
}

/// The output projection's weights.
#[inline]
fn landed<const C: Config, W: Stored<C>>(device: &mut Device, layer: &W) -> OutputWeight<C, W> {
    let mut place = W::unlanded();
    layer.land_output(device, &mut place);
    place
}

/// The attended rows, and the output projection's weights: they land once the last history read is
/// in flight, as the scores that follow need no transfer, or behind scores that leave them no room.
#[inline]
fn attend<const C: Config, W: Stored<C>>(
    device: &mut Device,
    layer: &W,
    (query, history, work): (
        &QRowsHbm<C>,
        &paged::Retained<'_, Reach, KvHeads, Head>,
        &LayerWork<'_, C>,
    ),
) -> (QRowsHbm<C>, OutputWeight<C, W>) {
    if const { lands_early::<C>() } {
        let mut weight = W::unlanded();
        let mut attended = QRowsHbm::<C>::new();
        let land = &mut |device: &mut Device| layer.land_output(device, &mut weight);
        PagedAttn::<C>::default().forward(device, (query, history, work, land, &mut attended));
        (attended, weight)
    } else {
        let mut attended = QRowsHbm::<C>::new();
        let nothing = &mut |_: &mut Device| {};
        PagedAttn::<C>::default().forward(device, (query, history, work, nothing, &mut attended));
        (attended, landed(device, layer))
    }
}

/// The gains of layer `layer`'s query and key heads, in the slices `Q` and `K` that hold them.
#[inline]
fn head_gains<Q: M, K: M, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    norms: Option<HeadNorms<'_, DEPTH, EPSILON>>,
    layer: usize,
) -> (Option<HeadGainDm<Q>>, Option<HeadGainDm<K>>) {
    let Some([query, key]) = norms else {
        return (None, None);
    };
    let query = Depth::layer(&query.weight.tensor, layer);
    let query = contramap::<Scale<Head>, { Transport::Tdma }, (), _>(device, &query);
    let key = Depth::layer(&key.weight.tensor, layer);
    let key = contramap::<Scale<Head>, { Transport::Tdma }, (), _>(device, &key);
    // SAFETY: every slice holds the same gain, whatever its coordinates are called.
    unsafe { (Some(query.reshape()), Some(key.reshape())) }
}

/// Output tile `tile` of the rows of `term`, the gate's or the up projection's.
pub(in crate::models::decoder) fn gate_up_tile<'w, const C: Config, D: Scalar, Row: M>(
    rows: HbmTensorView<'w, D, Chip, GateUpSource<C, Row>>,
    term: usize,
    tile: usize,
) -> HbmTensorView<'w, D, Chip, GateUpTile<C, Row>> {
    rows.tile::<m![Term], 1, m![Term = 1 # Term, { Symbol<Intermediate<C>> }, { Row }]>(term)
        .tile::<InterTiles<C>, 1, GateUpTile<C, Row>>(tile)
}

/// The FP32 rows of a residual and what a block adds to them, not rounded: that waits in registers.
#[inline]
pub(in crate::models::decoder) fn add<C: M, S: M, Elem: M + 'static, Added: M>(
    device: &mut Device,
    residual: &DmTensor<f32, Chip, C, S, Elem>,
    added: &VrfTensor<f32, Chip, C, S, Added>,
) -> DmTensor<f32, Chip, C, S, Elem> {
    const { assert!(Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8)) };
    map(
        device,
        Map::<DmTensor<f32, _, _, _, _>, Packets<m![{ Elem } / 8], m![{ Elem } % 8]>>::fours(|x| {
            x.add(added)
        }),
        residual.view(),
    )
}

/// The codes and the scales of a weight, each output's scale in every slice that holds it.
#[inline]
pub(in crate::models::decoder) fn land<
    Cl: M,
    S: M,
    Out: M + 'static,
    In: M + 'static,
    Codes: M,
    Scales: M,
>(
    device: &mut Device,
    (codes, scales): (
        HbmTensorView<'_, f8e4m3, Chip, Codes>,
        HbmTensorView<'_, f32, Chip, Scales>,
    ),
) -> Coded<Cl, S, Out, In> {
    Scaled {
        codes: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, codes),
        scales: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, scales),
        extra: (),
    }
}
