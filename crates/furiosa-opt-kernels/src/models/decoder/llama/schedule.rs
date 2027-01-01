//! The schedules of Llama's binding: a launch of each root over each number format its checkpoints
//! store, every layer as one flat program.
//!
//! - [`Program`] is a layer as its launch runs it. [`Weights`] is the form of the weights that rows
//!   of BF16 meet: BF16 values, E4M3 codes under one scale an output, or E2M1 codes under one a
//!   block. [`CodedLayer`] has E4M3 weights whose activations quantize too.
//! - A tile's rows cost a contraction and the copies its registers take what the whole tile does. A
//!   launch's code is one task's at most, which holds two straight layers beside the tiled one; more
//!   than 16 rows take the tiled one, whose loops also run once.
//! - A layer's gate, up and down weights together do not fit DM, so each comes in output tiles.
//!   They are most of its transfer time, so the next tile is always queued before the one in hand
//!   is multiplied.
//! - A straight layer's rows reach a projection's register through HBM, which lands one copy in
//!   every output group's slices.
//! - A stage of the tiled layer runs over the live tiles of [`Weights::Tile`] rows, which fill at
//!   most one register bank, and each weight tile meets all of them before the next takes its place.
//!   A tile's rows load while the tile before multiplies, once its register holds that tile's.
//! - [`Updates`] is what a call's adapters add to the output of each weight tile; a call that runs
//!   none adds nothing, and one that runs some takes the tiled layer at any size.
//! - Every function that only a device runs is `#[inline]`, or the crate would generate host code
//!   for it.

use super::{
    Adapted, Base, Body, CONFIG, ClQ, Classifier, Dense, EPSILON, HeadGainDm, HeadNorm, HiddenHbm,
    Input, Launch, LayerCache, LayerWork, Model, Norm, Operands, Outcome, RotHbm, SCALE, Scores,
    Stack, State, Values, WeightScaled, normalize, run_body,
};
use crate::functional::On;
use crate::functional::activation::swiglu;
use crate::functional::attention::full::head::Scale;
use crate::functional::elementwise::add;
use crate::functional::linear::nvfp4::tiled;
use crate::functional::normalization::rms_norm;
use crate::functional::quantization::quantize;
use crate::functional::rotary::rotate;
use crate::models::decoder::{
    self, Capacity, Config, Groups, Head, Hidden, Intermediate, KvHeads, QueryWidth, Rank, Ranks,
    Reach,
};
use crate::modules::activation::Silu;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::attention::{Attention, KeyValue, NormalizedQkv, Positioned, Projection};
use crate::modules::elementwise::{Add, Convert, Multiply};
use crate::modules::feedforward::glu::Glu;
use crate::modules::indexing::{Gather, Scatter};
use crate::modules::rotary::Rotary;
use crate::modules::transformer::PreNorm;
use crate::primitives::contract::{LaneMode, Nest, Operand};
use crate::primitives::contramap::ClusterSwap;
use crate::primitives::hardware::engine::VRF;
use crate::primitives::order::{self, Lanes, Looked, Packets, Turned};
use crate::primitives::reduce::{Along, Slices};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{
    Command, Contract, Contramap, Map, Reduce, Transport, ZipWith, contract, contramap, map,
    reduce, zip_with,
};
use crate::tensor::layout::{AxisFactor, Cells, FetchWidth, Flat, SizeOf, only_axis};
use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
use crate::tensor::quantization::{Quantization, Scaled, WeightShape};
use crate::tensor::scalar::{F32, Finite};
use crate::tensor::{Chip, alloc, dm, hbm, prelude::*, view};
use crate::{Module, Scheduled};
pub use blocks::BlockScaled;
use core::marker::PhantomData;
use std::marker::ConstParamTy;

/// The layer of E4M3 weights with one scale per output channel, over activations that quantize per
/// token at run time.
pub type ChannelScaled = CodedLayer<CONFIG, CodedProjections<CONFIG>, EPSILON>;

/// A causal model: the selected rows' greedy tokens.
impl<'i, 'a, 's, 'b, const C: Config, L, const N: usize, const E: usize, const TIED: bool, A>
    Module<(
        &'i mut Input<&'a Operands<C>>,
        State<'s, C, Stack<'b, [A; N]>>,
    )> for Scheduled<Model<C, L, N, E, TIED>>
where
    L: Program<C, E, A>,
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (body, tokens)): (
            &'i mut Input<&'a Operands<C>>,
            State<'s, C, Stack<'b, [A; N]>>,
        ),
    ) {
        let decoder::ForCausalLM { model, lm_head } = &self.0;
        let (rows, selected) = run(device, model, (input, body));
        lm_head.read(device, &rows, selected, tokens);
    }
}

/// A base model: the selected rows' hidden values.
impl<'i, 'a, 's, 'b, const C: Config, L, const N: usize, const E: usize, A>
    Module<(
        &'i mut Input<&'a Operands<C>>,
        State<'s, C, Stack<'b, [A; N]>, Values<C>>,
    )> for Scheduled<Base<C, L, N, E>>
where
    L: Program<C, E, A>,
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (body, values)): (
            &'i mut Input<&'a Operands<C>>,
            State<'s, C, Stack<'b, [A; N]>, Values<C>>,
        ),
    ) {
        let model = &self.0;
        let (rows, selected) = run(device, model, (input, body));
        selected.hidden(device, &rows, values);
    }
}

/// A sequence classifier: the selected rows' scores.
impl<'i, 'a, 's, 'b, const C: Config, L, const N: usize, const E: usize, A>
    Module<(
        &'i mut Input<&'a Operands<C>>,
        State<'s, C, Stack<'b, [A; N]>, Scores>,
    )> for Scheduled<Classifier<C, L, N, E>>
where
    L: Program<C, E, A>,
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (body, scores)): (
            &'i mut Input<&'a Operands<C>>,
            State<'s, C, Stack<'b, [A; N]>, Scores>,
        ),
    ) {
        let decoder::ForSequenceClassification { model, score } = &self.0;
        let (rows, selected) = run(device, model, (input, body));
        score.read(device, &rows, selected, scores);
    }
}

/// A layer as a launch runs all of them, its norms' epsilon `E` and each layer's adapter slot `A`.
pub(crate) trait Program<const C: Config, const E: usize, A>:
    Transfer<In<Dram> = Self>
{
    /// Every layer of `stack` over a launch's live rows: the last layer's rows.
    fn run<const N: usize>(
        device: &mut Device,
        layers: (&Layers<Self, N>, &[A; N]),
        hidden: HiddenHbm<C>,
        launch: Launch<'_, C>,
    ) -> HiddenHbm<C>;
}

/// BF16 weights, the heads normed.
impl<const C: Config, const E: usize, A: Updates<C, Self>> Program<C, E, A>
    for Dense<C, HeadNorm<E>, E>
{
    #[inline]
    fn run<const N: usize>(
        device: &mut Device,
        (stack, slots): (&Layers<Self, N>, &[A; N]),
        hidden: HiddenHbm<C>,
        launch: Launch<'_, C>,
    ) -> HiddenHbm<C> {
        let heads = &stack.self_attn.qkv.projection;
        let norms = Some([&heads.q_norm, &heads.k_norm]);
        forward::<C, Self, A, N, E>(device, (stack, slots), norms, hidden, launch)
    }
}

/// BF16 weights, the heads as projected.
impl<const C: Config, const E: usize, A: Updates<C, Self>> Program<C, E, A> for Dense<C, (), E> {
    #[inline]
    fn run<const N: usize>(
        device: &mut Device,
        (stack, slots): (&Layers<Self, N>, &[A; N]),
        hidden: HiddenHbm<C>,
        launch: Launch<'_, C>,
    ) -> HiddenHbm<C> {
        forward::<C, Self, A, N, E>(device, (stack, slots), None, hidden, launch)
    }
}

/// E4M3 weights under one scale an output channel, the heads normed.
impl<const C: Config, const E: usize> Program<C, E, ()> for WeightScaled<C, HeadNorm<E>, E> {
    #[inline]
    fn run<const N: usize>(
        device: &mut Device,
        (stack, slots): (&Layers<Self, N>, &[(); N]),
        hidden: HiddenHbm<C>,
        launch: Launch<'_, C>,
    ) -> HiddenHbm<C> {
        let heads = &stack.self_attn.qkv.projection;
        let norms = Some([&heads.q_norm, &heads.k_norm]);
        forward::<C, Self, (), N, E>(device, (stack, slots), norms, hidden, launch)
    }
}

/// NVFP4 weights.
impl Program<CONFIG, EPSILON, ()> for BlockScaled {
    #[inline]
    fn run<const N: usize>(
        device: &mut Device,
        (stack, slots): (&Layers<Self, N>, &[(); N]),
        hidden: HiddenHbm<CONFIG>,
        launch: Launch<'_, CONFIG>,
    ) -> HiddenHbm<CONFIG> {
        forward::<CONFIG, Self, (), N, EPSILON>(device, (stack, slots), None, hidden, launch)
    }
}

/// E4M3 weights and activations: the checkpoint's codes and channel scales run unchanged.
impl<const C: Config, const E: usize> Program<C, E, ()> for CodedLayer<C, CodedProjections<C>, E> {
    #[inline]
    fn run<const N: usize>(
        device: &mut Device,
        (stack, _): (&Layers<Self, N>, &[(); N]),
        hidden: HiddenHbm<C>,
        launch: Launch<'_, C>,
    ) -> HiddenHbm<C> {
        let heads = (&stack.self_attn.qkv.projection, None);
        forward_coded::<C, Shared<C>, _, N, E>(device, stack, heads, hidden, launch)
    }
}

/// The same under the scales a load folded, the heads normed.
impl<const C: Config, const E: usize> Program<C, E, ()>
    for CodedLayer<C, NormalizedQkv<CodedProjections<C>, Norm<Head, E>, Norm<Head, E>>, E>
{
    #[inline]
    fn run<const N: usize>(
        device: &mut Device,
        (stack, _): (&Layers<Self, N>, &[(); N]),
        hidden: HiddenHbm<C>,
        launch: Launch<'_, C>,
    ) -> HiddenHbm<C> {
        let heads = &stack.self_attn.qkv.projection;
        let heads = (&heads.projection, Some([&heads.q_norm, &heads.k_norm]));
        forward_coded::<C, Paired<C>, _, N, E>(device, stack, heads, hidden, launch)
    }
}

axes![
    Rows8 = 8,
    Rows16 = 16,
    Wide32 = 32,
    Wide64 = 64,
    Term = 2,
    Part = 2
];

/// The layers `L` of a launch, stacked leaf by leaf.
type Layers<L, const DEPTH: usize> = <L as Transfer>::In<(Depth<DEPTH>, Dram)>;

/// A share of a width that a group of slices, a slice or a weight tile holds.
#[derive(Clone, Copy, PartialEq, Eq, ConstParamTy)]
enum Stage {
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

/// How much of a width, or how many slices, one [`Stage`] is for a model of dimensions `C`.
struct PartSize<const C: Config, W, const PART: Stage>(PhantomData<fn() -> W>);

impl<const C: Config, W: Weights<C>, const PART: Stage> AxisName for PartSize<C, W, PART> {
    const NAME: Ident = Ident::new("PartSize");
    const SIZE: usize = share(C, W::BLOCKS, PART);
}

type OPart<const C: Config, W> = PartSize<C, W, { Stage::Output }>;

type DownPart<const C: Config, W> = PartSize<C, W, { Stage::Down }>;

type DownTile<const C: Config, W> = PartSize<C, W, { Stage::DownTile }>;

type InterPart<const C: Config, W> = PartSize<C, W, { Stage::Inter }>;

type InterTile<const C: Config, W> = PartSize<C, W, { Stage::InterTile }>;

type RowsIn<const C: Config, W> = Symbol<PartSize<C, W, { Stage::Rows }>>;

type HeadsIn<const C: Config, W> = Symbol<PartSize<C, W, { Stage::Heads }>>;

type KeysIn<const C: Config, W> = Symbol<PartSize<C, W, { Stage::Keys }>>;

type OutputIn<const C: Config, W> = Symbol<PartSize<C, W, { Stage::Attended }>>;

type MlpIn<const C: Config, W> = Symbol<PartSize<C, W, { Stage::Mlp }>>;

type DownIn<const C: Config, W> = Symbol<PartSize<C, W, { Stage::Gated }>>;

type RowsPad<const C: Config, W> = Symbol<PartSize<C, W, { Stage::RowsCopies }>>;

type HeadsPad<const C: Config, W> = Symbol<PartSize<C, W, { Stage::HeadsCopies }>>;

type KeysPad<const C: Config, W> = Symbol<PartSize<C, W, { Stage::KeysCopies }>>;

type OutputPad<const C: Config, W> = Symbol<PartSize<C, W, { Stage::OutputCopies }>>;

type GatePad<const C: Config, W> = Symbol<PartSize<C, W, { Stage::GateCopies }>>;

type DownPad<const C: Config, W> = Symbol<PartSize<C, W, { Stage::DownCopies }>>;

// # The slices that share a row's features, by what each multiplies or holds
type RowParts<const C: Config, W> = m![{ Symbol<Hidden<C>> } / ({ RowsIn<C, W> }) # ({ Symbol<PartSize<C, W, { Stage::RowsParts }>> })];

type KeyParts<const C: Config, W> = m![{ Symbol<Hidden<C>> } / ({ KeysIn<C, W> }) # ({ Symbol<PartSize<C, W, { Stage::KeysParts }>> })];

type HeadParts<const C: Config, W> = m![{ Symbol<Hidden<C>> } / ({ HeadsIn<C, W> }) # ({ Symbol<PartSize<C, W, { Stage::HeadsParts }>> })];

type MlpParts<const C: Config, W> = m![{ Symbol<Hidden<C>> } / ({ MlpIn<C, W> }) # ({ Symbol<PartSize<C, W, { Stage::MlpParts }>> })];

type DownParts<const C: Config, W> = m![
    { Symbol<Intermediate<C>> } / ({ DownIn<C, W> })
        # ({ Symbol<PartSize<C, W, { Stage::GatedParts }>> })
];

type ClO<const C: Config> = m![{ Symbol<Hidden<C>> } / ({ Symbol<Hidden<C>> } / 2)];

type ClInter<const C: Config> = m![{ Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 2)];

type OutputS<const C: Config, W> = m![
    1 # ({ OutputPad<C, W> }),
    { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2) / ({ Symbol<OPart<C, W>> }),
    { Symbol<QueryWidth<C>> } / ({ OutputIn<C, W> })
];

type GateS<const C: Config, W> = m![
    1 # ({ GatePad<C, W> }),
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<InterPart<C, W>> }),
    { MlpParts<C, W> }
];

type DownWS<const C: Config, W> = m![
    1 # ({ DownPad<C, W> }),
    { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2) / ({ Symbol<DownPart<C, W>> }),
    { DownParts<C, W> }
];

type ActS<const C: Config, W, R> = m![R / 8 # ({ RowsPad<C, W> }), { RowParts<C, W> }];

type Act<const C: Config, W, R> = DmTensor<
    bf16,
    Chip,
    EachCluster,
    ActS<C, W, R>,
    m![R % 8, { Symbol<Hidden<C>> } % ({ RowsIn<C, W> })],
>;

/// The residual stream, which takes each branch without rounding.
type Residual<const C: Config, W, R> = DmTensor<
    f32,
    Chip,
    EachCluster,
    ActS<C, W, R>,
    m![R % 8, { Symbol<Hidden<C>> } % ({ RowsIn<C, W> })],
>;

type NormGain<const C: Config, W, R> = DmTensor<
    bf16,
    Chip,
    EachCluster,
    ActS<C, W, R>,
    m![{ Symbol<Hidden<C>> } % ({ RowsIn<C, W> })],
>;

/// A tile's rows in every slice that multiplies `In` of their features, as its register holds them.
type Spread<R, C, S, In> = DmTensor<bf16, Chip, C, S, m![R % 8, R / 8, { In }]>;

type RowTrf<R, C, S, In> = TrfTensor<bf16, Chip, C, S, m![R % 8], m![R / 8, { In }]>;

type QStoreS<const C: Config, W, R> = m![
    1 # ({ HeadsPad<C, W> }),
    KvHeads % 4,
    { Symbol<Groups<C>> },
    R / 8 # ({ Symbol<PartSize<C, W, { Stage::HeadsParts }>> })
];

type KvStoreS<const C: Config, W, R> = m![
    1 # ({ KeysPad<C, W> }),
    KvHeads % 4,
    R / 8 # ({ Symbol<PartSize<C, W, { Stage::KeysParts }>> })
];

type QStore<const C: Config, W, R> = DmTensor<bf16, Chip, ClQ, QStoreS<C, W, R>, m![R % 8, Head]>;

type KvStore<const C: Config, W, R> = DmTensor<bf16, Chip, ClQ, KvStoreS<C, W, R>, m![R % 8, Head]>;

/// Rows of the hidden width as the output projection leaves them.
type Projected<const C: Config, W, R> = DmTensor<
    bf16,
    Chip,
    ClO<C>,
    m![
        1 # ({ OutputPad<C, W> }),
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2) / ({ Symbol<OPart<C, W>> }),
        R / 8 # ({ Symbol<QueryWidth<C>> } / ({ OutputIn<C, W> }))
    ],
    m![R % 8, { Symbol<Hidden<C>> } % ({ Symbol<OPart<C, W>> })],
>;

type OutputInput<const C: Config, W> = m![{ Symbol<QueryWidth<C>> } % ({ OutputIn<C, W> })];

type GateInput<const C: Config, W> = m![{ Symbol<Hidden<C>> } % ({ MlpIn<C, W> })];

type DownInput<const C: Config, W> = m![{ Symbol<Intermediate<C>> } % ({ DownIn<C, W> })];

type QueryRows<const C: Config, W, R> =
    Spread<R, ClQ, <W as Weights<C>>::QueryS, <W as Weights<C>>::HeadsInput>;

type OutputRows<const C: Config, W, R> = Spread<R, ClO<C>, OutputS<C, W>, OutputInput<C, W>>;

type GateRows<const C: Config, W, R> = Spread<R, ClInter<C>, GateS<C, W>, GateInput<C, W>>;

type DownRows<const C: Config, W, R> = Spread<R, ClO<C>, DownWS<C, W>, DownInput<C, W>>;

type QueryTrf<const C: Config, W, R> =
    RowTrf<R, ClQ, <W as Weights<C>>::QueryS, <W as Weights<C>>::HeadsInput>;

type OutputTrf<const C: Config, W, R> = RowTrf<R, ClO<C>, OutputS<C, W>, OutputInput<C, W>>;

type GateTrf<const C: Config, W, R> = RowTrf<R, ClInter<C>, GateS<C, W>, GateInput<C, W>>;

type DownTrf<const C: Config, W, R> = RowTrf<R, ClO<C>, DownWS<C, W>, DownInput<C, W>>;

/// `Tiles` row tiles of the gated product.
type InterHbm<const C: Config, R, Tiles> =
    HbmTensor<bf16, Chip, m![{ Tiles }, R, { Symbol<Intermediate<C>> }]>;

/// A row tile of it to read, and one to write an output tile at a time.
type InterRead<const C: Config, R, Tiles> =
    m![{ Tiles } = 1 # ({ Tiles }), R, { Symbol<Intermediate<C>> }];

type InterRow<const C: Config, R, Tiles> =
    m![{ Tiles } = 1 #{!} ({ Tiles }), R, { Symbol<Intermediate<C>> }];

type InterTiles<const C: Config, W> = m![
    { Symbol<Intermediate<C>> } % ({ Symbol<InterPart<C, W>> })
        / ({ Symbol<InterTile<C, W>> })
];

type InterPlace<const C: Config, W, R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    R,
    { Symbol<Intermediate<C>> } / ({ Symbol<InterPart<C, W>> }),
    { InterTiles<C, W> }
        = 1 #{!} ({ Symbol<InterPart<C, W>> } / ({ Symbol<InterTile<C, W>> })),
    { Symbol<Intermediate<C>> } % ({ Symbol<InterTile<C, W>> })
];

/// One output tile of the gate, of the up projection, or of their gated product.
type MlpOut<const C: Config, W, R> = DmTensor<
    bf16,
    Chip,
    ClInter<C>,
    m![
        1 # ({ GatePad<C, W> }),
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<InterPart<C, W>> }),
        R / 8 # ({ Symbol<PartSize<C, W, { Stage::MlpParts }>> })
    ],
    m![R % 8, { Symbol<Intermediate<C>> } % ({ Symbol<InterTile<C, W>> })],
>;

type DownS<const C: Config, W, R> = m![
    1 # ({ DownPad<C, W> }),
    { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2) / ({ Symbol<DownPart<C, W>> }),
    R / 8 # ({ Symbol<PartSize<C, W, { Stage::GatedParts }>> })
];

/// The down projection's rows, `Tiles` of them, whole once each output tile wrote its share.
type DownOut<const C: Config, W, R, Tiles> = DmTensor<
    bf16,
    Chip,
    ClO<C>,
    DownS<C, W, R>,
    m![
        { Tiles },
        { Symbol<Hidden<C>> } % ({ Symbol<DownPart<C, W>> }) / ({ Symbol<DownTile<C, W>> }),
        R % 8,
        { Symbol<Hidden<C>> } % ({ Symbol<DownTile<C, W>> })
    ],
>;

/// A row tile of them to read, and one to write an output tile at a time.
type LoweredRead<const C: Config, W, R, Tiles> = m![
    { Tiles } = 1 # ({ Tiles }),
    { DownTiles<C, W> },
    R % 8,
    { Symbol<Hidden<C>> } % ({ Symbol<DownTile<C, W>> })
];

type LoweredRow<const C: Config, W, R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    { DownTiles<C, W> },
    R % 8,
    { Symbol<Hidden<C>> } % ({ Symbol<DownTile<C, W>> })
];

type DownTiles<const C: Config, W> = m![
    { Symbol<Hidden<C>> } % ({ Symbol<DownPart<C, W>> })
        / ({ Symbol<DownTile<C, W>> })
];

type LoweredPlace<const C: Config, W, R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    { DownTiles<C, W> }
        = 1 #{!} ({ Symbol<DownPart<C, W>> } / ({ Symbol<DownTile<C, W>> })),
    R % 8,
    { Symbol<Hidden<C>> } % ({ Symbol<DownTile<C, W>> })
];

/// One output tile of the down projection's rows.
type Lowered<const C: Config, W, R> = DmTensor<
    bf16,
    Chip,
    ClO<C>,
    DownS<C, W, R>,
    m![R % 8, { Symbol<Hidden<C>> } % ({ Symbol<DownTile<C, W>> })],
>;

/// The tiles of the capacity.
type WideTiles<R> = m![{ Symbol<Capacity> } / ({ Symbol<R> })];

/// The row tiles and one more, which the last down projection's last trip loads ahead in vain.
#[derive(Clone, Debug)]
struct TilesPlusOne<C, W>(PhantomData<fn() -> (C, W)>);

impl<C: AxisName, W: AxisName> AxisName for TilesPlusOne<C, W> {
    const NAME: Ident = Ident::new("TilesPlusOne");
    const SIZE: usize = C::SIZE / W::SIZE + 1;
}

type PaddedTiles<R> = m![{ Symbol<TilesPlusOne<Capacity, R>> }];

type ResidualHbm<const C: Config> =
    HbmTensor<f32, Chip, m![{ Symbol<Capacity> }, { Symbol<Hidden<C>> }]>;

/// Both clusters hold a copy.
type EachCluster = m![2];

type QRowsHbm<const C: Config> =
    HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, { Symbol<Groups<C>> }, Head]>;

type KvRowsHbm = HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Head]>;

/// A key or value projection's rows and registers, where it multiplies other shares of a row than the
/// query does.
type KeyRows<const C: Config, W, R> =
    Spread<R, ClQ, <W as Weights<C>>::KeyS, <W as Weights<C>>::KeysInput>;

type KeyTrf<const C: Config, W, R> =
    RowTrf<R, ClQ, <W as Weights<C>>::KeyS, <W as Weights<C>>::KeysInput>;

type QueryWeight<const C: Config, W> = <W as Weights<C>>::Landed<
    ClQ,
    <W as Weights<C>>::QueryS,
    <W as Weights<C>>::QueryOut,
    <W as Weights<C>>::HeadsInput,
>;

type KeyWeight<const C: Config, W> =
    <W as Weights<C>>::Landed<ClQ, <W as Weights<C>>::KeyS, m![Head], <W as Weights<C>>::KeysInput>;

type OutputWeight<const C: Config, W> = <W as Weights<C>>::Landed<
    ClO<C>,
    OutputS<C, W>,
    m![{ Symbol<Hidden<C>> } % ({ Symbol<OPart<C, W>> })],
    OutputInput<C, W>,
>;

type GateWeight<const C: Config, W> = <W as Weights<C>>::Landed<
    ClInter<C>,
    GateS<C, W>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<InterTile<C, W>> })],
    GateInput<C, W>,
>;

type DownWeight<const C: Config, W> = <W as Weights<C>>::Landed<
    ClO<C>,
    DownWS<C, W>,
    m![{ Symbol<Hidden<C>> } % ({ Symbol<DownTile<C, W>> })],
    DownInput<C, W>,
>;

/// The query, key and value weights, and the gate and up ones, as rows of the form `F` meet them.
type HeadWeights<'f, const C: Config, W, F> = (
    <F as Form<C, W>>::Weight<
        'f,
        ClQ,
        <W as Weights<C>>::QueryS,
        <W as Weights<C>>::QueryOut,
        <W as Weights<C>>::HeadsInput,
    >,
    KeyTaken<'f, C, W, F>,
    KeyTaken<'f, C, W, F>,
);

type KeyTaken<'f, const C: Config, W, F> = <F as Form<C, W>>::Weight<
    'f,
    ClQ,
    <W as Weights<C>>::KeyS,
    m![Head],
    <W as Weights<C>>::KeysInput,
>;

type GateTaken<'f, const C: Config, W, F> = <F as Form<C, W>>::Weight<
    'f,
    ClInter<C>,
    GateS<C, W>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<InterTile<C, W>> })],
    GateInput<C, W>,
>;

type GateWeights<'f, const C: Config, W, F> = (GateTaken<'f, C, W, F>, GateTaken<'f, C, W, F>);

type QueryUpdate<const C: Config, W, A> = <A as Updates<C, W>>::Tile<
    ClQ,
    <W as Weights<C>>::QueryS,
    <W as Weights<C>>::QueryOut,
    <W as Weights<C>>::HeadsInput,
>;

type KeyUpdate<const C: Config, W, A> = <A as Updates<C, W>>::Tile<
    ClQ,
    <W as Weights<C>>::KeyS,
    m![Head],
    <W as Weights<C>>::KeysInput,
>;

type OutputUpdate<const C: Config, W, A> = <A as Updates<C, W>>::Tile<
    ClO<C>,
    OutputS<C, W>,
    m![{ Symbol<Hidden<C>> } % ({ Symbol<OPart<C, W>> })],
    OutputInput<C, W>,
>;

type GateUpdate<const C: Config, W, A> = <A as Updates<C, W>>::Tile<
    ClInter<C>,
    GateS<C, W>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<InterTile<C, W>> })],
    GateInput<C, W>,
>;

type DownUpdate<const C: Config, W, A> = <A as Updates<C, W>>::Tile<
    ClO<C>,
    DownWS<C, W>,
    m![{ Symbol<Hidden<C>> } % ({ Symbol<DownTile<C, W>> })],
    DownInput<C, W>,
>;

type HeadUpdates<const C: Config, W, A> =
    (QueryUpdate<C, W, A>, KeyUpdate<C, W, A>, KeyUpdate<C, W, A>);

type GateUpdates<const C: Config, W, A> = (GateUpdate<C, W, A>, GateUpdate<C, W, A>);

/// The norms of every layer's query and key heads.
type HeadNorms<'a, const DEPTH: usize, const EPSILON: usize> =
    [&'a Layers<HeadNorm<EPSILON>, DEPTH>; 2];

/// The gains of a layer's query and key heads, where the family norms them.
type HeadGains<const C: Config, W, R> = (
    Option<HeadGainDm<QStoreS<C, W, R>>>,
    Option<HeadGainDm<KvStoreS<C, W, R>>>,
);

/// The gain of a layer's norm.
type Gain<const C: Config> = HbmTensor<bf16, Chip, m![{ Symbol<Hidden<C>> }]>;

/// A layer's projections, in the order a launch holds the tensor scales of their weights.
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

/// A layer as its weights are stored: how a launch lands each of them, and multiplies rows by them.
trait Weights<const C: Config>: Transfer<In<Dram> = Self> + Sized + 'static {
    /// How the weights meet the rows of a launch of at most eight, and of more.
    type Eight: Form<C, Self>;
    type More: Form<C, Self>;
    /// The rows of a tile of a launch of more than 16: they fill at most one register bank.
    type Tile: AxisName;
    /// Whether a scale is a block's, so that a slice multiplies few inputs for many outputs.
    const BLOCKS: bool;

    /// `Out` outputs of `In` inputs in each slice.
    type Landed<Cl: M, S: M, Out: M + 'static, In: M + 'static>;
    /// The scales of whole tensors, which a launch lands once.
    type Scales: 'static;

    // # The slices that hold query heads and key or value heads, and the inputs each multiplies
    type QueryS: Cells;
    type QueryOut: Cells;
    type HeadsInput: Cells + AxisFactor;
    type KeyS: Cells;
    type KeysInput: Cells + AxisFactor;
    /// The rows and the register of the keys and values, or nothing where the query's serve.
    type Keys<R: AxisName>;
    type KeyRegister<R: AxisName>;

    fn land_scales<const DEPTH: usize>(
        device: &mut Device,
        stack: &Layers<Self, DEPTH>,
    ) -> Self::Scales;

    /// The norms before the attention and before the feed-forward.
    fn norms(&self) -> [&Gain<C>; 2];

    /// The query, key and value weights.
    fn heads(
        &self,
        device: &mut Device,
    ) -> (QueryWeight<C, Self>, KeyWeight<C, Self>, KeyWeight<C, Self>);

    fn keys<R: AxisName>(device: &mut Device, rows: &HiddenHbm<C>, tile: usize) -> Self::Keys<R>;

    fn fill_keys<R: AxisName>(device: &mut Device, keys: &Self::Keys<R>) -> Self::KeyRegister<R>;

    /// The query, key and value heads of a tile's rows.
    fn project<F: Form<C, Self>, A: Updates<C, Self>, R: AxisName>(
        device: &mut Device,
        rows: ((&QueryTrf<C, Self, R>, &Self::KeyRegister<R>), usize),
        weights: &HeadWeights<'_, C, Self, F>,
        updates: (&A, &HeadUpdates<C, Self, A>),
    ) -> (QStore<C, Self, R>, KvStore<C, Self, R>, KvStore<C, Self, R>);

    /// The place of the output projection's weights.
    fn unlanded() -> OutputWeight<C, Self>;

    type OutputCodes: MaterializableScalar;
    type OutputCodesSrc: M;
    type OutputScales: MaterializableScalar;
    type OutputScalesSrc: M;
    type OutputScalesS: M;
    type OutputScalesE: M;

    fn output_transfers<'a>(
        &'a self,
        place: &'a mut OutputWeight<C, Self>,
    ) -> attention::Transfers<
        'a,
        Self::OutputCodes,
        Self::OutputCodesSrc,
        ClO<C>,
        OutputS<C, Self>,
        Pair<m![{ Symbol<Hidden<C>> } % ({ Symbol<OPart<C, Self>> })], OutputInput<C, Self>>,
        Self::OutputScales,
        Self::OutputScalesSrc,
        ClO<C>,
        Self::OutputScalesS,
        Self::OutputScalesE,
    >;

    #[inline]
    fn land_output(&self, device: &mut Device, place: &mut OutputWeight<C, Self>) {
        let mut transfers = self.output_transfers(place);
        attention::land_early(device, &mut transfers);
    }

    /// Output tile `tile` of the gate's weights, then of the up projection's.
    fn gate_up(
        &self,
        device: &mut Device,
        tile: usize,
    ) -> (GateWeight<C, Self>, GateWeight<C, Self>);

    /// Output tile `tile` of the down projection's weights.
    fn down(&self, device: &mut Device, tile: usize) -> DownWeight<C, Self>;

    /// `rows` by the weights of a tile, the slices' sums added into the slices `To`; the tile's
    /// tensor scale is the `entry`-th of `scales`.
    fn multiply<
        Cl: M,
        S: Cells,
        To: Cells,
        L: Cells,
        G: Cells,
        Out: Cells,
        In: Cells + AxisFactor,
    >(
        device: &mut Device,
        rows: &TrfTensor<bf16, Chip, Cl, S, L, Pair<G, In>>,
        weight: &Self::Landed<Cl, S, Out, In>,
        scale: (&Self::Scales, usize),
    ) -> DmTensor<bf16, Chip, Cl, To, Pair<L, Out>>;
}

/// What the layers of a launch add to the outputs of their projections: nothing, or the updates of the
/// adapters its rows run with. An update lands as the rows start to multiply by its weight tile.
trait Updates<const C: Config, W: Weights<C>>: Sized {
    /// Whether an update adds anything. Its code leaves a task no room for the straight layers beside
    /// the tiled one, and its factors leave a slice none for the next projection's weights.
    const ADDS: bool;

    /// The update of a tile of `Out` outputs of `In` inputs in each slice.
    type Tile<Cl: M, S: M, Out: M + 'static, In: M + 'static>;

    /// Those of the query, key and value heads.
    fn heads(&self, device: &mut Device) -> HeadUpdates<C, W, Self>;

    /// That of the output projection.
    fn output(&self, device: &mut Device) -> OutputUpdate<C, W, Self>;

    /// Those of output tile `tile` of the gate and of the up projection.
    fn gate_up(&self, device: &mut Device, tile: usize) -> GateUpdates<C, W, Self>;

    /// That of output tile `tile` of the down projection.
    fn down(&self, device: &mut Device, tile: usize) -> DownUpdate<C, W, Self>;

    /// `output`, the product of `rows` and the weights of a tile, and the tile's `update` of it; the
    /// rows are row tile `.1` of the launch.
    fn add<Cl, S, To, Lane, Group, Out, In>(
        &self,
        device: &mut Device,
        output: DmTensor<bf16, Chip, Cl, To, Pair<Lane, Out>>,
        rows: (&TrfTensor<bf16, Chip, Cl, S, Lane, Pair<Group, In>>, usize),
        update: &Self::Tile<Cl, S, Out, In>,
    ) -> DmTensor<bf16, Chip, Cl, To, Pair<Lane, Out>>
    where
        Cl: M + 'static,
        S: M + 'static,
        To: M + 'static,
        Lane: M + 'static,
        Group: M + 'static,
        Out: M + 'static,
        In: AxisFactor + 'static;
}

impl<const C: Config, W: Weights<C>> Updates<C, W> for () {
    const ADDS: bool = false;

    type Tile<Cl: M, S: M, Out: M + 'static, In: M + 'static> = ();

    #[inline]
    fn heads(&self, _: &mut Device) -> ((), (), ()) {
        ((), (), ())
    }

    #[inline]
    fn output(&self, _: &mut Device) {}

    #[inline]
    fn gate_up(&self, _: &mut Device, _: usize) -> ((), ()) {
        ((), ())
    }

    #[inline]
    fn down(&self, _: &mut Device, _: usize) {}

    #[inline]
    fn add<Cl, S, To, Lane, Group, Out, In>(
        &self,
        _: &mut Device,
        output: DmTensor<bf16, Chip, Cl, To, Pair<Lane, Out>>,
        _: (&TrfTensor<bf16, Chip, Cl, S, Lane, Pair<Group, In>>, usize),
        (): &(),
    ) -> DmTensor<bf16, Chip, Cl, To, Pair<Lane, Out>>
    where
        Cl: M + 'static,
        S: M + 'static,
        To: M + 'static,
        Lane: M + 'static,
        Group: M + 'static,
        Out: M + 'static,
        In: AxisFactor + 'static,
    {
        output
    }
}

/// The factors of a launch's `N` adapters for a weight tile, one adapter's rank columns after
/// another's: `A`, whose inputs are the tile's, and `B`, whose outputs are.
struct Factors<Cl: M, S: M, Out: M + 'static, In: M + 'static, const N: usize> {
    a: DmTensor<bf16, Chip, Cl, S, Pair<Symbol<Ranks<N>>, In>>,
    b: DmTensor<bf16, Chip, Cl, S, Pair<Out, Symbol<Ranks<N>>>>,
}

/// The rank columns of one of `N` adapters.
type Columns<const N: usize> = m![{ Symbol<Ranks<N>> } % ({ Symbol<Rank<1>> })];

/// The adapters, by the rank columns of each.
type AdapterSlots<const N: usize> = m![{ Symbol<Ranks<N>> } / ({ Symbol<Rank<1>> })];

impl<Cl: M, S: M, Out: M, In: M, const N: usize> Factors<Cl, S, Out, In, N> {
    /// The place of the factors.
    #[inline]
    fn new() -> Self {
        Self { a: dm(), b: dm() }
    }

    /// Writes the factors `A` and `B` of adapter `slot` in their place.
    #[inline]
    fn land<Inputs: M, Outputs: M>(
        &mut self,
        device: &mut Device,
        slot: usize,
        a: HbmTensorView<'_, bf16, Chip, Inputs>,
        b: HbmTensorView<'_, bf16, Chip, Outputs>,
    ) {
        type Slot<const N: usize> =
            m![{ AdapterSlots<N> } = 1 #{!} ({ AdapterSlots<N> }), { Columns<N> }];
        let place =
            view::tile::<AdapterSlots<N>, 1, m![{ Slot<N> }, { In }], _>(self.a.view_mut(), slot);
        contramap::<_, { Transport::Tdma }, (), _>(device, (a, place));
        let place =
            view::tile::<AdapterSlots<N>, 1, m![{ Out }, { Slot<N> }], _>(self.b.view_mut(), slot);
        contramap::<_, { Transport::Tdma }, (), _>(device, (b, place));
    }
}

/// The update `B (A x)` of the adapter that each row runs with.
impl<const C: Config, H: Transfer<In<Dram> = H> + 'static, const EPSILON: usize, const N: usize>
    Updates<C, Dense<C, H, EPSILON>> for Adapted<'_, C, N>
{
    const ADDS: bool = true;

    type Tile<Cl: M, S: M, Out: M + 'static, In: M + 'static> = Factors<Cl, S, Out, In, N>;

    #[inline]
    fn heads(&self, device: &mut Device) -> HeadUpdates<C, Dense<C, H, EPSILON>, Self> {
        type Inputs<const C: Config, const N: usize> = m![{ Columns<N> }, { Symbol<Hidden<C>> }];
        type KeySource<const N: usize> = m![KvHeads, Head, { Columns<N> }];
        let (mut query, mut key, mut value) = (Factors::new(), Factors::new(), Factors::new());
        #[unroll]
        for slot in 0..N {
            let term = &self.terms[slot].q_proj;
            query.land::<Inputs<C, N>, QuerySource<C, Columns<N>>>(
                device,
                slot,
                view::relabel(term.lora_a.weight.view()),
                view::relabel(term.lora_b.weight.view()),
            );
            let term = &self.terms[slot].k_proj;
            key.land::<Inputs<C, N>, KeySource<N>>(
                device,
                slot,
                view::relabel(term.lora_a.weight.view()),
                view::relabel(term.lora_b.weight.view()),
            );
            let term = &self.terms[slot].v_proj;
            value.land::<Inputs<C, N>, KeySource<N>>(
                device,
                slot,
                view::relabel(term.lora_a.weight.view()),
                view::relabel(term.lora_b.weight.view()),
            );
        }
        (query, key, value)
    }

    #[inline]
    fn output(&self, device: &mut Device) -> OutputUpdate<C, Dense<C, H, EPSILON>, Self> {
        let mut output = Factors::new();
        #[unroll]
        for slot in 0..N {
            let term = &self.terms[slot].o_proj;
            output.land::<m![{ Columns<N> }, { Symbol<QueryWidth<C>> }], m![{ Symbol<Hidden<C>> }, { Columns<N> }]>(
                device,
                slot,
                view::relabel(term.lora_a.weight.view()),
                view::relabel(term.lora_b.weight.view()),
            );
        }
        output
    }

    #[inline]
    fn gate_up(
        &self,
        device: &mut Device,
        tile: usize,
    ) -> GateUpdates<C, Dense<C, H, EPSILON>, Self> {
        type Inputs<const C: Config, const N: usize, Part> =
            m![{ Part }, { Columns<N> }, { Symbol<Hidden<C>> }];
        let (mut gate, mut up) = (Factors::new(), Factors::new());
        // The gate's rows read the first rank columns of a term, the up projection's the others.
        let mut land = |update: &mut GateUpdate<C, Dense<C, H, EPSILON>, Self>, term: usize| {
            #[unroll]
            for slot in 0..N {
                let factors = self.terms[slot].gate_up.term();
                let a: HbmTensorView<'_, bf16, Chip, Inputs<C, N, m![Term]>> =
                    view::relabel(factors.lora_a.weight.view());
                let b: HbmTensorView<'_, bf16, Chip, GateUpSource<C, m![Part, { Columns<N> }]>> =
                    view::relabel(factors.lora_b.weight.view());
                update.land(
                    device,
                    slot,
                    view::tile::<m![Term], 1, Inputs<C, N, m![Term = 1 # Term]>, _>(a, term),
                    view::tile::<
                        m![Part],
                        1,
                        GateUpTile<C, Dense<C, H, EPSILON>, m![Part = 1 # Part, { Columns<N> }]>,
                        _,
                    >(
                        gate_up_tile::<C, Dense<C, H, EPSILON>, _, _>(b, term, tile),
                        term,
                    ),
                );
            }
        };
        land(&mut gate, 0);
        land(&mut up, 1);
        (gate, up)
    }

    #[inline]
    fn down(&self, device: &mut Device, tile: usize) -> DownUpdate<C, Dense<C, H, EPSILON>, Self> {
        let mut update = Factors::new();
        #[unroll]
        for slot in 0..N {
            let term = &self.terms[slot].down_proj;
            let b: HbmTensorView<'_, bf16, Chip, m![{ Symbol<Hidden<C>> }, { Columns<N> }]> =
                view::relabel(term.lora_b.weight.view());
            update.land::<m![{ Columns<N> }, { Symbol<Intermediate<C>> }], _>(
                device,
                slot,
                view::relabel(term.lora_a.weight.view()),
                view::tile::<
                    DownTiles<C, Dense<C, H, EPSILON>>,
                    1,
                    DownRowsTile<C, Dense<C, H, EPSILON>, Columns<N>>,
                    _,
                >(b, tile),
            );
        }
        update
    }

    /// `A x` rounds to BF16, the selection keeps or zeroes it exactly, `B` of it rounds to BF16, and
    /// its sum with `output` rounds once.
    #[inline]
    fn add<Cl, S, To, Lane, Group, Out, In>(
        &self,
        device: &mut Device,
        output: DmTensor<bf16, Chip, Cl, To, Pair<Lane, Out>>,
        (rows, tile): (&TrfTensor<bf16, Chip, Cl, S, Lane, Pair<Group, In>>, usize),
        update: &Self::Tile<Cl, S, Out, In>,
    ) -> DmTensor<bf16, Chip, Cl, To, Pair<Lane, Out>>
    where
        Cl: M + 'static,
        S: M + 'static,
        To: M + 'static,
        Lane: M + 'static,
        Group: M + 'static,
        Out: M + 'static,
        In: AxisFactor + 'static,
    {
        type Reduced<Cl, To, Lane, const N: usize> =
            DmTensor<bf16, Chip, Cl, To, Pair<Lane, Symbol<Ranks<N>>>>;
        let reduced: Reduced<Cl, To, Lane, N> = contract(
            device,
            Contract::<DmTensor<_, _, _, _, _>>::new(),
            (rows, &update.a),
        );
        let selection = contramap::<Reduced<Cl, To, Lane, N>, { Transport::Tdma }, (), _>(
            device,
            (self.selection, tile),
        );
        let selection = contramap::<
            VrfTensor<f32, Chip, Cl, To, Pair<Lane, Symbol<Ranks<N>>>>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, &selection);
        let selected = map(
            device,
            Map::<Reduced<Cl, To, Lane, N>>::on(|x| x.mul(&selection)),
            reduced.view(),
        );
        let selected = contramap::<
            TrfTensor<bf16, Chip, Cl, To, Lane, Pair<m![1], Symbol<Ranks<N>>>>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, &selected);
        // SAFETY: every slice that shares an output's inputs holds the same `B`, whatever its
        // coordinates are called.
        let b = unsafe { (update.b.view()).reshape::<Chip, Cl, To, Pair<Out, Symbol<Ranks<N>>>>() };
        let raised = contract(
            device,
            Contract::<
                DmTensor<bf16, Chip, Cl, To, Pair<Lane, Out>>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![{ Out }, { Symbol<Ranks<N>> } / 16], m![{ Symbol<Ranks<N>> } % 16]>,
                    Packets<m![{ Out }, { Symbol<Ranks<N>> } / 32], m![{ Symbol<Ranks<N>> } % 32]>,
                    Packets<Out, m![1]>,
                    Packets<Out, Lane, Turned<m![{ Out } / 4, { Lane }], m![{ Out } % 4]>>,
                >,
            >::new(LaneMode::Interleaved),
            (b, &selected, ()),
        );
        let raised = contramap::<
            VrfTensor<f32, Chip, Cl, To, Pair<Lane, Out>>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, &raised);
        map(
            device,
            Map::<DmTensor<bf16, Chip, Cl, To, Pair<Lane, Out>>>::on(|x| x.add(&raised)),
            output.view(),
        )
    }
}

/// What a landed weight is when rows meet it.
trait Form<const C: Config, W: Weights<C>> {
    type Weight<'f, Cl: M, S: Cells, Out: Cells, In: Cells + AxisFactor>;

    /// The weight `landed`, whose tensor scale is the `entry`-th of `scales`.
    fn take<'f, Cl: M, S: Cells, Out: Cells, In: Cells + AxisFactor>(
        device: &mut Device,
        scale: (&'f W::Scales, usize),
        landed: W::Landed<Cl, S, Out, In>,
    ) -> Self::Weight<'f, Cl, S, Out, In>;

    fn multiply<
        Cl: M,
        S: Cells,
        To: Cells,
        L: Cells,
        G: Cells,
        Out: Cells,
        In: Cells + AxisFactor,
    >(
        device: &mut Device,
        rows: &TrfTensor<bf16, Chip, Cl, S, L, Pair<G, In>>,
        weight: &Self::Weight<'_, Cl, S, Out, In>,
    ) -> DmTensor<bf16, Chip, Cl, To, Pair<L, Out>>;
}

/// The weight as it is stored.
struct Stored;

impl<const C: Config, W: Weights<C>> Form<C, W> for Stored {
    type Weight<'f, Cl: M, S: Cells, Out: Cells, In: Cells + AxisFactor> =
        (W::Landed<Cl, S, Out, In>, (&'f W::Scales, usize));

    #[inline]
    fn take<'f, Cl: M, S: Cells, Out: Cells, In: Cells + AxisFactor>(
        _: &mut Device,
        scale: (&'f W::Scales, usize),
        landed: W::Landed<Cl, S, Out, In>,
    ) -> Self::Weight<'f, Cl, S, Out, In> {
        (landed, scale)
    }

    #[inline]
    fn multiply<
        Cl: M,
        S: Cells,
        To: Cells,
        L: Cells,
        G: Cells,
        Out: Cells,
        In: Cells + AxisFactor,
    >(
        device: &mut Device,
        rows: &TrfTensor<bf16, Chip, Cl, S, L, Pair<G, In>>,
        (weight, scale): &Self::Weight<'_, Cl, S, Out, In>,
    ) -> DmTensor<bf16, Chip, Cl, To, Pair<L, Out>> {
        W::multiply(device, rows, weight, *scale)
    }
}

/// The rows of the query weight, a query head its group of its KV head.
type QuerySource<const C: Config, Row> = m![KvHeads, { Symbol<Groups<C>> }, Head, { Row }];

/// The gate's rows, then the up projection's.
type GateUpSource<const C: Config, Row> = m![Term, { Symbol<Intermediate<C>> }, { Row }];

/// Output tile `tile` of them.
type GateUpTile<const C: Config, W, Row> = m![
    Term = 1 # Term,
    { Symbol<Intermediate<C>> } / ({ Symbol<InterPart<C, W>> }),
    { InterTiles<C, W> } = 1 # ({ Symbol<InterPart<C, W>> } / ({ Symbol<InterTile<C, W>> })),
    { Symbol<Intermediate<C>> } % ({ Symbol<InterTile<C, W>> }),
    { Row }
];

/// Output tile `tile` of the down projection's rows.
type DownRowsTile<const C: Config, W, Row> = m![
    { Symbol<Hidden<C>> } / ({ Symbol<DownPart<C, W>> }),
    { DownTiles<C, W> } = 1 # ({ Symbol<DownPart<C, W>> } / ({ Symbol<DownTile<C, W>> })),
    { Symbol<Hidden<C>> } % ({ Symbol<DownTile<C, W>> }),
    { Row }
];

/// The slices that hold heads, `QueryS` and `KeyS` of weights that are not in blocks.
type GroupS<const C: Config, W> =
    m![1 # ({ HeadsPad<C, W> }), KvHeads % 4, { Symbol<Groups<C>> }, { HeadParts<C, W> }];

type HeadS<const C: Config, W> = m![1 # ({ KeysPad<C, W> }), KvHeads % 4, { KeyParts<C, W> }];

type GroupsInput<const C: Config, W> = m![{ Symbol<Hidden<C>> } % ({ HeadsIn<C, W> })];

type HeadInput<const C: Config, W> = m![{ Symbol<Hidden<C>> } % ({ KeysIn<C, W> })];

/// `Out` outputs of `In` inputs in each slice as codes, and one scale an output beside them.
type Coded<Cl, S, Out, In> = Scaled<
    DmTensor<f8e4m3, Chip, Cl, S, Pair<Out, In>>,
    DmTensor<f32, Chip, Cl, S, Pair<Out, m![1 # 8]>>,
    { Quantization::Fp8Channel },
>;

impl<const C: Config, H: Transfer<In<Dram> = H> + 'static, const EPSILON: usize> Weights<C>
    for Dense<C, H, EPSILON>
{
    type Landed<Cl: M, S: M, Out: M + 'static, In: M + 'static> =
        DmTensor<bf16, Chip, Cl, S, Pair<Out, In>>;
    const BLOCKS: bool = false;
    type Eight = Stored;
    type More = Stored;
    type Tile = Wide32;
    type Scales = ();
    type QueryS = GroupS<C, Self>;
    type QueryOut = m![Head];
    type HeadsInput = GroupsInput<C, Self>;
    type KeyS = HeadS<C, Self>;
    type KeysInput = HeadInput<C, Self>;
    type Keys<R: AxisName> = KeyRows<C, Self, R>;
    type KeyRegister<R: AxisName> = KeyTrf<C, Self, R>;

    #[inline]
    fn land_scales<const DEPTH: usize>(_: &mut Device, _: &Layers<Self, DEPTH>) {}

    #[inline]
    fn keys<R: AxisName>(device: &mut Device, rows: &HiddenHbm<C>, tile: usize) -> Self::Keys<R> {
        contramap::<KeyRows<C, Self, R>, { Transport::Tdma }, (), _>(device, (rows, tile))
    }

    #[inline]
    fn fill_keys<R: AxisName>(device: &mut Device, keys: &Self::Keys<R>) -> Self::KeyRegister<R> {
        contramap::<KeyTrf<C, Self, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, keys)
    }

    #[inline]
    fn project<F: Form<C, Self>, A: Updates<C, Self>, R: AxisName>(
        device: &mut Device,
        ((query, key), tile): ((&QueryTrf<C, Self, R>, &Self::KeyRegister<R>), usize),
        (w_q, w_k, w_v): &HeadWeights<'_, C, Self, F>,
        (updates, (u_q, u_k, u_v)): (&A, &HeadUpdates<C, Self, A>),
    ) -> (QStore<C, Self, R>, KvStore<C, Self, R>, KvStore<C, Self, R>) {
        let q = F::multiply(device, query, w_q);
        let q = updates.add(device, q, (query, tile), u_q);
        let k = F::multiply(device, key, w_k);
        let k = updates.add(device, k, (key, tile), u_k);
        let v = F::multiply(device, key, w_v);
        let v = updates.add(device, v, (key, tile), u_v);
        (q, k, v)
    }

    #[inline]
    fn norms(&self) -> [&Gain<C>; 2] {
        [
            &self.input_layernorm.weight.tensor,
            &self.post_attention_layernorm.weight.tensor,
        ]
    }

    #[inline]
    fn heads(
        &self,
        device: &mut Device,
    ) -> (QueryWeight<C, Self>, KeyWeight<C, Self>, KeyWeight<C, Self>) {
        let heads = &self.self_attn.qkv.projection.projection;
        let query = heads.q_proj.weight.view();
        let query = query.relabel::<Chip, QuerySource<C, m![{ Symbol<Hidden<C>> }]>>();
        (
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, query),
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                &heads.k_proj.weight,
            ),
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                &heads.v_proj.weight,
            ),
        )
    }

    type OutputCodes = bf16;
    type OutputCodesSrc = m![{ Symbol<Hidden<C>> }, { Symbol<QueryWidth<C>> }];
    type OutputScales = bf16;
    type OutputScalesSrc = m![{ Symbol<Hidden<C>> }, { Symbol<QueryWidth<C>> }];
    type OutputScalesS = OutputS<C, Self>;
    type OutputScalesE =
        Pair<m![{ Symbol<Hidden<C>> } % ({ Symbol<OPart<C, Self>> })], OutputInput<C, Self>>;

    #[inline]
    fn unlanded() -> OutputWeight<C, Self> {
        dm()
    }

    #[inline]
    fn output_transfers<'a>(
        &'a self,
        place: &'a mut OutputWeight<C, Self>,
    ) -> attention::Transfers<
        'a,
        Self::OutputCodes,
        Self::OutputCodesSrc,
        ClO<C>,
        OutputS<C, Self>,
        Pair<m![{ Symbol<Hidden<C>> } % ({ Symbol<OPart<C, Self>> })], OutputInput<C, Self>>,
        Self::OutputScales,
        Self::OutputScalesSrc,
        ClO<C>,
        Self::OutputScalesS,
        Self::OutputScalesE,
    > {
        (Some((self.self_attn.o_proj.weight.view(), place)), None)
    }

    #[inline]
    fn gate_up(
        &self,
        device: &mut Device,
        tile: usize,
    ) -> (GateWeight<C, Self>, GateWeight<C, Self>) {
        let mut term = |term: usize| -> GateWeight<C, Self> {
            let rows = self.mlp.fc1.weight.tensor.view();
            let rows = rows.relabel::<Chip, GateUpSource<C, m![{ Symbol<Hidden<C>> }]>>();
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                gate_up_tile::<C, Self, _, _>(rows, term, tile),
            )
        };
        (term(0), term(1))
    }

    #[inline]
    fn down(&self, device: &mut Device, tile: usize) -> DownWeight<C, Self> {
        let rows = self.mlp.fc2.weight.tensor.view();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            rows.tile::<DownTiles<C, Self>, 1, DownRowsTile<C, Self, m![{ Symbol<Intermediate<C>> }]>>(tile),
        )
    }

    #[inline]
    fn multiply<
        Cl: M,
        S: Cells,
        To: Cells,
        L: Cells,
        G: Cells,
        Out: Cells,
        In: Cells + AxisFactor,
    >(
        device: &mut Device,
        rows: &TrfTensor<bf16, Chip, Cl, S, L, Pair<G, In>>,
        weight: &Self::Landed<Cl, S, Out, In>,
        _: (&Self::Scales, usize),
    ) -> DmTensor<bf16, Chip, Cl, To, Pair<L, Out>> {
        contract(
            device,
            Contract::<DmTensor<_, _, _, _, _>>::new(),
            (rows, weight),
        )
    }
}

/// One scale an output, as a load leaves it.
type ScaleRow = m![1 # 8];

impl<const C: Config, H: Transfer<In<Dram> = H> + 'static, const EPSILON: usize> Weights<C>
    for WeightScaled<C, H, EPSILON>
{
    type Landed<Cl: M, S: M, Out: M + 'static, In: M + 'static> = Coded<Cl, S, Out, In>;
    const BLOCKS: bool = false;
    type Eight = Stored;
    type More = Stored;
    type Tile = Wide32;
    type Scales = ();
    type QueryS = GroupS<C, Self>;
    type QueryOut = m![Head];
    type HeadsInput = GroupsInput<C, Self>;
    type KeyS = HeadS<C, Self>;
    type KeysInput = HeadInput<C, Self>;
    type Keys<R: AxisName> = KeyRows<C, Self, R>;
    type KeyRegister<R: AxisName> = KeyTrf<C, Self, R>;

    #[inline]
    fn land_scales<const DEPTH: usize>(_: &mut Device, _: &Layers<Self, DEPTH>) {}

    #[inline]
    fn keys<R: AxisName>(device: &mut Device, rows: &HiddenHbm<C>, tile: usize) -> Self::Keys<R> {
        contramap::<KeyRows<C, Self, R>, { Transport::Tdma }, (), _>(device, (rows, tile))
    }

    #[inline]
    fn fill_keys<R: AxisName>(device: &mut Device, keys: &Self::Keys<R>) -> Self::KeyRegister<R> {
        contramap::<KeyTrf<C, Self, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, keys)
    }

    #[inline]
    fn project<F: Form<C, Self>, A: Updates<C, Self>, R: AxisName>(
        device: &mut Device,
        ((query, key), tile): ((&QueryTrf<C, Self, R>, &Self::KeyRegister<R>), usize),
        (w_q, w_k, w_v): &HeadWeights<'_, C, Self, F>,
        (updates, (u_q, u_k, u_v)): (&A, &HeadUpdates<C, Self, A>),
    ) -> (QStore<C, Self, R>, KvStore<C, Self, R>, KvStore<C, Self, R>) {
        let q = F::multiply(device, query, w_q);
        let q = updates.add(device, q, (query, tile), u_q);
        let k = F::multiply(device, key, w_k);
        let k = updates.add(device, k, (key, tile), u_k);
        let v = F::multiply(device, key, w_v);
        let v = updates.add(device, v, (key, tile), u_v);
        (q, k, v)
    }

    #[inline]
    fn norms(&self) -> [&Gain<C>; 2] {
        [
            &self.input_layernorm.weight.tensor,
            &self.post_attention_layernorm.weight.tensor,
        ]
    }

    #[inline]
    fn heads(
        &self,
        device: &mut Device,
    ) -> (QueryWeight<C, Self>, KeyWeight<C, Self>, KeyWeight<C, Self>) {
        type KeySource<Row> = m![KvHeads, Head, { Row }];
        type Inputs<const C: Config> = m![{ Symbol<Hidden<C>> }];
        let heads = &self.self_attn.qkv.projection.projection;
        let (query, key, value) = (
            &heads.q_proj.tensor,
            &heads.k_proj.tensor,
            &heads.v_proj.tensor,
        );
        let query = (
            query
                .codes
                .view()
                .relabel::<Chip, QuerySource<C, Inputs<C>>>(),
            query
                .scales
                .view()
                .relabel::<Chip, QuerySource<C, ScaleRow>>(),
        );
        let [key, value] = [key, value].map(|weight| {
            (
                weight.codes.view().relabel::<Chip, KeySource<Inputs<C>>>(),
                weight.scales.view().relabel::<Chip, KeySource<ScaleRow>>(),
            )
        });
        (land(device, query), land(device, key), land(device, value))
    }

    type OutputCodes = f8e4m3;
    type OutputCodesSrc = m![{ Symbol<Hidden<C>> }, { Symbol<QueryWidth<C>> }];
    type OutputScales = f32;
    type OutputScalesSrc = m![{ Symbol<Hidden<C>> }, 1 # 8];
    type OutputScalesS = OutputS<C, Self>;
    type OutputScalesE = Pair<m![{ Symbol<Hidden<C>> } % ({ Symbol<OPart<C, Self>> })], m![1 # 8]>;

    #[inline]
    fn unlanded() -> OutputWeight<C, Self> {
        Scaled {
            codes: dm(),
            scales: dm(),
            extra: (),
        }
    }

    #[inline]
    fn output_transfers<'a>(
        &'a self,
        place: &'a mut OutputWeight<C, Self>,
    ) -> attention::Transfers<
        'a,
        Self::OutputCodes,
        Self::OutputCodesSrc,
        ClO<C>,
        OutputS<C, Self>,
        Pair<m![{ Symbol<Hidden<C>> } % ({ Symbol<OPart<C, Self>> })], OutputInput<C, Self>>,
        Self::OutputScales,
        Self::OutputScalesSrc,
        ClO<C>,
        Self::OutputScalesS,
        Self::OutputScalesE,
    > {
        let output = &self.self_attn.o_proj.tensor;
        (
            Some((output.codes.view(), &mut place.codes)),
            Some((output.scales.view(), &mut place.scales)),
        )
    }

    #[inline]
    fn gate_up(
        &self,
        device: &mut Device,
        tile: usize,
    ) -> (GateWeight<C, Self>, GateWeight<C, Self>) {
        let mut term = |term: usize| -> GateWeight<C, Self> {
            let weight = &self.mlp.fc1.weight.tensor;
            let (codes, scales) = (
                weight
                    .codes
                    .view()
                    .relabel::<Chip, GateUpSource<C, m![{ Symbol<Hidden<C>> }]>>(),
                weight
                    .scales
                    .view()
                    .relabel::<Chip, GateUpSource<C, ScaleRow>>(),
            );
            let tiles = (
                gate_up_tile::<C, Self, _, _>(codes, term, tile),
                gate_up_tile::<C, Self, _, _>(scales, term, tile),
            );
            land(device, tiles)
        };
        (term(0), term(1))
    }

    #[inline]
    fn down(&self, device: &mut Device, tile: usize) -> DownWeight<C, Self> {
        let weight = &self.mlp.fc2.weight.tensor;
        let tiles = (
            weight
                .codes
                .view()
                .tile::<DownTiles<C, Self>, 1, DownRowsTile<C, Self, m![{ Symbol<Intermediate<C>> }]>>(tile),
            weight
                .scales
                .view()
                .tile::<DownTiles<C, Self>, 1, DownRowsTile<C, Self, ScaleRow>>(tile),
        );
        land(device, tiles)
    }

    /// The codes multiply as they stream, at the rate of BF16 weights. A slice's FP32 sum takes its
    /// output's scale before the slices add up, so no coefficient rounds; the output rounds once.
    #[inline]
    fn multiply<
        Cl: M,
        S: Cells,
        To: Cells,
        L: Cells,
        G: Cells,
        Out: Cells,
        In: Cells + AxisFactor,
    >(
        device: &mut Device,
        rows: &TrfTensor<bf16, Chip, Cl, S, L, Pair<G, In>>,
        weight: &Self::Landed<Cl, S, Out, In>,
        _: (&Self::Scales, usize),
    ) -> DmTensor<bf16, Chip, Cl, To, Pair<L, Out>> {
        const {
            assert!(
                Out::SIZE * 8 * size_of::<f32>() <= VRF - 1024,
                "the scales of a slice's outputs fit the register beside its cache"
            );
        }
        let scales: VrfTensor<f32, Chip, Cl, S, Pair<Out, m![1 # 8]>> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                &weight.scales,
            );
        contract(
            device,
            Contract::<
                DmTensor<bf16, Chip, Cl, To, Pair<L, Out>>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<
                        bf16,
                        Packets<
                            m![{ Out }, { In } / 16],
                            m![{ In } % 16],
                            m![{ In } % 16],
                            m![{ Out }, { In } / 32],
                            m![{ In } % 32],
                        >,
                    >,
                    Packets<m![{ Out }, { In } / 32, { G }], m![{ In } % 32]>,
                    Packets<m![{ Out }, { G }], m![1]>,
                    Packets<m![{ Out }, { G }], L, Turned<m![{ Out } / 4, { L }], m![{ Out } % 4]>>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain()
                    .fp(|x| x.mul(&scales))
                    .reduce_slices::<{ ReduceOp::Sum }, _, Out>()
            }),
            (weight.codes.view(), rows, ()),
        )
    }
}

/// NVFP4 weights, which land as stored. At most eight rows multiply the codes and block scales; more
/// meet a weight tile that `Main` restored to BF16.
mod blocks {
    use super::*;

    type Hidden = decoder::Hidden<CONFIG>;
    type Intermediate = decoder::Intermediate<CONFIG>;
    type Groups = decoder::Groups<CONFIG>;
    type QWidth = decoder::QueryWidth<CONFIG>;

    axes![KvWidth = 1024, Kinds = 8, Entry = 256];

    /// Rows that the lanes of a register hold.
    const LANES: usize = 8;

    /// Bytes of block scales a pass holds, beside a register file's cache.
    const SCALES: usize = VRF - 1024;

    /// Inputs under one block scale.
    const BLOCK: usize = 16;

    /// The layer of E2M1 weights with one E4M3 scale per 16 inputs, packed as their tiled kernels read
    /// them, over BF16 activations and cache.
    ///
    /// A slice multiplies few inputs for many outputs, so that a row lands in few slices and fills
    /// little of their registers.
    pub type BlockScaled<X = Dram> = PreNorm<
        Attention<
            Positioned<Projection<Query<X>, Key<X>, Key<X>>, Rotary<Head, Head, bf16>>,
            KeyValue<Scatter, Gather>,
            DotProduct<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>,
            Output<X>,
        >,
        Glu<Gate<X>, Silu, Gate<X>, Multiply, Down<X>>,
        Norm<Hidden, EPSILON, X>,
        Add,
    >;

    /// A projection's codes and block scales in HBM: each slice's weight tiles in turn.
    type Packed<I, O, C, S, T, E, B, X> =
        tiled::Weights<I, O, m![{ C }, { S }, { T }, { E }], m![{ C }, { S }, { T }, { B }], X>;

    // # The projections as stored: a row of each keeps the name of its outputs
    type Query<X = Dram> = Packed<
        Hidden,
        QWidth,
        m![QWidth / 2048],
        m![QWidth % 2048 / 512, Hidden / 64],
        m![1],
        m![QWidth % 512, Hidden % 64],
        m![QWidth % 512, Hidden % 64 / 16],
        X,
    >;

    type Key<X = Dram> = Packed<
        Hidden,
        KvWidth,
        m![KvWidth / 512],
        m![KvWidth % 512 / 128, Hidden / 64],
        m![1],
        m![KvWidth % 128, Hidden % 64],
        m![KvWidth % 128, Hidden % 64 / 16],
        X,
    >;

    type Output<X = Dram> = Packed<
        QWidth,
        Hidden,
        m![Hidden / 2048],
        m![Hidden % 2048 / 512, QWidth / 64],
        m![1],
        m![Hidden % 512, QWidth % 64],
        m![Hidden % 512, QWidth % 64 / 16],
        X,
    >;

    type Gate<X = Dram> = Packed<
        Hidden,
        Intermediate,
        m![Intermediate / 7168],
        m![Intermediate % 7168 / 896, Hidden / 128],
        m![Intermediate % 896 / 448],
        m![Intermediate % 448, Hidden % 128],
        m![Intermediate % 448, Hidden % 128 / 16],
        X,
    >;

    type Down<X = Dram> = Packed<
        Intermediate,
        Hidden,
        m![Hidden / 2048],
        m![Hidden % 2048 / 512, Intermediate / 224],
        m![Hidden % 512 / 512],
        m![Hidden % 512, Intermediate % 224],
        m![Hidden % 512, Intermediate % 224 / 16],
        X,
    >;

    /// A weight tile whose transfer is queued.
    pub(crate) struct Staged<C: M, S: M, Out: M + 'static, In: M + 'static> {
        codes: DmTensor<f4e2m1, Chip, C, S, Pair<Out, In>>,
        scales: DmTensor<f8e4m3, Chip, C, S, m![{ Out }, { In } / 16]>,
    }

    /// Every projection's tensor scale of every layer in every slice: a launch lands them once, as
    /// a transfer into every slice takes as long for one scale as for a layer's weight tile.
    type Factors = DmTensor<f32, Chip, m![2], m![256], m![Entry, 1 # 8]>;

    /// A value repeated over one packet.
    type OfValue = Packets<m![1], m![1 # 8]>;

    /// Outputs whose block scales fit the register together.
    #[derive(Clone, Debug)]
    struct Pass<Out, In>(PhantomData<fn() -> (Out, In)>);

    impl<Out: M + 'static, In: M + 'static> AxisName for Pass<Out, In> {
        const NAME: Ident = Ident::new("Pass");
        const SIZE: usize = {
            let mut passes = 1;
            while !Out::SIZE.is_multiple_of(passes * LANES)
                || Out::SIZE / passes * (In::SIZE / BLOCK) * size_of::<f32>() > SCALES
            {
                passes += 1;
                assert!(passes <= Out::SIZE, "a pass takes whole packets of outputs");
            }
            Out::SIZE / passes
        };
    }

    type Passes<Out, In> = m![{ Out } / ({ Symbol<Pass<Out, In>> })];
    type Outs<Out, In> = m![{ Out } % ({ Symbol<Pass<Out, In>> })];

    /// A pass's block scales.
    type PassScales<Out, In> = m![{ Outs<Out, In> }, { In } / 16];

    /// The query heads as their projection leaves them: every query head of a key head in a slice.
    type QProduct<R> =
        DmTensor<bf16, Chip, ClQ, m![KvHeads % 4, R / 8 # (Hidden / 64)], m![R % 8, Groups, Head]>;

    impl Weights<CONFIG> for BlockScaled {
        type Eight = Stored;
        type More = Restored;
        type Tile = Wide64;
        const BLOCKS: bool = true;
        type Landed<Cl: M, S: M, Out: M + 'static, In: M + 'static> = Staged<Cl, S, Out, In>;
        type Scales = Factors;
        type QueryS = m![KvHeads % 4, Hidden / 64];
        type QueryOut = m![Groups, Head];
        type HeadsInput = m![Hidden % 64];
        type KeyS = Self::QueryS;
        type KeysInput = Self::HeadsInput;
        type Keys<R: AxisName> = ();
        type KeyRegister<R: AxisName> = ();

        #[inline]
        fn land_scales<const DEPTH: usize>(
            device: &mut Device,
            stack: &Layers<Self, DEPTH>,
        ) -> Factors {
            const { assert!(Kinds::SIZE * DEPTH == Entry::SIZE) };
            type Held<const DEPTH: usize> =
                DmTensor<f32, Chip, m![2], m![256], m![Kinds, { Symbol<Depth<DEPTH>> }, 1 # 8]>;
            let mut held: Held<DEPTH> = dm();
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

        #[inline]
        fn norms(&self) -> [&Gain<CONFIG>; 2] {
            [
                &self.input_layernorm.weight.tensor,
                &self.post_attention_layernorm.weight.tensor,
            ]
        }

        #[inline]
        fn heads(
            &self,
            device: &mut Device,
        ) -> (
            QueryWeight<CONFIG, Self>,
            KeyWeight<CONFIG, Self>,
            KeyWeight<CONFIG, Self>,
        ) {
            let heads = &self.self_attn.qkv.projection;
            (
                stage(device, &heads.q_proj, 0),
                stage(device, &heads.k_proj, 0),
                stage(device, &heads.v_proj, 0),
            )
        }

        #[inline]
        fn keys<R: AxisName>(_: &mut Device, _: &HiddenHbm<CONFIG>, _: usize) {}

        #[inline]
        fn fill_keys<R: AxisName>(_: &mut Device, (): &()) {}

        #[inline]
        fn project<F: Form<CONFIG, Self>, A: Updates<CONFIG, Self>, R: AxisName>(
            device: &mut Device,
            ((rows, ()), tile): ((&QueryTrf<CONFIG, Self, R>, &()), usize),
            (w_q, w_k, w_v): &HeadWeights<'_, CONFIG, Self, F>,
            (updates, (u_q, u_k, u_v)): (&A, &HeadUpdates<CONFIG, Self, A>),
        ) -> (
            QStore<CONFIG, Self, R>,
            KvStore<CONFIG, Self, R>,
            KvStore<CONFIG, Self, R>,
        ) {
            let q: QProduct<R> = F::multiply(device, rows, w_q);
            let q = updates.add(device, q, (rows, tile), u_q);
            let q = contramap::<QStore<CONFIG, Self, R>, { Transport::Tdma }, (), _>(device, &q);
            let k = F::multiply(device, rows, w_k);
            let k = updates.add(device, k, (rows, tile), u_k);
            let v = F::multiply(device, rows, w_v);
            let v = updates.add(device, v, (rows, tile), u_v);
            (q, k, v)
        }

        type OutputCodes = f4e2m1;
        type OutputCodesSrc = m![
            { m![Hidden / 2048] },
            { m![Hidden % 2048 / 512, QWidth / 64] },
            { m![1] },
            { m![Hidden % 512, QWidth % 64] }
        ];
        type OutputScales = f8e4m3;
        type OutputScalesSrc = m![
            { m![Hidden / 2048] },
            { m![Hidden % 2048 / 512, QWidth / 64] },
            { m![1] },
            { m![Hidden % 512, QWidth % 64 / 16] }
        ];
        type OutputScalesS = OutputS<CONFIG, Self>;
        type OutputScalesE = m![
            { m![{ Symbol<decoder::Hidden<CONFIG>> } % ({ Symbol<OPart<CONFIG, Self>> })] },
            { OutputInput<CONFIG, Self> } / 16
        ];

        #[inline]
        fn unlanded() -> OutputWeight<CONFIG, Self> {
            Staged {
                codes: dm(),
                scales: dm(),
            }
        }

        #[inline]
        fn output_transfers<'a>(
            &'a self,
            place: &'a mut OutputWeight<CONFIG, Self>,
        ) -> attention::Transfers<
            'a,
            Self::OutputCodes,
            Self::OutputCodesSrc,
            ClO<CONFIG>,
            OutputS<CONFIG, Self>,
            Pair<
                m![{ Symbol<decoder::Hidden<CONFIG>> } % ({ Symbol<OPart<CONFIG, Self>> })],
                OutputInput<CONFIG, Self>,
            >,
            Self::OutputScales,
            Self::OutputScalesSrc,
            ClO<CONFIG>,
            Self::OutputScalesS,
            Self::OutputScalesE,
        > {
            let weight = &self.self_attn.o_proj;
            (
                Some((weight.codes.view(), &mut place.codes)),
                Some((weight.scales.view(), &mut place.scales)),
            )
        }

        #[inline]
        fn gate_up(
            &self,
            device: &mut Device,
            tile: usize,
        ) -> (GateWeight<CONFIG, Self>, GateWeight<CONFIG, Self>) {
            (
                stage(device, &self.mlp.gate_proj, tile),
                stage(device, &self.mlp.up_proj, tile),
            )
        }

        #[inline]
        fn down(&self, device: &mut Device, tile: usize) -> DownWeight<CONFIG, Self> {
            stage(device, &self.mlp.down_proj, tile)
        }

        /// Eight rows by a weight tile as it is stored: the codes multiply as they stream.
        ///
        /// - A block's FP32 partial takes its scale, then the tensor's, and the row's blocks sum, so no
        ///   coefficient rounds; the output rounds once.
        /// - The vector engine meets one partial a row and block where a restoration meets the block's 16
        ///   codes, so up to eight rows cost less than restoring the weight alone.
        #[inline]
        fn multiply<
            Cl: M,
            S: Cells,
            To: Cells,
            L: Cells,
            G: Cells,
            Out: Cells,
            In: Cells + AxisFactor,
        >(
            device: &mut Device,
            rows: &TrfTensor<bf16, Chip, Cl, S, L, Pair<G, In>>,
            weight: &Staged<Cl, S, Out, In>,
            scale: (&Factors, usize),
        ) -> DmTensor<bf16, Chip, Cl, To, Pair<L, Out>> {
            let factor = contramap::<
                DmTensor<f32, Chip, Cl, S, m![1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                OfValue,
                _,
            >(&mut *device, factor::<Cl, S>(scale));
            const {
                assert!(
                    L::SIZE == LANES && G::SIZE == 1 && In::SIZE.is_multiple_of(2 * BLOCK),
                    "a block contraction takes one group of eight rows and whole packets of codes"
                );
            }
            let mut output: DmTensor<bf16, Chip, Cl, To, Pair<L, Out>> = dm();
            let codes = (weight.codes.view())
                .relabel::<Chip, Cl, S, m![{ Passes<Out, In> }, { Outs<Out, In> }, { In }]>();
            let scales = (weight.scales.view())
                .relabel::<Chip, Cl, S, m![{ Passes<Out, In> }, { Outs<Out, In> }, { In } / 16]>();
            #[unroll]
            for pass in 0..<Passes<Out, In> as M>::SIZE {
                let scales = scales.clone().tile::<Passes<Out, In>, 1, m![
                    { Passes<Out, In> } = 1 # ({ Passes<Out, In> }),
                    { PassScales<Out, In> }
                ]>(pass);
                let scales = scales.relabel::<Chip, Cl, S, m![
                    1 # ({ Passes<Out, In> }),
                    { Symbol<Flat<PassScales<Out, In>>> }
                ]>();
                let scales: VrfTensor<f32, Chip, Cl, S, Symbol<Flat<PassScales<Out, In>>>> =
                    contramap::<
                        VrfTensor<_, _, _, _, _>,
                        { Transport::Direct(Tu::Sub) },
                        Packets<
                            m![{ Symbol<Flat<PassScales<Out, In>>> } / 8],
                            m![{ Symbol<Flat<PassScales<Out, In>>> } % 8],
                        >,
                        _,
                    >(device, scales);
                // SAFETY: inverse of the flattening above.
                let scales: VrfTensor<f32, Chip, Cl, S, PassScales<Out, In>> =
                    unsafe { scales.reshape() };
                contract(
                    &mut *device,
                    Contract::<
                        DmTensor<bf16, Chip, Cl, To, m![1]>,
                        { Transport::Direct(Tu::Main) },
                        Nest<
                            Looked<
                                bf16,
                                Packets<
                                    m![{ Outs<Out, In> }, { In } / 16],
                                    m![{ In } % 16],
                                    m![{ In } % 16],
                                    m![{ Outs<Out, In> }, { In } / 32],
                                    m![{ In } % 32],
                                >,
                            >,
                            Packets<m![{ Outs<Out, In> }, { In } / 16, { G }], m![{ In } % 16]>,
                            Packets<m![{ Outs<Out, In> }, { In } / 16, { G }], m![1]>,
                            Packets<
                                m![{ Outs<Out, In> }, { In } / 16, { G }],
                                L,
                                Turned<m![{ Outs<Out, In> } / 4, { L }], m![{ Outs<Out, In> } % 4]>,
                            >,
                        >,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain()
                            .fours()
                            .mul(&scales)
                            .mul1(&factor)
                            .reduce::<
                                { ReduceOp::Sum },
                                <In as AxisFactor>::Axis,
                                m![{ m![{ Outs<Out, In> }, { G }] }, { L } / 4],
                                m![{ L } % 4],
                            >()
                            .eights()
                            .reduce_slices::<{ ReduceOp::Sum }, _, Outs<Out, In>>()
                    }),
                    (
                        codes.clone().tile::<Passes<Out, In>, 1, m![
                            { Passes<Out, In> } = 1 # ({ Passes<Out, In> }),
                            { Outs<Out, In> },
                            { In }
                        ]>(pass),
                        rows,
                        output.view_mut().tile::<Passes<Out, In>, 1, m![
                            { L },
                            { Passes<Out, In> } = 1 #{!} ({ Passes<Out, In> }),
                            { Outs<Out, In> }
                        ]>(pass),
                    ),
                );
            }
            output
        }
    }

    #[derive(Clone, Debug)]
    struct Span<E>(PhantomData<fn() -> E>);

    impl<E: M + 'static> AxisName for Span<E> {
        const NAME: Ident = Ident::new("Span");
        const SIZE: usize = {
            let mut tiles = 1;
            while (E::SIZE / tiles / BLOCK + LANES) * size_of::<f32>() > VRF
                || !E::SIZE.is_multiple_of(tiles * 8 * BLOCK)
            {
                tiles += 1;
                assert!(
                    tiles <= E::SIZE,
                    "a slice holds whole flits of block scales"
                );
            }
            E::SIZE / tiles
        };
    }

    /// A weight tile restored to BF16 on `Main`.
    pub(crate) struct Restored;

    impl Form<CONFIG, BlockScaled> for Restored {
        type Weight<'f, Cl: M, S: Cells, Out: Cells, In: Cells + AxisFactor> =
            DmTensor<bf16, Chip, Cl, S, Pair<Out, In>>;

        #[inline]
        fn take<Cl: M, S: Cells, Out: Cells, In: Cells + AxisFactor>(
            device: &mut Device,
            scale: (&Factors, usize),
            landed: Staged<Cl, S, Out, In>,
        ) -> DmTensor<bf16, Chip, Cl, S, Pair<Out, In>> {
            type Codes<E> = Symbol<Flat<E>>;
            type Window<E> = Symbol<Span<E>>;
            type Values<E> = m![{ Codes<E> } % ({ Window<E> })];
            type Tile<E> = m![{ Codes<E> } / ({ Window<E> })];
            type Scales<E> = m![{ Values<E> } / 16];
            type E<Out, In> = Pair<Out, In>;
            let factor = contramap::<
                VrfTensor<f32, Chip, Cl, S, m![1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                OfValue,
                _,
            >(&mut *device, factor::<Cl, S>(scale));
            let codes = view::relabel::<
                DmTensorView<_, Chip, Cl, S, m![{ Tile<E<Out, In>> }, { Values<E<Out, In>> }]>,
                _,
            >(landed.codes.view());
            let scales = view::relabel::<
                DmTensorView<_, Chip, Cl, S, m![{ Tile<E<Out, In>> }, { Scales<E<Out, In>> }]>,
                _,
            >(landed.scales.view());
            let mut restored: DmTensor<
                bf16,
                Chip,
                Cl,
                S,
                m![{ Tile<E<Out, In>> }, { Values<E<Out, In>> }],
            > = dm();
            #[unroll]
            for tile in 0..<Tile<E<Out, In>> as M>::SIZE {
                let scales: VrfTensor<f32, Chip, Cl, S, Scales<E<Out, In>>> = contramap::<
                    VrfTensor<_, _, _, _, _>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(
                    device,
                    view::tile::<
                        Tile<E<Out, In>>,
                        1,
                        m![{ Tile<E<Out, In>> } = 1 # ({ Tile<E<Out, In>> }), { Scales<E<Out, In>> }],
                        _,
                    >(scales.clone(), tile),
                );
                map(
                    &mut *device,
                    Map::<
                        DmTensor<bf16, _, _, _, m![1]>,
                        Looked<
                            f8e4m3,
                            Packets<
                                m![{ Values<E<Out, In>> } / 8],
                                m![{ Values<E<Out, In>> } % 8],
                                m![{ Values<E<Out, In>> } % 8],
                                m![{ Values<E<Out, In>> } / 32],
                                m![{ Values<E<Out, In>> } % 32],
                            >,
                        >,
                    >::looked(|x| x.fp(|x| x.mul(&scales).mul1(&factor))),
                    (
                        view::tile::<
                            Tile<E<Out, In>>,
                            1,
                            m![{ Tile<E<Out, In>> } = 1 # ({ Tile<E<Out, In>> }), { Values<E<Out, In>> }],
                            _,
                        >(codes.clone(), tile),
                        view::tile::<
                            Tile<E<Out, In>>,
                            1,
                            m![{ Tile<E<Out, In>> } = 1 #{!} ({ Tile<E<Out, In>> }), { Values<E<Out, In>> }],
                            _,
                        >(restored.view_mut(), tile),
                    ),
                );
            }
            view::relabel(restored)
        }

        #[inline]
        fn multiply<
            Cl: M,
            S: Cells,
            To: Cells,
            L: Cells,
            G: Cells,
            Out: Cells,
            In: Cells + AxisFactor,
        >(
            device: &mut Device,
            rows: &TrfTensor<bf16, Chip, Cl, S, L, Pair<G, In>>,
            weight: &DmTensor<bf16, Chip, Cl, S, Pair<Out, In>>,
        ) -> DmTensor<bf16, Chip, Cl, To, Pair<L, Out>> {
            contract(
                device,
                Contract::<DmTensor<_, _, _, _, _>>::new(),
                (rows, weight),
            )
        }
    }

    /// Queues weight tile `tile` of `weights`, whose slices `S` names as the contraction does.
    #[inline]
    fn stage<I, O, HC, HS, HE, HB, C, S, T, Out, In>(
        device: &mut Device,
        weights: &Packed<I, O, HC, HS, T, HE, HB, Dram>,
        tile: usize,
    ) -> Staged<C, S, Out, In>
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
        Out: M + 'static,
        In: M + 'static,
    {
        let codes =
            (weights.codes.view()).relabel::<Chip, m![{ C }, { S }, { T }, { Out }, { In }]>();
        let scales = (weights.scales.view())
            .relabel::<Chip, m![{ C }, { S }, { T }, { Out }, { In } / 16]>();
        Staged {
            codes: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                codes.tile::<T, 1, m![{ C }, { S }, { T } = 1 # ({ T }), { Out }, { In }]>(tile),
            ),
            scales: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                scales.tile::<T, 1, m![{ C }, { S }, { T } = 1 # ({ T }), { Out }, { In } / 16]>(
                    tile,
                ),
            ),
        }
    }

    /// The tensor scale `entry` in every slice of a projection.
    #[inline]
    fn factor<C: M, S: M>(
        (factors, entry): (&Factors, usize),
    ) -> DmTensorView<'_, f32, Chip, C, S, m![Entry = 1 # Entry, 1 # 8]> {
        let factors = factors.view().relabel::<Chip, C, S, m![Entry, 1 # 8]>();
        factors.tile::<m![Entry], 1, m![Entry = 1 # Entry, 1 # 8]>(entry)
    }
}

// # E4M3 weights over activations that quantize a row at a time
//
// - Up to 8, 32 and 64 rows run as one tile of that size, up to 128 as one whole tile, and more in
//   tiles of 128: a form's register fills and contractions cost what its whole tile does, live or
//   not.
// - A tiled stage prepares its first two tiles, loops with the next tile's operand and the one
//   after it in flight, then drains the last two.
// - In a full launch the heads and the gated feed-forward take the rows in two waves that stay in
//   their registers. The output and down projections, whose outputs cross both clusters, take them
//   tile by tile.
// - [`narrow`] is how a tile of at most 64 rows lies over the slices, 128 features of a row in
//   each; [`wide`] a tile of 128, [`pair`] the stages of it whose slices multiply 64 rows, and
//   [`wave`] half of a full launch, four tiles that stay in their registers.

/// The least scale of a row, so that a row of zeros divides.
const LEAST_SCALE: f32 = 1.0 / (f8e4m3::LARGEST * 512.0);

type ClCoded<const C: Config> = m![{ Symbol<Hidden<C>> } / 2048];

type QS<const C: Config> = m![KvHeads % 4, { Symbol<Groups<C>> } / 2, { Symbol<Hidden<C>> } / 128];

type QE<const C: Config> = m![{ Symbol<Groups<C>> } % 2, Head, { Symbol<Hidden<C>> } % 128];

type KvS<const C: Config> = m![KvHeads % 4, { Symbol<Hidden<C>> } / 128];

type OS<const C: Config> = m![{ Symbol<Hidden<C>> } % 2048 / 256, { Symbol<QueryWidth<C>> } / 128];

type OE<const C: Config> = m![{ Symbol<Hidden<C>> } % 256, { Symbol<QueryWidth<C>> } % 128];

type MlpS<const C: Config> = m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 16), { Symbol<Hidden<C>> } / 128];

type MlpE<const C: Config> = m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16), { Symbol<Hidden<C>> } % 128];

type DownCodeS<const C: Config> = m![{ Symbol<Hidden<C>> } % 2048 / 512, { Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 64)];

type DownE<const C: Config> = m![{ Symbol<Hidden<C>> } % 512, { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)];

type QCodes<const C: Config> = m![{ ClQ }, { QS<C> }, { QE<C> }];

type KvCodes<const C: Config> = m![{ ClQ }, { KvS<C> }, Head, { Symbol<Hidden<C>> } % 128];

type OCodes<const C: Config> = m![{ ClCoded<C> }, { OS<C> }, { OE<C> }];

type MlpCodes<const C: Config> = m![{ ClInter<C> }, { MlpS<C> }, { MlpE<C> }];

type DownCodes<const C: Config> = m![{ ClCoded<C> }, { DownCodeS<C> }, { DownE<C> }];

type CodedQuery<const C: Config, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, QCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![KvHeads, { Symbol<Groups<C>> }, Head]>,
    { Quantization::Fp8Channel },
    WeightShape<m![{ Symbol<Hidden<C>> }], m![KvHeads, { Symbol<Groups<C>> }, Head]>,
>;

type CodedKv<const C: Config, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, KvCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![KvHeads, Head]>,
    { Quantization::Fp8Channel },
    WeightShape<m![{ Symbol<Hidden<C>> }], m![KvHeads, Head]>,
>;

type CodedOutput<const C: Config, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, OCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![{ Symbol<Hidden<C>> }]>,
    { Quantization::Fp8Channel },
    WeightShape<m![{ Symbol<QueryWidth<C>> }], m![{ Symbol<Hidden<C>> }]>,
>;

type CodedMlp<const C: Config, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, MlpCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![{ Symbol<Intermediate<C>> }]>,
    { Quantization::Fp8Channel },
    WeightShape<m![{ Symbol<Hidden<C>> }], m![{ Symbol<Intermediate<C>> }]>,
>;

type CodedDown<const C: Config, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, DownCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![{ Symbol<Hidden<C>> }]>,
    { Quantization::Fp8Channel },
    WeightShape<m![{ Symbol<Intermediate<C>> }], m![{ Symbol<Hidden<C>> }]>,
>;

/// The query, key and value projections of a layer.
pub(in crate::models::decoder) type CodedProjections<const C: Config, X = Dram> =
    Projection<CodedQuery<C, X>, CodedKv<C, X>, CodedKv<C, X>>;

type Ffn<const C: Config, X = Dram> =
    Glu<CodedMlp<C, X>, Silu, CodedMlp<C, X>, Multiply, CodedDown<C, X>>;

/// A layer whose heads `Qkv` projects, its weights stored as the slices multiply them.
pub(in crate::models::decoder) type CodedLayer<
    const C: Config,
    Qkv,
    const EPSILON: usize,
    X = Dram,
> = PreNorm<
    Attention<
        Positioned<Qkv, Rotary<Head, Head, bf16>>,
        KeyValue<Scatter, Gather>,
        DotProduct<PhantomData<(KvHeads, Groups<C>, Head)>, F32<SCALE>>,
        CodedOutput<C, X>,
    >,
    Ffn<C, X>,
    Norm<Hidden<C>, EPSILON, X>,
    Add,
>;

/// The projections of every layer's heads, and the norms of the heads where the family has them.
type CodedHeads<'a, const C: Config, const DEPTH: usize, const EPSILON: usize> = (
    &'a CodedProjections<C, (Depth<DEPTH>, Dram)>,
    Option<[&'a Norm<Head, EPSILON, (Depth<DEPTH>, Dram)>; 2]>,
);

/// Down-projection inputs of the rows a register holds, where a slice's fill whole pairs of flits.
type Paired<const C: Config> =
    m![Rows128 / 8, { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)];

/// The same where they are an odd count of flits: these pair across two outputs, so eight row
/// groups share each flit.
type Shared<const C: Config> = m![
    Rows128 / 64,
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64) / 32,
    Rows128 / 8 % 8,
    { Symbol<Intermediate<C>> } % 32
];

type RowsCoded<Dst, Scales> = Scaled<Dst, Scales, { Quantization::Fp8Channel }>;

axes![Rows32 = 32, Rows64 = 64, Rows128 = 128, OutGroups = 8];

/// A tile's rows, `E` of each in a slice of `S`.
type Rows<D, C, S, R, E> = DmTensor<D, Chip, C, S, m![R % 8, { E }]>;

/// One scale a row.
type RowScales<C, S, R> = DmTensor<f32, Chip, C, S, m![R % 8]>;

/// One scale a row, beside the rows it scales.
type RowFactors<C, S, R> = VrfTensor<f32, Chip, C, S, m![R % 8]>;

/// One scale an output, beside the outputs it scales.
type OutFactors<C, S, E> = VrfTensor<f32, Chip, C, S, E>;

/// Rows' codes as a contraction multiplies them.
type RowCodes<C, S, R, E> = TrfTensor<f8e4m3, Chip, C, S, m![R % 8], E>;

/// A projection's codes and one scale an output.
type Weight<C, S, E, ScaleS, Out> = Scaled<
    DmTensor<f8e4m3, Chip, C, S, E>,
    DmTensor<f32, Chip, C, ScaleS, Out>,
    { Quantization::Fp8Channel },
>;

// # Weights
type KvWeightS<const C: Config> = m![1 # 2, KvHeads % 4, { Symbol<Hidden<C>> } / 128];

type OutScaleS<const C: Config> = m![{ Symbol<Hidden<C>> } % 2048 / 128, 16];

type InterScaleS<const C: Config> = m![
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 16),
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 32),
    16
];

type QWeightDm<const C: Config> =
    Weight<ClQ, QS<C>, QE<C>, m![KvHeads % 4, { Symbol<Groups<C>> }, 16], m![Head]>;

type KvWeightDm<const C: Config> = Weight<
    ClQ,
    KvWeightS<C>,
    m![Head, { Symbol<Hidden<C>> } % 128],
    m![1 # 2, KvHeads % 4, 32],
    m![Head],
>;

type OWeightDm<const C: Config> =
    Weight<ClCoded<C>, OS<C>, OE<C>, OutScaleS<C>, m![{ Symbol<Hidden<C>> } % 128]>;

type InterWeightDm<const C: Config> = Weight<
    ClInter<C>,
    MlpS<C>,
    MlpE<C>,
    InterScaleS<C>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)],
>;

type DownWeightDm<const C: Config> =
    Weight<ClCoded<C>, DownCodeS<C>, DownE<C>, OutScaleS<C>, m![{ Symbol<Hidden<C>> } % 128]>;

// # Rows between stages
// # Slices of a projection's output
type QHeadS<const C: Config, R> = m![KvHeads % 4, { Symbol<Groups<C>> }, R / 8 # 16];

type KvHeadS<R> = m![1 # 2, KvHeads % 4, R / 8 # 32];

type OutHiddenS<const C: Config, R> = m![{ Symbol<Hidden<C>> } % 2048 / 128, R / 8 # 16];

type InterOutS<const C: Config, R> = m![
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 16),
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 32),
    R / 8 # 16
];

// The same slices, as every cluster's half of the outputs names them.
type QScaleS<const C: Config, R> = m![OutGroups, { Symbol<Groups<C>> } % 2, R / 8 # 16];

type KvScaleS<R> = m![OutGroups, R / 8 # 32];

type InterScalesS<const C: Config, R> = m![
    OutGroups,
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 32),
    R / 8 # 16
];

// # Outputs, and the factors that scale them
type QHeads<const C: Config, R> = Rows<bf16, ClQ, QHeadS<C, R>, R, m![Head]>;

type KvHeadRows<R> = Rows<bf16, ClQ, KvHeadS<R>, R, m![Head]>;

type OutHidden<const C: Config, R> =
    Rows<bf16, ClCoded<C>, OutHiddenS<C, R>, R, m![{ Symbol<Hidden<C>> } % 128]>;

type InterOut<const C: Config, R> = Rows<
    bf16,
    ClInter<C>,
    InterOutS<C, R>,
    R,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)],
>;

type QOutFactors<const C: Config, R> = OutFactors<EachCluster, QScaleS<C, R>, m![Head]>;

type KvOutFactors<R> = OutFactors<EachCluster, KvScaleS<R>, m![Head]>;

type OOutFactors<const C: Config, R> =
    OutFactors<ClCoded<C>, OutHiddenS<C, R>, m![{ Symbol<Hidden<C>> } % 128]>;

type InterOutFactors<const C: Config, R> = OutFactors<
    EachCluster,
    InterScalesS<C, R>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)],
>;

// # The gated product's codes
/// Each row's largest magnitude of a slice's share, then of a cluster's.
type SliceMax<const C: Config, R> = RowScales<ClInter<C>, InterOutS<C, R>, R>;

type TileMax<const C: Config, R> = RowScales<
    ClInter<C>,
    m![
        R / 8 # 16,
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 32)
    ],
    R,
>;

type ClusterMax<const C: Config, R> = RowScales<ClInter<C>, m![R / 8 # 16, 16], R>;

type TileScales<R> = RowScales<EachCluster, m![R / 8 # 16, 16], R>;

type SliceScales<R> = RowScales<EachCluster, m![16, R / 8 # 16], R>;

type InterCodes<const C: Config, R> = Rows<
    f8e4m3,
    ClInter<C>,
    InterOutS<C, R>,
    R,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)],
>;

mod narrow {
    use super::*;

    pub(super) type NormGain<const C: Config, R> = DmTensor<
        bf16,
        Chip,
        EachCluster,
        m![R / 8 # 8, { Symbol<Hidden<C>> } / 128],
        m![{ Symbol<Hidden<C>> } % 128],
    >;

    pub(super) type QNorm<const C: Config, R> = Option<HeadGainDm<QHeadS<C, R>>>;

    pub(super) type KNorm<const C: Config, R> = Option<HeadGainDm<KvHeadS<R>>>;

    // # Rows a projection multiplies
    type HiddenS<const C: Config, R> = m![R / 8 # 8, { Symbol<Hidden<C>> } / 128];

    type AttendedS<const C: Config, R> = m![R / 8 # 8, { Symbol<QueryWidth<C>> } / 128];

    pub(super) type HiddenRows<const C: Config, R> =
        Rows<bf16, EachCluster, HiddenS<C, R>, R, m![{ Symbol<Hidden<C>> } % 128]>;

    pub(super) type HiddenCodes<const C: Config, R> = RowsCoded<
        Rows<f8e4m3, EachCluster, HiddenS<C, R>, R, m![{ Symbol<Hidden<C>> } % 128]>,
        RowScales<EachCluster, m![R / 8 # 8, 32], R>,
    >;

    pub(super) type AttendedRows<const C: Config, R> =
        Rows<bf16, ClCoded<C>, AttendedS<C, R>, R, m![{ Symbol<QueryWidth<C>> } % 128]>;

    pub(super) type AttendedCodes<const C: Config, R> = RowsCoded<
        Rows<f8e4m3, ClCoded<C>, AttendedS<C, R>, R, m![{ Symbol<QueryWidth<C>> } % 128]>,
        RowScales<ClCoded<C>, m![R / 8 # 8, 32], R>,
    >;

    /// A tile's scales in every slice of a cluster.
    pub(super) type Everywhere<C, R> = RowScales<C, m![32, R / 8 # 8], R>;

    // # Their registers
    type HiddenGroups<const C: Config> = m![OutGroups, { Symbol<Hidden<C>> } / 128];

    pub(super) type HiddenRoute<const C: Config, R> = Rows<
        f8e4m3,
        EachCluster,
        HiddenGroups<C>,
        R,
        m![{ Symbol<Hidden<C>> } % 128 / 32, R / 8, { Symbol<Hidden<C>> } % 32],
    >;

    pub(super) type HiddenTrf<const C: Config, R> = RowCodes<
        EachCluster,
        HiddenGroups<C>,
        R,
        m![{ Symbol<Hidden<C>> } % 128 / 32, R / 8, { Symbol<Hidden<C>> } % 32],
    >;

    pub(super) type AttendedTrf<const C: Config, R> = RowCodes<
        ClCoded<C>,
        OS<C>,
        R,
        m![{ Symbol<QueryWidth<C>> } % 128 / 32, R / 8, { Symbol<QueryWidth<C>> } % 32],
    >;

    // # The down projection, split between the clusters by input
    type DownInS<const C: Config> = m![
        { Symbol<Hidden<C>> } / 512,
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 64)
    ];

    pub(super) type DownOutS<const C: Config, R> = m![{ Symbol<Hidden<C>> } / 256, R / 8 # 16];

    pub(super) type DownWeightIn<const C: Config> = Weight<
        ClInter<C>,
        DownInS<C>,
        m![{ Symbol<Hidden<C>> } % 512, { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)],
        m![{ Symbol<Hidden<C>> } / 256, 16],
        m![{ Symbol<Hidden<C>> } % 256],
    >;

    pub(super) type DownOutFactors<const C: Config, R> =
        OutFactors<ClInter<C>, DownOutS<C, R>, m![{ Symbol<Hidden<C>> } % 256]>;

    pub(super) type InterRoute<const C: Config, R> = Rows<
        f8e4m3,
        ClInter<C>,
        DownInS<C>,
        R,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64) / 32,
            R / 8,
            { Symbol<Intermediate<C>> } % 32
        ],
    >;

    pub(super) type InterParts<const C: Config, R> = Rows<
        f8e4m3,
        ClInter<C>,
        m![
            R / 8 # 8,
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 64)
        ],
        R,
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)],
    >;

    pub(super) type InterTrf<const C: Config, R> = RowCodes<
        ClInter<C>,
        DownInS<C>,
        R,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64) / 32,
            R / 8,
            { Symbol<Intermediate<C>> } % 32
        ],
    >;

    pub(super) type DownPart<const C: Config, R> =
        Rows<bf16, ClInter<C>, DownOutS<C, R>, R, m![{ Symbol<Hidden<C>> } % 256]>;

    pub(super) type DownFull<const C: Config, R> =
        Rows<bf16, EachCluster, DownOutS<C, R>, R, m![{ Symbol<Hidden<C>> } % 256]>;
}

/// What a tile of 128 rows needs, a slice holding 256 features of a row.
mod wide {
    pub(super) use super::Rows128 as R;
    use super::*;

    axes![Tiles = 8];

    /// A row's factor beside every cluster's outputs, or beside the cluster's own.
    pub(super) type ByHead<S> = RowFactors<EachCluster, S, R>;

    pub(super) type ByOut<const C: Config, S> = RowFactors<ClCoded<C>, S, R>;

    pub(super) type NormGain<const C: Config> = DmTensor<
        bf16,
        Chip,
        EachCluster,
        m![R / 8, { Symbol<Hidden<C>> } / 256],
        m![{ Symbol<Hidden<C>> } % 256],
    >;

    pub(super) type QNorm<const C: Config> = Option<HeadGainDm<QHeadS<C, R>>>;

    pub(super) type KNorm<const C: Config> = Option<HeadGainDm<KvHeadS<R>>>;

    // # Rows a projection multiplies
    type HiddenS<const C: Config> = m![R / 8, { Symbol<Hidden<C>> } / 256];

    type AttendedS<const C: Config> = m![R / 8, { Symbol<QueryWidth<C>> } / 256];

    pub(super) type HiddenRows<const C: Config> =
        Rows<bf16, EachCluster, HiddenS<C>, R, m![{ Symbol<Hidden<C>> } % 256]>;

    pub(super) type HiddenCodes<const C: Config> = RowsCoded<
        Rows<f8e4m3, EachCluster, HiddenS<C>, R, m![{ Symbol<Hidden<C>> } % 256]>,
        RowScales<EachCluster, m![R / 8, 16], R>,
    >;

    pub(super) type AttendedRows<const C: Config> =
        Rows<bf16, EachCluster, AttendedS<C>, R, m![{ Symbol<QueryWidth<C>> } % 256]>;

    pub(super) type AttendedCodes<const C: Config> = RowsCoded<
        Rows<f8e4m3, EachCluster, AttendedS<C>, R, m![{ Symbol<QueryWidth<C>> } % 256]>,
        RowScales<EachCluster, m![R / 8, 16], R>,
    >;

    /// A tile's scales in every slice.
    pub(super) type Everywhere = RowScales<EachCluster, m![16, R / 8], R>;

    // # Their registers
    pub(super) type HiddenRoute<const C: Config> = Rows<
        f8e4m3,
        EachCluster,
        m![R / 8 % 8, { Symbol<Hidden<C>> } / 128],
        R,
        m![R / 64, { Symbol<Hidden<C>> } % 128],
    >;

    pub(super) type HiddenTrf<const C: Config> = RowCodes<
        EachCluster,
        m![OutGroups, { Symbol<Hidden<C>> } / 128],
        R,
        m![R / 64, { Symbol<Hidden<C>> } % 128 / 32, R / 8 % 8, { Symbol<Hidden<C>> } % 32],
    >;

    pub(super) type AttendedRoute<const C: Config> = Rows<
        f8e4m3,
        ClCoded<C>,
        m![R / 8 % 8, { Symbol<QueryWidth<C>> } / 128],
        R,
        m![R / 64, { Symbol<QueryWidth<C>> } % 128],
    >;

    pub(super) type AttendedTrf<const C: Config> = RowCodes<
        ClCoded<C>,
        OS<C>,
        R,
        m![R / 64, { Symbol<QueryWidth<C>> } % 128 / 32, R / 8 % 8, { Symbol<QueryWidth<C>> } % 32],
    >;

    // # The down projection, split between the clusters by output, so its codes cross through HBM
    pub(super) type InterCodesHbm<const C: Config> = HbmTensor<
        f8e4m3,
        Chip,
        m![
            Tiles,
            { Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 32),
            R / 8,
            R % 8,
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)
        ],
    >;

    pub(super) type RowScalesHbm = HbmTensor<f32, Chip, m![{ Symbol<Capacity> }, 1]>;

    pub(super) type StoredScales = RowScales<EachCluster, m![R / 8, 1 # 16], R>;

    pub(super) type DownRows<const C: Config> = DmTensor<
        f8e4m3,
        Chip,
        ClCoded<C>,
        m![4, { Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 64)],
        m![R / 8, R % 8, { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)],
    >;

    pub(super) type DownScales<const C: Config> = RowScales<ClCoded<C>, m![16, R / 8], R>;

    pub(super) type DownTrf<const C: Config, Down> = RowCodes<ClCoded<C>, DownCodeS<C>, R, Down>;

    /// A tile's register and scales, and the next tile's codes.
    pub(super) type Lowering<const C: Config, Down> =
        (DownTrf<C, Down>, DownScales<C>, DownRows<C>);
}

/// The attention stage of such a tile: a slice multiplies 64 rows, for all of a head's groups.
mod pair {
    use super::wide::{R, Tiles};
    use super::*;

    axes![OutPairs = 4];

    /// A tile's half, over half the slices.
    type Half = m![R / 64];

    type Groups8 = m![R % 64 / 8];

    // # Weights, a copy for each half
    pub(super) type QWeightDm<const C: Config> = Weight<
        ClQ,
        m![2, KvHeads % 4, { Symbol<Hidden<C>> } / 128],
        m![{ Symbol<Groups<C>> }, Head, { Symbol<Hidden<C>> } % 128],
        m![2, KvHeads % 4, { Symbol<Groups<C>> }, 8],
        m![Head],
    >;

    pub(super) type KvWeightDm<const C: Config> = Weight<
        ClQ,
        m![2, KvHeads % 4, { Symbol<Hidden<C>> } / 128],
        m![Head, { Symbol<Hidden<C>> } % 128],
        m![2, KvHeads % 4, 32],
        m![Head],
    >;

    pub(super) type OWeightDm<const C: Config> = Weight<
        ClCoded<C>,
        m![2, { Symbol<Hidden<C>> } % 2048 / 512, { Symbol<QueryWidth<C>> } / 128],
        m![{ Symbol<Hidden<C>> } % 512, { Symbol<QueryWidth<C>> } % 128],
        m![2, { Symbol<Hidden<C>> } % 2048 / 128, 8],
        m![{ Symbol<Hidden<C>> } % 128],
    >;

    // # Slices of a projection's output
    pub(super) type QHeadS<const C: Config> =
        m![{ Half }, KvHeads % 4, { Symbol<Groups<C>> }, { Groups8 }];

    pub(super) type KvHeadS = m![{ Half }, KvHeads % 4, 1 # 4, { Groups8 }];

    pub(super) type OutHiddenS<const C: Config> =
        m![{ Half }, { Symbol<Hidden<C>> } % 2048 / 128, { Groups8 }];

    pub(super) type QScaleS<const C: Config> =
        m![{ Half }, OutPairs, { Symbol<Groups<C>> }, { Groups8 }];

    pub(super) type KvScaleS = m![{ Half }, OutPairs, 1 # 4, { Groups8 }];

    // # Outputs, and the factors that scale them
    pub(super) type QHeads<const C: Config> = Rows<bf16, ClQ, QHeadS<C>, R, m![Head]>;

    pub(super) type KvHeadRows = Rows<bf16, ClQ, KvHeadS, R, m![Head]>;

    pub(super) type OutHidden<const C: Config> =
        Rows<bf16, ClCoded<C>, OutHiddenS<C>, R, m![{ Symbol<Hidden<C>> } % 128]>;

    pub(super) type QOutFactors<const C: Config> = OutFactors<EachCluster, QScaleS<C>, m![Head]>;

    pub(super) type KvOutFactors = OutFactors<EachCluster, KvScaleS, m![Head]>;

    pub(super) type OOutFactors<const C: Config> =
        OutFactors<ClCoded<C>, OutHiddenS<C>, m![{ Symbol<Hidden<C>> } % 128]>;

    pub(super) type QNorm<const C: Config> = Option<HeadGainDm<QHeadS<C>>>;

    pub(super) type KNorm<const C: Config> = Option<HeadGainDm<KvHeadS>>;

    pub(super) type Turn = Rows<bf16, EachCluster, m![{ Half }, 16, { Groups8 }], R, m![Head]>;

    /// A tile's scales in every slice.
    pub(super) type Everywhere = RowScales<EachCluster, m![{ Half }, 16, { Groups8 }], R>;

    // # The registers of the rows a projection multiplies
    pub(super) type HiddenRoute<const C: Config> = Rows<
        f8e4m3,
        EachCluster,
        m![{ Half }, R % 64 / 8 % 4, { Symbol<Hidden<C>> } / 128],
        R,
        m![R % 64 / 32, { Symbol<Hidden<C>> } % 128],
    >;

    pub(super) type HiddenTrf<const C: Config> = RowCodes<
        EachCluster,
        m![{ Half }, OutPairs, { Symbol<Hidden<C>> } / 128],
        R,
        m![R % 64 / 32, { Symbol<Hidden<C>> } % 128 / 32, R % 64 / 8 % 4, { Symbol<Hidden<C>> } % 32],
    >;

    pub(super) type AttendedRoute<const C: Config> = Rows<
        f8e4m3,
        ClCoded<C>,
        m![{ Half }, R % 64 / 8 % 4, { Symbol<QueryWidth<C>> } / 128],
        R,
        m![R % 64 / 32, { Symbol<QueryWidth<C>> } % 128],
    >;

    pub(super) type AttendedTrf<const C: Config> = RowCodes<
        ClCoded<C>,
        m![{ Half }, { Symbol<Hidden<C>> } % 2048 / 512, { Symbol<QueryWidth<C>> } / 128],
        R,
        m![R % 64 / 32, { Symbol<QueryWidth<C>> } % 128 / 32, R % 64 / 8 % 4, { Symbol<QueryWidth<C>> } % 32],
    >;

    /// A tile's register and scales, and the next tile's codes and scales on their way there.
    pub(super) type AttendedNow<const C: Config> = (AttendedTrf<C>, Everywhere);

    pub(super) type AttendedNext<const C: Config> =
        (AttendedRoute<C>, RowScales<EachCluster, m![R / 8, 16], R>);

    /// The residual stream between attention and the feed-forward.
    pub(super) type MiddleHbm<const C: Config> = HbmTensor<
        bf16,
        Chip,
        m![Tiles, { Symbol<Hidden<C>> } / 128, R / 8, R % 8, { Symbol<Hidden<C>> } % 128],
    >;
}

/// Half of a full launch: a slice keeps 16 of its rows with all their features.
mod wave {
    use super::wide::{R, Tiles};
    use super::*;

    axes![Wave = 2, Quarter = 4];

    // # A wave of the rows between stages, to read and to write
    pub(super) type WaveRows<const C: Config> = m![Wave, Quarter, R, { Symbol<Hidden<C>> }];

    pub(super) type OneWave<const C: Config> =
        m![Wave = 1 # Wave, Quarter, R, { Symbol<Hidden<C>> }];

    pub(super) type OneWaveMut<const C: Config> =
        m![Wave = 1 #{!} Wave, Quarter, R, { Symbol<Hidden<C>> }];

    pub(super) type WaveScales = m![Wave, Quarter, R, 1];

    pub(super) type OneWaveScales = m![Wave = 1 # Wave, Quarter, R, 1];

    pub(super) type OneWaveScalesMut = m![Wave = 1 #{!} Wave, Quarter, R, 1];

    /// The same of the residual stream between attention and the feed-forward.
    pub(super) type MiddleWaves<const C: Config> =
        m![Wave, Quarter, { Symbol<Hidden<C>> } / 128, R / 8, R % 8, { Symbol<Hidden<C>> } % 128];

    pub(super) type MiddleWave<const C: Config> = m![
        Wave = 1 # Wave,
        Quarter,
        { Symbol<Hidden<C>> } / 128,
        R / 8,
        R % 8,
        { Symbol<Hidden<C>> } % 128
    ];

    /// And of a rotation.
    pub(super) type TurnWaves = m![Wave, Quarter, R, Head];

    pub(super) type TurnWave = m![Wave = 1 # Wave, Quarter, R, Head];

    // # A wave's rows as their norm takes them
    type Own = m![Quarter, R % 8];

    type NormS<const C: Config> = m![R / 8, { Symbol<Hidden<C>> } / 256];

    type NormOf<const C: Config, D> =
        DmTensor<D, Chip, EachCluster, NormS<C>, m![{ Own }, { Symbol<Hidden<C>> } % 256]>;

    pub(super) type NormRows<const C: Config> = NormOf<C, bf16>;

    pub(super) type NormCodes<const C: Config> = Scaled<
        NormOf<C, f8e4m3>,
        DmTensor<f32, Chip, EachCluster, m![R / 8, 16], Own>,
        { Quantization::Fp8Channel },
    >;

    /// One scale a row, as HBM stores a wave's.
    pub(super) type StoredScale = DmTensor<f32, Chip, EachCluster, m![R / 8, 1 # 16], Own>;

    // # And as its contraction does, 16 in each slice of every group
    pub(super) type Row16 = m![R % 16];

    pub(super) type RowSlices = m![Quarter, R / 16];

    pub(super) type RowS = m![8, { RowSlices }];

    pub(super) type RowsDm<const C: Config> =
        DmTensor<f8e4m3, Chip, EachCluster, RowS, m![{ Row16 }, { Symbol<Hidden<C>> }]>;

    pub(super) type ScalesDm = DmTensor<f32, Chip, EachCluster, RowS, Row16>;

    pub(super) type RowsTrf<const C: Config> = TrfTensor<
        f8e4m3,
        Chip,
        EachCluster,
        RowS,
        m![R % 8],
        m![
            R % 16 / 8,
            { Symbol<Hidden<C>> } % 128 / 32,
            { Symbol<Hidden<C>> } / 128,
            { Symbol<Hidden<C>> } % 128 % 32
        ],
    >;

    pub(super) type ByRow = VrfTensor<f32, Chip, EachCluster, RowS, Row16>;

    /// Both waves' codes and scales in HBM.
    pub(super) struct WaveCodes<const C: Config> {
        pub(crate) codes: HbmTensor<f8e4m3, Chip, WaveRows<C>>,
        pub(crate) scales: HbmTensor<f32, Chip, WaveScales>,
    }

    impl<const C: Config> WaveCodes<C> {
        #[inline]
        pub(super) fn new() -> Self {
            Self {
                codes: hbm(),
                scales: hbm(),
            }
        }
    }

    /// A wave's rows and their scales where the register's slices read them.
    pub(super) struct Staged<const C: Config> {
        pub(crate) rows: RowsDm<C>,
        pub(crate) scales: ScalesDm,
    }

    impl<const C: Config> Staged<C> {
        pub(super) fn unwritten() -> Self {
            Self {
                rows: alloc::<RowsDm<C>>(),
                scales: alloc::<ScalesDm>(),
            }
        }
    }

    axes![Pick = 2];

    // # Weights: half a query head group's, or halves of key or value heads
    pub(super) type QGroup<const C: Config> = m![KvHeads % 4, { Symbol<Groups<C>> } / 2];

    pub(super) type KvGroup = m![KvHeads % 4, Head / 64];

    pub(super) type QWeightHalf<const C: Config> = DmTensor<
        f8e4m3,
        Chip,
        ClQ,
        m![{ QGroup<C> }, { Symbol<Hidden<C>> } / 128],
        m![Head, { Symbol<Hidden<C>> } % 128],
    >;

    pub(super) type KvWeightHalves<const C: Config> = DmTensor<
        f8e4m3,
        Chip,
        ClQ,
        m![{ KvGroup }, { Symbol<Hidden<C>> } / 128],
        m![Head % 64, { Symbol<Hidden<C>> } % 128],
    >;

    /// One scale an output in every slice of its group.
    pub(super) type QScales<const C: Config> =
        DmTensor<f32, Chip, ClQ, m![{ QGroup<C> }, 32], m![{ Symbol<Groups<C>> } % 2, Head]>;

    pub(super) type KvScales = DmTensor<f32, Chip, ClQ, m![{ KvGroup }, 32], m![Head % 64]>;

    // # A wave's heads: as their contraction leaves them, and as a norm takes keys
    pub(super) type QSlices<const C: Config> = m![{ QGroup<C> }, { RowSlices }];

    pub(super) type KvSlices = m![{ KvGroup }, { RowSlices }];

    pub(super) type Whole = m![KvHeads % 4, R % 16 / 8, { RowSlices }];

    pub(super) type SumsOf<S, Out> = DmTensor<f32, Chip, ClQ, S, m![{ Out }, R % 16 / 8, R % 8]>;

    pub(super) type QSums<const C: Config> = SumsOf<QSlices<C>, m![Head]>;

    pub(super) type KvSums = SumsOf<KvSlices, m![Head % 64]>;

    pub(super) type QHalf<const C: Config> =
        DmTensor<bf16, Chip, ClQ, QSlices<C>, m![{ Row16 }, Head]>;

    pub(super) type KvHalves = DmTensor<bf16, Chip, ClQ, KvSlices, m![{ Row16 }, Head % 64]>;

    pub(super) type KvWhole = DmTensor<bf16, Chip, ClQ, Whole, m![R % 8, Head]>;

    pub(super) type Turn<S, L> = DmTensor<bf16, Chip, EachCluster, S, m![{ L }, Head]>;

    pub(super) type QTurn = Turn<RowS, Row16>;

    pub(super) type KTurn = Turn<m![4, R % 16 / 8, { RowSlices }], m![R % 8]>;

    /// One scale an output beside a slice's sums.
    pub(super) type KvByOut = VrfTensor<f32, Chip, EachCluster, RowS, m![Head % 64]>;

    /// A pair of query groups' weights, its first one in front.
    pub(super) type QWeightPairs<const C: Config> = m![
        { ClQ },
        KvHeads % 4,
        { Symbol<Groups<C>> } / 2,
        { Symbol<Hidden<C>> } / 128,
        Pick,
        Head,
        { Symbol<Hidden<C>> } % 128
    ];

    pub(super) type QWeightPick<const C: Config> = m![{ ClQ }, KvHeads % 4, { Symbol<Groups<C>> } / 2, { Symbol<Hidden<C>> } / 128, Pick = 1 # Pick, Head, { Symbol<Hidden<C>> } % 128];

    /// Where a wave's heads lie in HBM.
    pub(super) type QHalfRows<const C: Config> =
        m![Quarter #{!} ({ Symbol<Reach> } / R), R, KvHeads, { Symbol<Groups<C>> } / 2, Pick, Head];

    pub(super) type QWaveMut<const C: Config> =
        m![{ Symbol<Reach> } = 512 #{!} ({ Symbol<Reach> }), KvHeads, { Symbol<Groups<C>> }, Head];

    pub(super) type KvWaveMut = m![{ Symbol<Reach> } = 512 #{!} ({ Symbol<Reach> }), KvHeads, Head];

    pub(super) type KvWaveRows = m![Quarter #{!} ({ Symbol<Reach> } / R), R, KvHeads, Head];

    pub(super) type QHalfRow<const C: Config> = m![
        Quarter #{!} ({ Symbol<Reach> } / R),
        R,
        KvHeads,
        { Symbol<Groups<C>> } / 2,
        Pick = 1 #{!} Pick,
        Head
    ];

    // # A half of a weight, and one scale an output in every slice of its group
    pub(super) type HalfWeight<const C: Config> = DmTensor<
        f8e4m3,
        Chip,
        ClInter<C>,
        MlpS<C>,
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32), { Symbol<Hidden<C>> } % 128],
    >;

    pub(super) type OutScales<const C: Config> = DmTensor<
        f32,
        Chip,
        ClInter<C>,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 16),
            32
        ],
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 32),
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)
        ],
    >;

    // # Outputs
    pub(super) type OutS<const C: Config> = m![
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 16),
        { RowSlices }
    ];

    pub(super) type InterSums<const C: Config> = DmTensor<
        f32,
        Chip,
        ClInter<C>,
        OutS<C>,
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32), R % 16 / 8, R % 8],
    >;

    /// A slice's outputs of 16 rows, in the parts the down projection's slices take.
    pub(super) type OutRows<const C: Config, D, E> = DmTensor<D, Chip, ClInter<C>, OutS<C>, E>;

    pub(super) type PartRows<const C: Config> =
        m![{ Row16 }, { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)];

    pub(super) type InterValues<const C: Config> = OutRows<
        C,
        bf16,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 32),
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32) / ({ Symbol<Intermediate<C>> } / 64),
            { PartRows<C> }
        ],
    >;

    pub(super) type InParts<const C: Config> = m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 64)];

    /// The outputs of a part.
    pub(super) type InPart<const C: Config> =
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)];

    pub(super) type InPartRows<const C: Config, D> = OutRows<
        C,
        D,
        m![
            { InParts<C> },
            { PartRows<C> }
        ],
    >;

    /// Each row's largest magnitude: of a slice's outputs, of a cluster's, of both clusters'.
    pub(super) type OutMax<const C: Config> = OutRows<C, f32, Row16>;

    pub(super) type RowMax<C, S> = DmTensor<f32, Chip, C, m![{ RowSlices }, { S }], Row16>;

    pub(super) type GroupS<const C: Config> = m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 16)];

    /// The gated product's codes, by the parts the down projection's slices take.
    pub(super) type PartsHbm<const C: Config> = HbmTensor<
        f8e4m3,
        Chip,
        m![
            Tiles,
            { Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 64),
            R / 8,
            R % 8,
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)
        ],
    >;

    /// The largest magnitudes on their way to every slice: by group, cluster and wave; as stored.
    pub(super) type GroupMax<const C: Config> = RowMax<ClInter<C>, GroupS<C>>;

    pub(super) type InterMax<const C: Config> = RowMax<ClInter<C>, m![8]>;

    pub(super) type WaveMax = RowMax<EachCluster, m![8]>;

    pub(super) type StoredMax = RowMax<EachCluster, m![1 # 8]>;

    pub(super) type InterFactors<const C: Config> =
        VrfTensor<f32, Chip, ClInter<C>, OutS<C>, Row16>;

    /// The halves of a weight, one to load.
    pub(super) type HalfOf<const C: Config> = m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 32)];

    pub(super) type WeightHalves<const C: Config> = m![
        { ClInter<C> },
        { MlpS<C> },
        { HalfOf<C> },
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32),
        { Symbol<Hidden<C>> } % 128
    ];

    pub(super) type WeightHalf<const C: Config> = m![
        { ClInter<C> },
        { MlpS<C> },
        { HalfOf<C> } = 1 # ({ HalfOf<C> }),
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32),
        { Symbol<Hidden<C>> } % 128
    ];

    /// A wave's codes in HBM, to write.
    pub(super) type PartWaves<const C: Config> = m![
        Wave,
        Quarter,
        { Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 64),
        R,
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)
    ];

    pub(super) type PartWaveMut<const C: Config> = m![
        Wave = 1 #{!} Wave,
        Quarter,
        { Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 64),
        R,
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)
    ];
}

mod attention {
    use super::super::sharded::{
        CachePool, Chips, DecodeItems, DecodeShape, DecodeWaves, LocalKvHeads, LocalQHeads,
        SlotCount, SlotRun, Wide as ShardedWide, WideTime,
    };
    use super::super::{Sequences, Waves};
    use super::{
        Config, Groups, Head, KvHeads, KvRowsHbm, LayerCache, LayerWork, QRowsHbm, Reach, SCALE,
    };
    use crate::functional::attention::{DECODES, INPUTS, SLOTS, WAVES};
    use crate::functional::embedding::embedding;
    use crate::functional::embedding::gather::{Prefix as GatherPrefix, Read as GatherRead};
    use crate::models::decoder::Windows;
    use crate::primitives::Prefix;
    use crate::primitives::contract::{LaneMode, Nest};
    use crate::primitives::contramap::{Columns as TeColumns, Fill, SwitchConfig};
    use crate::primitives::order::{Lanes as _, Looked, Packets, Turned};
    use crate::primitives::reduce::{Along, Down, Slices};
    use crate::primitives::tag::{self, Guard};
    use crate::primitives::zip_with::Interleave;
    use crate::primitives::{
        Contract, Entry, Keyed, Lengths, Map, Reduce, Transport, ZipWith, contract, contramap,
        flat_map, map, reduce, zip_with,
    };
    use crate::tensor::cache::{Block, Blocks, KeyValue, Layer};
    use crate::tensor::live::Rows;
    use crate::tensor::view::{self, Alias};
    use crate::tensor::{Chip, alloc, dm, hbm, prelude::*};
    use core::marker::PhantomData;

    const CLEARED: Guard = Guard::clear(0);
    const ADMITTED: Guard = Guard::set(0);
    const SECOND: Guard = Guard::clear(1);
    const ATTN_SCALE: f32 = f32::from_bits(SCALE as u32);
    const DOMAINS: [usize; 3] = [2, 3, 3];
    const RECORD: [usize; 7] = [8, 2, 5, 4, 2, 1 << TilePair::SIZE, Cache::SIZE];

    const SWITCH_PANEL: SwitchConfig = SwitchConfig::InterTranspose {
        slice1: 4,
        slice0: 1,
        time0: 2,
    };

    axes![
        Round = 16,
        Slot = 64,
        Pack = 2,
        Half = 2,
        WideTime64 = 64,
        Eight = 8,
        Lane = 8,
        Cache = 128,
        Row = 128,
        TileGroup = 4,
        SingleTile = 1,
        Span128 = 1,
        TilePair = 8,
        Halves = 2,
        Span512 = 4,
        Keys512 = 512,
        Span1024 = 8,
        Keys1024 = 1024,
        Span2048 = 16,
        Keys2048 = 2048,
        Keys256 = 256,
        Keys384 = 384,
        Span256 = 2,
        Span384 = 3,
        Tail2 = 2,
        Tail3 = 3,
        Tail5 = 5,
        Tail6 = 6,
        Tail7 = 7,
        Panels4 = 4,
        ScoreWindow = 1,
        ScoreWindows2 = 2,
        ScoreWindows4 = 4
    ];

    #[derive(Clone, Debug)]
    struct PackedCol;
    impl AxisName for PackedCol {
        const NAME: Ident = Ident::new("Column");
        const SIZE: usize = 64;
    }

    #[derive(Clone, Debug)]
    struct WideCol;
    impl AxisName for WideCol {
        const NAME: Ident = Ident::new("Column");
        const SIZE: usize = 16;
    }

    #[derive(Clone, Debug)]
    struct PackedWaves;
    impl AxisName for PackedWaves {
        const NAME: Ident = Ident::new("Waves");
        const SIZE: usize = WAVES;
    }

    #[derive(Clone, Debug)]
    struct Input;
    impl AxisName for Input {
        const NAME: Ident = Ident::new("Input");
        const SIZE: usize = INPUTS;
    }

    #[derive(Clone, Debug)]
    struct Chunks<W>(PhantomData<fn() -> W>);
    impl<W: AxisName> AxisName for Chunks<W> {
        const NAME: Ident = Ident::new("Chunks");
        const SIZE: usize = W::SIZE * Keys512::SIZE / Cache::SIZE;
    }

    #[derive(Clone, Debug)]
    struct ChunkWords<S, W>(PhantomData<(S, W)>);
    impl<S: AxisName, W: AxisName> AxisName for ChunkWords<S, W> {
        const NAME: Ident = Ident::new("Words");
        const SIZE: usize = S::SIZE * chunk_row::<W>();
    }

    #[derive(Clone, Debug)]
    struct Whole<W, const KEYS: usize>(PhantomData<W>);
    impl<W: AxisName, const KEYS: usize> AxisName for Whole<W, KEYS> {
        const NAME: Ident = match KEYS {
            512 => Ident::new("Count512"),
            1024 => Ident::new("Count1024"),
            _ => Ident::new("Count2048"),
        };
        const SIZE: usize = Chunks::<W>::SIZE * Cache::SIZE / KEYS;
    }

    #[derive(Clone, Debug)]
    struct ShapeBound<W>(PhantomData<W>);
    impl<W: AxisName> AxisName for ShapeBound<W> {
        const NAME: Ident = Ident::new("Shape");
        const SIZE: usize = field_largest(&chunk_shape::<W>(), 0);
    }

    #[derive(Clone, Debug)]
    struct BeginsBound<W, const N: usize>(PhantomData<W>);
    impl<W: AxisName, const N: usize> AxisName for BeginsBound<W, N> {
        const NAME: Ident = Ident::new("Begins");
        const SIZE: usize = field_largest(&chunk_begins::<W>(), N);
    }

    pub(super) type Stage<'a, D, Src, Cl, S, E> = Option<(
        HbmTensorView<'a, D, Chip, Src>,
        &'a mut DmTensor<D, Chip, Cl, S, E>,
    )>;

    pub(super) type Transfers<'a, D0, Src0, Cl0, S0, E0, D1, Src1, Cl1, S1, E1> = (
        Stage<'a, D0, Src0, Cl0, S0, E0>,
        Stage<'a, D1, Src1, Cl1, S1, E1>,
    );

    #[derive(Clone, Debug)]
    struct LocalHeads<KvH>(PhantomData<fn() -> KvH>);
    impl<KvH: AxisName> AxisName for LocalHeads<KvH> {
        const NAME: Ident = Ident::new("LocalHeads");
        const SIZE: usize = {
            let half = KvH::SIZE.div_ceil(2);
            if half < 4 { half } else { 4 }
        };
    }

    type Local<KvH> = Symbol<LocalHeads<KvH>>;
    type ShardedReach = Rows<512>;
    type WideColumns = Rows<SLOTS>;
    type WideDecodes = Rows<DECODES>;
    type ItemCluster<KvH = KvHeads> = m![{ Symbol<KvH> } / ({ Local<KvH> }) # 2];
    type ItemDm<S, D, E, P = Chip, KvH = KvHeads> = DmTensor<D, P, ItemCluster<KvH>, S, E>;
    type ItemVrf<S, D, E, P = Chip, KvH = KvHeads> = VrfTensor<D, P, ItemCluster<KvH>, S, E>;
    type ItemKept<S, R, P = Chip, KvH = KvHeads> = (
        ItemDm<S, f32, m![{ R }, Head], P, KvH>,
        ItemDm<S, f32, m![{ R }, 1 # 8], P, KvH>,
        ItemVrf<S, f32, m![{ R }, 1 # 8], P, KvH>,
    );
    type ColumnSlices<Inner> = m![WideCol / 4, WideCol % 2, WideCol % 4 / 2, { Inner }];
    type PackedDm<D, E, P = Chip, KvH = KvHeads> = ItemDm<m![PackedCol, Block / 4], D, E, P, KvH>;
    type PackedVrf<D, E, P = Chip, KvH = KvHeads> = ItemVrf<m![PackedCol, Block / 4], D, E, P, KvH>;
    type PackedInDm<D = bf16, P = Chip, KvH = KvHeads> =
        PackedDm<D, m![Slot, KeyValue, { Symbol<KvH> } % ({ Local<KvH> }), Head], P, KvH>;
    type PackedKeys<P = Chip, KvH = KvHeads> = PackedDm<i32, m![Pack, Slot], P, KvH>;
    type PackedLimits<P = Chip, KvH = KvHeads> =
        PackedDm<i32, m![PackedWaves % 4, Pack, 1 # 8], P, KvH>;
    type PackedQueries<const C: Config, P = Chip, KvH = KvHeads> = DmTensor<
        bf16,
        P,
        ItemCluster<KvH>,
        m![PackedCol, { Symbol<KvH> } % ({ Local<KvH> }) # 4],
        m![PackedWaves % 4, Pack, { Symbol<Groups<C>> }, Head],
    >;
    type PackedLanes<const C: Config, P = Chip, KvH = KvHeads> =
        (PackedQueries<C, P, KvH>, PackedLimits<P, KvH>);
    type PackedRows<const C: Config, KvH = KvHeads> =
        m![Pack, { Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }];
    type PackedRounded<const C: Config, P = Chip, KvH = KvHeads> =
        PackedDm<bf16, m![PackedWaves % 2, { PackedRows<C, KvH> }, Head], P, KvH>;

    type WideDm<D, E, P = Chip, KvH = KvHeads> = ItemDm<ColumnSlices<m![Block]>, D, E, P, KvH>;
    type WideVrf<D, E, P = Chip, KvH = KvHeads> = ItemVrf<ColumnSlices<m![Block]>, D, E, P, KvH>;
    type WideInDm<D = bf16, Time = WideTime64, P = Chip, KvH = KvHeads> =
        WideDm<D, m![{ Symbol<Time> }, KeyValue, { Symbol<KvH> } % ({ Local<KvH> }), Head], P, KvH>;
    type WideKeys<Time = WideTime64, P = Chip, KvH = KvHeads> =
        WideDm<i32, m![{ Symbol<Time> }], P, KvH>;
    type WideLimit<P = Chip, KvH = KvHeads> = WideDm<i32, m![1 # 8], P, KvH>;
    type WideLimits<const C: Config, W = Waves<C>, P = Chip, KvH = KvHeads> =
        DmTensor<i32, P, ItemCluster<KvH>, ColumnSlices<m![1 # 16]>, m![{ Symbol<W> }, 1 # 8]>;
    type WideQueries<const C: Config, W = Waves<C>, P = Chip, KvH = KvHeads> = DmTensor<
        bf16,
        P,
        ItemCluster<KvH>,
        ColumnSlices<m![{ Symbol<KvH> } % ({ Local<KvH> }) # 4, { Symbol<Groups<C>> } # 4]>,
        m![{ Symbol<W> } % 4, Head],
    >;
    type WideRows<const C: Config, KvH = KvHeads> =
        m![{ Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }];
    type WideRounded<const C: Config, W = Waves<C>, P = Chip, KvH = KvHeads> =
        WideDm<bf16, m![{ Symbol<W> } % 2, { WideRows<C, KvH> }, Head], P, KvH>;
    type WideKept<const C: Config, P = Chip, KvH = KvHeads> =
        ItemKept<ColumnSlices<m![Block]>, WideRows<C, KvH>, P, KvH>;
    type WideLocal<const C: Config, P = Chip, KvH = KvHeads> =
        WideDm<f32, m![{ Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, 1 # 8], P, KvH>;
    type WidePartials<const C: Config, P = Chip, KvH = KvHeads> = HbmTensor<
        f32,
        P,
        m![{ Symbol<WideColumns> }, { Symbol<KvH> }, { Symbol<Groups<C>> }, Head],
    >;
    type WideScales<const C: Config, P = Chip, KvH = KvHeads> = HbmTensor<
        f32,
        P,
        m![{ Symbol<WideColumns> }, { Symbol<KvH> }, { Symbol<Groups<C>> }, Lane],
    >;
    type MergeDm<E, P = Chip, KvH = KvHeads> =
        DmTensor<f32, P, ItemCluster<KvH>, m![Eight, Input / 2], E>;
    type Jobs<T, P = Chip> = DmTensor<i32, P, m![1 # 2], m![1 # 256], m![{ T }, 1 # 8]>;

    type SlotsDm<D, E> = DmTensor<D, Chips, m![Half], ColumnSlices<m![Block]>, E>;
    type SlotsVrf<D, E> = VrfTensor<D, Chips, m![Half], ColumnSlices<m![Block]>, E>;
    type SlotsInDm = SlotsDm<
        f8e4m3,
        m![{ Symbol<SlotCount> }, { Symbol<SlotRun> }, KeyValue, { Symbol<LocalKvHeads> }, Head],
    >;
    type SlotsDecoded = SlotsDm<
        bf16,
        m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, { Symbol<SlotRun> }, Head],
    >;
    type SlotsQueries<const C: Config> = DmTensor<
        bf16,
        Chips,
        m![Half],
        ColumnSlices<m![1 # 16]>,
        m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
    >;
    type SlotsRows<const C: Config> =
        m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }];
    type SlotsScores<const C: Config> = SlotsDm<f32, m![{ SlotsRows<C> }, { Symbol<SlotRun> }]>;
    type SlotsWeights<const C: Config> = SlotsDm<bf16, m![{ SlotsRows<C> }, { Symbol<SlotRun> }]>;
    type SlotsLocal<const C: Config> = SlotsDm<f32, m![{ SlotsRows<C> }, 1 # 8]>;
    type SlotsOperand<const C: Config> = SlotsVrf<f32, m![{ SlotsRows<C> }, 1 # 8]>;
    type SlotsPartial<const C: Config> = SlotsDm<f32, m![{ SlotsRows<C> }, Head]>;
    type SlotsRunning<const C: Config> = (SlotsLocal<C>, SlotsLocal<C>, SlotsPartial<C>);
    type SlotsLimits = DmTensor<
        i32,
        Chips,
        m![Half],
        ColumnSlices<m![1 # 16]>,
        m![{ Symbol<DecodeWaves> }, { Symbol<SlotCount> }, 1 # 8],
    >;
    type SlotsTables<'a, const C: Config> = (
        (
            &'a SlotsDm<i32, m![{ Symbol<SlotRun> }]>,
            &'a SlotsLimits,
            &'a SlotsDm<bf16, m![{ SlotsRows<C> }, Head]>,
        ),
        usize,
    );

    type Cluster = m![KvHeads / 4];
    type Slice<const C: Config> = m![KvHeads % 4, { Symbol<Groups<C>> } # 4, Row / 8];
    type ScalarVrf<const C: Config> = VrfTensor<f32, Chip, Cluster, Slice<C>, m![Row % 8, 1 # 8]>;
    type LocalDm<const C: Config> = DmTensor<f32, Chip, Cluster, Slice<C>, m![Row % 8, 1 # 8]>;
    type TileScores<const C: Config> = DmTensor<f32, Chip, Cluster, Slice<C>, m![Row % 8, Cache]>;
    type TilePartial<const C: Config> = DmTensor<f32, Chip, Cluster, Slice<C>, m![Row % 8, Head]>;
    type Carry<const C: Config, T> =
        DmTensor<f32, Chip, Cluster, Slice<C>, m![{ Symbol<T> }, Row % 8, Head]>;
    type Running<const C: Config, T> =
        DmTensor<f32, Chip, Cluster, Slice<C>, m![{ Symbol<T> }, Row % 8, 1 # 8]>;
    type QueryGroup<const C: Config, T> =
        DmTensor<bf16, Chip, Cluster, Slice<C>, m![{ Symbol<T> }, Row % 8, Head]>;
    type Probabilities<const C: Config, Keys, T> =
        DmTensor<bf16, Chip, Cluster, Slice<C>, m![{ Symbol<T> }, Row % 8, { Symbol<Keys> }]>;
    type PanelScores<const C: Config, Span, T> =
        DmTensor<f32, Chip, Cluster, Slice<C>, m![{ Symbol<T> }, Row % 8, { Symbol<Span> }, Cache]>;
    type Partials<const C: Config, Span, T> =
        DmTensor<f32, Chip, Cluster, Slice<C>, m![{ Symbol<T> }, { Symbol<Span> }, Row % 8, Head]>;
    type TileOf<T> = m![{ Symbol<T> } = 1 # ({ Symbol<T> })];
    type TileSlot<T> = m![{ Symbol<T> } = 1 #{!} ({ Symbol<T> })];
    type TileRows<T> = m![{ TileOf<T> }, Row % 8, Head];
    type TileRowSlot<T> = m![{ TileSlot<T> }, Row % 8, Head];
    type TileStat<T> = m![{ TileOf<T> }, Row % 8, 1 # 8];
    type TileStatSlot<T> = m![{ TileSlot<T> }, Row % 8, 1 # 8];
    type PanelOf<Span> = m![{ Symbol<Span> } = 1 # ({ Symbol<Span> })];
    type PanelSlot<Span> = m![{ Symbol<Span> } = 1 #{!} ({ Symbol<Span> })];
    type CachePanel = HbmTensor<bf16, Chip, m![Cache, KvHeads, Head]>;
    type Table<W> = HbmTensor<i32, Chip, m![{ Symbol<Chunks<W>> }, Cache / Block]>;
    type SlotTable<W> = HbmTensor<i32, Chip, m![{ Symbol<Chunks<W>> }, Cache]>;
    type Causal = HbmTensor<i8, Chip, m![Row, Cache]>;
    type ValueSlice = m![KvHeads % 4, Head / 16, Cache / 16];
    type StagedVal = DmTensor<bf16, Chip, Cluster, ValueSlice, m![Cache % 16, Head % 16]>;
    type KeyStage = m![KvHeads % 4, Cache / 8 % 8, Cache / 64, Cache / 2 % 4];
    type ValueStage = m![KvHeads % 4, Cache % 16 / 2, Cache / 16];
    type Switched = m![KvHeads % 4, Cache / 8 % 8, Cache / 64, Head / 32];
    type KeysTrf<const C: Config> = TrfTensor<
        bf16,
        Chip,
        Cluster,
        Slice<C>,
        m![Cache % 8],
        m![
            Head % 32 / 16,
            Cache / 8 % 8,
            Cache / 64,
            Head / 32,
            Head % 16
        ],
    >;
    type ValuesTrf<const C: Config> =
        TrfTensor<bf16, Chip, Cluster, Slice<C>, m![Head % 8], m![Head % 16 / 8, Head / 16, Cache]>;
    type SwitchPanel = Packets<
        m![Cache % 2, Head % 32 / 16, Cache / 2 % 4],
        m![Head % 16],
        m![Head % 16],
        m![Cache % 2, Head / 16],
        m![Head % 16],
    >;
    type TransposeTile = TeColumns<bf16, m![1], m![Head % 16], m![Cache % 16]>;
    type KeptFresh = (
        DmTensor<bf16, Chip, Cluster, Switched, m![Span1024, Cache % 8, Head % 32]>,
        DmTensor<bf16, Chip, Cluster, ValueSlice, m![Span1024, Head % 16, Cache % 16]>,
    );
    type DmSlices = m![KvHeads % 4, Cache / Block # 64];
    type Tokens = DmTensor<bf16, Chip, Cluster, DmSlices, m![Cache % Block, Head]>;
    type Distance = DmTensor<i32, Chip, Cluster, DmSlices, m![Cache % Block]>;
    type Ended = VrfTensor<i4, Chip, Cluster, DmSlices, m![Cache % Block, Head]>;
    type InDm<Keys> = DmTensor<
        bf16,
        Chip,
        Cluster,
        m![KvHeads % 4, { Symbol<Keys> } % 128 / Block # 64],
        m![{ Symbol<Keys> } / 128, Block, KeyValue, Head],
    >;
    type StagedKeys<Span> =
        DmTensor<bf16, Chip, Cluster, KeyStage, m![{ Symbol<Span> }, Cache % 2, Head]>;
    type PanelSum<const C: Config, S> = Reduce<
        { ReduceOp::Sum },
        DmTensor<f32, Chip, Cluster, Slice<C>, m![Row % 8, Head]>,
        Down<
            S,
            Packets<m![Row % 8, Head / 8, { Symbol<S> }], m![Head % 8]>,
            m![Row % 8, Head / 8],
            m![Head % 8],
        >,
    >;
    type HalfOf<E> =
        m![{ Symbol<Halves> } = 1 # ({ Symbol<Halves> }), { Symbol<TileGroup> }, Row % 8, { E }];
    type HalfSlot<E> =
        m![{ Symbol<Halves> } = 1 #{!} ({ Symbol<Halves> }), { Symbol<TileGroup> }, Row % 8, { E }];
    type ValDimsSlice = m![KvHeads % 4, Head % 32 / 16, Panels4, Cache / 16];
    type WinKeys = DmTensor<bf16, Chip, Cluster, KeyStage, m![Panels4, Cache % 2, Head]>;
    type SwitchedWinKeys =
        DmTensor<bf16, Chip, Cluster, Switched, m![Panels4, Cache % 8, Head % 32]>;
    type WinValsDims =
        DmTensor<bf16, Chip, Cluster, ValDimsSlice, m![Head / 32, Cache % 16, Head % 16]>;
    type TransposedValsDims =
        DmTensor<bf16, Chip, Cluster, ValDimsSlice, m![Head / 32, Head % 16, Cache % 16]>;
    type PeDimsTrf<const C: Config> = TrfTensor<
        bf16,
        Chip,
        Cluster,
        Slice<C>,
        m![Head % 8],
        m![
            Head % 16 / 8,
            Head % 32 / 16,
            Panels4,
            Cache / 16,
            Cache % 16
        ],
    >;
    type WinScores<const C: Config, Tiles> =
        DmTensor<f32, Chip, Cluster, Slice<C>, m![{ Symbol<Tiles> }, Row % 8, Panels4, Cache]>;
    type WinWeights<const C: Config, Tiles> =
        DmTensor<bf16, Chip, Cluster, Slice<C>, m![{ Symbol<Tiles> }, Row % 8, Panels4, Cache]>;
    type WinFlat<const C: Config, D, Tiles> =
        DmTensor<D, Chip, Cluster, Slice<C>, m![{ Symbol<Tiles> }, Row % 8, Keys512]>;
    type AccF32<const C: Config, Tiles> = DmTensor<
        f32,
        Chip,
        Cluster,
        Slice<C>,
        m![
            { Symbol<Tiles> },
            Row % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            Row % 2,
            Head % 8
        ],
    >;
    type StatVrf<const C: Config, Tiles> =
        VrfTensor<f32, Chip, Cluster, Slice<C>, m![{ Symbol<Tiles> }, Row % 8, 1 # 8]>;
    type DiagBias<const C: Config> = DmTensor<f32, Chip, Cluster, Slice<C>, m![Row % 8, Cache]>;
    type ChunkRuns = (
        (usize, usize),
        (usize, usize),
        (usize, usize),
        (usize, usize),
    );

    #[inline(always)]
    pub(super) fn land_early<
        D0: MaterializableScalar,
        Src0: M,
        Cl0: M,
        S0: M,
        E0: M,
        D1: MaterializableScalar,
        Src1: M,
        Cl1: M,
        S1: M,
        E1: M,
    >(
        device: &mut Device,
        (first, second): &mut Transfers<'_, D0, Src0, Cl0, S0, E0, D1, Src1, Cl1, S1, E1>,
    ) {
        if let Some((src, dst)) = first {
            contramap::<_, { Transport::Tdma }, (), _>(device, (src.clone(), dst.view_mut()));
        }
        if let Some((src, dst)) = second {
            contramap::<_, { Transport::Tdma }, (), _>(device, (src.clone(), dst.view_mut()));
        }
    }

    #[inline]
    pub(super) fn attend<const C: Config>(
        device: &mut Device,
        inputs: (
            &QRowsHbm<C>,
            (&LayerCache<'_>, &KvRowsHbm, &KvRowsHbm),
            &LayerWork<'_, C>,
            usize,
        ),
    ) -> QRowsHbm<C> {
        let mut attended = alloc::<QRowsHbm<C>>();
        let mut none: Transfers<
            '_,
            f32,
            m![1],
            m![1],
            m![1],
            m![1],
            f32,
            m![1],
            m![1],
            m![1],
            m![1],
        > = (None, None);
        attend_early::<C, false, _, _, _, _, _, _, _, _, _, _>(
            device,
            inputs,
            &mut none,
            &mut attended,
        );
        attended
    }

    #[inline]
    pub(super) fn attend_early<
        const C: Config,
        const EARLY: bool,
        D0: MaterializableScalar,
        Src0: M,
        Cl0: M,
        S0: M,
        E0: M,
        D1: MaterializableScalar,
        Src1: M,
        Cl1: M,
        S1: M,
        E1: M,
    >(
        device: &mut Device,
        (query, (cache, key, value), work, layer): (
            &QRowsHbm<C>,
            (&LayerCache<'_>, &KvRowsHbm, &KvRowsHbm),
            &LayerWork<'_, C>,
            usize,
        ),
        early: &mut Transfers<'_, D0, Src0, Cl0, S0, E0, D1, Src1, Cl1, S1, E1>,
        attended: &mut QRowsHbm<C>,
    ) {
        const {
            assert!(KvHeads::SIZE == 8);
            assert!(Groups::<C>::SIZE <= 4);
            assert!(Reach::SIZE >= TilePair::SIZE * Row::SIZE);
        }
        let pool = Layer {
            blocks: &*cache.blocks,
            entry: layer * cache.stride,
        };

        // # Packed decode items
        {
            let items = &work.work.items.packed;
            let shape = work.shape.packed;
            let guests = 1 - work.shape.wide.waves.min(1);
            let history = |device: &mut Device, wave: usize| -> PackedInDm {
                let indices = table_row(&items.tables.entries, wave);
                let lengths = table_row(&items.tables.lengths, wave);
                let in_dm: PackedDm<bf16, m![Round, Block % 4, KeyValue, KvHeads % 4, Head]> =
                    embedding(
                        &mut *device,
                        GatherPrefix {
                            read: GatherRead {
                                pool,
                                indices: &*indices,
                                output: PhantomData,
                            },
                            lengths: &*lengths,
                            offset: 0,
                            sparse: PhantomData::<m![Round]>,
                        },
                    );
                view::relabel(in_dm)
            };
            let stage =
                |device: &mut Device, ((queries, limits), pair): (&mut PackedLanes<C>, usize)| {
                    let rows = table_pair(&items.tables.queries, pair);
                    flat_map::<
                        DmTensor<_, _, _, _, _>,
                        Keyed<m![{ Symbol<Reach> }], m![KvHeads, { Symbol<Groups<C>> }, Head]>,
                        _,
                    >(
                        device,
                        (
                            query,
                            &*rows,
                            view::tile::<
                                m![PackedWaves % 4 / 2],
                                1,
                                m![1 #{!} 2, PackedWaves % 2, Pack, { Symbol<Groups<C>> }, Head],
                                _,
                            >(queries.view_mut(), pair % 2),
                        ),
                    );
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            table_pair(&items.limits, pair).view(),
                            view::tile::<
                                m![PackedWaves % 4 / 2],
                                1,
                                m![1 #{!} 2, PackedWaves % 2, Pack, 1 # 8],
                                _,
                            >(limits.view_mut(), pair % 2),
                        ),
                    );
                };
            let store = |device: &mut Device,
                         pair: usize,
                         rounded: &PackedRounded<C>,
                         dst: HbmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![{ Symbol<Reach> }, KvHeads, { Symbol<Groups<C>> }, Head],
            >| {
                let leads: DmTensorView<
                    '_,
                    bf16,
                    Chip,
                    ItemCluster,
                    m![PackedCol, 1 # 4],
                    m![PackedWaves % 2, Pack, KvHeads % 4, { Symbol<Groups<C>> }, Head],
                > = view::relabel(rounded.view());
                let outputs = table_pair(&items.tables.outputs, pair);
                flat_map::<
                    HbmTensor<_, _, _>,
                    Keyed<m![{ Symbol<Reach> }], m![KvHeads, { Symbol<Groups<C>> }, Head]>,
                    _,
                >(device, (dst, &*outputs, leads));
            };
            let store_last = |device: &mut Device,
                              wave: usize,
                              rounded: &PackedRounded<C>,
                              dst: HbmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![{ Symbol<Reach> }, KvHeads, { Symbol<Groups<C>> }, Head],
            >| {
                let leads: DmTensorView<
                    '_,
                    bf16,
                    Chip,
                    ItemCluster,
                    m![PackedCol, 1 # 4],
                    m![PackedWaves % 2, Pack, KvHeads % 4, { Symbol<Groups<C>> }, Head],
                > = view::relabel(rounded.view());
                let lead = view::tile::<
                    m![PackedWaves % 2],
                    1,
                    m![1 # 2, Pack, KvHeads % 4, { Symbol<Groups<C>> }, Head],
                    _,
                >(leads, wave % 2);
                let outputs = table_row(&items.tables.outputs, wave);
                flat_map::<
                    HbmTensor<_, _, _>,
                    Keyed<m![{ Symbol<Reach> }], m![KvHeads, { Symbol<Groups<C>> }, Head]>,
                    _,
                >(device, (dst, &*outputs, lead));
            };
            let (any, rest) = (shape.waves.min(1), shape.waves.max(1) - 1);
            for _ in 0..any {
                let mut rounded = alloc::<PackedRounded<C>>();
                let mut lanes = (alloc::<PackedQueries<C>>(), alloc::<PackedLimits>());
                let keys = contramap::<PackedKeys, { Transport::Tdma }, (), _>(device, &items.keys);
                stage(device, (&mut lanes, 0));
                let mut in_dm = history(device, 0);
                let chain =
                    |device: &mut Device,
                     (queries, limits): &PackedLanes<C>,
                     in_dm: &PackedInDm,
                     (wave, rounded): (usize, &mut PackedRounded<C>)| {
                        let heads: PackedDm<bf16, m![{ PackedRows<C> }, Head]> = spread::<
                            Chip,
                            KvHeads,
                            m![Pack, { Symbol<Groups<C>> }, Head / 16],
                            m![Pack, { Symbol<Groups<C>> }, Head / 16, KvHeads % 4],
                            _,
                            _,
                            PackedWaves,
                            _,
                            _,
                        >(
                            device,
                            (queries, wave),
                            SwitchConfig::CustomBroadcast { ring_size: 4 },
                        );
                        let limit: PackedVrf<i32, m![Pack, 1 # 8]> = contramap::<
                            VrfTensor<_, _, _, _, _>,
                            { Transport::Direct(Tu::Sub) },
                            (),
                            _,
                        >(
                            device,
                            view::tile::<m![PackedWaves % 4], 1, m![1 # 4, Pack, 1 # 8], _>(
                                limits.view(),
                                wave % 4,
                            ),
                        );
                        attend_wave::<
                            Chip,
                            KvHeads,
                            m![Pack, { Symbol<Groups<C>> }],
                            _,
                            Slot,
                            _,
                            _,
                            _,
                            PackedWaves,
                            _,
                        >(
                            device,
                            (&limit, &keys),
                            (shape.units, shape.depth),
                            (wave, rounded),
                            |device| {
                                prepare_bf16::<
                                    Chip,
                                    KvHeads,
                                    m![Pack, { Symbol<Groups<C>> }],
                                    _,
                                    Slot,
                                    _,
                                >(device, &heads, in_dm, shape.units)
                            },
                        );
                    };
                for pair in 0..rest / 2 {
                    let next = history(device, 2 * pair + 1);
                    chain(device, &lanes, &in_dm, (2 * pair, &mut rounded));
                    stage(device, (&mut lanes, pair + 1));
                    in_dm = history(device, 2 * pair + 2);
                    chain(device, &lanes, &next, (2 * pair + 1, &mut rounded));
                    store(device, pair, &rounded, attended.view_mut());
                }
                for _ in 0..rest % 2 {
                    let other = history(device, rest);
                    chain(device, &lanes, &in_dm, (rest - 1, &mut rounded));
                    if const { EARLY } {
                        for _ in 0..guests {
                            land_early(device, early);
                        }
                    }
                    chain(device, &lanes, &other, (rest, &mut rounded));
                    store(device, rest / 2, &rounded, attended.view_mut());
                }
                for _ in 0..1 - rest % 2 {
                    if const { EARLY } {
                        for _ in 0..guests {
                            land_early(device, early);
                        }
                    }
                    chain(device, &lanes, &in_dm, (rest, &mut rounded));
                    store_last(device, rest, &rounded, attended.view_mut());
                }
            }
        }

        // # Wide decode items and merge
        {
            let items = &work.work.items.wide;
            let shape = work.shape.wide;
            let history = |device: &mut Device, wave: usize| -> WideInDm {
                let indices = table_row(&items.tables.entries, wave);
                let lengths = table_row(&items.tables.lengths, wave);
                embedding(
                    &mut *device,
                    GatherPrefix {
                        read: GatherRead {
                            pool,
                            indices: &*indices,
                            output: PhantomData,
                        },
                        lengths: &*lengths,
                        offset: 0,
                        sparse: PhantomData::<m![WideTime64]>,
                    },
                )
            };
            let stage = |device: &mut Device, (queries, pair): (&mut WideQueries<C>, usize)| {
                let rows = table_pair(&items.tables.queries, pair);
                flat_map::<
                    DmTensor<_, _, _, _, _>,
                    Keyed<m![{ Symbol<Reach> }], m![KvHeads, { Symbol<Groups<C>> }, Head]>,
                    _,
                >(
                    device,
                    (
                        query,
                        &*rows,
                        view::tile::<
                            m![{ Symbol<Waves<C>> } % 4 / 2],
                            1,
                            m![1 #{!} 2, { Symbol<Waves<C>> } % 2, Head],
                            _,
                        >(queries.view_mut(), pair % 2),
                    ),
                );
            };
            let store = |device: &mut Device,
                         pair: usize,
                         rounded: &WideRounded<C>,
                         dst: HbmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![{ Symbol<Reach> }, KvHeads, { Symbol<Groups<C>> }, Head],
            >| {
                let leads: DmTensorView<
                    '_,
                    bf16,
                    Chip,
                    ItemCluster,
                    ColumnSlices<m![1 # 16]>,
                    m![{ Symbol<Waves<C>> } % 2, KvHeads % 4, { Symbol<Groups<C>> }, Head],
                > = view::relabel(rounded.view());
                let outputs = table_pair(&items.tables.outputs, pair);
                flat_map::<
                    HbmTensor<_, _, _>,
                    Keyed<m![{ Symbol<Reach> }], m![KvHeads, { Symbol<Groups<C>> }, Head]>,
                    _,
                >(device, (dst, &*outputs, leads));
            };
            let keep =
                |device: &mut Device,
                 wave: usize,
                 (output, mass, top): WideKept<C>,
                 (partials, scales): &mut (WidePartials<C>, WideScales<C>)| {
                    for _ in 0..shape.merges.min(1) {
                        let lse: WideLocal<C> = zip_with(
                            device,
                            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, top| {
                                x.plain().first().ln().add(top).pad()
                            }),
                            (mass.view(), &top),
                        );
                        let (output, lse): (
                            DmTensorView<
                                '_,
                                f32,
                                Chip,
                                ItemCluster,
                                ColumnSlices<m![1 # 16]>,
                                m![KvHeads % 4, { Symbol<Groups<C>> }, Head],
                            >,
                            DmTensorView<
                                '_,
                                f32,
                                Chip,
                                ItemCluster,
                                ColumnSlices<m![1 # 16]>,
                                m![KvHeads % 4, { Symbol<Groups<C>> }, Lane],
                            >,
                        ) = (
                            view::relabel(output.view()),
                            view::relabel(view::flatten(lse.view())),
                        );
                        let (to, by) = (
                            table_row(&items.tables.partials, wave),
                            table_row(&items.tables.scales, wave),
                        );
                        flat_map::<
                            HbmTensor<_, _, _>,
                            Keyed<
                                m![{ Symbol<WideColumns> }],
                                m![KvHeads, { Symbol<Groups<C>> }, Head],
                            >,
                            _,
                        >(device, (partials.view_mut(), &*to, output));
                        flat_map::<
                            HbmTensor<_, _, _>,
                            Keyed<
                                m![{ Symbol<WideColumns> }],
                                m![KvHeads, { Symbol<Groups<C>> }, Lane],
                            >,
                            _,
                        >(device, (scales.view_mut(), &*by, lse));
                    }
                };
            let (any, rest) = (shape.waves.min(1), shape.waves.max(1) - 1);
            for _ in 0..any {
                let mut kept = (alloc::<WidePartials<C>>(), alloc::<WideScales<C>>());
                let mut rounded = alloc::<WideRounded<C>>();
                let mut queries = alloc::<WideQueries<C>>();
                let keys = contramap::<WideKeys, { Transport::Tdma }, (), _>(device, &items.keys);
                let limits =
                    contramap::<WideLimits<C>, { Transport::Tdma }, (), _>(device, &items.limits);
                stage(device, (&mut queries, 0));
                let mut in_dm = history(device, 0);
                let chain = |device: &mut Device,
                             queries: &WideQueries<C>,
                             in_dm: &WideInDm,
                             (wave, rounded): (usize, &mut WideRounded<C>)|
                 -> WideKept<C> {
                    let heads: WideDm<bf16, m![{ WideRows<C> }, Head]> = spread::<
                        Chip,
                        KvHeads,
                        m![Head / 16],
                        m![Head / 16, KvHeads % 4, { Symbol<Groups<C>> }],
                        _,
                        _,
                        Waves<C>,
                        _,
                        _,
                    >(
                        device,
                        (queries, wave),
                        SwitchConfig::CustomBroadcast { ring_size: 16 },
                    );
                    let limit: WideLimit = contramap::<
                        DmTensor<_, _, _, _, _>,
                        { Transport::Switch(Tu::Main) },
                        (),
                        _,
                    >(
                        device,
                        (
                            view::tile::<
                                m![{ Symbol<Waves<C>> }],
                                1,
                                m![{ Symbol<Waves<C>> } = 1 # ({ Symbol<Waves<C>> }), 1 # 8],
                                _,
                            >(limits.view(), wave),
                            SwitchConfig::CustomBroadcast { ring_size: 16 },
                        ),
                    );
                    let limit: WideVrf<i32, m![1 # 8]> = contramap::<
                        VrfTensor<_, _, _, _, _>,
                        { Transport::Direct(Tu::Sub) },
                        (),
                        _,
                    >(device, limit.view());
                    attend_wave::<
                        Chip,
                        KvHeads,
                        m![{ Symbol<Groups<C>> }],
                        _,
                        WideTime64,
                        _,
                        _,
                        _,
                        Waves<C>,
                        _,
                    >(
                        device,
                        (&limit, &keys),
                        (shape.units, shape.depth),
                        (wave, rounded),
                        |device| {
                            prepare_bf16::<Chip, KvHeads, m![{ Symbol<Groups<C>> }], _, WideTime64, _>(
                                device,
                                &heads,
                                in_dm,
                                shape.units,
                            )
                        },
                    )
                };
                for pair in 0..rest / 2 {
                    let next = history(device, 2 * pair + 1);
                    let first = chain(device, &queries, &in_dm, (2 * pair, &mut rounded));
                    stage(device, (&mut queries, pair + 1));
                    keep(device, 2 * pair, first, &mut kept);
                    in_dm = history(device, 2 * pair + 2);
                    let second = chain(device, &queries, &next, (2 * pair + 1, &mut rounded));
                    store(device, pair, &rounded, attended.view_mut());
                    keep(device, 2 * pair + 1, second, &mut kept);
                }
                for _ in 0..rest % 2 {
                    let other = history(device, rest);
                    let first = chain(device, &queries, &in_dm, (rest - 1, &mut rounded));
                    keep(device, rest - 1, first, &mut kept);
                    if const { EARLY } {
                        land_early(device, early);
                    }
                    let second = chain(device, &queries, &other, (rest, &mut rounded));
                    store(device, rest / 2, &rounded, attended.view_mut());
                    keep(device, rest, second, &mut kept);
                }
                for _ in 0..1 - rest % 2 {
                    if const { EARLY } {
                        land_early(device, early);
                    }
                    let only = chain(device, &queries, &in_dm, (rest, &mut rounded));
                    store(device, rest / 2, &rounded, attended.view_mut());
                    keep(device, rest, only, &mut kept);
                }
                for tile in 0..shape.merges {
                    let jobs = &items.jobs;
                    merge_tile::<C, Chip, KvHeads, Reach, _>(
                        device,
                        (&jobs.firsts, &jobs.counts, &jobs.rows, &jobs.inputs),
                        (&kept.0, &kept.1),
                        tile,
                        attended.view_mut(),
                    );
                }
            }
        }

        // # Prompt chunks
        {
            let idle = (Reach::SIZE - work.items.rows()) / Reach::SIZE;
            let chunks = &work.work.chunks;
            let chunk_slots =
                view::alias::<m![{ Symbol<Chunks<Windows<C>>> }, Cache], _, _, _>(&chunks.slots);
            let chunk_causal = view::alias::<m![Row, Cache], _, _, _>(&chunks.causal);
            for sequence in 0..work.chunks {
                let h = view::alias_tile::<m![{ Symbol<Sequences> }], 1, m![1], m![1], _, _, _>(
                    &chunks.h, sequence,
                );
                let start_val =
                    view::alias_tile::<m![{ Symbol<Sequences> }], 1, m![1], m![1], _, _, _>(
                        &chunks.start,
                        sequence,
                    )
                    .extent::<m![{ Symbol<Reach> }]>();
                type Entries<const C: Config> = m![{ Symbol<Chunks<Windows<C>>> }, Cache / Block];
                let table = view::alias_tile::<
                    m![{ Symbol<Sequences> }],
                    1,
                    Entries<C>,
                    Entries<C>,
                    _,
                    _,
                    _,
                >(&chunks.tables, sequence);
                let lanes = view::alias_tile::<
                    m![{ Symbol<Sequences> }],
                    1,
                    m![Cache],
                    m![Cache],
                    _,
                    _,
                    _,
                >(&chunks.lanes, sequence);

                const { assert!(field_words(&chunk_shape::<Windows<C>>()) == 1) };
                let row = sequence * chunk_row::<Windows<C>>();
                let shape_word = work_word::<Windows<C>, m![{ Symbol<ShapeBound<Windows<C>>> }], _>(
                    &chunks.work,
                    row,
                );
                let b0 = work_word::<Windows<C>, m![{ Symbol<BeginsBound<Windows<C>, 0>> }], _>(
                    &chunks.work,
                    row + 1,
                );
                let b1 = match const { field_words(&chunk_begins::<Windows<C>>()) } {
                    1 => b0,
                    _ => work_word::<Windows<C>, m![{ Symbol<BeginsBound<Windows<C>, 1>> }], _>(
                        &chunks.work,
                        row + 2,
                    ),
                };
                let begins = [b0, b1];
                let pair_count =
                    unpack(shape_word, const { field(&chunk_shape::<Windows<C>>(), 0) });
                let group_count =
                    unpack(shape_word, const { field(&chunk_shape::<Windows<C>>(), 1) });
                let single_count =
                    unpack(shape_word, const { field(&chunk_shape::<Windows<C>>(), 2) });
                let double_run = (
                    unpack(shape_word, const { field(&chunk_shape::<Windows<C>>(), 3) }),
                    0,
                );
                let wide_f = const { field(&chunk_begins::<Windows<C>>(), 0) };
                let wide_run = (
                    unpack(shape_word, const { field(&chunk_shape::<Windows<C>>(), 4) }),
                    unpack(begins[wide_f.0], wide_f),
                );
                let early_run = (
                    unpack(shape_word, const { field(&chunk_shape::<Windows<C>>(), 5) }),
                    0,
                );
                let rest_f = const { field(&chunk_begins::<Windows<C>>(), 1) };
                let rest_run = (
                    unpack(shape_word, const { field(&chunk_shape::<Windows<C>>(), 6) }),
                    unpack(begins[rest_f.0], rest_f),
                );
                let half_f = const { field(&chunk_begins::<Windows<C>>(), 2) };
                let half_run = (
                    unpack(shape_word, const { field(&chunk_shape::<Windows<C>>(), 7) }),
                    unpack(begins[half_f.0], half_f),
                );
                let single_f = const { field(&chunk_begins::<Windows<C>>(), 3) };
                let single_run = (
                    unpack(shape_word, const { field(&chunk_shape::<Windows<C>>(), 8) }),
                    unpack(begins[single_f.0], single_f),
                );
                let partial_f = const { field(&chunk_begins::<Windows<C>>(), 4) };
                let partial_run = (
                    unpack(shape_word, const { field(&chunk_shape::<Windows<C>>(), 9) }),
                    unpack(begins[partial_f.0], partial_f),
                );
                let rec_base = row + 1 + const { field_words(&chunk_begins::<Windows<C>>()) };

                let mut last_key = alloc::<CachePanel>();
                let mut last_value = alloc::<CachePanel>();
                for _ in 0..partial_run.0 {
                    let p = partial_run.1;
                    let entries = view::alias_tile::<
                        m![{ Symbol<Chunks<Windows<C>>> }],
                        1,
                        m![Cache / Block],
                        m![Cache / Block],
                        _,
                        _,
                        _,
                    >(&*table, p);
                    let packed: DmTensor<bf16, Chip, Cluster, DmSlices, m![Block, KeyValue, Head]> =
                        embedding(
                            &mut *device,
                            GatherPrefix {
                                read: GatherRead {
                                    pool,
                                    indices: &*entries,
                                    output: PhantomData,
                                },
                                lengths: &*h,
                                offset: (p * 128) as i32,
                                sparse: PhantomData::<m![Cache]>,
                            },
                        );
                    let rows = view::relabel::<
                        DmTensorView<_, Chip, Cluster, DmSlices, m![Cache % Block, KeyValue, Head]>,
                        _,
                    >(packed.view());
                    let mut p_key = alloc::<Tokens>();
                    let mut p_val = alloc::<Tokens>();
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            view::tile::<
                                m![KeyValue],
                                1,
                                m![Cache % Block, KeyValue = 1 # 2, Head],
                                _,
                            >(rows.clone(), 0),
                            p_key.view_mut(),
                        ),
                    );
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            view::tile::<
                                m![KeyValue],
                                1,
                                m![Cache % Block, KeyValue = 1 # 2, Head],
                                _,
                            >(rows, 1),
                            p_val.view_mut(),
                        ),
                    );
                    let len_dm = contramap::<
                        DmTensor<i32, Chip, Cluster, DmSlices, m![Cache % Block]>,
                        { Transport::Tdma },
                        (),
                        _,
                    >(device, &*lanes);
                    let len_vrf: VrfTensor<i32, Chip, Cluster, DmSlices, m![Cache % Block]> =
                        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device,
                            len_dm.view(),
                        );
                    let slot_dm = contramap::<
                        DmTensor<i32, Chip, Cluster, DmSlices, m![Cache % Block]>,
                        { Transport::Tdma },
                        (),
                        _,
                    >(
                        device,
                        view::tile::<
                            m![{ Symbol<Chunks<Windows<C>>> }],
                            1,
                            m![{ Symbol<Chunks<Windows<C>>> } = 1 # ({ Symbol<Chunks<Windows<C>>> }), Cache],
                            _,
                        >(chunk_slots.view(), p),
                    );
                    let dist: Distance = zip_with(
                        device,
                        ZipWith::<DmTensor<i32, _, _, _, _>>::words(|x, len| x.sub_sat(len)),
                        (slot_dm.view(), &len_vrf),
                    );
                    let ended = end_mask(device, &dist);
                    last_key = zero_tokens(device, &p_key, &ended);
                    last_value = zero_tokens(device, &p_val, &ended);
                }

                for r in 0..pair_count {
                    let rec = work_word::<Windows<C>, Broadcast<{ field_largest(&RECORD, 0) }>, _>(
                        &chunks.work,
                        rec_base + r,
                    );
                    let first = unpack(rec, const { field(&RECORD, 0) });
                    let guest = unpack(rec, const { field(&RECORD, 4) });
                    let cut_bits = const { field(&RECORD, 5) };
                    let cut_last = (rec / (cut_bits.1 << (TilePair::SIZE - 1))) % 2;
                    let last_row = unpack(rec, const { field(&RECORD, 6) });
                    let row0 = start_val + first * 128;

                    let queries = contramap::<QueryGroup<C, TilePair>, { Transport::Tdma }, (), _>(
                        device,
                        view::relabel::<
                            HbmTensorView<
                                _,
                                Chip,
                                m![
                                    { Symbol<TilePair> } # ({ Symbol<Reach> } / Row),
                                    Row,
                                    KvHeads,
                                    { Symbol<Groups<C>> },
                                    Head
                                ],
                            >,
                            _,
                        >(view::tile::<
                            m![{ Symbol<Reach> }],
                            1024,
                            m![{ Symbol<Reach> } = 1024 # ({ Symbol<Reach> }), KvHeads, { Symbol<Groups<C>> }, Head],
                            _,
                        >(query.view(), row0)),
                    );
                    let diag_dm: DiagBias<C> = {
                        let diag_i8 = diagonal::<C>(device, &chunk_causal);
                        let visible: VrfTensor<i4, Chip, Cluster, Slice<C>, m![Row % 8, Cache]> =
                            map(
                                device,
                                Map::<VrfTensor<i4, _, _, _, _>>::tags([
                                    Cmp::Equal(0i32),
                                    Cmp::False,
                                    Cmp::False,
                                    Cmp::False,
                                ]),
                                diag_i8.view(),
                            );
                        let mut zeros = alloc::<DiagBias<C>>();
                        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device,
                            (Fill::<0>, zeros.view_mut()),
                        );
                        let bias = zip_with(
                            device,
                            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, visible| {
                                x.tagged(visible)
                                    .fp(|x| x.add(tag::imm(CLEARED, f32::NEG_INFINITY)))
                            }),
                            (zeros.view(), &visible),
                        );
                        drop(visible);
                        bias
                    };
                    let keys0_dm = window_keys(device, key, row0);
                    let keys0 = switch_keys(device, keys0_dm);
                    let scores0 = {
                        let diag_vrf: VrfTensor<f32, Chip, Cluster, Slice<C>, m![Row % 8, Cache]> =
                            contramap::<
                                VrfTensor<_, _, _, _, _>,
                                { Transport::Direct(Tu::Sub) },
                                (),
                                _,
                            >(device, diag_dm.view());
                        let mut scores = alloc::<WinScores<C, TilePair>>();
                        let q_t = |t: usize| {
                            view::tile::<
                                m![{ Symbol<TilePair> }],
                                1,
                                m![{ TileOf<TilePair> }, Row % 8, Head],
                                _,
                            >(queries.view(), t)
                        };
                        let k0 = take_key::<C>(device, &keys0, 0);
                        let k1 = take_key::<C>(device, &keys0, 1);
                        score_one(device, q_t(0), &k0, Some(&diag_vrf), &mut scores, (0, 0));
                        score_tail::<C, TilePair, Tail7, 7>(
                            device,
                            &queries,
                            &k0,
                            &mut scores,
                            (1, 1, 0),
                        );
                        drop(k0);
                        let k2 = take_key::<C>(device, &keys0, 2);
                        bar_score(device, &diag_dm, &mut scores, 0, 1);
                        score_one(device, q_t(1), &k1, Some(&diag_vrf), &mut scores, (1, 1));
                        score_tail::<C, TilePair, Tail6, 6>(
                            device,
                            &queries,
                            &k1,
                            &mut scores,
                            (2, 2, 1),
                        );
                        drop(k1);
                        let k3 = take_key::<C>(device, &keys0, 3);
                        bar_score(device, &diag_dm, &mut scores, 0, 2);
                        bar_score(device, &diag_dm, &mut scores, 1, 2);
                        score_one(device, q_t(2), &k2, Some(&diag_vrf), &mut scores, (2, 2));
                        score_tail::<C, TilePair, Tail5, 5>(
                            device,
                            &queries,
                            &k2,
                            &mut scores,
                            (3, 3, 2),
                        );
                        drop(k2);
                        bar_score(device, &diag_dm, &mut scores, 0, 3);
                        bar_score(device, &diag_dm, &mut scores, 1, 3);
                        bar_score(device, &diag_dm, &mut scores, 2, 3);
                        score_one(device, q_t(3), &k3, Some(&diag_vrf), &mut scores, (3, 3));
                        score_tail::<C, TilePair, TileGroup, 4>(
                            device,
                            &queries,
                            &k3,
                            &mut scores,
                            (4, 4, 3),
                        );
                        drop(k3);
                        drop(diag_vrf);
                        scores
                    };
                    drop(keys0);
                    let val0_dm = window_values(device, value, row0);
                    let (w0, m0, l0) = {
                        let flat: WinFlat<C, f32, TilePair> = view::relabel(scores0);
                        let m: Running<C, TilePair> = reduce(
                            device,
                            Reduce::<
                                { ReduceOp::Max },
                                Running<C, TilePair>,
                                Along<
                                    Keys512,
                                    Packets<
                                        m![{ Symbol<TilePair> }, Row % 8, Keys512 / 8],
                                        m![Keys512 % 8],
                                    >,
                                    m![{ Symbol<TilePair> }, Row % 8],
                                >,
                            >::on(|x| x.fours(), |m| m.pad()),
                            flat.view(),
                        );
                        let (w, l) = softmax_flat::<C, TilePair, _>(device, flat, m.view());
                        (w, m, l)
                    };
                    let val0_t = transpose_win(device, val0_dm);
                    let mut keys1_dm = window_keys(device, key, row0 + 512);
                    let ended = (&*chunk_causal, last_row);
                    for _ in 0..cut_last {
                        let window = cut_four(device, (key, row0 + 512), ended);
                        contramap::<_, { Transport::Tdma }, (), _>(
                            device,
                            (window.view(), keys1_dm.view_mut()),
                        );
                    }
                    let pv0 = weigh_four::<C, TilePair>(device, &w0, &val0_t);
                    drop(w0);
                    drop(val0_t);
                    let lse0: Running<C, TilePair> = {
                        let m_vrf: StatVrf<C, TilePair> =
                            contramap::<
                                VrfTensor<_, _, _, _, _>,
                                { Transport::Direct(Tu::Sub) },
                                (),
                                _,
                            >(device, m0.view());
                        zip_with(
                            device,
                            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, m_vrf| {
                                x.plain().first().ln().add(m_vrf).pad()
                            }),
                            (l0.view(), &m_vrf),
                        )
                    };
                    drop(m0);

                    let keys1 = switch_keys(device, keys1_dm);
                    let scores1 = {
                        let diag_vrf: VrfTensor<f32, Chip, Cluster, Slice<C>, m![Row % 8, Cache]> =
                            contramap::<
                                VrfTensor<_, _, _, _, _>,
                                { Transport::Direct(Tu::Sub) },
                                (),
                                _,
                            >(device, diag_dm.view());
                        let mut scores = alloc::<WinScores<C, TileGroup>>();
                        let q_t = |t: usize| {
                            view::tile::<
                                m![{ Symbol<TilePair> }],
                                1,
                                m![{ TileOf<TilePair> }, Row % 8, Head],
                                _,
                            >(queries.view(), 4 + t)
                        };
                        let k0 = take_key::<C>(device, &keys1, 0);
                        let k1 = take_key::<C>(device, &keys1, 1);
                        score_one(device, q_t(0), &k0, Some(&diag_vrf), &mut scores, (0, 0));
                        score_tail::<C, TileGroup, Tail3, 3>(
                            device,
                            &queries,
                            &k0,
                            &mut scores,
                            (5, 1, 0),
                        );
                        drop(k0);
                        let k2 = take_key::<C>(device, &keys1, 2);
                        bar_score(device, &diag_dm, &mut scores, 0, 1);
                        score_one(device, q_t(1), &k1, Some(&diag_vrf), &mut scores, (1, 1));
                        score_tail::<C, TileGroup, Tail2, 2>(
                            device,
                            &queries,
                            &k1,
                            &mut scores,
                            (6, 2, 1),
                        );
                        drop(k1);
                        let k3 = take_key::<C>(device, &keys1, 3);
                        bar_score(device, &diag_dm, &mut scores, 0, 2);
                        bar_score(device, &diag_dm, &mut scores, 1, 2);
                        score_one(device, q_t(2), &k2, Some(&diag_vrf), &mut scores, (2, 2));
                        score_one(device, q_t(3), &k2, None, &mut scores, (3, 2));
                        drop(k2);
                        bar_score(device, &diag_dm, &mut scores, 0, 3);
                        bar_score(device, &diag_dm, &mut scores, 1, 3);
                        bar_score(device, &diag_dm, &mut scores, 2, 3);
                        score_one(device, q_t(3), &k3, Some(&diag_vrf), &mut scores, (3, 3));
                        drop(k3);
                        drop(diag_vrf);
                        scores
                    };
                    drop(keys1);
                    drop(diag_dm);
                    let mut val1_dm = window_values(device, value, row0 + 512);
                    for _ in 0..cut_last {
                        let window = cut_four(device, (value, row0 + 512), ended);
                        contramap::<_, { Transport::Tdma }, (), _>(
                            device,
                            (window.view(), val1_dm.view_mut()),
                        );
                    }
                    fn stat_half<'a, const C: Config>(
                        stat: &'a Running<C, TilePair>,
                        h: usize,
                    ) -> DmTensorView<'a, f32, Chip, Cluster, Slice<C>, HalfOf<m![1 # 8]>>
                    {
                        view::tile::<m![{ Symbol<Halves> }], 1, HalfOf<m![1 # 8]>, _>(
                            view::relabel::<
                                DmTensorView<
                                    _,
                                    Chip,
                                    Cluster,
                                    Slice<C>,
                                    m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Row % 8, 1 # 8],
                                >,
                                _,
                            >(stat.view()),
                            h,
                        )
                    }
                    fn stat_mut<'a, const C: Config>(
                        stat: &'a mut Running<C, TilePair>,
                        h: usize,
                    ) -> DmTensorViewMut<'a, f32, Chip, Cluster, Slice<C>, HalfSlot<m![1 # 8]>>
                    {
                        view::tile::<m![{ Symbol<Halves> }], 1, HalfSlot<m![1 # 8]>, _>(
                            view::relabel::<
                                DmTensorViewMut<
                                    _,
                                    Chip,
                                    Cluster,
                                    Slice<C>,
                                    m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Row % 8, 1 # 8],
                                >,
                                _,
                            >(stat.view_mut()),
                            h,
                        )
                    }
                    fn carry_mut<'a, const C: Config>(
                        carry: &'a mut Carry<C, TilePair>,
                        h: usize,
                    ) -> DmTensorViewMut<'a, f32, Chip, Cluster, Slice<C>, HalfSlot<m![Head]>>
                    {
                        view::tile::<m![{ Symbol<Halves> }], 1, HalfSlot<m![Head]>, _>(
                            view::relabel::<
                                DmTensorViewMut<
                                    _,
                                    Chip,
                                    Cluster,
                                    Slice<C>,
                                    m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Row % 8, Head],
                                >,
                                _,
                            >(carry.view_mut()),
                            h,
                        )
                    }
                    fn pv_half<'a, const C: Config>(
                        pv: &'a AccF32<C, TilePair>,
                        h: usize,
                    ) -> DmTensorView<
                        'a,
                        f32,
                        Chip,
                        Cluster,
                        Slice<C>,
                        m![
                            { Symbol<Halves> } = 1 # ({ Symbol<Halves> }),
                            { Symbol<TileGroup> },
                            Row % 8 / 2,
                            Head / 32,
                            Head % 32 / 8,
                            Row % 2,
                            Head % 8
                        ],
                    > {
                        view::tile::<
                            m![{ Symbol<Halves> }],
                            1,
                            m![
                                { Symbol<Halves> } = 1 # ({ Symbol<Halves> }),
                                { Symbol<TileGroup> },
                                Row % 8 / 2,
                                Head / 32,
                                Head % 32 / 8,
                                Row % 2,
                                Head % 8
                            ],
                            _,
                        >(
                            view::relabel::<
                                DmTensorView<
                                    _,
                                    Chip,
                                    Cluster,
                                    Slice<C>,
                                    m![
                                        { Symbol<Halves> },
                                        { Symbol<TileGroup> },
                                        Row % 8 / 2,
                                        Head / 32,
                                        Head % 32 / 8,
                                        Row % 2,
                                        Head % 8
                                    ],
                                >,
                                _,
                            >(pv.view()),
                            h,
                        )
                    }
                    let lse0_h1 = stat_half(&lse0, 1);
                    let flat1: WinFlat<C, f32, TileGroup> = view::relabel(scores1);
                    let (w1, dl1) = softmax_flat::<C, TileGroup, _>(device, flat1, lse0_h1.clone());
                    let val1_t = transpose_win(device, val1_dm);
                    let pv1 = weigh_four::<C, TileGroup>(device, &w1, &val1_t);
                    drop(w1);
                    drop(val1_t);

                    let mut carry = alloc::<Carry<C, TilePair>>();
                    let mut running = alloc::<Running<C, TilePair>>();

                    let inv_l0_h0: StatVrf<C, TileGroup> = map(
                        device,
                        Map::<
                            StatVrf<C, TileGroup>,
                            Packets<m![{ Symbol<TileGroup> }, Row % 8], m![1 # 8]>,
                            { Tu::Sub },
                        >::on(|x| {
                            x.first().add(1e-30f32).rdiv(1.0f32).pad()
                        }),
                        stat_half(&l0, 0),
                    );
                    zip_with(
                        device,
                        ZipWith::<DmTensor<f32, _, _, _, m![{ Symbol<TileGroup> }, Row % 8, Head]>>::on(
                            |x, inv_l0_h0| x.mul(inv_l0_h0),
                        ),
                        (pv_half(&pv0, 0), &inv_l0_h0, carry_mut(&mut carry, 0)),
                    );
                    drop(inv_l0_h0);

                    contramap::<
                        DmTensor<_, _, _, _, m![{ Symbol<TileGroup> }, Row % 8, 1 # 8]>,
                        { Transport::Direct(Tu::Main) },
                        (),
                        _,
                    >(device, (stat_half(&lse0, 0), stat_mut(&mut running, 0)));

                    let denom: Running<C, TileGroup> = map(
                        device,
                        Map::<DmTensor<f32, _, _, _, _>>::eights(|x| x.plain().plus(1.0f32)),
                        dl1.view(),
                    );
                    drop(dl1);
                    let lse0_h1_vrf: StatVrf<C, TileGroup> = contramap::<
                        VrfTensor<_, _, _, _, _>,
                        { Transport::Direct(Tu::Sub) },
                        (),
                        _,
                    >(device, lse0_h1);
                    zip_with(
                        device,
                        ZipWith::<DmTensor<f32, _, _, _, m![{ Symbol<TileGroup> }, Row % 8, 1 # 8]>>::eights(
                            |x, lse0_h1_vrf| x.plain().first().ln().add(lse0_h1_vrf).pad(),
                        ),
                        (denom.view(), &lse0_h1_vrf, stat_mut(&mut running, 1)),
                    );
                    drop(lse0_h1_vrf);

                    let l0_h1 = stat_half(&l0, 1);
                    let w_new: StatVrf<C, TileGroup> = map(
                        device,
                        Map::<
                            StatVrf<C, TileGroup>,
                            Packets<m![{ Symbol<TileGroup> }, Row % 8], m![1 # 8]>,
                            { Tu::Sub },
                        >::on(|x| x.first().rdiv(1.0f32).pad()),
                        denom.view(),
                    );
                    let w_old: StatVrf<C, TileGroup> = map(
                        device,
                        Map::<
                            StatVrf<C, TileGroup>,
                            Packets<m![{ Symbol<TileGroup> }, Row % 8], m![1 # 8]>,
                        >::on(|x| x.first().rdiv(&w_new).pad()),
                        l0_h1,
                    );
                    drop(denom);

                    let pv0_h1 = pv_half(&pv0, 1).unpad::<m![
                        { Symbol<TileGroup> },
                        Row % 8 / 2,
                        Head / 32,
                        Head % 32 / 8,
                        Row % 2,
                        Head % 8
                    ]>();
                    zip_with(
                        device,
                        ZipWith::<
                            DmTensor<
                                f32,
                                Chip,
                                Cluster,
                                Slice<C>,
                                m![{ Symbol<TileGroup> }, Row % 8, Head],
                            >,
                            Interleave<m![{ Symbol<TileGroup> }, Row % 8, Head / 8]>,
                        >::with(|pair, (w_old, w_new)| {
                            pair.mul(w_old, ()).mul1((), w_new).zip_add()
                        }),
                        (
                            pv0_h1,
                            pv1.view(),
                            (&w_old, &w_new),
                            carry_mut(&mut carry, 1),
                        ),
                    );
                    drop(w_old);
                    drop(w_new);

                    if const { EARLY } {
                        for _ in 0..idle {
                            for _ in 0..guest {
                                land_early(device, early);
                            }
                        }
                    }
                    for _ in 0..early_run.0 {
                        let early_block: InDm<Keys1024> = embedding(
                            device,
                            GatherPrefix {
                                read: GatherRead {
                                    pool,
                                    indices: &block_entries::<
                                        Keys1024,
                                        Whole<Windows<C>, 1024>,
                                        Windows<C>,
                                    >(&*table, 0),
                                    output: PhantomData,
                                },
                                lengths: &*h,
                                offset: 0,
                                sparse: PhantomData::<m![Keys1024]>,
                            },
                        );
                        fold_full::<C, TilePair>(
                            device,
                            &early_block,
                            &queries,
                            (&mut carry, &mut running),
                        );
                    }
                    fold_history::<C, TilePair>(
                        device,
                        pool,
                        (&*table, &*lanes, &*chunk_slots),
                        (rest_run, half_run, single_run, partial_run),
                        (&last_key, &last_value),
                        (&queries, &mut carry, &mut running),
                    );
                    let out_dm: DmTensor<
                        bf16,
                        Chip,
                        Cluster,
                        Slice<C>,
                        m![{ Symbol<TilePair> }, Row % 8, Head],
                    > = map(
                        device,
                        Map::<DmTensor<bf16, _, _, _, _>>::cast(),
                        carry.view(),
                    );
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            out_dm.view(),
                            view::relabel::<
                                HbmTensorViewMut<
                                    _,
                                    Chip,
                                    m![
                                        { Symbol<TilePair> } #{!} ({ Symbol<Reach> } / Row),
                                        Row,
                                        KvHeads,
                                        { Symbol<Groups<C>> },
                                        Head
                                    ],
                                >,
                                _,
                            >(view::tile::<
                                m![{ Symbol<Reach> }],
                                1024,
                                m![{ Symbol<Reach> } = 1024 #{!} ({ Symbol<Reach> }), KvHeads, { Symbol<Groups<C>> }, Head],
                                _,
                            >(
                                attended.view_mut(), row0
                            )),
                        ),
                    );
                }

                let mut kept: KeptFresh = (dm(), dm());
                for r in 0..group_count {
                    let rec = work_word::<Windows<C>, Broadcast<{ field_largest(&RECORD, 0) }>, _>(
                        &chunks.work,
                        rec_base + 1 + r,
                    );
                    let first = unpack(rec, const { field(&RECORD, 0) });
                    let preceding = unpack(rec, const { field(&RECORD, 1) });
                    let guest = unpack(rec, const { field(&RECORD, 4) });
                    let cut_bits = const { field(&RECORD, 5) };
                    let last_row = unpack(rec, const { field(&RECORD, 6) });
                    let base_row = start_val + first * 128;
                    let slot = r * TileGroup::SIZE;

                    let key0 = load_kept_key::<C>(device, key, base_row, &mut kept.0, slot, 0);
                    let queries = contramap::<QueryGroup<C, TileGroup>, { Transport::Tdma }, (), _>(
                        device,
                        view::relabel::<
                            HbmTensorView<
                                _,
                                Chip,
                                m![
                                    { Symbol<TileGroup> } # ({ Symbol<Reach> } / Row),
                                    Row,
                                    KvHeads,
                                    { Symbol<Groups<C>> },
                                    Head
                                ],
                            >,
                            _,
                        >(view::tile::<
                            m![{ Symbol<Reach> }],
                            512,
                            m![{ Symbol<Reach> } = 512 # ({ Symbol<Reach> }), KvHeads, { Symbol<Groups<C>> }, Head],
                            _,
                        >(query.view(), base_row)),
                    );
                    let mut carry = alloc::<Carry<C, TileGroup>>();
                    let mut running = alloc::<Running<C, TileGroup>>();

                    let mut scores = alloc::<PanelScores<C, Span512, TileGroup>>();
                    let key1 = load_kept_key::<C>(device, key, base_row, &mut kept.0, slot, 1);
                    score_at::<C, Span512, TileGroup, _>(
                        device,
                        queries.view(),
                        &key0,
                        &mut scores,
                        0,
                    );
                    let key2 = load_kept_key::<C>(device, key, base_row, &mut kept.0, slot, 2);
                    tail_score::<C, Tail3, { Tail3::SIZE }>(
                        device,
                        &queries,
                        &key1,
                        &mut scores,
                        1,
                    );
                    let key3 = load_kept_key::<C>(device, key, base_row, &mut kept.0, slot, 3);
                    tail_score::<C, Tail2, { Tail2::SIZE }>(
                        device,
                        &queries,
                        &key2,
                        &mut scores,
                        2,
                    );
                    tail_score::<C, SingleTile, { SingleTile::SIZE }>(
                        device,
                        &queries,
                        &key3,
                        &mut scores,
                        3,
                    );

                    let diag = diagonal::<C>(device, &chunk_causal);
                    let mut mask = alloc::<
                        DmTensor<
                            i8,
                            Chip,
                            Cluster,
                            Slice<C>,
                            m![{ Symbol<TileGroup> }, Row % 8, Span512, Cache],
                        >,
                    >();
                    contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device,
                        (Fill::<0>, mask.view_mut()),
                    );
                    #[unroll]
                    for t in 0..TileGroup::SIZE {
                        contramap::<
                            DmTensor<_, _, _, _, m![Row % 8, Cache]>,
                            { Transport::Direct(Tu::Main) },
                            (),
                            _,
                        >(
                            device,
                            (
                                diag.view(),
                                view::tile::<
                                    m![Span512],
                                    1,
                                    m![{ TileSlot<TileGroup> }, Row % 8, { PanelSlot<Span512> }, Cache],
                                    _,
                                >(
                                    view::tile::<
                                        m![{ Symbol<TileGroup> }],
                                        1,
                                        m![{ TileSlot<TileGroup> }, Row % 8, Span512, Cache],
                                        _,
                                    >(mask.view_mut(), t),
                                    t,
                                ),
                            ),
                        );
                    }
                    if const { EARLY } {
                        for _ in 0..idle {
                            for _ in 0..guest {
                                land_early(device, early);
                            }
                        }
                    }

                    let (score_rows, mask_rows) = (
                        view::relabel::<
                            DmTensorView<
                                _,
                                Chip,
                                Cluster,
                                Slice<C>,
                                m![{ Symbol<TileGroup> }, Row % 8, Keys512],
                            >,
                            _,
                        >(scores.view()),
                        view::relabel::<
                            DmTensorView<
                                _,
                                Chip,
                                Cluster,
                                Slice<C>,
                                m![{ Symbol<TileGroup> }, Row % 8, Keys512],
                            >,
                            _,
                        >(mask.view()),
                    );
                    let mut probabilities = alloc::<Probabilities<C, Keys512, TileGroup>>();
                    let mut total = alloc::<Running<C, TileGroup>>();
                    causal_softmax::<C, Cache, { Cache::SIZE }, Keys512, TileGroup, _>(
                        device,
                        (score_rows.clone(), mask_rows.clone()),
                        (
                            &mut probabilities,
                            &mut total,
                            view::tile::<m![{ Symbol<TileGroup> }], 1, TileStatSlot<TileGroup>, _>(
                                running.view_mut(),
                                0,
                            ),
                        ),
                        0,
                    );
                    causal_softmax::<C, Keys256, { Keys256::SIZE }, Keys512, TileGroup, _>(
                        device,
                        (score_rows.clone(), mask_rows.clone()),
                        (
                            &mut probabilities,
                            &mut total,
                            view::tile::<m![{ Symbol<TileGroup> }], 1, TileStatSlot<TileGroup>, _>(
                                running.view_mut(),
                                1,
                            ),
                        ),
                        1,
                    );
                    causal_softmax::<C, Keys384, { Keys384::SIZE }, Keys512, TileGroup, _>(
                        device,
                        (score_rows.clone(), mask_rows.clone()),
                        (
                            &mut probabilities,
                            &mut total,
                            view::tile::<m![{ Symbol<TileGroup> }], 1, TileStatSlot<TileGroup>, _>(
                                running.view_mut(),
                                2,
                            ),
                        ),
                        2,
                    );
                    causal_softmax::<C, Keys512, { Keys512::SIZE }, Keys512, TileGroup, _>(
                        device,
                        (score_rows, mask_rows),
                        (
                            &mut probabilities,
                            &mut total,
                            view::tile::<m![{ Symbol<TileGroup> }], 1, TileStatSlot<TileGroup>, _>(
                                running.view_mut(),
                                3,
                            ),
                        ),
                        3,
                    );
                    let partials = {
                        let probs = view::relabel::<
                            DmTensorView<
                                _,
                                Chip,
                                Cluster,
                                Slice<C>,
                                m![{ Symbol<TileGroup> }, Row % 8, Span512, Cache],
                            >,
                            _,
                        >(probabilities.view());
                        let mut partials = alloc::<Partials<C, Span512, TileGroup>>();
                        let cut_s = |s: usize| (rec / (cut_bits.1 << s)) % 2;
                        let v0 = load_kept_value::<C>(
                            device,
                            (value, &*chunk_causal),
                            (base_row, cut_s(0), last_row),
                            &mut kept.1,
                            slot,
                            0,
                        );
                        let v1 = load_kept_value::<C>(
                            device,
                            (value, &*chunk_causal),
                            (base_row, cut_s(1), last_row),
                            &mut kept.1,
                            slot,
                            1,
                        );
                        weigh_at::<C, Span512, TileGroup>(device, &probs, &v0, &mut partials, 0);
                        let v2 = load_kept_value::<C>(
                            device,
                            (value, &*chunk_causal),
                            (base_row, cut_s(2), last_row),
                            &mut kept.1,
                            slot,
                            2,
                        );
                        tail_weigh::<C, Tail3, { Tail3::SIZE }>(
                            device,
                            &probs,
                            &v1,
                            &mut partials,
                            1,
                        );
                        let v3 = load_kept_value::<C>(
                            device,
                            (value, &*chunk_causal),
                            (base_row, cut_s(3), last_row),
                            &mut kept.1,
                            slot,
                            3,
                        );
                        tail_weigh::<C, Tail2, { Tail2::SIZE }>(
                            device,
                            &probs,
                            &v2,
                            &mut partials,
                            2,
                        );
                        tail_weigh::<C, SingleTile, { SingleTile::SIZE }>(
                            device,
                            &probs,
                            &v3,
                            &mut partials,
                            3,
                        );
                        partials
                    };
                    seed_lead::<C, Span128, 1, Span512, TileGroup>(
                        device, &mut carry, &partials, &total, 0,
                    );
                    seed_lead::<C, Span256, 2, Span512, TileGroup>(
                        device, &mut carry, &partials, &total, 1,
                    );
                    seed_lead::<C, Span384, 3, Span512, TileGroup>(
                        device, &mut carry, &partials, &total, 2,
                    );
                    seed_lead::<C, Span512, 4, Span512, TileGroup>(
                        device, &mut carry, &partials, &total, 3,
                    );

                    finish_group::<C, TileGroup>(
                        device,
                        (pool, attended),
                        (&*table, &*lanes, &*chunk_slots),
                        (double_run, (wide_run, half_run, single_run, partial_run)),
                        (&last_key, &last_value),
                        (&kept, preceding, base_row),
                        (&queries, &mut carry, &mut running),
                    );
                }

                for r in 0..single_count {
                    let rec = work_word::<Windows<C>, Broadcast<{ field_largest(&RECORD, 0) }>, _>(
                        &chunks.work,
                        rec_base + 3 + r,
                    );
                    let first = unpack(rec, const { field(&RECORD, 0) });
                    let preceding = unpack(rec, const { field(&RECORD, 1) });
                    let within_start = unpack(rec, const { field(&RECORD, 2) });
                    let within_count = unpack(rec, const { field(&RECORD, 3) });
                    let guest = unpack(rec, const { field(&RECORD, 4) });
                    let cut_bits = const { field(&RECORD, 5) };
                    let cut0 = (rec / cut_bits.1) % 2;
                    let last_row = unpack(rec, const { field(&RECORD, 6) });
                    let base_row = start_val + first * 128;
                    let slot = TileGroup::SIZE + r;

                    let key0 = load_kept_key::<C>(device, key, base_row, &mut kept.0, slot, 0);
                    let q_view = view::relabel::<
                        HbmTensorView<
                            _,
                            Chip,
                            m![Row # ({ Symbol<Reach> }), KvHeads, { Symbol<Groups<C>> }, Head],
                        >,
                        _,
                    >(view::tile::<
                        m![{ Symbol<Reach> }],
                        128,
                        m![{ Symbol<Reach> } = 128 # ({ Symbol<Reach> }), KvHeads, { Symbol<Groups<C>> }, Head],
                        _,
                    >(
                        query.view(), base_row
                    ));
                    let q_dm = contramap::<
                        DmTensor<bf16, Chip, Cluster, Slice<C>, m![Row % 8, Head]>,
                        { Transport::Tdma },
                        (),
                        _,
                    >(device, q_view);
                    let queries: QueryGroup<C, SingleTile> = view::relabel(q_dm);
                    let mut carry = alloc::<Carry<C, SingleTile>>();
                    let mut running = alloc::<Running<C, SingleTile>>();

                    let mut scores = alloc::<PanelScores<C, Span128, SingleTile>>();
                    score_at::<C, Span128, SingleTile, _>(
                        device,
                        queries.view(),
                        &key0,
                        &mut scores,
                        0,
                    );
                    let mask: DmTensor<
                        i8,
                        Chip,
                        Cluster,
                        Slice<C>,
                        m![{ Symbol<SingleTile> }, Row % 8, Span128, Cache],
                    > = view::relabel(diagonal::<C>(device, &chunk_causal));
                    if const { EARLY } {
                        for _ in 0..idle {
                            for _ in 0..guest {
                                land_early(device, early);
                            }
                        }
                    }

                    let (score_rows, mask_rows) = (
                        view::relabel::<
                            DmTensorView<
                                _,
                                Chip,
                                Cluster,
                                Slice<C>,
                                m![{ Symbol<SingleTile> }, Row % 8, Cache],
                            >,
                            _,
                        >(scores.view()),
                        view::relabel::<
                            DmTensorView<
                                _,
                                Chip,
                                Cluster,
                                Slice<C>,
                                m![{ Symbol<SingleTile> }, Row % 8, Cache],
                            >,
                            _,
                        >(mask.view()),
                    );
                    let mut masked = dm::<
                        f32,
                        Chip,
                        Cluster,
                        Slice<C>,
                        m![{ Symbol<SingleTile> }, Row % 8, Cache],
                    >();
                    let mut probabilities = alloc::<Probabilities<C, Cache, SingleTile>>();
                    let mut total = alloc::<Running<C, SingleTile>>();
                    let visible: VrfTensor<i4, Chip, Cluster, Slice<C>, m![Row % 8, Cache]> = map(
                        device,
                        Map::<VrfTensor<i4, _, _, _, _>>::tags([
                            Cmp::Equal(0i32),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]),
                        view::tile::<
                            m![{ Symbol<SingleTile> }],
                            1,
                            m![{ TileOf<SingleTile> }, Row % 8, Cache],
                            _,
                        >(mask_rows, 0),
                    );
                    zip_with(
                        device,
                        ZipWith::<DmTensor<f32, _, _, _, m![Row % 8, Cache]>>::eights(
                            |x, visible| {
                                x.tagged(visible)
                                    .and(tag::imm(CLEARED, 0.0f32))
                                    .plus(tag::imm(CLEARED, f32::NEG_INFINITY))
                            },
                        ),
                        (
                            view::tile::<
                                m![{ Symbol<SingleTile> }],
                                1,
                                m![{ TileOf<SingleTile> }, Row % 8, Cache],
                                _,
                            >(score_rows, 0),
                            &visible,
                            view::tile::<
                                m![{ Symbol<SingleTile> }],
                                1,
                                m![{ TileSlot<SingleTile> }, Row % 8, Cache],
                                _,
                            >(masked.view_mut(), 0),
                        ),
                    );
                    let top = maximum::<C, Cache, _>(
                        device,
                        view::tile::<
                            m![{ Symbol<SingleTile> }],
                            1,
                            m![{ TileOf<SingleTile> }, Row % 8, Cache],
                            _,
                        >(masked.view(), 0),
                    );
                    exponentiate::<C, Cache, SingleTile>(
                        device,
                        (masked.view(), &top),
                        (&mut probabilities, &mut total),
                        0,
                    );
                    lse::<C, _, _>(
                        device,
                        (
                            view::tile::<m![{ Symbol<SingleTile> }], 1, TileStat<SingleTile>, _>(
                                total.view(),
                                0,
                            ),
                            &top,
                        ),
                        view::tile::<m![{ Symbol<SingleTile> }], 1, TileStatSlot<SingleTile>, _>(
                            running.view_mut(),
                            0,
                        ),
                    );
                    let probs = view::relabel::<
                        DmTensorView<
                            _,
                            Chip,
                            Cluster,
                            Slice<C>,
                            m![{ Symbol<SingleTile> }, Row % 8, Span128, Cache],
                        >,
                        _,
                    >(probabilities.view());
                    let mut partials = alloc::<Partials<C, Span128, SingleTile>>();
                    let v0 = load_kept_value::<C>(
                        device,
                        (value, &*chunk_causal),
                        (base_row, cut0, last_row),
                        &mut kept.1,
                        slot,
                        0,
                    );
                    weigh_at::<C, Span128, SingleTile>(device, &probs, &v0, &mut partials, 0);
                    let total_vrf = operand::<C, _>(
                        device,
                        view::tile::<m![{ Symbol<SingleTile> }], 1, TileStat<SingleTile>, _>(
                            total.view(),
                            0,
                        ),
                    );
                    reduce(
                        device,
                        PanelSum::<C, Span128>::on(
                            |x| x.fours(),
                            |sum| sum.div(&total_vrf).eights(),
                        ),
                        (
                            view::tile::<
                                m![{ Symbol<SingleTile> }],
                                1,
                                m![{ TileOf<SingleTile> }, Span128, Row % 8, Head],
                                _,
                            >(partials.view(), 0),
                            view::tile::<m![{ Symbol<SingleTile> }], 1, TileRowSlot<SingleTile>, _>(
                                carry.view_mut(),
                                0,
                            ),
                        ),
                    );

                    let q_single =
                        view::tile::<m![{ Symbol<SingleTile> }], 1, TileRows<SingleTile>, _>(
                            queries.view(),
                            0,
                        );
                    for w_idx in 0..within_count {
                        let j = within_start + w_idx;
                        let k = load_keys::<C, _>(device, fresh_slice(key, start_val + j * 128));
                        let mut s = alloc::<TileScores<C>>();
                        score_unit::<C, _, _>(device, q_single.clone(), &k, s.view_mut());
                        let (p, l) = softmax::<C>(device, s.view());
                        let v =
                            load_values::<C, _>(device, fresh_slice(value, start_val + j * 128));
                        let part = weigh_unit::<C, _>(device, p.view(), &v);
                        fold_unit::<C, SingleTile, _, _>(
                            device,
                            (&mut carry, &mut running, 0),
                            (part.view(), l.view()),
                        );
                    }

                    finish_group::<C, SingleTile>(
                        device,
                        (pool, attended),
                        (&*table, &*lanes, &*chunk_slots),
                        (double_run, (wide_run, half_run, single_run, partial_run)),
                        (&last_key, &last_value),
                        (&kept, preceding, base_row),
                        (&queries, &mut carry, &mut running),
                    );
                }
            }
        }
    }

    #[inline]
    pub(super) fn attend_sharded<const C: Config>(
        device: &mut Device,
        query: &HbmTensor<
            bf16,
            Chips,
            m![{ Symbol<ShardedWide> }, { Symbol<LocalQHeads<C>> }, Head],
        >,
        cache: &CachePool<'_>,
        items: &DecodeItems<C>,
        shape: &DecodeShape,
        layer: usize,
    ) -> HbmTensor<bf16, Chips, m![{ Symbol<ShardedWide> }, { Symbol<LocalQHeads<C>> }, Head]> {
        const {
            assert!(LocalKvHeads::SIZE == 4);
            assert!(Groups::<C>::SIZE <= 4);
            assert!(Head::SIZE == 128);
            assert!(ShardedReach::SIZE == ShardedWide::SIZE + 2 * PackedCol::SIZE * Pack::SIZE);
        }
        let q_heads = view::alias::<
            m![{ Symbol<ShardedWide> }, { Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
            _,
            _,
            _,
        >(query);
        let mut attended: HbmTensor<
            bf16,
            Chips,
            m![{ Symbol<ShardedReach> }, { Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
        > = hbm();
        let pool = Layer {
            blocks: &*cache.blocks,
            entry: layer * cache.stride,
        };

        // # Packed decode items
        {
            let items = &items.packed;
            let shape = shape.packed;
            let history =
                |device: &mut Device, wave: usize| -> PackedInDm<f8e4m3, Chips, LocalKvHeads> {
                    let indices = table_row(&items.tables.entries, wave);
                    let lengths = table_row(&items.tables.lengths, wave);
                    let in_dm: PackedDm<
                        f8e4m3,
                        m![Round, Block % 4, KeyValue, { Symbol<LocalKvHeads> } % 2, Head],
                        Chips,
                        LocalKvHeads,
                    > = embedding(
                        &mut *device,
                        GatherPrefix {
                            read: GatherRead {
                                pool,
                                indices: &*indices,
                                output: PhantomData,
                            },
                            lengths: &*lengths,
                            offset: 0,
                            sparse: PhantomData::<m![Round]>,
                        },
                    );
                    view::relabel(in_dm)
                };
            let stage = |device: &mut Device,
                         ((queries, limits), pair): (
                &mut PackedLanes<C, Chips, LocalKvHeads>,
                usize,
            )| {
                let rows = table_pair(&items.tables.queries, pair);
                flat_map::<
                    DmTensor<_, _, _, _, _>,
                    Keyed<
                        m![{ Symbol<ShardedWide> }],
                        m![{ Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
                    >,
                    _,
                >(
                    device,
                    (
                        &*q_heads,
                        &*rows,
                        view::tile::<
                            m![PackedWaves % 4 / 2],
                            1,
                            m![1 #{!} 2, PackedWaves % 2, Pack, { Symbol<Groups<C>> }, Head],
                            _,
                        >(queries.view_mut(), pair % 2),
                    ),
                );
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        table_pair(&items.limits, pair).view(),
                        view::tile::<
                            m![PackedWaves % 4 / 2],
                            1,
                            m![1 #{!} 2, PackedWaves % 2, Pack, 1 # 8],
                            _,
                        >(limits.view_mut(), pair % 2),
                    ),
                );
            };
            let store = |device: &mut Device,
                         pair: usize,
                         rounded: &PackedRounded<C, Chips, LocalKvHeads>,
                         dst: HbmTensorViewMut<
                '_,
                bf16,
                Chips,
                m![{ Symbol<ShardedReach> }, { Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
            >| {
                let leads: DmTensorView<
                    '_,
                    bf16,
                    Chips,
                    ItemCluster<LocalKvHeads>,
                    m![PackedCol, 1 # 4],
                    m![
                        PackedWaves % 2,
                        Pack,
                        { Symbol<LocalKvHeads> } % 2,
                        { Symbol<Groups<C>> },
                        Head
                    ],
                > = view::relabel(rounded.view());
                let outputs = table_pair(&items.tables.outputs, pair);
                flat_map::<
                    HbmTensor<_, _, _>,
                    Keyed<
                        m![{ Symbol<ShardedReach> }],
                        m![{ Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
                    >,
                    _,
                >(device, (dst, &*outputs, leads));
            };
            let store_last = |device: &mut Device,
                              wave: usize,
                              rounded: &PackedRounded<C, Chips, LocalKvHeads>,
                              dst: HbmTensorViewMut<
                '_,
                bf16,
                Chips,
                m![{ Symbol<ShardedReach> }, { Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
            >| {
                let leads: DmTensorView<
                    '_,
                    bf16,
                    Chips,
                    ItemCluster<LocalKvHeads>,
                    m![PackedCol, 1 # 4],
                    m![
                        PackedWaves % 2,
                        Pack,
                        { Symbol<LocalKvHeads> } % 2,
                        { Symbol<Groups<C>> },
                        Head
                    ],
                > = view::relabel(rounded.view());
                let lead = view::tile::<
                    m![PackedWaves % 2],
                    1,
                    m![
                        1 # 2,
                        Pack,
                        { Symbol<LocalKvHeads> } % 2,
                        { Symbol<Groups<C>> },
                        Head
                    ],
                    _,
                >(leads, wave % 2);
                let outputs = table_row(&items.tables.outputs, wave);
                flat_map::<
                    HbmTensor<_, _, _>,
                    Keyed<
                        m![{ Symbol<ShardedReach> }],
                        m![{ Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
                    >,
                    _,
                >(device, (dst, &*outputs, lead));
            };
            let (any, rest) = (shape.waves.min(1), shape.waves.max(1) - 1);
            for _ in 0..any {
                let mut rounded = alloc::<PackedRounded<C, Chips, LocalKvHeads>>();
                let mut lanes = (
                    alloc::<PackedQueries<C, Chips, LocalKvHeads>>(),
                    alloc::<PackedLimits<Chips, LocalKvHeads>>(),
                );
                let keys = contramap::<PackedKeys<Chips, LocalKvHeads>, { Transport::Tdma }, (), _>(
                    device,
                    &items.keys,
                );
                stage(device, (&mut lanes, 0));
                let mut in_dm = history(device, 0);
                let chain = |device: &mut Device,
                             (queries, limits): &PackedLanes<C, Chips, LocalKvHeads>,
                             in_dm: &PackedInDm<f8e4m3, Chips, LocalKvHeads>,
                             (wave, rounded): (
                    usize,
                    &mut PackedRounded<C, Chips, LocalKvHeads>,
                )| {
                    let heads: PackedDm<
                        bf16,
                        m![{ PackedRows<C, LocalKvHeads> }, Head],
                        Chips,
                        LocalKvHeads,
                    > = spread::<
                        Chips,
                        LocalKvHeads,
                        m![Pack, { Symbol<Groups<C>> }, Head / 16],
                        m![
                            Pack,
                            { Symbol<Groups<C>> },
                            Head / 16,
                            { Symbol<LocalKvHeads> } % 2
                        ],
                        _,
                        _,
                        PackedWaves,
                        _,
                        _,
                    >(
                        device,
                        (queries, wave),
                        SwitchConfig::CustomBroadcast { ring_size: 4 },
                    );
                    let limit: PackedVrf<i32, m![Pack, 1 # 8], Chips, LocalKvHeads> = contramap::<
                        VrfTensor<_, _, _, _, _>,
                        { Transport::Direct(Tu::Sub) },
                        (),
                        _,
                    >(
                        device,
                        view::tile::<m![PackedWaves % 4], 1, m![1 # 4, Pack, 1 # 8], _>(
                            limits.view(),
                            wave % 4,
                        ),
                    );
                    attend_wave::<
                        Chips,
                        LocalKvHeads,
                        m![Pack, { Symbol<Groups<C>> }],
                        _,
                        Slot,
                        _,
                        _,
                        _,
                        PackedWaves,
                        _,
                    >(
                        device,
                        (&limit, &keys),
                        (shape.units, shape.depth),
                        (wave, rounded),
                        |device| {
                            prepare_fp8::<
                                Chips,
                                LocalKvHeads,
                                m![Pack, { Symbol<Groups<C>> }],
                                _,
                                Slot,
                                _,
                            >(device, &heads, in_dm, shape.units)
                        },
                    );
                };
                for pair in 0..rest / 2 {
                    let next = history(device, 2 * pair + 1);
                    chain(device, &lanes, &in_dm, (2 * pair, &mut rounded));
                    stage(device, (&mut lanes, pair + 1));
                    in_dm = history(device, 2 * pair + 2);
                    chain(device, &lanes, &next, (2 * pair + 1, &mut rounded));
                    store(device, pair, &rounded, attended.view_mut());
                }
                for _ in 0..rest % 2 {
                    let other = history(device, rest);
                    chain(device, &lanes, &in_dm, (rest - 1, &mut rounded));
                    chain(device, &lanes, &other, (rest, &mut rounded));
                    store(device, rest / 2, &rounded, attended.view_mut());
                }
                for _ in 0..1 - rest % 2 {
                    chain(device, &lanes, &in_dm, (rest, &mut rounded));
                    store_last(device, rest, &rounded, attended.view_mut());
                }
            }
        }

        // # Wide decode items and merge
        {
            let items = &items.wide;
            let shape = shape.wide;
            let history = |device: &mut Device,
                           wave: usize|
             -> WideInDm<f8e4m3, WideTime, Chips, LocalKvHeads> {
                let indices = table_row(&items.tables.entries, wave);
                let lengths = table_row(&items.tables.lengths, wave);
                embedding(
                    &mut *device,
                    GatherPrefix {
                        read: GatherRead {
                            pool,
                            indices: &*indices,
                            output: PhantomData,
                        },
                        lengths: &*lengths,
                        offset: 0,
                        sparse: PhantomData::<m![{ Symbol<WideTime> }]>,
                    },
                )
            };
            let stage = |device: &mut Device,
                         (queries, pair): (
                &mut WideQueries<C, DecodeWaves, Chips, LocalKvHeads>,
                usize,
            )| {
                let rows = table_pair(&items.tables.queries, pair);
                flat_map::<
                    DmTensor<_, _, _, _, _>,
                    Keyed<
                        m![{ Symbol<ShardedWide> }],
                        m![{ Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
                    >,
                    _,
                >(
                    device,
                    (
                        &*q_heads,
                        &*rows,
                        view::tile::<
                            m![{ Symbol<DecodeWaves> } % 4 / 2],
                            1,
                            m![1 #{!} 2, { Symbol<DecodeWaves> } % 2, Head],
                            _,
                        >(queries.view_mut(), pair % 2),
                    ),
                );
            };
            let store = |device: &mut Device,
                         pair: usize,
                         rounded: &WideRounded<C, DecodeWaves, Chips, LocalKvHeads>,
                         dst: HbmTensorViewMut<
                '_,
                bf16,
                Chips,
                m![{ Symbol<ShardedReach> }, { Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
            >| {
                let leads: DmTensorView<
                    '_,
                    bf16,
                    Chips,
                    ItemCluster<LocalKvHeads>,
                    ColumnSlices<m![1 # 16]>,
                    m![
                        { Symbol<DecodeWaves> } % 2,
                        { Symbol<LocalKvHeads> } % 2,
                        { Symbol<Groups<C>> },
                        Head
                    ],
                > = view::relabel(rounded.view());
                let outputs = table_pair(&items.tables.outputs, pair);
                flat_map::<
                    HbmTensor<_, _, _>,
                    Keyed<
                        m![{ Symbol<ShardedReach> }],
                        m![{ Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
                    >,
                    _,
                >(device, (dst, &*outputs, leads));
            };
            let keep = |device: &mut Device,
                        wave: usize,
                        (output, mass, top): WideKept<C, Chips, LocalKvHeads>,
                        (partials, scales): &mut (
                WidePartials<C, Chips, LocalKvHeads>,
                WideScales<C, Chips, LocalKvHeads>,
            )| {
                for _ in 0..shape.merges.min(1) {
                    let lse: WideLocal<C, Chips, LocalKvHeads> = zip_with(
                        device,
                        ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, top| {
                            x.plain().first().ln().add(top).pad()
                        }),
                        (mass.view(), &top),
                    );
                    let (output, lse): (
                        DmTensorView<
                            '_,
                            f32,
                            Chips,
                            ItemCluster<LocalKvHeads>,
                            ColumnSlices<m![1 # 16]>,
                            m![{ Symbol<LocalKvHeads> } % 2, { Symbol<Groups<C>> }, Head],
                        >,
                        DmTensorView<
                            '_,
                            f32,
                            Chips,
                            ItemCluster<LocalKvHeads>,
                            ColumnSlices<m![1 # 16]>,
                            m![{ Symbol<LocalKvHeads> } % 2, { Symbol<Groups<C>> }, Lane],
                        >,
                    ) = (
                        view::relabel(output.view()),
                        view::relabel(view::flatten(lse.view())),
                    );
                    let (to, by) = (
                        table_row(&items.tables.partials, wave),
                        table_row(&items.tables.scales, wave),
                    );
                    flat_map::<
                        HbmTensor<_, _, _>,
                        Keyed<
                            m![{ Symbol<WideColumns> }],
                            m![{ Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
                        >,
                        _,
                    >(device, (partials.view_mut(), &*to, output));
                    flat_map::<
                        HbmTensor<_, _, _>,
                        Keyed<
                            m![{ Symbol<WideColumns> }],
                            m![{ Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Lane],
                        >,
                        _,
                    >(device, (scales.view_mut(), &*by, lse));
                }
            };
            let (any, rest) = (shape.waves.min(1), shape.waves.max(1) - 1);
            for _ in 0..any {
                let mut kept = (
                    alloc::<WidePartials<C, Chips, LocalKvHeads>>(),
                    alloc::<WideScales<C, Chips, LocalKvHeads>>(),
                );
                let mut rounded = alloc::<WideRounded<C, DecodeWaves, Chips, LocalKvHeads>>();
                let mut queries = alloc::<WideQueries<C, DecodeWaves, Chips, LocalKvHeads>>();
                let keys = contramap::<
                    WideKeys<WideTime, Chips, LocalKvHeads>,
                    { Transport::Tdma },
                    (),
                    _,
                >(device, &items.keys);
                let limits = contramap::<
                    WideLimits<C, DecodeWaves, Chips, LocalKvHeads>,
                    { Transport::Tdma },
                    (),
                    _,
                >(device, &items.limits);
                stage(device, (&mut queries, 0));
                let mut in_dm = history(device, 0);
                let chain = |device: &mut Device,
                             queries: &WideQueries<C, DecodeWaves, Chips, LocalKvHeads>,
                             in_dm: &WideInDm<f8e4m3, WideTime, Chips, LocalKvHeads>,
                             (wave, rounded): (
                    usize,
                    &mut WideRounded<C, DecodeWaves, Chips, LocalKvHeads>,
                )|
                 -> WideKept<C, Chips, LocalKvHeads> {
                    let heads: WideDm<
                        bf16,
                        m![{ WideRows<C, LocalKvHeads> }, Head],
                        Chips,
                        LocalKvHeads,
                    > = spread::<
                        Chips,
                        LocalKvHeads,
                        m![Head / 16],
                        m![Head / 16, { Symbol<LocalKvHeads> } % 2, { Symbol<Groups<C>> }],
                        _,
                        _,
                        DecodeWaves,
                        _,
                        _,
                    >(
                        device,
                        (queries, wave),
                        SwitchConfig::CustomBroadcast { ring_size: 16 },
                    );
                    let limit: WideLimit<Chips, LocalKvHeads> = contramap::<
                        DmTensor<_, _, _, _, _>,
                        { Transport::Switch(Tu::Main) },
                        (),
                        _,
                    >(
                        device,
                        (
                            view::tile::<
                                m![{ Symbol<DecodeWaves> }],
                                1,
                                m![{ Symbol<DecodeWaves> } = 1 # ({ Symbol<DecodeWaves> }), 1 # 8],
                                _,
                            >(limits.view(), wave),
                            SwitchConfig::CustomBroadcast { ring_size: 16 },
                        ),
                    );
                    let limit: WideVrf<i32, m![1 # 8], Chips, LocalKvHeads> = contramap::<
                        VrfTensor<_, _, _, _, _>,
                        { Transport::Direct(Tu::Sub) },
                        (),
                        _,
                    >(
                        device,
                        limit.view(),
                    );
                    attend_wave::<
                        Chips,
                        LocalKvHeads,
                        m![{ Symbol<Groups<C>> }],
                        _,
                        WideTime,
                        _,
                        _,
                        _,
                        DecodeWaves,
                        _,
                    >(
                        device,
                        (&limit, &keys),
                        (shape.units, shape.depth),
                        (wave, rounded),
                        |device| {
                            prepare_fp8::<
                                Chips,
                                LocalKvHeads,
                                m![{ Symbol<Groups<C>> }],
                                _,
                                WideTime,
                                _,
                            >(device, &heads, in_dm, shape.units)
                        },
                    )
                };
                if shape.merges == 0 {
                    for pair in 0..rest / 2 {
                        let next = history(device, 2 * pair + 1);
                        let _ = chain(device, &queries, &in_dm, (2 * pair, &mut rounded));
                        stage(device, (&mut queries, pair + 1));
                        in_dm = history(device, 2 * pair + 2);
                        let _ = chain(device, &queries, &next, (2 * pair + 1, &mut rounded));
                        store(device, pair, &rounded, attended.view_mut());
                    }
                    for _ in 0..rest % 2 {
                        let other = history(device, rest);
                        let _ = chain(device, &queries, &in_dm, (rest - 1, &mut rounded));
                        let _ = chain(device, &queries, &other, (rest, &mut rounded));
                        store(device, rest / 2, &rounded, attended.view_mut());
                    }
                    for _ in 0..1 - rest % 2 {
                        let _ = chain(device, &queries, &in_dm, (rest, &mut rounded));
                        store(device, rest / 2, &rounded, attended.view_mut());
                    }
                } else {
                    for pair in 0..rest / 2 {
                        let next = history(device, 2 * pair + 1);
                        let first = chain(device, &queries, &in_dm, (2 * pair, &mut rounded));
                        stage(device, (&mut queries, pair + 1));
                        keep(device, 2 * pair, first, &mut kept);
                        in_dm = history(device, 2 * pair + 2);
                        let second = chain(device, &queries, &next, (2 * pair + 1, &mut rounded));
                        store(device, pair, &rounded, attended.view_mut());
                        keep(device, 2 * pair + 1, second, &mut kept);
                    }
                    for _ in 0..rest % 2 {
                        let other = history(device, rest);
                        let first = chain(device, &queries, &in_dm, (rest - 1, &mut rounded));
                        keep(device, rest - 1, first, &mut kept);
                        let second = chain(device, &queries, &other, (rest, &mut rounded));
                        store(device, rest / 2, &rounded, attended.view_mut());
                        keep(device, rest, second, &mut kept);
                    }
                    for _ in 0..1 - rest % 2 {
                        let only = chain(device, &queries, &in_dm, (rest, &mut rounded));
                        store(device, rest / 2, &rounded, attended.view_mut());
                        keep(device, rest, only, &mut kept);
                    }
                    for tile in 0..shape.merges {
                        let jobs = &items.jobs;
                        merge_tile::<C, Chips, LocalKvHeads, ShardedReach, _>(
                            device,
                            (&jobs.firsts, &jobs.counts, &jobs.rows, &jobs.inputs),
                            (&kept.0, &kept.1),
                            tile,
                            attended.view_mut(),
                        );
                    }
                }
            }
        }

        // # Slot decode items
        {
            let items = &items.slots;
            let shape = shape.slots;
            let history_into = |device: &mut Device, wave: usize, dst: &mut SlotsInDm| {
                let indices = table_row(&items.entries, wave);
                let lengths = table_row(&items.lengths, wave);
                flat_map::<DmTensor<_, _, _, _, _>, (), _>(
                    device,
                    (
                        Entry::from_layer(pool),
                        &*indices,
                        Lengths::<m![{ Symbol<SlotRun> }], _, true>::new(&*lengths, 0),
                        dst.view_mut(),
                    ),
                )
            };
            let gather_q = |device: &mut Device, grp: usize, dst: &mut SlotsQueries<C>| {
                let grp_queries = table_row(&items.queries, grp);
                flat_map::<
                    DmTensor<_, _, _, _, _>,
                    Keyed<
                        m![{ Symbol<ShardedWide> }],
                        m![{ Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
                    >,
                    _,
                >(device, (&*q_heads, &*grp_queries, dst.view_mut()));
            };
            let broadcast_q = |device: &mut Device,
                               staged: &SlotsQueries<C>|
             -> SlotsDm<bf16, m![{ SlotsRows<C> }, Head]> {
                contramap::<
                    DmTensor<_, _, _, ColumnSlices<m![Block]>, _>,
                    { Transport::Switch(Tu::Main) },
                    Packets<
                        m![{ SlotsRows<C> }, Head / 16],
                        m![Head % 16],
                        m![Head % 16],
                        m![{ SlotsRows<C> }, Head / 16],
                        m![Head % 16],
                    >,
                    _,
                >(
                    &mut *device,
                    (
                        staged.view(),
                        SwitchConfig::CustomBroadcast { ring_size: 16 },
                    ),
                )
            };
            let (any, rest) = (shape.groups.min(1), shape.waves.max(1) - 1);
            let pairs = |device: &mut Device,
                         (base, tables): (usize, SlotsTables<'_, C>),
                         (current, other): (&mut SlotsInDm, &mut SlotsInDm),
                         (even, odd, scale): (
                &mut SlotsRunning<C>,
                &mut SlotsRunning<C>,
                &mut SlotsLocal<C>,
            )| {
                history_into(device, base + 1, other);
                let wave = (base, (&*odd, &mut *even, &mut *scale));
                slot_wave::<C, true>(device, tables, (current, wave));
                history_into(device, base + 2, current);
                let wave = (base + 1, (&*even, &mut *odd, &mut *scale));
                slot_wave::<C, false>(device, tables, (other, wave));
                for pair in 1..rest / 2 {
                    history_into(device, base + 2 * pair + 1, other);
                    let wave = (base + 2 * pair, (&*odd, &mut *even, &mut *scale));
                    slot_wave::<C, false>(device, tables, (current, wave));
                    history_into(device, base + 2 * pair + 2, current);
                    let wave = (base + 2 * pair + 1, (&*even, &mut *odd, &mut *scale));
                    slot_wave::<C, false>(device, tables, (other, wave));
                }
            };
            for _ in 0..any {
                let positions =
                    contramap::<SlotsDm<i32, m![{ Symbol<SlotRun> }]>, { Transport::Tdma }, (), _>(
                        device,
                        &items.positions,
                    );
                let limits =
                    contramap::<SlotsLimits, { Transport::Tdma }, (), _>(device, &items.limits);
                let mut staged = alloc::<SlotsQueries<C>>();
                let mut buf_a = alloc::<SlotsInDm>();
                let mut buf_b = alloc::<SlotsInDm>();
                let mut even: SlotsRunning<C> = (alloc(), alloc(), alloc());
                let mut odd: SlotsRunning<C> = (alloc(), alloc(), alloc());
                let mut scale = alloc::<SlotsLocal<C>>();
                gather_q(device, 0, &mut staged);
                history_into(device, 0, &mut buf_a);
                if rest == 0 {
                    for grp in 0..shape.groups {
                        let base = grp * shape.waves;
                        let grp_outputs = table_row(&items.outputs, grp);
                        let has_next = (shape.groups - 1 - grp).min(1);
                        let heads = broadcast_q(device, &staged);
                        let tables = ((&positions, &limits, &heads), shape.slices);
                        for _ in 0..has_next {
                            gather_q(device, grp + 1, &mut staged);
                            if grp % 2 == 0 {
                                history_into(device, base + shape.waves, &mut buf_b);
                            } else {
                                history_into(device, base + shape.waves, &mut buf_a);
                            }
                        }
                        let wave = (base, (&odd, &mut even, &mut scale));
                        let rounded = if grp % 2 == 0 {
                            slot_last::<C, true>(device, tables, (&buf_a, wave))
                        } else {
                            slot_last::<C, true>(device, tables, (&buf_b, wave))
                        };
                        slot_scatter::<C, _>(
                            device,
                            (&*grp_outputs, &rounded),
                            attended.view_mut(),
                        );
                    }
                } else if rest % 2 == 1 {
                    for grp in 0..shape.groups {
                        let base = grp * shape.waves;
                        let grp_outputs = table_row(&items.outputs, grp);
                        let has_next = (shape.groups - 1 - grp).min(1);
                        let heads = broadcast_q(device, &staged);
                        let tables = ((&positions, &limits, &heads), shape.slices);
                        if rest == 1 {
                            history_into(device, base + 1, &mut buf_b);
                            let wave = (base, (&odd, &mut even, &mut scale));
                            slot_wave::<C, true>(device, tables, (&buf_a, wave));
                        } else {
                            pairs(
                                device,
                                (base, tables),
                                (&mut buf_a, &mut buf_b),
                                (&mut even, &mut odd, &mut scale),
                            );
                            history_into(device, base + rest, &mut buf_b);
                            let wave = (base + rest - 1, (&odd, &mut even, &mut scale));
                            slot_wave::<C, false>(device, tables, (&buf_a, wave));
                        }
                        for _ in 0..has_next {
                            gather_q(device, grp + 1, &mut staged);
                            history_into(device, base + shape.waves, &mut buf_a);
                        }
                        let wave = (base + rest, (&even, &mut odd, &mut scale));
                        let rounded = slot_last::<C, false>(device, tables, (&buf_b, wave));
                        slot_scatter::<C, _>(
                            device,
                            (&*grp_outputs, &rounded),
                            attended.view_mut(),
                        );
                    }
                } else {
                    for gpair in 0..shape.groups / 2 {
                        let grp = 2 * gpair;
                        let base = grp * shape.waves;
                        let grp_outputs = table_row(&items.outputs, grp);
                        let heads = broadcast_q(device, &staged);
                        let tables = ((&positions, &limits, &heads), shape.slices);
                        pairs(
                            device,
                            (base, tables),
                            (&mut buf_a, &mut buf_b),
                            (&mut even, &mut odd, &mut scale),
                        );
                        gather_q(device, grp + 1, &mut staged);
                        history_into(device, base + shape.waves, &mut buf_b);
                        let wave = (base + rest, (&odd, &mut even, &mut scale));
                        let rounded = slot_last::<C, false>(device, tables, (&buf_a, wave));
                        slot_scatter::<C, _>(
                            device,
                            (&*grp_outputs, &rounded),
                            attended.view_mut(),
                        );

                        let grp = 2 * gpair + 1;
                        let base = grp * shape.waves;
                        let grp_outputs = table_row(&items.outputs, grp);
                        let has_next = (shape.groups - 1 - grp).min(1);
                        let heads = broadcast_q(device, &staged);
                        let tables = ((&positions, &limits, &heads), shape.slices);
                        pairs(
                            device,
                            (base, tables),
                            (&mut buf_b, &mut buf_a),
                            (&mut even, &mut odd, &mut scale),
                        );
                        for _ in 0..has_next {
                            gather_q(device, grp + 1, &mut staged);
                            history_into(device, base + shape.waves, &mut buf_a);
                        }
                        let wave = (base + rest, (&odd, &mut even, &mut scale));
                        let rounded = slot_last::<C, false>(device, tables, (&buf_b, wave));
                        slot_scatter::<C, _>(
                            device,
                            (&*grp_outputs, &rounded),
                            attended.view_mut(),
                        );
                    }
                    for _ in 0..shape.groups % 2 {
                        let grp = shape.groups - 1;
                        let base = grp * shape.waves;
                        let grp_outputs = table_row(&items.outputs, grp);
                        let heads = broadcast_q(device, &staged);
                        let tables = ((&positions, &limits, &heads), shape.slices);
                        pairs(
                            device,
                            (base, tables),
                            (&mut buf_a, &mut buf_b),
                            (&mut even, &mut odd, &mut scale),
                        );
                        let wave = (base + rest, (&odd, &mut even, &mut scale));
                        let rounded = slot_last::<C, false>(device, tables, (&buf_a, wave));
                        slot_scatter::<C, _>(
                            device,
                            (&*grp_outputs, &rounded),
                            attended.view_mut(),
                        );
                    }
                }
            }
        }

        view::head::<m![{ Symbol<ShardedWide> }], m![{ Symbol<LocalQHeads<C>> }, Head], _, _, _>(
            attended,
        )
    }

    const fn field(radices: &[usize], k: usize) -> (usize, usize, usize) {
        let mut word = 0;
        let mut divisor = 1;
        let mut radix = radices[0];
        let mut at = 0;
        while at < k {
            at += 1;
            let next = divisor * radix;
            if next * radices[at] <= i32::MAX as usize + 1 {
                divisor = next;
                radix = radices[at];
            } else {
                word += 1;
                divisor = 1;
                radix = radices[at];
            }
        }
        (word, divisor, radix)
    }

    const fn field_words(radices: &[usize]) -> usize {
        field(radices, radices.len() - 1).0 + 1
    }

    const fn field_largest(radices: &[usize], word: usize) -> usize {
        let (mut at, mut product) = (0, 1);
        while at < radices.len() {
            if field(radices, at).0 == word {
                product *= radices[at];
            }
            at += 1;
        }
        product - 1
    }

    const fn unpack(word: usize, (_, divisor, radix): (usize, usize, usize)) -> usize {
        word / divisor % radix
    }

    const fn chunk_shape<W: AxisName>() -> [usize; 10] {
        let keys = Chunks::<W>::SIZE * Cache::SIZE;
        [
            DOMAINS[0],
            DOMAINS[1],
            DOMAINS[2],
            keys / Keys2048::SIZE + 1,
            2,
            2,
            keys / Keys1024::SIZE + 1,
            2,
            4,
            2,
        ]
    }

    const fn chunk_begins<W: AxisName>() -> [usize; 5] {
        let chunks = Chunks::<W>::SIZE;
        let keys = chunks * Cache::SIZE;
        [
            keys / Keys1024::SIZE + 1,
            2,
            keys / Keys512::SIZE + 1,
            chunks + 1,
            chunks + 1,
        ]
    }

    const fn chunk_row<W: AxisName>() -> usize {
        1 + field_words(&chunk_begins::<W>()) + 5
    }

    #[inline(always)]
    fn work_word<W: AxisName, Max: M, E: M + 'static>(
        work: &HbmTensor<i32, Chip, E>,
        at: usize,
    ) -> usize {
        let word =
            view::alias_tile::<m![{ Symbol<ChunkWords<Sequences, W>> }], 1, m![1], m![1], _, _, _>(
                work, at,
            );
        word.extent::<Max>()
    }

    #[inline(always)]
    fn table_row<'a, P: M, IndexA: AxisName, CellsA: M + 'static>(
        table: &'a HbmTensor<i32, P, m![IndexA, { CellsA }]>,
        at: usize,
    ) -> Alias<'a, HbmTensor<i32, P, CellsA>> {
        view::alias_tile::<m![IndexA], 1, CellsA, CellsA, _, _, _>(table, at)
    }

    #[inline(always)]
    fn table_pair<'a, P: M, IndexA: AxisName, CellsA: M + 'static>(
        table: &'a HbmTensor<i32, P, m![IndexA, { CellsA }]>,
        pair: usize,
    ) -> Alias<'a, HbmTensor<i32, P, m![IndexA % 2, { CellsA }]>> {
        view::alias_tile::<
            m![IndexA / 2],
            1,
            m![IndexA % 2, { CellsA }],
            m![IndexA % 2, { CellsA }],
            _,
            _,
            _,
        >(table, pair)
    }

    #[inline(always)]
    fn spread<P: M, KvH: AxisName, F: M, W: M, Q: M, SrcS: M, WavesA: AxisName, S: M, R: M>(
        device: &mut Device,
        (queries, wave): (
            &DmTensor<bf16, P, ItemCluster<KvH>, SrcS, m![WavesA % 4, { Q }]>,
            usize,
        ),
        switch: SwitchConfig,
    ) -> ItemDm<S, bf16, m![{ R }, Head], P, KvH> {
        contramap::<
            DmTensor<_, _, _, S, _>,
            { Transport::Switch(Tu::Main) },
            Packets<W, m![Head % 16], m![Head % 16], F, m![Head % 16]>,
            _,
        >(
            &mut *device,
            (
                view::tile::<m![WavesA % 4], 1, m![1 # 4, { Q }], _>(queries.view(), wave % 4),
                switch,
            ),
        )
    }

    #[inline(always)]
    fn prepare_bf16<P: M, KvH: AxisName, L: M, S: M, T: AxisName, R: M>(
        device: &mut Device,
        heads: &ItemDm<S, bf16, m![{ R }, Head], P, KvH>,
        in_dm: &ItemDm<S, bf16, m![T, KeyValue, { Symbol<KvH> } % ({ Local<KvH> }), Head], P, KvH>,
        units: usize,
    ) -> (
        ItemDm<S, f32, m![T / 8, { R }, T % 8], P, KvH>,
        ItemDm<S, bf16, m![1, { Symbol<KvH> } % ({ Local<KvH> }), Head / 32, T, Head % 32], P, KvH>,
    ) {
        let mut raw = alloc::<ItemDm<S, f32, m![T / 8, { R }, T % 8], P, KvH>>();
        let lanes: TrfTensor<
            bf16,
            P,
            ItemCluster<KvH>,
            S,
            L,
            m![{ Symbol<KvH> } % ({ Local<KvH> }), Head],
        > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            heads.view(),
        );
        type KeyIdx<KvH, T> = m![T / 8, { Symbol<KvH> } % ({ Local<KvH> }), T % 8];
        type Fetches<KvH, T> = Packets<m![{ KeyIdx<KvH, T> }, Head / 16], m![Head % 16]>;
        contract(
            &mut *device,
            Contract::<
                DmTensor<f32, _, _, _, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Fetches<KvH, T>,
                    Packets<m![{ KeyIdx<KvH, T> }, Head / 32], m![Head % 32]>,
                    Packets<KeyIdx<KvH, T>, m![1]>,
                    Packets<
                        KeyIdx<KvH, T>,
                        m![{ L } # 8],
                        Turned<
                            m![T / 8, { Symbol<KvH> } % ({ Local<KvH> }), T % 8 / 2, { L }],
                            m![T % 2],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(ATTN_SCALE)),
            (
                view::tile::<
                    m![KeyValue],
                    1,
                    m![T, KeyValue = 1 # 2, { Symbol<KvH> } % ({ Local<KvH> }), Head],
                    _,
                >(in_dm.view(), 0),
                &lanes,
                (raw.view_mut(), Prefix::<m![T / 8]>::new(units)),
            ),
        );
        let values: ItemDm<
            S,
            bf16,
            m![1, { Symbol<KvH> } % ({ Local<KvH> }), Head / 32, T, Head % 32],
            P,
            KvH,
        > = map(
            device,
            Map::<DmTensor<bf16, _, _, _, _>>::eights(|x| {
                x.compared([
                    Cmp::Less(f32::INFINITY),
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                ])
                .and(tag::two_imm((CLEARED, 0.0f32), (SECOND, 0.0f32)))
            }),
            view::tile::<
                m![KeyValue],
                1,
                m![T, KeyValue = 1 # 2, { Symbol<KvH> } % ({ Local<KvH> }), Head],
                _,
            >(in_dm.view(), 1),
        );
        (raw, values)
    }

    #[inline(always)]
    fn prepare_fp8<P: M, KvH: AxisName, L: M, S: M, T: AxisName, R: M>(
        device: &mut Device,
        heads: &ItemDm<S, bf16, m![{ R }, Head], P, KvH>,
        in_dm: &ItemDm<
            S,
            f8e4m3,
            m![T, KeyValue, { Symbol<KvH> } % ({ Local<KvH> }), Head],
            P,
            KvH,
        >,
        units: usize,
    ) -> (
        ItemDm<S, f32, m![T / 8, { R }, T % 8], P, KvH>,
        ItemDm<
            S,
            bf16,
            m![T / 8, { Symbol<KvH> } % ({ Local<KvH> }), Head / 32, T % 8, Head % 32],
            P,
            KvH,
        >,
    ) {
        let mut raw = alloc::<ItemDm<S, f32, m![T / 8, { R }, T % 8], P, KvH>>();
        let lanes: TrfTensor<
            bf16,
            P,
            ItemCluster<KvH>,
            S,
            L,
            m![{ Symbol<KvH> } % ({ Local<KvH> }), Head],
        > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            heads.view(),
        );
        type KeyIdx<KvH, T> = m![T / 8, { Symbol<KvH> } % ({ Local<KvH> }), T % 8];
        contract(
            device,
            Contract::<
                ItemDm<S, f32, m![T / 8, { R }, T % 8], P, KvH>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<bf16, Packets<m![{ KeyIdx<KvH, T> }, Head / 16], m![Head % 16]>>,
                    Packets<m![{ KeyIdx<KvH, T> }, Head / 32], m![Head % 32]>,
                    Packets<KeyIdx<KvH, T>, m![1]>,
                    Packets<
                        KeyIdx<KvH, T>,
                        m![{ L } # 8],
                        Turned<
                            m![T / 8, { Symbol<KvH> } % ({ Local<KvH> }), T % 8 / 2, { L }],
                            m![T % 2],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(ATTN_SCALE)),
            (
                view::tile::<
                    m![KeyValue],
                    1,
                    m![T, KeyValue = 1 # 2, { Symbol<KvH> } % ({ Local<KvH> }), Head],
                    _,
                >(in_dm.view(), 0),
                &lanes,
                (raw.view_mut(), Prefix::<m![T / 8]>::new(units)),
            ),
        );
        let mut values: ItemDm<
            S,
            bf16,
            m![T / 8, { Symbol<KvH> } % ({ Local<KvH> }), Head / 32, T % 8, Head % 32],
            P,
            KvH,
        > = dm();
        map(
            device,
            Map::<
                ItemDm<
                    S,
                    bf16,
                    m![T / 8, { Symbol<KvH> } % ({ Local<KvH> }), Head / 32, T % 8, Head % 32],
                    P,
                    KvH,
                >,
                Packets<
                    m![T / 8, { Symbol<KvH> } % ({ Local<KvH> }), Head / 32, T % 8, Head % 32 / 8],
                    m![Head % 8],
                >,
            >::on(|x| x),
            (
                view::tile::<
                    m![KeyValue],
                    1,
                    m![T, KeyValue = 1 # 2, { Symbol<KvH> } % ({ Local<KvH> }), Head],
                    _,
                >(in_dm.view(), 1),
                (values.view_mut(), Prefix::<m![T / 8]>::new(units)),
            ),
        );
        (raw, values)
    }

    #[inline(always)]
    fn attend_wave<
        P: M,
        KvH: AxisName,
        L: M,
        S: M,
        T: AxisName,
        R: M,
        Keys: M,
        Limit: M,
        WavesA: AxisName,
        ValuesE: M,
    >(
        device: &mut Device,
        (limit, keys): (
            &ItemVrf<S, i32, Limit, P, KvH>,
            &ItemDm<S, i32, Keys, P, KvH>,
        ),
        (units, depth): (usize, usize),
        (wave, rounded): (
            usize,
            &mut ItemDm<S, bf16, m![WavesA % 2, { R }, Head], P, KvH>,
        ),
        prepare: impl FnOnce(
            &mut Device,
        ) -> (
            ItemDm<S, f32, m![T / 8, { R }, T % 8], P, KvH>,
            ItemDm<S, bf16, ValuesE, P, KvH>,
        ),
    ) -> ItemKept<S, R, P, KvH> {
        let to_vrf = |device: &mut Device,
                      local: &ItemDm<S, f32, m![{ R }, 1 # 8], P, KvH>|
         -> ItemVrf<S, f32, m![{ R }, 1 # 8], P, KvH> {
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                local.view(),
            )
        };
        let distance: ItemDm<S, i32, Keys, P, KvH> = zip_with(
            device,
            ZipWith::<DmTensor<i32, _, _, _, _>>::words(|x, limit| x.sub(limit)),
            (keys.view(), limit),
        );
        let present: ItemVrf<S, i4, m![{ R }, T], P, KvH> = map(
            device,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            distance.view(),
        );
        let (raw, values) = prepare(device);
        let local: ItemDm<S, f32, m![{ R }, 1 # 8], P, KvH> = reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                ItemDm<S, f32, m![{ R }, 1 # 8], P, KvH>,
                Along<T, Packets<m![{ R }, T / 8], m![T % 8]>, R>,
            >::untagged(
                |x| {
                    x.tagged(&present)
                        .and(tag::imm(CLEARED, 0.0f32))
                        .fours()
                        .add(tag::imm(CLEARED, f32::NEG_INFINITY))
                },
                |m| m.pad(),
            ),
            raw.view(),
        );
        let top: ItemDm<S, f32, m![{ R }, 1 # 8], P, KvH> = reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                ItemDm<S, f32, m![{ R }, 1 # 8], P, KvH>,
                Slices<Packets<R, m![1 # 8]>>,
            >::new()
            .within(depth),
            local.view(),
        );
        let top = to_vrf(device, &top);
        let probabilities: ItemDm<S, bf16, m![{ R }, T], P, KvH> = zip_with(
            device,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, (present, top)| {
                x.tagged(present).and(tag::imm(CLEARED, 0.0f32)).fp(|x| {
                    x.sub(tag::imm(CLEARED, f32::INFINITY).rf(ADMITTED.into(), top))
                        .exp()
                })
            }),
            (raw.view(), (&present, &top)),
        );
        let local: ItemDm<S, f32, m![{ R }, 1 # 8], P, KvH> = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                ItemDm<S, f32, m![{ R }, 1 # 8], P, KvH>,
                Along<T, Packets<m![{ R }, T / 8], m![T % 8]>, R>,
            >::on(|x| x.fours(), |s| s.pad().plus(1e-6f32 / 2.0)),
            probabilities.view(),
        );
        let mass: ItemDm<S, f32, m![{ R }, 1 # 8], P, KvH> = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                ItemDm<S, f32, m![{ R }, 1 # 8], P, KvH>,
                Slices<Packets<R, m![1 # 8]>>,
            >::new()
            .within(depth),
            local.view(),
        );
        let total = to_vrf(device, &mass);
        let weights: TrfTensor<
            bf16,
            P,
            ItemCluster<KvH>,
            S,
            L,
            m![{ Symbol<KvH> } % ({ Local<KvH> }), T],
        > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            probabilities.view(),
        );
        let output: ItemDm<S, f32, m![{ R }, Head], P, KvH> = contract(
            device,
            Contract::<
                ItemDm<S, f32, m![{ R }, Head], P, KvH>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![Head / 32, { Symbol<KvH> } % ({ Local<KvH> }), T, Head % 32 / 16],
                        m![Head % 16],
                        m![Head % 16],
                        m![Head / 32, { Symbol<KvH> } % ({ Local<KvH> }), T],
                        m![Head % 32],
                    >,
                    Packets<m![Head / 32, { Symbol<KvH> } % ({ Local<KvH> }), T], m![Head % 32]>,
                    Packets<m![Head / 32, { Symbol<KvH> } % ({ Local<KvH> })], m![Head % 32]>,
                    Packets<
                        m![Head / 32, { Symbol<KvH> } % ({ Local<KvH> }), { L }, Head % 32 / 8],
                        m![Head % 8],
                    >,
                >,
            >::then(LaneMode::Sequential, |x| {
                x.reduce_span::<{ ReduceOp::Sum }>(depth)
                    .plain()
                    .fp(|x| x.div(&total))
            })
            .first(Prefix::<m![T / 8]>::new(units)),
            (values.view(), &weights, ()),
        );
        map(
            device,
            Map::<DmTensor<bf16, _, _, _, m![{ R }, Head]>>::eights(|x| x.plain()),
            (
                output.view(),
                view::tile::<m![WavesA % 2], 1, m![1 #{!} 2, { R }, Head], _>(
                    rounded.view_mut(),
                    wave % 2,
                ),
            ),
        );
        (output, mass, top)
    }

    #[inline(always)]
    fn merge_tile<const C: Config, P: M + 'static, KvH: AxisName, RowsA: AxisName, InE: M>(
        device: &mut Device,
        (firsts_tbl, counts_tbl, rows_tbl, inputs_tbl): (
            &HbmTensor<i32, P, m![{ Symbol<WideDecodes> }, 1 # 8]>,
            &HbmTensor<i32, P, m![{ Symbol<WideDecodes> }, 1 # 8]>,
            &HbmTensor<i32, P, m![{ Symbol<WideDecodes> }, 1 # 8]>,
            &HbmTensor<i32, P, InE>,
        ),
        (partials, scales): (&WidePartials<C, P, KvH>, &WideScales<C, P, KvH>),
        tile: usize,
        attended: HbmTensorViewMut<'_, bf16, P, m![RowsA, KvH, { Symbol<Groups<C>> }, Head]>,
    ) {
        let mut rows =
            |table: &HbmTensor<i32, P, m![{ Symbol<WideDecodes> }, 1 # 8]>| -> Jobs<m![Eight], P> {
                let rows = view::alias_tile::<
                    m![{ Symbol<WideDecodes> }],
                    8,
                    m![1 # 8],
                    m![Eight, 1 # 8],
                    _,
                    _,
                    _,
                >(table, 8 * tile);
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, &*rows)
            };
        let (firsts, counts, indices) = (rows(firsts_tbl), rows(counts_tbl), rows(rows_tbl));
        let merging = map(
            device,
            Map::<Jobs<m![Eight], P>>::words(|x| x.add(-1).max(0).min(1)),
            counts.view(),
        );
        let to_vrf = |device: &mut Device,
                      input: &Jobs<m![Eight], P>|
         -> VrfTensor<i32, P, m![1 # 2], m![1 # 256], m![Eight, 1 # 8]> {
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                input.view(),
            )
        };
        let merging = to_vrf(device, &merging);
        let inputs = zip_with(
            device,
            ZipWith::<Jobs<m![Eight], P>>::words(|x, merging| x.mul(merging)),
            (counts.view(), &merging),
        );
        let width =
            const { (<m![KvH, { Symbol<Groups<C>> }, Head]>::SIZE * size_of::<bf16>()) as i32 };
        let spare =
            const { ((RowsA::SIZE - 1) * <m![KvH, { Symbol<Groups<C>> }, Head]>::SIZE * 2) as i32 };
        let targets = map(
            device,
            Map::<Jobs<m![Eight], P>>::words(|x| x.mul(width).add(-spare)),
            indices.view(),
        );
        let targets = zip_with(
            device,
            ZipWith::<Jobs<m![Eight], P>>::words(|x, merging| x.mul(merging).add(spare)),
            (targets.view(), &merging),
        );
        let (firsts, limits) = (to_vrf(device, &firsts), to_vrf(device, &inputs));
        let ordinals =
            contramap::<Jobs<m![Eight, Input], P>, { Transport::Tdma }, (), _>(device, inputs_tbl);
        let slots = zip_with(
            device,
            ZipWith::<Jobs<m![Eight, Input], P>>::words(|x, firsts| x.add(firsts)),
            (ordinals.view(), &firsts),
        );
        let live = zip_with(
            device,
            ZipWith::<Jobs<m![Eight, Input], P>>::words(|x, limits| x.sub(limits).shr1(31)),
            (ordinals.view(), &limits),
        );
        let bytes = |device: &mut Device, size: i32| -> HbmTensor<i32, P, m![Eight, Input]> {
            let bytes = map(
                device,
                Map::<Jobs<m![Eight, Input], P>>::words(move |x| x.mul(size)),
                slots.view(),
            );
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &bytes)
        };
        let partial_stride =
            const { (<m![KvH, { Symbol<Groups<C>> }, Head]>::SIZE * size_of::<f32>()) as i32 };
        let scale_stride =
            const { (<m![KvH, { Symbol<Groups<C>> }, Lane]>::SIZE * size_of::<f32>()) as i32 };
        let pieces = bytes(device, partial_stride);
        let parts = bytes(device, scale_stride);
        let inputs =
            contramap::<HbmTensor<i32, P, m![Eight]>, { Transport::Tdma }, (), _>(device, &inputs);
        let targets =
            contramap::<HbmTensor<i32, P, m![Eight]>, { Transport::Tdma }, (), _>(device, &targets);
        let live = contramap::<HbmTensor<i32, P, m![Eight, Input]>, { Transport::Tdma }, (), _>(
            device, &live,
        );
        let live = contramap::<
            DmTensor<i32, P, ItemCluster<KvH>, m![Eight, Input / 2], m![Input % 2]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &live);
        let pieces = flat_map::<
            MergeDm<
                m![Input % 2, { Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, Head],
                P,
                KvH,
            >,
            Keyed<m![{ Symbol<WideColumns> }], m![KvH, { Symbol<Groups<C>> }, Head]>,
            _,
        >(
            device,
            (partials, &pieces, Lengths::<m![Input], _>::new(&inputs, 0)),
        );
        let terms = flat_map::<
            MergeDm<
                m![Input % 2, { Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, Lane],
                P,
                KvH,
            >,
            Keyed<m![{ Symbol<WideColumns> }], m![KvH, { Symbol<Groups<C>> }, Lane]>,
            _,
        >(
            device,
            (scales, &parts, Lengths::<m![Input], _>::new(&inputs, 0)),
        );
        let terms: MergeDm<
            m![Input % 2, { Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, 1 # 8],
            P,
            KvH,
        > = view::relabel(terms);
        let tags: VrfTensor<
            i4,
            P,
            ItemCluster<KvH>,
            m![Eight, Input / 2],
            m![Input % 2, { Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, 1 # 8],
        > = map(
            device,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            live.view(),
        );
        let terms: MergeDm<
            m![Input % 2, { Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, 1 # 8],
            P,
            KvH,
        > = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, tags| {
                x.tagged(tags)
                    .and(tag::imm(ADMITTED, 0.0f32))
                    .plus(tag::imm(ADMITTED, f32::NEG_INFINITY))
            }),
            (terms.view(), &tags),
        );
        type Summands<const C: Config, KvH> = Along<
            Input,
            Packets<
                m![{ Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, Input % 2],
                m![1 # 8],
            >,
            m![{ Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }],
            m![1 # 8],
            true,
        >;
        let top: VrfTensor<
            f32,
            P,
            ItemCluster<KvH>,
            m![Eight, 32],
            m![{ Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, 1 # 8],
        > = reduce(
            device,
            Reduce::<{ ReduceOp::Max }, VrfTensor<f32, _, _, _, _>, Summands<C, KvH>>::on(
                |x| x.first(),
                |largest| largest.pad(),
            ),
            terms.view(),
        );
        let top: VrfTensor<
            f32,
            P,
            ItemCluster<KvH>,
            m![Eight, Input / 2],
            m![{ Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, 1 # 8],
        > = view::relabel(top);
        let total: VrfTensor<
            f32,
            P,
            ItemCluster<KvH>,
            m![Eight, 32],
            m![{ Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, 1 # 8],
        > = reduce(
            device,
            Reduce::<{ ReduceOp::Sum }, VrfTensor<f32, _, _, _, _>, Summands<C, KvH>>::on(
                |x| x.first().sub(tag::reg(CLEARED, &top)).exp(),
                |sum| sum.pad().plus(1e-6f32 / 32.0),
            )
            .tagged([Cmp::Equal(f32::NEG_INFINITY); 4]),
            terms.view(),
        );
        let total: VrfTensor<
            f32,
            P,
            ItemCluster<KvH>,
            m![Eight, Input / 2],
            m![{ Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, 1 # 8],
        > = view::relabel(total);
        let shares: VrfTensor<
            f32,
            P,
            ItemCluster<KvH>,
            m![Eight, Input / 2],
            m![Input % 2, { Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, 1 # 8],
        > = map(
            device,
            Map::<
                VrfTensor<f32, _, _, _, _>,
                Packets<
                    m![Input % 2, { Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }],
                    m![1 # 8],
                >,
            >::tagged([Cmp::Equal(f32::NEG_INFINITY); 4], |x| {
                x.first()
                    .sub(tag::reg(CLEARED, &top))
                    .exp()
                    .div(&total)
                    .pad()
            }),
            terms.view(),
        );
        let weighted: MergeDm<
            m![Input % 2, { Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, Head],
            P,
            KvH,
        > = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, shares| {
                x.compared([
                    Cmp::Less(f32::INFINITY),
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                ])
                .and(tag::two_imm((CLEARED, 0.0f32), (SECOND, 0.0f32)))
                .fp(|x| x.mul(shares))
            }),
            (pieces.view(), &shares),
        );
        let merged: DmTensor<
            bf16,
            P,
            ItemCluster<KvH>,
            m![Eight, 1 # 32],
            m![{ Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, Head],
        > = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                DmTensor<
                    bf16,
                    P,
                    ItemCluster<KvH>,
                    m![Eight, 1 # 32],
                    m![{ Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, Head],
                >,
                Down<
                    Input,
                    Packets<
                        m![
                            { Symbol<KvH> } % ({ Local<KvH> }),
                            { Symbol<Groups<C>> },
                            Head / 8,
                            Input % 2
                        ],
                        m![Head % 8],
                    >,
                    m![{ Symbol<KvH> } % ({ Local<KvH> }), { Symbol<Groups<C>> }, Head / 8],
                    m![Head % 8],
                    true,
                >,
            >::on(|x| x.fours(), |sum| sum.eights()),
            weighted.view(),
        );
        flat_map::<HbmTensor<_, _, _>, Keyed<m![RowsA], m![KvH, { Symbol<Groups<C>> }, Head]>, _>(
            device,
            (attended, &targets, merged.view()),
        );
    }

    #[inline(always)]
    fn slot_operand<const C: Config>(
        device: &mut Device,
        tensor: &SlotsLocal<C>,
    ) -> SlotsOperand<C> {
        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            tensor.view(),
        )
    }

    #[inline(always)]
    fn slot_scores<const C: Config>(
        device: &mut Device,
        ((positions, limits, heads), _): SlotsTables<'_, C>,
        (in_dm, wave): (&SlotsInDm, usize),
    ) -> (
        SlotsScores<C>,
        SlotsVrf<i4, m![{ SlotsRows<C> }, { Symbol<SlotRun> }]>,
        SlotsDecoded,
        SlotsLocal<C>,
    ) {
        let lanes: TrfTensor<
            bf16,
            Chips,
            m![Half],
            ColumnSlices<m![Block]>,
            m![{ Symbol<Groups<C>> }],
            m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, Head],
        > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            heads.view(),
        );
        let scores: SlotsScores<C> = contract(
            device,
            Contract::<
                SlotsScores<C>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<
                        bf16,
                        Packets<
                            m![
                                { Symbol<SlotCount> },
                                { Symbol<LocalKvHeads> },
                                { Symbol<SlotRun> },
                                Head / 16
                            ],
                            m![Head % 16],
                        >,
                    >,
                    Packets<
                        m![
                            { Symbol<SlotCount> },
                            { Symbol<LocalKvHeads> },
                            { Symbol<SlotRun> },
                            Head / 32
                        ],
                        m![Head % 32],
                    >,
                    Packets<
                        m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, { Symbol<SlotRun> }],
                        m![1],
                    >,
                    Packets<
                        m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, { Symbol<SlotRun> }],
                        m![{ Symbol<Groups<C>> } # 8],
                        Turned<
                            m![
                                { Symbol<SlotCount> },
                                { Symbol<LocalKvHeads> },
                                { Symbol<SlotRun> } / 2,
                                { Symbol<Groups<C>> }
                            ],
                            m![{ Symbol<SlotRun> } % 2],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(ATTN_SCALE)),
            (
                view::tile::<
                    m![KeyValue],
                    1,
                    m![
                        { Symbol<SlotCount> },
                        { Symbol<SlotRun> },
                        KeyValue = 1 # 2,
                        { Symbol<LocalKvHeads> },
                        Head
                    ],
                    _,
                >(in_dm.view(), 0),
                &lanes,
                (),
            ),
        );
        let limit: SlotsDm<i32, m![{ Symbol<SlotCount> }, 1 # 8]> = contramap::<
            SlotsDm<i32, m![{ Symbol<SlotCount> }, 1 # 8]>,
            { Transport::Switch(Tu::Main) },
            (),
            _,
        >(
            device,
            (
                view::tile::<
                    m![{ Symbol<DecodeWaves> }],
                    1,
                    m![
                        { Symbol<DecodeWaves> } = 1 # ({ Symbol<DecodeWaves> }),
                        { Symbol<SlotCount> },
                        1 # 8
                    ],
                    _,
                >(limits.view(), wave),
                SwitchConfig::CustomBroadcast { ring_size: 16 },
            ),
        );
        let limit: SlotsVrf<i32, m![{ Symbol<SlotCount> }, 1 # 8]> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                limit.view(),
            );
        let distance: SlotsDm<i32, m![{ Symbol<SlotCount> }, { Symbol<SlotRun> }]> = zip_with(
            device,
            ZipWith::<DmTensor<i32, _, _, _, _>>::words(|x, limit| x.sub(limit)),
            (positions.view(), &limit),
        );
        let present: SlotsVrf<i4, m![{ SlotsRows<C> }, { Symbol<SlotRun> }]> = map(
            device,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            distance.view(),
        );
        let values: SlotsDecoded = map(
            device,
            Map::<DmTensor<bf16, _, _, _, _>>::eights(|x| {
                x.compared([
                    Cmp::Less(f32::INFINITY),
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                ])
                .and(tag::two_imm((CLEARED, 0.0f32), (SECOND, 0.0f32)))
            }),
            view::tile::<
                m![KeyValue],
                1,
                m![
                    { Symbol<SlotCount> },
                    { Symbol<SlotRun> },
                    KeyValue = 1 # 2,
                    { Symbol<LocalKvHeads> },
                    Head
                ],
                _,
            >(in_dm.view(), 1),
        );
        let local: SlotsLocal<C> = reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                SlotsLocal<C>,
                Along<
                    SlotRun,
                    Packets<
                        m![{ SlotsRows<C> }, { Symbol<SlotRun> } / 8],
                        m![{ Symbol<SlotRun> } % 8],
                    >,
                    SlotsRows<C>,
                >,
            >::untagged(
                |x| {
                    x.tagged(&present)
                        .and(tag::imm(CLEARED, 0.0f32))
                        .fours()
                        .add(tag::imm(CLEARED, f32::NEG_INFINITY))
                },
                |m| m.pad(),
            ),
            scores.view(),
        );
        (scores, present, values, local)
    }

    #[inline(always)]
    fn slot_weights<const C: Config>(
        device: &mut Device,
        (scores, present, top): (
            &SlotsScores<C>,
            &SlotsVrf<i4, m![{ SlotsRows<C> }, { Symbol<SlotRun> }]>,
            &SlotsOperand<C>,
        ),
    ) -> (
        TrfTensor<
            bf16,
            Chips,
            m![Half],
            ColumnSlices<m![Block]>,
            m![{ Symbol<Groups<C>> }],
            m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, { Symbol<SlotRun> }],
        >,
        SlotsLocal<C>,
    ) {
        let probabilities: SlotsWeights<C> = zip_with(
            device,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, (present, top)| {
                x.tagged(present).and(tag::imm(CLEARED, 0.0f32)).fp(|x| {
                    x.sub(tag::imm(CLEARED, f32::INFINITY).rf(ADMITTED.into(), top))
                        .exp()
                })
            }),
            (scores.view(), (present, top)),
        );
        let weights: TrfTensor<
            bf16,
            Chips,
            m![Half],
            ColumnSlices<m![Block]>,
            m![{ Symbol<Groups<C>> }],
            m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, { Symbol<SlotRun> }],
        > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            probabilities.view(),
        );
        let local: SlotsLocal<C> = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                SlotsLocal<C>,
                Along<
                    SlotRun,
                    Packets<
                        m![{ SlotsRows<C> }, { Symbol<SlotRun> } / 8],
                        m![{ Symbol<SlotRun> } % 8],
                    >,
                    SlotsRows<C>,
                >,
            >::on(|x| x.fours(), |s| s.pad()),
            probabilities.view(),
        );
        (weights, local)
    }

    #[inline(always)]
    fn slot_body<const C: Config>(
        device: &mut Device,
        tables @ (_, slices): SlotsTables<'_, C>,
        (in_dm, (wave, (old, new, scale))): (
            &SlotsInDm,
            (
                usize,
                (&SlotsRunning<C>, &mut SlotsRunning<C>, &mut SlotsLocal<C>),
            ),
        ),
    ) -> (SlotsPartial<C>, SlotsOperand<C>) {
        let (scores, present, values, local) = slot_scores::<C>(device, tables, (in_dm, wave));
        let before = slot_operand::<C>(device, &old.0);
        reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                SlotsLocal<C>,
                Slices<Packets<SlotsRows<C>, m![1 # 8]>>,
            >::after(|x| x.max(&before))
            .within(slices),
            (local.view(), new.0.view_mut()),
        );
        let top = slot_operand::<C>(device, &new.0);
        zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, m![{ SlotsRows<C> }, 1 # 8]>>::eights(|x, top| {
                x.compared([
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ])
                .first()
                .sub(tag::imm(CLEARED, f32::INFINITY).rf(ADMITTED.into(), top))
                .exp()
                .pad()
            }),
            (old.0.view(), &top, scale.view_mut()),
        );
        let (weights, local) = slot_weights::<C>(device, (&scores, &present, &top));
        let now: SlotsLocal<C> = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                SlotsLocal<C>,
                Slices<Packets<SlotsRows<C>, m![1 # 8]>>,
            >::new()
            .within(slices),
            local.view(),
        );
        let weighted: SlotsPartial<C> = contract(
            device,
            Contract::<
                SlotsPartial<C>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![
                            { Symbol<SlotCount> },
                            { Symbol<LocalKvHeads> },
                            Head / 32,
                            { Symbol<SlotRun> },
                            Head % 32 / 16
                        ],
                        m![Head % 16],
                        m![Head % 16],
                        m![
                            { Symbol<SlotCount> },
                            { Symbol<LocalKvHeads> },
                            Head / 32,
                            { Symbol<SlotRun> }
                        ],
                        m![Head % 32],
                    >,
                    Packets<
                        m![
                            { Symbol<SlotCount> },
                            { Symbol<LocalKvHeads> },
                            Head / 32,
                            { Symbol<SlotRun> }
                        ],
                        m![Head % 32],
                    >,
                    Packets<
                        m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, Head / 32],
                        m![Head % 32],
                    >,
                    Packets<
                        m![
                            { Symbol<SlotCount> },
                            { Symbol<LocalKvHeads> },
                            Head / 32,
                            { Symbol<Groups<C>> },
                            Head % 32 / 8
                        ],
                        m![Head % 8],
                    >,
                >,
            >::then(LaneMode::Sequential, |x| {
                x.reduce_span::<{ ReduceOp::Sum }>(slices)
            }),
            (values.view(), &weights, ()),
        );
        let factor = slot_operand::<C>(device, scale);
        let (carried, wave_mass, mass): (
            DmTensorView<
                '_,
                f32,
                Chips,
                m![Half],
                ColumnSlices<m![Block]>,
                m![{ SlotsRows<C> }, Lane],
            >,
            DmTensorView<
                '_,
                f32,
                Chips,
                m![Half],
                ColumnSlices<m![Block]>,
                m![{ SlotsRows<C> }, Lane],
            >,
            DmTensorViewMut<
                '_,
                f32,
                Chips,
                m![Half],
                ColumnSlices<m![Block]>,
                m![{ SlotsRows<C> }, Lane],
            >,
        ) = (
            view::relabel(view::flatten(old.1.view())),
            view::relabel(view::flatten(now.view())),
            view::relabel(new.1.view_mut()),
        );
        zip_with(
            device,
            ZipWith::<SlotsDm<f32, m![{ SlotsRows<C> }, Lane]>, Interleave<SlotsRows<C>>>::with(
                |pair, factor| pair.mul(factor, ()).zip_add(),
            ),
            (carried, wave_mass, &factor, mass),
        );
        (weighted, factor)
    }

    #[inline(always)]
    fn slot_first<const C: Config>(
        device: &mut Device,
        tables @ (_, slices): SlotsTables<'_, C>,
        (in_dm, (wave, new)): (&SlotsInDm, (usize, &mut SlotsRunning<C>)),
    ) -> (
        SlotsDecoded,
        TrfTensor<
            bf16,
            Chips,
            m![Half],
            ColumnSlices<m![Block]>,
            m![{ Symbol<Groups<C>> }],
            m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, { Symbol<SlotRun> }],
        >,
    ) {
        let (scores, present, values, local) = slot_scores::<C>(device, tables, (in_dm, wave));
        reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                SlotsLocal<C>,
                Slices<Packets<SlotsRows<C>, m![1 # 8]>>,
            >::new()
            .within(slices),
            (local.view(), new.0.view_mut()),
        );
        let top = slot_operand::<C>(device, &new.0);
        let (weights, local) = slot_weights::<C>(device, (&scores, &present, &top));
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                SlotsLocal<C>,
                Slices<Packets<SlotsRows<C>, m![1 # 8]>>,
            >::new()
            .within(slices),
            (local.view(), new.1.view_mut()),
        );
        (values, weights)
    }

    #[inline(always)]
    fn slot_wave<const C: Config, const FIRST: bool>(
        device: &mut Device,
        tables: SlotsTables<'_, C>,
        (in_dm, (wave, (old, new, scale))): (
            &SlotsInDm,
            (
                usize,
                (&SlotsRunning<C>, &mut SlotsRunning<C>, &mut SlotsLocal<C>),
            ),
        ),
    ) {
        if const { FIRST } {
            let (values, weights) = slot_first::<C>(device, tables, (in_dm, (wave, new)));
            contract(
                device,
                Contract::<
                    SlotsPartial<C>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<
                            m![
                                { Symbol<SlotCount> },
                                { Symbol<LocalKvHeads> },
                                Head / 32,
                                { Symbol<SlotRun> },
                                Head % 32 / 16
                            ],
                            m![Head % 16],
                            m![Head % 16],
                            m![
                                { Symbol<SlotCount> },
                                { Symbol<LocalKvHeads> },
                                Head / 32,
                                { Symbol<SlotRun> }
                            ],
                            m![Head % 32],
                        >,
                        Packets<
                            m![
                                { Symbol<SlotCount> },
                                { Symbol<LocalKvHeads> },
                                Head / 32,
                                { Symbol<SlotRun> }
                            ],
                            m![Head % 32],
                        >,
                        Packets<
                            m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, Head / 32],
                            m![Head % 32],
                        >,
                        Packets<
                            m![
                                { Symbol<SlotCount> },
                                { Symbol<LocalKvHeads> },
                                Head / 32,
                                { Symbol<Groups<C>> },
                                Head % 32 / 8
                            ],
                            m![Head % 8],
                        >,
                    >,
                >::then(LaneMode::Sequential, |x| {
                    x.reduce_span::<{ ReduceOp::Sum }>(tables.1)
                }),
                (values.view(), &weights, new.2.view_mut()),
            );
        } else {
            let (weighted, factor) =
                slot_body::<C>(device, tables, (in_dm, (wave, (old, new, scale))));
            zip_with(
                device,
                ZipWith::<SlotsPartial<C>, Interleave<m![{ SlotsRows<C> }, Head / 8]>>::with(
                    |pair, factor| pair.mul(factor, ()).zip_add(),
                ),
                (old.2.view(), weighted.view(), &factor, new.2.view_mut()),
            );
        }
    }

    #[inline(always)]
    fn slot_last<const C: Config, const FIRST: bool>(
        device: &mut Device,
        tables: SlotsTables<'_, C>,
        (in_dm, (wave, (old, new, scale))): (
            &SlotsInDm,
            (
                usize,
                (&SlotsRunning<C>, &mut SlotsRunning<C>, &mut SlotsLocal<C>),
            ),
        ),
    ) -> SlotsDm<bf16, m![{ SlotsRows<C> }, Head]> {
        if const { FIRST } {
            let (values, weights) = slot_first::<C>(device, tables, (in_dm, (wave, new)));
            let weighted: SlotsPartial<C> = contract(
                device,
                Contract::<
                    SlotsPartial<C>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<
                            m![
                                { Symbol<SlotCount> },
                                { Symbol<LocalKvHeads> },
                                Head / 32,
                                { Symbol<SlotRun> },
                                Head % 32 / 16
                            ],
                            m![Head % 16],
                            m![Head % 16],
                            m![
                                { Symbol<SlotCount> },
                                { Symbol<LocalKvHeads> },
                                Head / 32,
                                { Symbol<SlotRun> }
                            ],
                            m![Head % 32],
                        >,
                        Packets<
                            m![
                                { Symbol<SlotCount> },
                                { Symbol<LocalKvHeads> },
                                Head / 32,
                                { Symbol<SlotRun> }
                            ],
                            m![Head % 32],
                        >,
                        Packets<
                            m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, Head / 32],
                            m![Head % 32],
                        >,
                        Packets<
                            m![
                                { Symbol<SlotCount> },
                                { Symbol<LocalKvHeads> },
                                Head / 32,
                                { Symbol<Groups<C>> },
                                Head % 32 / 8
                            ],
                            m![Head % 8],
                        >,
                    >,
                >::then(LaneMode::Sequential, |x| {
                    x.reduce_span::<{ ReduceOp::Sum }>(tables.1)
                }),
                (values.view(), &weights, ()),
            );
            let total: SlotsOperand<C> = map(
                device,
                Map::<SlotsOperand<C>, Packets<SlotsRows<C>, m![1 # 8]>>::on(|x| {
                    x.plus(1e-6f32 / 2.0)
                }),
                new.1.view(),
            );
            zip_with(
                device,
                ZipWith::<DmTensor<bf16, _, _, _, _>>::on(|x, total| x.div(total)),
                (weighted.view(), &total),
            )
        } else {
            let (weighted, factor) =
                slot_body::<C>(device, tables, (in_dm, (wave, (old, new, scale))));
            let total: SlotsOperand<C> = map(
                device,
                Map::<SlotsOperand<C>, Packets<SlotsRows<C>, m![1 # 8]>>::on(|x| {
                    x.plus(1e-6f32 / 2.0)
                }),
                new.1.view(),
            );
            zip_with(
                device,
                ZipWith::<
                    SlotsDm<bf16, m![{ SlotsRows<C> }, Head]>,
                    Interleave<m![{ SlotsRows<C> }, Head / 8]>,
                >::with(|pair, (factor, total)| {
                    pair.mul(factor, ()).zip_add().div(total)
                }),
                (old.2.view(), weighted.view(), (&factor, &total)),
            )
        }
    }

    #[inline(always)]
    fn slot_scatter<const C: Config, OutE: M>(
        device: &mut Device,
        (outputs, rounded): (
            &HbmTensor<i32, Chips, OutE>,
            &SlotsDm<bf16, m![{ SlotsRows<C> }, Head]>,
        ),
        attended: HbmTensorViewMut<
            '_,
            bf16,
            Chips,
            m![{ Symbol<ShardedReach> }, { Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
        >,
    ) {
        let leads: DmTensorView<
            '_,
            bf16,
            Chips,
            m![Half],
            ColumnSlices<m![1 # 16]>,
            m![{ Symbol<SlotCount> }, { Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
        > = view::relabel(rounded.view());
        flat_map::<
            HbmTensor<_, _, _>,
            Keyed<
                m![{ Symbol<ShardedReach> }],
                m![{ Symbol<LocalKvHeads> }, { Symbol<Groups<C>> }, Head],
            >,
            _,
        >(device, (attended, outputs, leads));
    }

    #[inline(always)]
    fn fresh_slice(
        tensor: &KvRowsHbm,
        row: usize,
    ) -> HbmTensorView<'_, bf16, Chip, m![Cache # ({ Symbol<Reach> }), KvHeads, Head]> {
        view::relabel::<HbmTensorView<_, Chip, m![Cache # ({ Symbol<Reach> }), KvHeads, Head]>, _>(
            view::tile::<
                m![{ Symbol<Reach> }],
                128,
                m![{ Symbol<Reach> } = 128 # ({ Symbol<Reach> }), KvHeads, Head],
                _,
            >(tensor.view(), row),
        )
    }

    #[inline(always)]
    fn diagonal<const C: Config>(
        device: &mut Device,
        causal: &Causal,
    ) -> DmTensor<i8, Chip, Cluster, Slice<C>, m![Row % 8, Cache]> {
        contramap::<
            DmTensor<i8, Chip, Cluster, Slice<C>, m![Row % 8, Cache]>,
            { Transport::Tdma },
            (),
            _,
        >(device, causal)
    }

    #[inline(always)]
    fn register_keys<const C: Config, E: M>(
        device: &mut Device,
        keys: DmTensorView<'_, bf16, Chip, Cluster, Switched, E>,
    ) -> KeysTrf<C> {
        contramap::<
            TrfTensor<_, _, _, _, _, _>,
            { Transport::Switch(Tu::Sub) },
            Packets<
                m![
                    Cache % 8,
                    Head % 32 / 16,
                    Cache / 8 % 8,
                    Cache / 64,
                    Head / 32
                ],
                m![Head % 16],
                m![Head % 16],
                m![Cache % 8, Head % 32 / 16],
                m![Head % 16],
            >,
            _,
        >(
            device,
            (
                keys,
                SwitchConfig::Broadcast01 {
                    slice1: 8,
                    slice0: 8,
                    time0: 1,
                },
            ),
        )
    }

    #[inline(always)]
    fn fill_keys<const C: Config, E: M>(
        device: &mut Device,
        keys: DmTensorView<'_, bf16, Chip, Cluster, KeyStage, E>,
    ) -> KeysTrf<C> {
        let keys: DmTensor<bf16, Chip, Cluster, Switched, m![Cache % 8, Head % 32]> =
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Switch(Tu::Main) }, SwitchPanel, _>(
                &mut *device,
                (keys, SWITCH_PANEL),
            );
        register_keys::<C, _>(device, keys.view())
    }

    #[inline(always)]
    fn load_keys<const C: Config, K: M>(
        device: &mut Device,
        keys: HbmTensorView<'_, bf16, Chip, K>,
    ) -> KeysTrf<C> {
        let keys = contramap::<
            DmTensor<bf16, Chip, Cluster, KeyStage, m![Cache % 2, Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, keys);
        fill_keys::<C, _>(device, keys.view())
    }

    #[inline(always)]
    fn load_kept_key<const C: Config>(
        device: &mut Device,
        key: &KvRowsHbm,
        start: usize,
        kept_keys: &mut DmTensor<bf16, Chip, Cluster, Switched, m![Span1024, Cache % 8, Head % 32]>,
        slot: usize,
        s: usize,
    ) -> KeysTrf<C> {
        let staged = contramap::<
            DmTensor<bf16, Chip, Cluster, KeyStage, m![Cache % 2, Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, fresh_slice(key, start + s * 128));
        contramap::<
            DmTensor<bf16, Chip, Cluster, Switched, m![1]>,
            { Transport::Switch(Tu::Main) },
            SwitchPanel,
            _,
        >(
            device,
            (
                staged.view(),
                SWITCH_PANEL,
                view::tile::<m![Span1024], 1, m![{ PanelSlot<Span1024> }, Cache % 8, Head % 32], _>(
                    kept_keys.view_mut(),
                    slot + s,
                ),
            ),
        );
        register_keys::<C, _>(
            device,
            view::tile::<m![Span1024], 1, m![{ PanelOf<Span1024> }, Cache % 8, Head % 32], _>(
                kept_keys.view(),
                slot + s,
            ),
        )
    }

    #[inline(always)]
    fn stage_values<V: M, O: M>(
        device: &mut Device,
        values: HbmTensorView<'_, bf16, Chip, V>,
        output: DmTensorViewMut<'_, bf16, Chip, Cluster, ValueSlice, O>,
    ) {
        let values = contramap::<
            DmTensor<bf16, Chip, Cluster, ValueStage, m![Cache % 2, Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, values);
        contramap::<
            DmTensor<_, _, _, ValueSlice, m![1]>,
            { Transport::Switch(Tu::Main) },
            Packets<
                m![Cache % 2, Cache % 16 / 2],
                m![Head % 16],
                m![Head % 16],
                m![Cache % 2, Head / 16],
                m![Head % 16],
            >,
            _,
        >(
            &mut *device,
            (
                values.view(),
                SwitchConfig::InterTranspose {
                    slice1: 8,
                    slice0: 8,
                    time0: 1,
                },
                output,
            ),
        );
    }

    #[inline(always)]
    fn register_values<const C: Config, E: M>(
        device: &mut Device,
        values: DmTensorView<'_, bf16, Chip, Cluster, ValueSlice, E>,
    ) -> ValuesTrf<C> {
        contramap::<
            TrfTensor<_, _, _, _, _, _>,
            { Transport::Switch(Tu::Sub) },
            Packets<
                m![Head % 8, Head % 16 / 8, Head / 16, Cache / 16],
                m![Cache % 16],
                m![Cache % 16],
                m![Head % 8, Head % 16 / 8],
                m![Cache % 16],
            >,
            _,
        >(
            device,
            (
                values,
                SwitchConfig::Broadcast01 {
                    slice1: 8,
                    slice0: 8,
                    time0: 1,
                },
            ),
        )
    }

    #[inline(always)]
    fn fill_values<const C: Config, E: M>(
        device: &mut Device,
        values: DmTensorView<'_, bf16, Chip, Cluster, ValueSlice, E>,
    ) -> ValuesTrf<C> {
        let values: DmTensor<bf16, Chip, Cluster, ValueSlice, m![Head % 16, Cache % 16]> =
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Te(Tu::Main) }, TransposeTile, _>(
                &mut *device,
                values,
            );
        register_values::<C, _>(device, values.view())
    }

    #[inline(always)]
    fn load_values<const C: Config, V: M>(
        device: &mut Device,
        values: HbmTensorView<'_, bf16, Chip, V>,
    ) -> ValuesTrf<C> {
        let mut staged = alloc::<StagedVal>();
        stage_values(device, values, staged.view_mut());
        fill_values::<C, _>(device, staged.view())
    }

    #[inline(always)]
    fn load_kept_value<const C: Config>(
        device: &mut Device,
        (value, causal): (&KvRowsHbm, &Causal),
        (start, cut_flag, last_row): (usize, usize, usize),
        kept_vals: &mut DmTensor<
            bf16,
            Chip,
            Cluster,
            ValueSlice,
            m![Span1024, Head % 16, Cache % 16],
        >,
        slot: usize,
        s: usize,
    ) -> ValuesTrf<C> {
        let values = fresh_slice(value, start + s * 128);
        let mut staged = alloc::<StagedVal>();
        stage_values(device, values.clone(), staged.view_mut());
        for _ in 0..cut_flag {
            let zeroed = cut_values(&mut *device, values.clone(), (causal, last_row));
            stage_values(device, zeroed.view(), staged.view_mut());
        }
        contramap::<DmTensor<_, _, _, _, m![1]>, { Transport::Te(Tu::Main) }, TransposeTile, _>(
            device,
            (
                staged.view(),
                view::tile::<m![Span1024], 1, m![{ PanelSlot<Span1024> }, Head % 16, Cache % 16], _>(
                    kept_vals.view_mut(),
                    slot + s,
                ),
            ),
        );
        register_values::<C, _>(
            device,
            view::tile::<m![Span1024], 1, m![{ PanelOf<Span1024> }, Head % 16, Cache % 16], _>(
                kept_vals.view(),
                slot + s,
            ),
        )
    }

    #[inline(always)]
    fn end_mask(device: &mut Device, distance: &Distance) -> Ended {
        let distance: VrfTensor<i32, Chip, Cluster, DmSlices, m![Cache % Block, 1 # 8]> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                distance.view(),
            );
        let mut zeros: DmTensor<i32, Chip, Cluster, DmSlices, m![Cache % Block, Head]> = dm();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            (Fill::<0>, zeros.view_mut()),
        );
        let expanded: DmTensor<i32, Chip, Cluster, DmSlices, m![Cache % Block, Head]> = zip_with(
            device,
            ZipWith::<DmTensor<i32, _, _, _, _>>::words(|x, distance| x.add_sat(distance)),
            (zeros.view(), &distance),
        );
        map(
            device,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Less(0i32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            expanded.view(),
        )
    }

    #[inline(always)]
    fn zero_tokens(device: &mut Device, tokens: &Tokens, ended: &Ended) -> CachePanel {
        let zeroed: Tokens = zip_with(
            device,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, ended| {
                x.tagged(ended).and(tag::imm(CLEARED, 0.0f32))
            }),
            (tokens.view(), ended),
        );
        let mut output = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(device, (zeroed.view(), output.view_mut()));
        output
    }

    #[inline(always)]
    fn cut_values<V: M>(
        device: &mut Device,
        values: HbmTensorView<'_, bf16, Chip, V>,
        (causal, last): (&Causal, usize),
    ) -> CachePanel {
        let tokens = contramap::<Tokens, { Transport::Tdma }, (), _>(device, values);
        let past = contramap::<
            DmTensor<i8, Chip, Cluster, DmSlices, m![Cache % Block]>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::tile::<m![Row], 1, m![Row = 1 # Row, Cache], _>(causal.view(), last),
        );
        let distance: Distance = map(
            &mut *device,
            Map::<DmTensor<i32, _, _, _, _>, Packets<m![Cache % Block / 8], m![Cache % 8]>>::words(
                |x| x.sub_sat(1i32),
            ),
            past.view(),
        );
        let ended = end_mask(device, &distance);
        zero_tokens(device, &tokens, &ended)
    }

    #[inline(always)]
    fn score_unit<const C: Config, Q: M, E: M>(
        device: &mut Device,
        projected: DmTensorView<'_, bf16, Chip, Cluster, Slice<C>, Q>,
        key: &KeysTrf<C>,
        output: DmTensorViewMut<'_, f32, Chip, Cluster, Slice<C>, E>,
    ) {
        type Tiles = m![Row % 8 / 2, Cache / 8 % 8];
        contract(
            device,
            Contract::<
                DmTensor<f32, Chip, Cluster, Slice<C>, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![{ Tiles }, Head / 16, Row % 2],
                        m![Head % 16],
                        m![Head % 16],
                        m![{ Tiles }, Head / 16],
                        m![Row % 2, Head % 16],
                    >,
                    Packets<m![{ Tiles }, Head / 16, Cache / 64], m![Row % 2, Head % 16]>,
                    Packets<m![{ Tiles }, Cache / 64], m![Row % 2]>,
                    Packets<m![{ Tiles }, Cache / 64, Row % 2], m![Cache % 8]>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain().fp(|x| x.mul(ATTN_SCALE))
            }),
            (projected, key, output),
        );
    }

    #[inline(always)]
    fn score_each<const C: Config, T: AxisName, Q: M, E: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip, Cluster, Slice<C>, Q>,
        key: &KeysTrf<C>,
        scores: DmTensorViewMut<'_, f32, Chip, Cluster, Slice<C>, E>,
    ) {
        contract(
            device,
            Contract::<
                DmTensor<f32, Chip, Cluster, Slice<C>, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![{ Symbol<T> }, Row % 8 / 2, Cache / 8 % 8, Head / 16, Row % 2],
                        m![Head % 16],
                        m![Head % 16],
                        m![{ Symbol<T> }, Row % 8 / 2, Cache / 8 % 8, Head / 16],
                        m![Row % 2, Head % 16],
                    >,
                    Packets<
                        m![{ Symbol<T> }, Row % 8 / 2, Cache / 8 % 8, Head / 16, Cache / 64],
                        m![Row % 2, Head % 16],
                    >,
                    Packets<m![{ Symbol<T> }, Row % 8 / 2, Cache / 8 % 8, Cache / 64], m![Row % 2]>,
                    Packets<
                        m![{ Symbol<T> }, Row % 8 / 2, Cache / 8 % 8, Cache / 64, Row % 2],
                        m![Cache % 8],
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain().fp(|x| x.mul(ATTN_SCALE))
            }),
            (query, key, scores),
        );
    }

    #[inline(always)]
    fn score_at<const C: Config, Span: AxisName, T: AxisName, Q: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip, Cluster, Slice<C>, Q>,
        key: &KeysTrf<C>,
        scores: &mut PanelScores<C, Span, T>,
        s: usize,
    ) {
        score_each::<C, T, _, _>(
            device,
            query,
            key,
            view::tile::<
                m![{ Symbol<Span> }],
                1,
                m![{ Symbol<T> }, Row % 8, { PanelSlot<Span> }, Cache],
                _,
            >(scores.view_mut(), s),
        );
    }

    #[inline(always)]
    fn tail_score<const C: Config, R: AxisName, const N: usize>(
        device: &mut Device,
        queries: &QueryGroup<C, TileGroup>,
        key: &KeysTrf<C>,
        scores: &mut PanelScores<C, Span512, TileGroup>,
        s: usize,
    ) {
        score_each::<C, R, _, _>(
            device,
            view::relabel::<
                DmTensorView<
                    _,
                    Chip,
                    Cluster,
                    Slice<C>,
                    m![{ Symbol<R> } # ({ Symbol<TileGroup> }), Row % 8, Head],
                >,
                _,
            >(view::tile::<
                m![{ Symbol<TileGroup> }],
                N,
                m![{ Symbol<TileGroup> } = { N } # ({ Symbol<TileGroup> }), Row % 8, Head],
                _,
            >(queries.view(), s)),
            key,
            view::relabel::<
                DmTensorViewMut<
                    _,
                    Chip,
                    Cluster,
                    Slice<C>,
                    m![
                        { Symbol<R> } #{!} ({ Symbol<TileGroup> }),
                        Row % 8,
                        { PanelSlot<Span512> },
                        Cache
                    ],
                >,
                _,
            >(view::tile::<
                m![{ Symbol<TileGroup> }],
                N,
                m![
                    { Symbol<TileGroup> } = { N } #{!} ({ Symbol<TileGroup> }),
                    Row % 8,
                    { PanelSlot<Span512> },
                    Cache
                ],
                _,
            >(
                view::tile::<
                    m![Span512],
                    1,
                    m![{ Symbol<TileGroup> }, Row % 8, { PanelSlot<Span512> }, Cache],
                    _,
                >(scores.view_mut(), s),
                s,
            )),
        );
    }

    #[inline(always)]
    fn score_block<
        const C: Config,
        Span: AxisName,
        T: AxisName,
        F: FnMut(&mut Device, usize) -> KeysTrf<C>,
    >(
        device: &mut Device,
        (mut key, mut fill, first): (KeysTrf<C>, F, usize),
        queries: &QueryGroup<C, T>,
        scores: &mut PanelScores<C, Span, T>,
    ) {
        #[unroll]
        for s in 1..Span::SIZE {
            let next = fill(device, first + s);
            score_at::<C, Span, T, _>(device, queries.view(), &key, &mut *scores, s - 1);
            key = next;
        }
        score_at::<C, Span, T, _>(device, queries.view(), &key, scores, Span::SIZE - 1);
    }

    #[inline(always)]
    fn weigh_each<const C: Config, T: AxisName, Q: M, E: M>(
        device: &mut Device,
        probabilities: DmTensorView<'_, bf16, Chip, Cluster, Slice<C>, Q>,
        value: &ValuesTrf<C>,
        partials: DmTensorViewMut<'_, f32, Chip, Cluster, Slice<C>, E>,
    ) {
        contract(
            device,
            Contract::<
                DmTensor<f32, Chip, Cluster, Slice<C>, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![{ Symbol<T> }, Row % 2, Head / 32, Cache / 8, Row % 8 / 4],
                        m![Row % 4 / 2, Cache % 8],
                        m![Row % 4 / 2, Cache % 8],
                        m![{ Symbol<T> }, Row % 2, Head / 32, Cache / 8],
                        m![Row % 8 / 2, Cache % 8],
                    >,
                    Packets<
                        m![{ Symbol<T> }, Row % 2, Head / 32, Cache / 8, Head % 32 / 8],
                        m![Row % 8 / 2, Cache % 8],
                    >,
                    Packets<m![{ Symbol<T> }, Row % 2, Head / 32, Head % 32 / 8], m![Row % 8 / 2]>,
                    Packets<
                        m![{ Symbol<T> }, Row % 2, Head / 32, Head % 32 / 8, Head % 8],
                        m![Row % 8 / 2 # 8],
                        Turned<m![{ Symbol<T> }, Row % 2, Head / 2, Row % 8 / 2], m![Head % 2]>,
                    >,
                >,
            >::then(LaneMode::Sequential, |x| x.plain()),
            (probabilities, value, partials),
        );
    }

    #[inline(always)]
    fn weigh_at<const C: Config, Span: AxisName, T: AxisName>(
        device: &mut Device,
        probabilities: &DmTensorView<
            '_,
            bf16,
            Chip,
            Cluster,
            Slice<C>,
            m![{ Symbol<T> }, Row % 8, { Symbol<Span> }, Cache],
        >,
        value: &ValuesTrf<C>,
        partials: &mut Partials<C, Span, T>,
        s: usize,
    ) {
        weigh_each::<C, T, _, _>(
            device,
            view::tile::<
                m![{ Symbol<Span> }],
                1,
                m![{ Symbol<T> }, Row % 8, { PanelOf<Span> }, Cache],
                _,
            >(probabilities.clone(), s),
            value,
            view::tile::<
                m![{ Symbol<Span> }],
                1,
                m![{ Symbol<T> }, { PanelSlot<Span> }, Row % 8, Head],
                _,
            >(partials.view_mut(), s),
        );
    }

    #[inline(always)]
    fn tail_weigh<const C: Config, R: AxisName, const N: usize>(
        device: &mut Device,
        probabilities: &DmTensorView<
            '_,
            bf16,
            Chip,
            Cluster,
            Slice<C>,
            m![{ Symbol<TileGroup> }, Row % 8, Span512, Cache],
        >,
        value: &ValuesTrf<C>,
        partials: &mut Partials<C, Span512, TileGroup>,
        s: usize,
    ) {
        weigh_each::<C, R, _, _>(
            device,
            view::relabel::<
                DmTensorView<
                    _,
                    Chip,
                    Cluster,
                    Slice<C>,
                    m![
                        { Symbol<R> } # ({ Symbol<TileGroup> }),
                        Row % 8,
                        { PanelOf<Span512> },
                        Cache
                    ],
                >,
                _,
            >(view::tile::<
                m![{ Symbol<TileGroup> }],
                N,
                m![
                    { Symbol<TileGroup> } = { N } # ({ Symbol<TileGroup> }),
                    Row % 8,
                    { PanelOf<Span512> },
                    Cache
                ],
                _,
            >(
                view::tile::<
                    m![Span512],
                    1,
                    m![{ Symbol<TileGroup> }, Row % 8, { PanelOf<Span512> }, Cache],
                    _,
                >(probabilities.clone(), s),
                s,
            )),
            value,
            view::relabel::<
                DmTensorViewMut<
                    _,
                    Chip,
                    Cluster,
                    Slice<C>,
                    m![
                        { Symbol<R> } #{!} ({ Symbol<TileGroup> }),
                        { PanelSlot<Span512> },
                        Row % 8,
                        Head
                    ],
                >,
                _,
            >(view::tile::<
                m![{ Symbol<TileGroup> }],
                N,
                m![
                    { Symbol<TileGroup> } = { N } #{!} ({ Symbol<TileGroup> }),
                    { PanelSlot<Span512> },
                    Row % 8,
                    Head
                ],
                _,
            >(
                view::tile::<
                    m![Span512],
                    1,
                    m![{ Symbol<TileGroup> }, { PanelSlot<Span512> }, Row % 8, Head],
                    _,
                >(partials.view_mut(), s),
                s,
            )),
        );
    }

    #[inline(always)]
    fn weigh_block<
        const C: Config,
        Span: AxisName,
        Keys: AxisName,
        T: AxisName,
        F: FnMut(&mut Device, usize) -> ValuesTrf<C>,
    >(
        device: &mut Device,
        mut fill: F,
        probabilities: &Probabilities<C, Keys, T>,
    ) -> Partials<C, Span, T> {
        let probabilities = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster,
                Slice<C>,
                m![{ Symbol<T> }, Row % 8, { Symbol<Span> }, Cache],
            >,
            _,
        >(probabilities.view());
        let mut partials = alloc::<Partials<C, Span, T>>();
        let mut value = fill(device, 0);
        #[unroll]
        for s in 1..Span::SIZE {
            let next = fill(device, s);
            weigh_at::<C, Span, T>(device, &probabilities, &value, &mut partials, s - 1);
            value = next;
        }
        weigh_at::<C, Span, T>(
            device,
            &probabilities,
            &value,
            &mut partials,
            Span::SIZE - 1,
        );
        partials
    }

    #[inline(always)]
    fn weigh_unit<const C: Config, P: M>(
        device: &mut Device,
        probabilities: DmTensorView<'_, bf16, Chip, Cluster, Slice<C>, P>,
        value: &ValuesTrf<C>,
    ) -> TilePartial<C> {
        let mut output = alloc::<TilePartial<C>>();
        contract(
            device,
            Contract::<
                TilePartial<C>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![Row % 2, Head / 32, Cache / 8, Row % 8 / 4],
                        m![Row % 4 / 2, Cache % 8],
                        m![Row % 4 / 2, Cache % 8],
                        m![Row % 2, Head / 32, Cache / 8],
                        m![Row % 8 / 2, Cache % 8],
                    >,
                    Packets<
                        m![Row % 2, Head / 32, Cache / 8, Head % 32 / 8],
                        m![Row % 8 / 2, Cache % 8],
                    >,
                    Packets<m![Row % 2, Head / 32, Head % 32 / 8], m![Row % 8 / 2]>,
                    Packets<
                        m![Row % 2, Head / 32, Head % 32 / 8, Head % 8],
                        m![Row % 8 / 2 # 8],
                        Turned<m![Row % 2, Head / 2, Row % 8 / 2], m![Head % 2]>,
                    >,
                >,
            >::then(LaneMode::Sequential, |x| x.plain()),
            (probabilities, value, output.view_mut()),
        );
        output
    }

    #[inline(always)]
    fn operand<const C: Config, E: M>(
        device: &mut Device,
        value: DmTensorView<'_, f32, Chip, Cluster, Slice<C>, E>,
    ) -> ScalarVrf<C> {
        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(device, value)
    }

    #[inline(always)]
    fn maximum<const C: Config, K: AxisName, Q: M>(
        device: &mut Device,
        scores: DmTensorView<'_, f32, Chip, Cluster, Slice<C>, Q>,
    ) -> ScalarVrf<C> {
        reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                ScalarVrf<C>,
                Along<
                    K,
                    Packets<m![Row % 8, { Symbol<K> } / 8], m![{ Symbol<K> } % 8]>,
                    m![Row % 8],
                >,
            >::on(|x| x.fours(), |m| m.pad()),
            scores,
        )
    }

    #[inline(always)]
    fn lse<const C: Config, Q: M, L: M>(
        device: &mut Device,
        (total, top): (
            DmTensorView<'_, f32, Chip, Cluster, Slice<C>, Q>,
            &ScalarVrf<C>,
        ),
        out: DmTensorViewMut<'_, f32, Chip, Cluster, Slice<C>, L>,
    ) {
        zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, m![Row % 8, 1 # 8]>>::eights(|x, top| {
                x.plain().first().ln().add(top).pad()
            }),
            (total, top, out),
        );
    }

    #[inline(always)]
    fn softmax<const C: Config>(
        device: &mut Device,
        scores: DmTensorView<'_, f32, Chip, Cluster, Slice<C>, m![Row % 8, Cache]>,
    ) -> (
        DmTensor<bf16, Chip, Cluster, Slice<C>, m![Row % 8, Cache]>,
        LocalDm<C>,
    ) {
        let mut probabilities = dm();
        let mut out_lse = alloc::<LocalDm<C>>();
        let max = maximum::<C, Cache, _>(device, scores.clone());
        let exponent: DmTensor<f32, Chip, Cluster, Slice<C>, m![Row % 8, Cache]> = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, max| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .fp(|x| x.sub(tag::reg(CLEARED, max)).exp())
            }),
            (scores, &max),
        );
        let total: LocalDm<C> = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                LocalDm<C>,
                Along<Cache, Packets<m![Row % 8, Cache / 8], m![Cache % 8]>, m![Row % 8]>,
            >::on(|x| x.fours(), |s| s.pad().max(1e-30f32)),
            exponent.view(),
        );
        lse::<C, _, _>(device, (total.view(), &max), out_lse.view_mut());
        let divisor = operand::<C, _>(device, total.view());
        zip_with(
            device,
            ZipWith::<DmTensor<bf16, _, _, _, m![Row % 8, Cache]>>::on(|x, divisor| x.div(divisor)),
            (exponent.view(), &divisor, probabilities.view_mut()),
        );
        (probabilities, out_lse)
    }

    #[inline(always)]
    fn add_total<const C: Config, K: AxisName, T: AxisName, Q: M>(
        device: &mut Device,
        exponent: DmTensorView<'_, bf16, Chip, Cluster, Slice<C>, Q>,
        total: &mut Running<C, T>,
        t: usize,
    ) {
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                LocalDm<C>,
                Along<
                    K,
                    Packets<
                        m![Row % 8, { Symbol<K> } / 8],
                        m![{ Symbol<K> } % 8],
                        m![{ Symbol<K> } % 8],
                        m![Row % 8, { Symbol<K> } / 16],
                        m![{ Symbol<K> } % 16],
                    >,
                    m![Row % 8],
                >,
            >::on(|x| x.fours(), |s| s.pad().max(1e-30f32)),
            (
                exponent,
                view::tile::<m![{ Symbol<T> }], 1, TileStatSlot<T>, _>(total.view_mut(), t),
            ),
        );
    }

    #[inline(always)]
    fn exponents<const C: Config, K: AxisName, T: AxisName, O: M>(
        device: &mut Device,
        (scores, top): (
            DmTensorView<
                '_,
                f32,
                Chip,
                Cluster,
                Slice<C>,
                m![{ Symbol<T> }, Row % 8, { Symbol<K> }],
            >,
            &ScalarVrf<C>,
        ),
        exponent: DmTensorViewMut<'_, bf16, Chip, Cluster, Slice<C>, O>,
        t: usize,
    ) {
        zip_with(
            device,
            ZipWith::<DmTensor<bf16, _, _, _, m![Row % 8, { Symbol<K> }]>>::eights(|x, top| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .fp(|x| x.sub(tag::reg(CLEARED, top)).exp())
            }),
            (
                view::tile::<m![{ Symbol<T> }], 1, m![{ TileOf<T> }, Row % 8, { Symbol<K> }], _>(
                    scores, t,
                ),
                top,
                exponent,
            ),
        );
    }

    #[inline(always)]
    fn exponentiate<const C: Config, K: AxisName, T: AxisName>(
        device: &mut Device,
        input: (
            DmTensorView<
                '_,
                f32,
                Chip,
                Cluster,
                Slice<C>,
                m![{ Symbol<T> }, Row % 8, { Symbol<K> }],
            >,
            &ScalarVrf<C>,
        ),
        (exponent, total): (
            &mut DmTensor<bf16, Chip, Cluster, Slice<C>, m![{ Symbol<T> }, Row % 8, { Symbol<K> }]>,
            &mut Running<C, T>,
        ),
        t: usize,
    ) {
        let slot = view::tile::<m![{ Symbol<T> }], 1, m![{ TileSlot<T> }, Row % 8, { Symbol<K> }], _>(
            exponent.view_mut(),
            t,
        );
        exponents::<C, K, T, _>(device, input, slot, t);
        add_total::<C, K, T, _>(
            device,
            view::tile::<m![{ Symbol<T> }], 1, m![{ TileOf<T> }, Row % 8, { Symbol<K> }], _>(
                exponent.view(),
                t,
            ),
            total,
            t,
        );
    }

    #[inline(always)]
    fn lead_keys<
        'a,
        const C: Config,
        K: AxisName,
        const KEYS: usize,
        D: Scalar,
        T: AxisName,
        W: AxisName,
    >(
        row: DmTensorView<
            'a,
            D,
            Chip,
            Cluster,
            Slice<C>,
            m![{ Symbol<T> }, Row % 8, { Symbol<W> }],
        >,
        t: usize,
    ) -> DmTensorView<
        'a,
        D,
        Chip,
        Cluster,
        Slice<C>,
        m![{ TileOf<T> }, Row % 8, { Symbol<K> } # ({ Symbol<W> })],
    > {
        view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster,
                Slice<C>,
                m![{ TileOf<T> }, Row % 8, { Symbol<K> } # ({ Symbol<W> })],
            >,
            _,
        >(view::tile::<
            m![{ Symbol<W> }],
            KEYS,
            m![{ TileOf<T> }, Row % 8, { Symbol<W> } = { KEYS } # ({ Symbol<W> })],
            _,
        >(
            view::tile::<m![{ Symbol<T> }], 1, m![{ TileOf<T> }, Row % 8, { Symbol<W> }], _>(
                row, t,
            ),
            0,
        ))
    }

    #[inline(always)]
    fn causal_softmax<
        const C: Config,
        K: AxisName,
        const KEYS: usize,
        W: AxisName,
        T: AxisName,
        L: M,
    >(
        device: &mut Device,
        (scores, mask): (
            DmTensorView<
                '_,
                f32,
                Chip,
                Cluster,
                Slice<C>,
                m![{ Symbol<T> }, Row % 8, { Symbol<W> }],
            >,
            DmTensorView<
                '_,
                i8,
                Chip,
                Cluster,
                Slice<C>,
                m![{ Symbol<T> }, Row % 8, { Symbol<W> }],
            >,
        ),
        (exponent, total, out_lse): (
            &mut DmTensor<bf16, Chip, Cluster, Slice<C>, m![{ Symbol<T> }, Row % 8, { Symbol<W> }]>,
            &mut Running<C, T>,
            DmTensorViewMut<'_, f32, Chip, Cluster, Slice<C>, L>,
        ),
        t: usize,
    ) {
        let visible: VrfTensor<i4, Chip, Cluster, Slice<C>, m![Row % 8, { Symbol<K> }]> = map(
            device,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Equal(0i32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            lead_keys::<C, K, KEYS, _, _, _>(mask, t),
        );
        let top: ScalarVrf<C> = reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                ScalarVrf<C>,
                Along<
                    K,
                    Packets<m![Row % 8, { Symbol<K> } / 8], m![{ Symbol<K> } % 8]>,
                    m![Row % 8],
                >,
            >::untagged(
                |x| {
                    x.tagged(&visible)
                        .and(tag::imm(CLEARED, 0.0f32))
                        .fours()
                        .add(tag::imm(CLEARED, f32::NEG_INFINITY))
                },
                |m| m.pad(),
            ),
            lead_keys::<C, K, KEYS, _, _, _>(scores.clone(), t),
        );
        zip_with(
            device,
            ZipWith::<DmTensor<bf16, _, _, _, m![Row % 8, { Symbol<K> }]>>::eights(
                |x, (visible, top)| {
                    x.tagged(visible).and(tag::imm(CLEARED, 0.0f32)).fp(|x| {
                        x.sub(tag::imm(CLEARED, f32::INFINITY).rf(ADMITTED.into(), top))
                            .exp()
                    })
                },
            ),
            (
                lead_keys::<C, K, KEYS, _, _, _>(scores, t),
                (&visible, &top),
                view::relabel::<
                    DmTensorViewMut<
                        _,
                        Chip,
                        Cluster,
                        Slice<C>,
                        m![{ TileSlot<T> }, Row % 8, { Symbol<K> } #{!} ({ Symbol<W> })],
                    >,
                    _,
                >(view::tile::<
                    m![{ Symbol<W> }],
                    KEYS,
                    m![{ TileSlot<T> }, Row % 8, { Symbol<W> } = { KEYS } #{!} ({ Symbol<W> })],
                    _,
                >(
                    view::tile::<
                        m![{ Symbol<T> }],
                        1,
                        m![{ TileSlot<T> }, Row % 8, { Symbol<W> }],
                        _,
                    >(exponent.view_mut(), t),
                    0,
                )),
            ),
        );
        add_total::<C, K, T, _>(
            device,
            lead_keys::<C, K, KEYS, _, _, _>(exponent.view(), t),
            &mut *total,
            t,
        );
        lse::<C, _, _>(
            device,
            (
                view::tile::<m![{ Symbol<T> }], 1, TileStat<T>, _>(total.view(), t),
                &top,
            ),
            out_lse,
        );
    }

    #[inline(always)]
    fn totals<const C: Config, Keys: AxisName, T: AxisName>(
        device: &mut Device,
        probabilities: &Probabilities<C, Keys, T>,
    ) -> Running<C, T> {
        let mut ones = dm::<bf16, Chip, Cluster, Slice<C>, m![{ Symbol<Keys> } % 32]>();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            (
                Fill::<{ bf16::from_f32(1.0).to_bits() as u32 }>,
                ones.view_mut(),
            ),
        );
        let ones: TrfTensor<bf16, Chip, Cluster, Slice<C>, m![1], m![{ Symbol<Keys> } % 32]> =
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                ones.view(),
            );
        let mut total = alloc::<Running<C, T>>();
        contract(
            device,
            Contract::<
                Running<C, T>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![
                            { Symbol<T> },
                            Row % 8,
                            { Symbol<Keys> } / 32,
                            { Symbol<Keys> } % 32 / 16
                        ],
                        m![{ Symbol<Keys> } % 16],
                        m![{ Symbol<Keys> } % 16],
                        m![{ Symbol<T> }, Row % 8, { Symbol<Keys> } / 32],
                        m![{ Symbol<Keys> } % 32],
                    >,
                    Packets<
                        m![{ Symbol<T> }, Row % 8, { Symbol<Keys> } / 32],
                        m![{ Symbol<Keys> } % 32],
                    >,
                    Packets<m![{ Symbol<T> }, Row % 8], m![1]>,
                    Packets<m![{ Symbol<T> }, Row % 8], m![1 # 8]>,
                >,
            >::then(LaneMode::Sequential, |x| x.plain()),
            (probabilities.view(), &ones, total.view_mut()),
        );
        total
    }

    #[inline(always)]
    fn seed_lead<const C: Config, S: AxisName, const PANELS: usize, W: AxisName, T: AxisName>(
        device: &mut Device,
        carry: &mut Carry<C, T>,
        partials: &Partials<C, W, T>,
        total: &Running<C, T>,
        t: usize,
    ) {
        let total = operand::<C, _>(
            device,
            view::tile::<m![{ Symbol<T> }], 1, TileStat<T>, _>(total.view(), t),
        );
        let panels = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster,
                Slice<C>,
                m![{ TileOf<T> }, { Symbol<S> } # ({ Symbol<W> }), Row % 8, Head],
            >,
            _,
        >(view::tile::<
            m![{ Symbol<W> }],
            PANELS,
            m![{ TileOf<T> }, { Symbol<W> } = { PANELS } # ({ Symbol<W> }), Row % 8, Head],
            _,
        >(
            view::tile::<m![{ Symbol<T> }], 1, m![{ TileOf<T> }, { Symbol<W> }, Row % 8, Head], _>(
                partials.view(),
                t,
            ),
            0,
        ));
        reduce(
            device,
            PanelSum::<C, S>::on(|x| x.fours(), |sum| sum.div(&total).eights()),
            (
                panels,
                view::tile::<m![{ Symbol<T> }], 1, TileRowSlot<T>, _>(carry.view_mut(), t),
            ),
        );
    }

    #[inline(always)]
    fn absorb<const C: Config, S: AxisName, T: AxisName>(
        device: &mut Device,
        (carry, running): (&mut Carry<C, T>, &mut Running<C, T>),
        partials: &Partials<C, S, T>,
        total: &Running<C, T>,
    ) {
        let held: StatVrf<C, T> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                running.view(),
            );
        let mass: Running<C, T> = map(
            device,
            Map::<DmTensor<f32, _, _, _, _>>::eights(|x| x.plain().plus(1.0f32)),
            total.view(),
        );
        zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, m![{ Symbol<T> }, Row % 8, 1 # 8]>>::eights(
                |x, held| x.plain().first().ln().add(held).pad(),
            ),
            (mass.view(), &held, running.view_mut()),
        );
        let kept: Running<C, T> = map(
            device,
            Map::<DmTensor<f32, _, _, _, _>>::eights(|x| x.plain().first().ln().neg_exp().pad()),
            mass.view(),
        );
        #[unroll]
        for t in 0..T::SIZE {
            let kept = operand::<C, _>(
                device,
                view::tile::<m![{ Symbol<T> }], 1, TileStat<T>, _>(kept.view(), t),
            );
            let old: VrfTensor<f32, Chip, Cluster, Slice<C>, m![Row % 8, Head]> = map(
                device,
                Map::<VrfTensor<f32, _, _, _, _>, Packets<m![Row % 8, Head / 8], m![Head % 8]>>::fours(
                    |x| x.mul(&kept),
                ),
                view::tile::<m![{ Symbol<T> }], 1, TileRows<T>, _>(carry.view(), t),
            );
            let divisor = operand::<C, _>(
                device,
                view::tile::<m![{ Symbol<T> }], 1, TileStat<T>, _>(mass.view(), t),
            );
            reduce(
                device,
                PanelSum::<C, S>::on(|x| x.fours(), |sum| sum.div(&divisor).eights().plus(&old)),
                (
                    view::tile::<
                        m![{ Symbol<T> }],
                        1,
                        m![{ TileOf<T> }, { Symbol<S> }, Row % 8, Head],
                        _,
                    >(partials.view(), t),
                    view::tile::<m![{ Symbol<T> }], 1, TileRowSlot<T>, _>(carry.view_mut(), t),
                ),
            );
        }
    }

    #[inline(always)]
    fn fold_unit<const C: Config, T: AxisName, P: M, L: M>(
        device: &mut Device,
        (carry, running, at): (&mut Carry<C, T>, &mut Running<C, T>, usize),
        (partial, lse_in): (
            DmTensorView<'_, f32, Chip, Cluster, Slice<C>, P>,
            DmTensorView<'_, f32, Chip, Cluster, Slice<C>, L>,
        ),
    ) {
        let held = operand::<C, _>(
            device,
            view::tile::<m![{ Symbol<T> }], 1, TileStat<T>, _>(running.view(), at),
        );
        let top: ScalarVrf<C> = map(
            device,
            Map::<VrfTensor<f32, _, _, _, _>, Packets<m![Row % 8], m![1 # 8]>>::on(|x| {
                x.max(&held)
            }),
            lse_in.clone(),
        );
        let old_mass: LocalDm<C> = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, top| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .first()
                    .sub(tag::reg(CLEARED, top))
                    .exp()
                    .pad()
            }),
            (
                view::tile::<m![{ Symbol<T> }], 1, TileStat<T>, _>(running.view(), at),
                &top,
            ),
        );
        let new_mass: LocalDm<C> = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, top| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .first()
                    .sub(tag::reg(CLEARED, top))
                    .exp()
                    .pad()
            }),
            (lse_in, &top),
        );
        let mass = operand::<C, _>(device, new_mass.view());
        let sum: LocalDm<C> = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, mass| {
                x.plain().plus(mass).max(1e-30f32)
            }),
            (old_mass.view(), &mass),
        );
        zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, m![Row % 8, 1 # 8]>>::eights(|x, top| {
                x.plain().first().ln().add(top).pad()
            }),
            (
                sum.view(),
                &top,
                view::tile::<m![{ Symbol<T> }], 1, TileStatSlot<T>, _>(running.view_mut(), at),
            ),
        );
        let divisor = operand::<C, _>(device, sum.view());
        let share = |device: &mut Device, m: &LocalDm<C>| -> ScalarVrf<C> {
            map(
                device,
                Map::<VrfTensor<f32, _, _, _, _>, Packets<m![Row % 8], m![1 # 8]>>::on(|x| {
                    x.first().div(&divisor).pad()
                }),
                m.view(),
            )
        };
        let old_share = share(device, &old_mass);
        let old_value: TilePartial<C> = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::on(|x, s| x.mul(s)),
            (
                view::tile::<m![{ Symbol<T> }], 1, TileRows<T>, _>(carry.view(), at),
                &old_share,
            ),
        );
        let new_share = share(device, &new_mass);
        let new_value: TilePartial<C> = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::on(|x, s| x.mul(s)),
            (partial, &new_share),
        );
        let value: VrfTensor<f32, Chip, Cluster, Slice<C>, m![Row % 8, Head]> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                new_value.view(),
            );
        zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, m![Row % 8, Head]>>::eights(|x, value| {
                x.plain().plus(value)
            }),
            (
                old_value.view(),
                &value,
                view::tile::<m![{ Symbol<T> }], 1, TileRowSlot<T>, _>(carry.view_mut(), at),
            ),
        );
    }

    #[inline(always)]
    fn block_entries<Keys: AxisName, Count: AxisName, W: AxisName>(
        table: &Table<W>,
        at: usize,
    ) -> Alias<'_, HbmTensor<i32, Chip, m![{ Symbol<Keys> } / Block]>> {
        view::alias_tile::<
            m![{ Symbol<Count> }],
            1,
            m![{ Symbol<Keys> } / Block],
            m![{ Symbol<Keys> } / Block],
            _,
            _,
            _,
        >(table, at)
    }

    #[inline(always)]
    fn gathered<Keys: AxisName, Count: AxisName, W: AxisName>(
        device: &mut Device,
        (table, pool): (&Table<W>, Layer<&Blocks<KvHeads, Head>>),
        at: usize,
    ) -> InDm<Keys> {
        embedding(
            device,
            GatherRead {
                pool,
                indices: &block_entries::<Keys, Count, W>(table, at),
                output: PhantomData,
            },
        )
    }

    #[inline(always)]
    fn probabilities<
        const C: Config,
        Span: AxisName,
        Keys: AxisName,
        WinSpan: AxisName,
        WinKeys: AxisName,
        WinCount: AxisName,
        T: AxisName,
    >(
        device: &mut Device,
        keys: &StagedKeys<Span>,
        query: &QueryGroup<C, T>,
        running: &Running<C, T>,
    ) -> Probabilities<C, Keys, T> {
        let fill = |device: &mut Device, s| {
            fill_keys::<C, _>(
                device,
                view::tile::<m![{ Symbol<Span> }], 1, m![{ PanelOf<Span> }, Cache % 2, Head], _>(
                    keys.view(),
                    s,
                ),
            )
        };
        let mut probs = alloc::<Probabilities<C, Keys, T>>();
        #[unroll]
        for w in 0..WinCount::SIZE {
            let first = w * WinSpan::SIZE;
            let mut scores = alloc::<PanelScores<C, WinSpan, T>>();
            let key = fill(device, first);
            score_block::<C, WinSpan, T, _>(device, (key, &fill, first), query, &mut scores);
            let rows = view::relabel::<
                DmTensorView<
                    _,
                    Chip,
                    Cluster,
                    Slice<C>,
                    m![{ Symbol<T> }, Row % 8, { Symbol<WinKeys> }],
                >,
                _,
            >(scores.view());
            #[unroll]
            for t in 0..T::SIZE {
                let top = operand::<C, _>(
                    device,
                    view::tile::<m![{ Symbol<T> }], 1, TileStat<T>, _>(running.view(), t),
                );
                let slot = view::tile::<
                    m![{ Symbol<WinCount> }],
                    1,
                    m![
                        { TileSlot<T> },
                        Row % 8,
                        { Symbol<WinCount> } = 1 #{!} ({ Symbol<WinCount> }),
                        { Symbol<WinKeys> }
                    ],
                    _,
                >(
                    view::tile::<
                        m![{ Symbol<T> }],
                        1,
                        m![
                            { TileSlot<T> },
                            Row % 8,
                            { Symbol<WinCount> },
                            { Symbol<WinKeys> }
                        ],
                        _,
                    >(
                        view::relabel::<
                            DmTensorViewMut<
                                _,
                                Chip,
                                Cluster,
                                Slice<C>,
                                m![
                                    { Symbol<T> },
                                    Row % 8,
                                    { Symbol<WinCount> },
                                    { Symbol<WinKeys> }
                                ],
                            >,
                            _,
                        >(probs.view_mut()),
                        t,
                    ),
                    w,
                );
                exponents::<C, WinKeys, T, _>(device, (rows.clone(), &top), slot, t);
            }
        }
        probs
    }

    #[inline(always)]
    fn fold_block<
        const C: Config,
        Span: AxisName,
        Keys: AxisName,
        Count: AxisName,
        WinSpan: AxisName,
        WinKeys: AxisName,
        WinCount: AxisName,
        T: AxisName,
    >(
        device: &mut Device,
        input: (&Table<Windows<C>>, Layer<&Blocks<KvHeads, Head>>),
        at: usize,
        query: &QueryGroup<C, T>,
        (carry, running): (&mut Carry<C, T>, &mut Running<C, T>),
    ) {
        let in_dm = gathered::<Keys, Count, Windows<C>>(device, input, at);
        let rows = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster,
                DmSlices,
                m![{ Symbol<Span> }, Cache % Block, KeyValue, Head],
            >,
            _,
        >(in_dm.view());
        let mut keys = alloc::<StagedKeys<Span>>();
        let mut values =
            dm::<bf16, Chip, Cluster, ValueSlice, m![{ Symbol<Span> }, Cache % 16, Head % 16]>();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![KeyValue],
                    1,
                    m![{ Symbol<Span> }, Cache % Block, KeyValue = 1 # 2, Head],
                    _,
                >(rows.clone(), 0),
                keys.view_mut(),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![KeyValue],
                    1,
                    m![{ Symbol<Span> }, Cache % Block, KeyValue = 1 # 2, Head],
                    _,
                >(rows, 1),
                values.view_mut(),
            ),
        );
        let probs = probabilities::<C, Span, Keys, WinSpan, WinKeys, WinCount, T>(
            device, &keys, query, &*running,
        );
        let partials = weigh_block::<C, Span, Keys, T, _>(
            device,
            |device: &mut Device, s| {
                fill_values::<C, _>(
                    device,
                    view::tile::<
                        m![{ Symbol<Span> }],
                        1,
                        m![{ PanelOf<Span> }, Cache % 16, Head % 16],
                        _,
                    >(values.view(), s),
                )
            },
            &probs,
        );
        let total = totals::<C, Keys, T>(device, &probs);
        absorb::<C, Span, T>(device, (carry, running), &partials, &total);
    }

    #[inline(always)]
    fn fold_full<const C: Config, T: AxisName>(
        device: &mut Device,
        in_dm: &InDm<Keys1024>,
        query: &QueryGroup<C, T>,
        (carry, running): (&mut Carry<C, T>, &mut Running<C, T>),
    ) {
        type RunsSlice = m![KvHeads % 4, Span1024, Cache / 16];
        type DimsTrf<const C: Config> = TrfTensor<
            bf16,
            Chip,
            Cluster,
            Slice<C>,
            m![Head % 8],
            m![Head % 16 / 8, Span1024, Cache],
        >;
        type DimsTile = m![Head / 16 = 1 # 8, Head % 16, Cache % 16];
        type Weighted<const C: Config, T> =
            DmTensor<f32, Chip, Cluster, Slice<C>, m![{ Symbol<T> }, Span128, Row % 8, Head]>;

        let rows = view::relabel::<
            DmTensorView<_, Chip, Cluster, DmSlices, m![Span1024, Cache % Block, KeyValue, Head]>,
            _,
        >(in_dm.view());
        let mut keys = alloc::<StagedKeys<Span1024>>();
        let mut values = dm::<bf16, Chip, Cluster, RunsSlice, m![Cache % 16, Head]>();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<m![KeyValue], 1, m![Span1024, Cache % Block, KeyValue = 1 # 2, Head], _>(
                    rows.clone(),
                    0,
                ),
                keys.view_mut(),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<m![KeyValue], 1, m![Span1024, Cache % Block, KeyValue = 1 # 2, Head], _>(
                    rows, 1,
                ),
                values.view_mut(),
            ),
        );
        let mut transposed =
            dm::<bf16, Chip, Cluster, RunsSlice, m![Head / 16, Head % 16, Cache % 16]>();
        contramap::<
            DmTensor<_, _, _, _, m![Head, Cache % 16]>,
            { Transport::Te(Tu::Main) },
            TeColumns<bf16, m![1], m![Head], m![Cache % 16]>,
            _,
        >(device, (values.view(), transposed.view_mut()));
        let fill_dims = |device: &mut Device,
                         vals: DmTensorView<'_, bf16, Chip, Cluster, RunsSlice, DimsTile>|
         -> DimsTrf<C> {
            contramap::<
                TrfTensor<_, _, _, _, _, _>,
                { Transport::Switch(Tu::Sub) },
                Packets<
                    m![Head % 8, Head % 16 / 8, Span1024, Cache / 16],
                    m![Cache % 16],
                    m![Cache % 16],
                    m![Head % 8, Head % 16 / 8],
                    m![Cache % 16],
                >,
                _,
            >(
                device,
                (
                    vals,
                    SwitchConfig::Broadcast01 {
                        slice1: 8,
                        slice0: 8,
                        time0: 1,
                    },
                ),
            )
        };
        let probs = probabilities::<C, Span1024, Keys1024, Span512, Keys512, ScoreWindows2, T>(
            device, &keys, query, &*running,
        );
        let mut value = fill_dims(
            device,
            view::tile::<m![Head / 16], 1, DimsTile, _>(transposed.view(), 0),
        );
        let panels = view::relabel::<
            DmTensorView<_, Chip, Cluster, Slice<C>, m![{ Symbol<T> }, Row % 8, Span1024, Cache]>,
            _,
        >(probs.view());
        type Pairs<T> = Packets<
            m![{ Symbol<T> }, Row % 8 / 2, Span1024, Cache / 16, Row % 2],
            m![Cache % 16],
            m![Cache % 16],
            m![{ Symbol<T> }, Row % 8 / 2, Span1024, Cache / 16],
            m![Row % 2, Cache % 16],
        >;
        type Products<T> = Packets<
            m![
                { Symbol<T> },
                Row % 8 / 2,
                Span1024,
                Cache / 16,
                Head % 16 / 8
            ],
            m![Row % 2, Cache % 16],
        >;
        type Added<T> = Packets<m![{ Symbol<T> }, Row % 8 / 2, Head % 16 / 8], m![Row % 2]>;
        type Sums<T> = Packets<
            m![{ Symbol<T> }, Row % 8 / 2, Head % 16 / 8, Head % 8],
            m![Row % 2 # 8],
            Turned<m![{ Symbol<T> }, Row % 8 / 2, Head % 16 / 2, Row % 2], m![Head % 2]>,
        >;
        let mut weighted = alloc::<Weighted<C, T>>();
        let weigh_dims = |device: &mut Device,
                          probabilities: &DmTensorView<
            '_,
            bf16,
            Chip,
            Cluster,
            Slice<C>,
            m![{ Symbol<T> }, Row % 8, Span1024, Cache],
        >,
                          value: &DimsTrf<C>,
                          weighted: &mut Weighted<C, T>,
                          d: usize| {
            contract(
                device,
                Contract::<
                    Weighted<C, T>,
                    { Transport::Direct(Tu::Main) },
                    Nest<Pairs<T>, Products<T>, Added<T>, Sums<T>>,
                >::then(LaneMode::Sequential, |x| x.plain()),
                (
                    probabilities.clone(),
                    value,
                    view::tile::<
                        m![Head / 16],
                        1,
                        m![{ Symbol<T> }, Span128, Row % 8, Head / 16 = 1 #{!} 8, Head % 16],
                        _,
                    >(weighted.view_mut(), d),
                ),
            );
        };
        #[unroll]
        for d in 1..Head::SIZE / 16 {
            let next = fill_dims(
                device,
                view::tile::<m![Head / 16], 1, DimsTile, _>(transposed.view(), d),
            );
            weigh_dims(device, &panels, &value, &mut weighted, d - 1);
            value = next;
        }
        weigh_dims(device, &panels, &value, &mut weighted, Head::SIZE / 16 - 1);
        let total = totals::<C, Keys1024, T>(device, &probs);
        absorb::<C, Span128, T>(device, (carry, running), &weighted, &total);
    }

    #[inline(always)]
    fn fold_history<const C: Config, T: AxisName>(
        device: &mut Device,
        pool: Layer<&Blocks<KvHeads, Head>>,
        (table, lanes, slots): (
            &Table<Windows<C>>,
            &HbmTensor<i32, Chip, m![Cache]>,
            &SlotTable<Windows<C>>,
        ),
        (wide_run, half_run, single_run, partial_run): ChunkRuns,
        last: (&CachePanel, &CachePanel),
        (queries, carry, running): (&QueryGroup<C, T>, &mut Carry<C, T>, &mut Running<C, T>),
    ) {
        let blocks = (table, pool);
        for b in 0..wide_run.0 {
            let block = gathered::<Keys1024, Whole<Windows<C>, 1024>, Windows<C>>(
                device,
                blocks,
                wide_run.1 + b,
            );
            fold_full::<C, T>(device, &block, queries, (&mut *carry, &mut *running));
        }
        for b in 0..half_run.0 {
            fold_block::<
                C,
                Span512,
                Keys512,
                Whole<Windows<C>, 512>,
                Span512,
                Keys512,
                ScoreWindow,
                T,
            >(
                device,
                blocks,
                half_run.1 + b,
                queries,
                (&mut *carry, &mut *running),
            );
        }
        for r in 0..single_run.0 {
            fold_block::<C, Span128, Cache, Chunks<Windows<C>>, Span128, Cache, ScoreWindow, T>(
                device,
                blocks,
                single_run.1 + r,
                queries,
                (&mut *carry, &mut *running),
            );
        }
        for _ in 0..partial_run.0 {
            let key = load_keys::<C, _>(device, last.0.view());
            let len_dm = contramap::<
                DmTensor<i32, Chip, Cluster, Slice<C>, m![Cache]>,
                { Transport::Tdma },
                (),
                _,
            >(device, lanes);
            let len_vrf: VrfTensor<i32, Chip, Cluster, Slice<C>, m![Cache]> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    len_dm.view(),
                );
            let slot_dm = contramap::<
                DmTensor<i32, Chip, Cluster, Slice<C>, m![Cache]>,
                { Transport::Tdma },
                (),
                _,
            >(
                device,
                view::tile::<
                    m![{ Symbol<Chunks<Windows<C>>> }],
                    1,
                    m![{ Symbol<Chunks<Windows<C>>> } = 1 # ({ Symbol<Chunks<Windows<C>>> }), Cache],
                    _,
                >(slots.view(), partial_run.1),
            );
            let dist: DmTensor<i32, Chip, Cluster, Slice<C>, m![Cache]> = zip_with(
                device,
                ZipWith::<DmTensor<i32, _, _, _, _>>::words(|x, len| x.sub_sat(len)),
                (slot_dm.view(), &len_vrf),
            );
            let mask: VrfTensor<i4, Chip, Cluster, Slice<C>, m![Cache]> = map(
                device,
                Map::<VrfTensor<i4, _, _, _, _>>::tags([
                    Cmp::Less(0i32),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]),
                dist.view(),
            );
            let value = load_values::<C, _>(device, last.1.view());
            #[unroll]
            for i in 0..T::SIZE {
                let q = view::tile::<m![{ Symbol<T> }], 1, TileRows<T>, _>(queries.view(), i);
                let mut scores = alloc::<TileScores<C>>();
                score_unit::<C, _, _>(device, q, &key, scores.view_mut());
                let mut masked = alloc::<TileScores<C>>();
                for row in 0..8 {
                    zip_with(
                        device,
                        ZipWith::<DmTensor<f32, _, _, _, m![Cache]>>::eights(|x, mask| {
                            x.tagged(mask)
                                .and(tag::imm(CLEARED, 0.0f32))
                                .plus(tag::imm(CLEARED, f32::NEG_INFINITY))
                        }),
                        (
                            view::tile::<m![Row % 8], 1, m![Row % 8 = 1 # 8, Cache], _>(
                                scores.view(),
                                row,
                            ),
                            &mask,
                            view::tile::<m![Row % 8], 1, m![Row % 8 = 1 #{!} 8, Cache], _>(
                                masked.view_mut(),
                                row,
                            ),
                        ),
                    );
                }
                let (probs, l) = softmax::<C>(device, masked.view());
                let part = weigh_unit::<C, _>(device, probs.view(), &value);
                fold_unit::<C, T, _, _>(
                    device,
                    (&mut *carry, &mut *running, i),
                    (part.view(), l.view()),
                );
            }
        }
    }

    #[inline(always)]
    fn finish_group<const C: Config, T: AxisName>(
        device: &mut Device,
        (pool, output): (Layer<&Blocks<KvHeads, Head>>, &mut QRowsHbm<C>),
        (table, lanes, slots): (
            &Table<Windows<C>>,
            &HbmTensor<i32, Chip, m![Cache]>,
            &SlotTable<Windows<C>>,
        ),
        (double_run, runs): ((usize, usize), ChunkRuns),
        last: (&CachePanel, &CachePanel),
        (kept, preceding, base_row): (&KeptFresh, usize, usize),
        (queries, carry, running): (&QueryGroup<C, T>, &mut Carry<C, T>, &mut Running<C, T>),
    ) {
        for _ in 0..preceding {
            let key0 = register_keys::<C, _>(
                device,
                view::tile::<m![Span1024], 1, m![{ PanelOf<Span1024> }, Cache % 8, Head % 32], _>(
                    kept.0.view(),
                    0,
                ),
            );
            let mut scores = alloc::<PanelScores<C, Span512, T>>();
            score_block::<C, Span512, T, _>(
                device,
                (
                    key0,
                    |device: &mut Device, s| {
                        register_keys::<C, _>(
                            device,
                            view::tile::<
                                m![Span1024],
                                1,
                                m![{ PanelOf<Span1024> }, Cache % 8, Head % 32],
                                _,
                            >(kept.0.view(), s),
                        )
                    },
                    0,
                ),
                queries,
                &mut scores,
            );
            let score_rows = view::relabel::<
                DmTensorView<_, Chip, Cluster, Slice<C>, m![{ Symbol<T> }, Row % 8, Keys512]>,
                _,
            >(scores.view());
            let mut probs = alloc::<Probabilities<C, Keys512, T>>();
            let mut total = alloc::<Running<C, T>>();
            #[unroll]
            for t in 0..T::SIZE {
                let top = operand::<C, _>(
                    device,
                    view::tile::<m![{ Symbol<T> }], 1, TileStat<T>, _>(running.view(), t),
                );
                exponentiate::<C, Keys512, T>(
                    device,
                    (score_rows.clone(), &top),
                    (&mut probs, &mut total),
                    t,
                );
            }
            let partials = weigh_block::<C, Span512, Keys512, T, _>(
                device,
                |device: &mut Device, s| {
                    register_values::<C, _>(
                        device,
                        view::tile::<
                            m![Span1024],
                            1,
                            m![{ PanelOf<Span1024> }, Head % 16, Cache % 16],
                            _,
                        >(kept.1.view(), s),
                    )
                },
                &probs,
            );
            absorb::<C, Span512, T>(device, (&mut *carry, &mut *running), &partials, &total);
        }
        for b in 0..double_run.0 {
            fold_block::<
                C,
                Span2048,
                Keys2048,
                Whole<Windows<C>, 2048>,
                Span512,
                Keys512,
                ScoreWindows4,
                T,
            >(
                device,
                (table, pool),
                double_run.1 + b,
                queries,
                (&mut *carry, &mut *running),
            );
        }
        fold_history::<C, T>(
            device,
            pool,
            (table, lanes, slots),
            runs,
            last,
            (queries, carry, running),
        );
        #[unroll]
        for i in 0..T::SIZE {
            let attended: DmTensor<bf16, Chip, Cluster, Slice<C>, m![Row % 8, Head]> = map(
                device,
                Map::<DmTensor<bf16, _, _, _, _>>::cast(),
                view::tile::<m![{ Symbol<T> }], 1, TileRows<T>, _>(carry.view(), i),
            );
            let tile: DmTensorView<
                '_,
                bf16,
                Chip,
                Cluster,
                Slice<C>,
                m![{ Symbol<SingleTile> }, Row % 8, Head],
            > = view::relabel(attended.view());
            let row = base_row + i * 128;
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    tile,
                    view::relabel::<
                        HbmTensorViewMut<
                            _,
                            Chip,
                            m![
                                { Symbol<SingleTile> } #{!} ({ Symbol<Reach> } / Row),
                                Row,
                                KvHeads,
                                { Symbol<Groups<C>> },
                                Head
                            ],
                        >,
                        _,
                    >(view::tile::<
                        m![{ Symbol<Reach> }],
                        128,
                        m![{ Symbol<Reach> } = 128 #{!} ({ Symbol<Reach> }), KvHeads, { Symbol<Groups<C>> }, Head],
                        _,
                    >(output.view_mut(), row)),
                ),
            );
        }
    }

    #[inline(always)]
    fn window_keys(device: &mut Device, key: &KvRowsHbm, row: usize) -> WinKeys {
        contramap::<WinKeys, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<
                HbmTensorView<
                    _,
                    Chip,
                    m![Panels4 # ({ Symbol<Reach> } / Cache), Cache, KvHeads, Head],
                >,
                _,
            >(view::tile::<
                m![{ Symbol<Reach> }],
                512,
                m![{ Symbol<Reach> } = 512 # ({ Symbol<Reach> }), KvHeads, Head],
                _,
            >(key.view(), row)),
        )
    }

    #[inline(always)]
    fn switch_keys(device: &mut Device, keys: WinKeys) -> SwitchedWinKeys {
        contramap::<
            DmTensor<_, _, _, Switched, _>,
            { Transport::Switch(Tu::Main) },
            Packets<
                m![Panels4, Cache % 2, Head % 32 / 16, Cache / 2 % 4],
                m![Head % 16],
                m![Head % 16],
                m![Panels4, Cache % 2, Head / 16],
                m![Head % 16],
            >,
            _,
        >(&mut *device, (keys.view(), SWITCH_PANEL))
    }

    #[inline(always)]
    fn take_key<const C: Config>(
        device: &mut Device,
        switched: &SwitchedWinKeys,
        panel: usize,
    ) -> KeysTrf<C> {
        register_keys::<C, _>(
            device,
            view::tile::<m![Panels4], 1, m![Panels4 = 1 # Panels4, Cache % 8, Head % 32], _>(
                switched.view(),
                panel,
            ),
        )
    }

    #[inline(always)]
    fn window_values(device: &mut Device, value: &KvRowsHbm, row: usize) -> WinValsDims {
        contramap::<WinValsDims, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<
                HbmTensorView<
                    _,
                    Chip,
                    m![Panels4 # ({ Symbol<Reach> } / Cache), Cache, KvHeads, Head],
                >,
                _,
            >(view::tile::<
                m![{ Symbol<Reach> }],
                512,
                m![{ Symbol<Reach> } = 512 # ({ Symbol<Reach> }), KvHeads, Head],
                _,
            >(value.view(), row)),
        )
    }

    #[inline(always)]
    fn cut_four(
        device: &mut Device,
        (rows, row): (&KvRowsHbm, usize),
        ended: (&Causal, usize),
    ) -> HbmTensor<bf16, Chip, m![Panels4, Cache, KvHeads, Head]> {
        let zeroed = cut_values(&mut *device, fresh_slice(rows, row + 384), ended);
        let mut window = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::relabel::<
                    HbmTensorView<
                        _,
                        Chip,
                        m![Panels4 # ({ Symbol<Reach> } / Cache), Cache, KvHeads, Head],
                    >,
                    _,
                >(view::tile::<
                    m![{ Symbol<Reach> }],
                    512,
                    m![{ Symbol<Reach> } = 512 # ({ Symbol<Reach> }), KvHeads, Head],
                    _,
                >(rows.view(), row)),
                window.view_mut(),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                zeroed.view(),
                view::tile::<m![Panels4], 1, m![Panels4 = 1 #{!} Panels4, Cache, KvHeads, Head], _>(
                    window.view_mut(),
                    3,
                ),
            ),
        );
        window
    }

    #[inline(always)]
    fn transpose_win(device: &mut Device, vals: WinValsDims) -> TransposedValsDims {
        contramap::<
            _,
            { Transport::Te(Tu::Main) },
            TeColumns<bf16, m![Head / 32], m![Head % 16], m![Cache % 16]>,
            _,
        >(device, vals.view())
    }

    #[inline(always)]
    fn weigh_four<const C: Config, Tiles: AxisName>(
        device: &mut Device,
        weights: &WinWeights<C, Tiles>,
        val_t: &TransposedValsDims,
    ) -> AccF32<C, Tiles> {
        let channels = |device: &mut Device, d: usize| -> PeDimsTrf<C> {
            contramap::<
                TrfTensor<_, _, _, _, _, _>,
                { Transport::Switch(Tu::Sub) },
                Packets<
                    m![Head % 8, Head % 16 / 8, Head % 32 / 16, Panels4, Cache / 16],
                    m![Cache % 16],
                    m![Cache % 16],
                    m![Head % 8, Head % 16 / 8],
                    m![Cache % 16],
                >,
                _,
            >(
                device,
                (
                    view::tile::<
                        m![Head / 32],
                        1,
                        m![Head / 32 = 1 # (Head / 32), Head % 16, Cache % 16],
                        _,
                    >(val_t.view(), d),
                    SwitchConfig::Broadcast01 {
                        slice1: 8,
                        slice0: 8,
                        time0: 1,
                    },
                ),
            )
        };
        let weigh =
            |device: &mut Device, v_trf: &PeDimsTrf<C>, out: &mut AccF32<C, Tiles>, d: usize| {
                contract(
                    device,
                    Contract::<
                        AccF32<C, Tiles>,
                        { Transport::Direct(Tu::Main) },
                        Nest<
                            Packets<
                                m![{ Symbol<Tiles> }, Row % 8 / 2, Panels4, Cache / 16, Row % 2],
                                m![Cache % 16],
                                m![Cache % 16],
                                m![{ Symbol<Tiles> }, Row % 8 / 2, Panels4, Cache / 16],
                                m![Row % 2, Cache % 16],
                            >,
                            Packets<
                                m![
                                    { Symbol<Tiles> },
                                    Row % 8 / 2,
                                    Panels4,
                                    Cache / 16,
                                    Head % 32 / 16,
                                    Head % 16 / 8
                                ],
                                m![Row % 2, Cache % 16],
                            >,
                            Packets<
                                m![{ Symbol<Tiles> }, Row % 8 / 2, Head % 32 / 16, Head % 16 / 8],
                                m![Row % 2],
                            >,
                            Packets<
                                m![
                                    { Symbol<Tiles> },
                                    Row % 8 / 2,
                                    Head % 32 / 16,
                                    Head % 16 / 8,
                                    Row % 2
                                ],
                                m![Head % 8],
                            >,
                        >,
                    >::then(LaneMode::Interleaved, |x| x.plain()),
                    (
                        weights.view(),
                        v_trf,
                        view::tile::<
                            m![Head / 32],
                            1,
                            m![
                                { Symbol<Tiles> },
                                Row % 8 / 2,
                                Head / 32 = 1 #{!} (Head / 32),
                                Head % 32 / 8,
                                Row % 2,
                                Head % 8
                            ],
                            _,
                        >(out.view_mut(), d),
                    ),
                );
            };
        let mut out = alloc::<AccF32<C, Tiles>>();
        let v0 = channels(device, 0);
        let v1 = channels(device, 1);
        weigh(device, &v0, &mut out, 0);
        drop(v0);
        let v2 = channels(device, 2);
        weigh(device, &v1, &mut out, 1);
        drop(v1);
        let v3 = channels(device, 3);
        weigh(device, &v2, &mut out, 2);
        drop(v2);
        weigh(device, &v3, &mut out, 3);
        drop(v3);
        out
    }

    #[inline(always)]
    fn score_one<const C: Config, Tiles: AxisName, Qe: M>(
        device: &mut Device,
        q_tile: DmTensorView<'_, bf16, Chip, Cluster, Slice<C>, Qe>,
        k_trf: &KeysTrf<C>,
        diag_vrf: Option<&VrfTensor<f32, Chip, Cluster, Slice<C>, m![Row % 8, Cache]>>,
        out: &mut WinScores<C, Tiles>,
        (t, p): (usize, usize),
    ) {
        let dst = view::tile::<
            m![Panels4],
            1,
            m![
                { Symbol<Tiles> } = 1 #{!} ({ Symbol<Tiles> }),
                Row % 8,
                Panels4 = 1 #{!} Panels4,
                Cache
            ],
            _,
        >(
            view::tile::<
                m![{ Symbol<Tiles> }],
                1,
                m![{ Symbol<Tiles> } = 1 #{!} ({ Symbol<Tiles> }), Row % 8, Panels4, Cache],
                _,
            >(out.view_mut(), t),
            p,
        );
        type ScoreOrder = Nest<
            Packets<
                m![Row % 8 / 2, Cache / 8 % 8, Head / 16, Row % 2],
                m![Head % 16],
                m![Head % 16],
                m![Row % 8 / 2, Cache / 8 % 8, Head / 16],
                m![Row % 2, Head % 16],
            >,
            Packets<m![Row % 8 / 2, Cache / 8 % 8, Head / 16, Cache / 64], m![Row % 2, Head % 16]>,
            Packets<m![Row % 8 / 2, Cache / 8 % 8, Cache / 64], m![Row % 2]>,
            Packets<m![Row % 8 / 2, Cache / 8 % 8, Cache / 64, Row % 2], m![Cache % 8]>,
        >;
        if let Some(bias) = diag_vrf {
            contract(
                device,
                Contract::<
                    DmTensor<f32, Chip, Cluster, Slice<C>, m![1]>,
                    { Transport::Direct(Tu::Main) },
                    ScoreOrder,
                >::then(LaneMode::Interleaved, |x| {
                    x.scale(ATTN_SCALE).plain().plus(bias)
                }),
                (q_tile, k_trf, dst),
            );
        } else {
            contract(
                device,
                Contract::<
                    DmTensor<f32, Chip, Cluster, Slice<C>, m![1]>,
                    { Transport::Direct(Tu::Main) },
                    ScoreOrder,
                >::then(LaneMode::Interleaved, |x| x.scale(ATTN_SCALE)),
                (q_tile, k_trf, dst),
            );
        }
    }

    #[inline(always)]
    fn bar_score<const C: Config, Tiles: AxisName>(
        device: &mut Device,
        diag_dm: &DiagBias<C>,
        scores: &mut WinScores<C, Tiles>,
        t: usize,
        p: usize,
    ) {
        map(
            device,
            Map::<DmTensor<f32, _, _, _, m![Row % 8, Cache]>>::eights(|x| {
                x.plain().min(f32::NEG_INFINITY)
            }),
            (
                diag_dm.view(),
                view::tile::<
                    m![Panels4],
                    1,
                    m![
                        { Symbol<Tiles> } = 1 #{!} ({ Symbol<Tiles> }),
                        Row % 8,
                        Panels4 = 1 #{!} Panels4,
                        Cache
                    ],
                    _,
                >(
                    view::tile::<
                        m![{ Symbol<Tiles> }],
                        1,
                        m![{ Symbol<Tiles> } = 1 #{!} ({ Symbol<Tiles> }), Row % 8, Panels4, Cache],
                        _,
                    >(scores.view_mut(), t),
                    p,
                ),
            ),
        );
    }

    #[inline(always)]
    fn score_tail<const C: Config, Tiles: AxisName, R: AxisName, const N: usize>(
        device: &mut Device,
        q_all: &QueryGroup<C, TilePair>,
        k_trf: &KeysTrf<C>,
        out: &mut WinScores<C, Tiles>,
        (q_start, dst_start, p): (usize, usize, usize),
    ) {
        let q_slice = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster,
                Slice<C>,
                m![{ Symbol<R> } # ({ Symbol<TilePair> }), Row % 8, Head],
            >,
            _,
        >(view::tile::<
            m![{ Symbol<TilePair> }],
            N,
            m![{ Symbol<TilePair> } = { N } # ({ Symbol<TilePair> }), Row % 8, Head],
            _,
        >(q_all.view(), q_start));
        let dst = view::relabel::<
            DmTensorViewMut<
                _,
                Chip,
                Cluster,
                Slice<C>,
                m![{ Symbol<R> } #{!} ({ Symbol<Tiles> }), Row % 8, Panels4 = 1 #{!} Panels4, Cache],
            >,
            _,
        >(view::tile::<
            m![Panels4],
            1,
            m![
                { Symbol<Tiles> } = { N } #{!} ({ Symbol<Tiles> }),
                Row % 8,
                Panels4 = 1 #{!} Panels4,
                Cache
            ],
            _,
        >(
            view::tile::<
                m![{ Symbol<Tiles> }],
                N,
                m![{ Symbol<Tiles> } = { N } #{!} ({ Symbol<Tiles> }), Row % 8, Panels4, Cache],
                _,
            >(out.view_mut(), dst_start),
            p,
        ));
        contract(
            device,
            Contract::<
                DmTensor<f32, Chip, Cluster, Slice<C>, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![{ Symbol<R> }, Row % 8 / 2, Cache / 8 % 8, Head / 16, Row % 2],
                        m![Head % 16],
                        m![Head % 16],
                        m![{ Symbol<R> }, Row % 8 / 2, Cache / 8 % 8, Head / 16],
                        m![Row % 2, Head % 16],
                    >,
                    Packets<
                        m![{ Symbol<R> }, Row % 8 / 2, Cache / 8 % 8, Head / 16, Cache / 64],
                        m![Row % 2, Head % 16],
                    >,
                    Packets<m![{ Symbol<R> }, Row % 8 / 2, Cache / 8 % 8, Cache / 64], m![Row % 2]>,
                    Packets<
                        m![{ Symbol<R> }, Row % 8 / 2, Cache / 8 % 8, Cache / 64, Row % 2],
                        m![Cache % 8],
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(ATTN_SCALE)),
            (q_slice, k_trf, dst),
        );
    }

    #[inline(always)]
    fn softmax_flat<const C: Config, Tiles: AxisName, Le: M>(
        device: &mut Device,
        flat: WinFlat<C, f32, Tiles>,
        base: DmTensorView<'_, f32, Chip, Cluster, Slice<C>, Le>,
    ) -> (WinWeights<C, Tiles>, Running<C, Tiles>) {
        let base_vrf: StatVrf<C, Tiles> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, base,
            );
        let flat_w: WinFlat<C, bf16, Tiles> = zip_with(
            device,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, base_vrf| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .fp(|x| x.sub(tag::reg(CLEARED, base_vrf)).exp())
            }),
            (flat.view(), &base_vrf),
        );
        drop(base_vrf);
        let l = totals::<C, Keys512, Tiles>(device, &flat_w);
        let weights: WinWeights<C, Tiles> = view::relabel(flat_w);
        (weights, l)
    }
}

mod sharded {
    use super::super::sharded::{
        AttnBlocks, AttnPages, CachePool, CausalReach, Chips, DecodeItems, DecodeShape, DownBlocks,
        DownElem, DownOwner, DownSlices, ForCausalLM, HalfHidden, HalfRows, Layers, LocalHidden,
        LocalIntermediate, LocalKvHeads, LocalQHeads, MaxRows, MlpBlocks, MlpCluster, MlpElem,
        MlpSlices, OBlocks, OCluster, OElem, OSlices, Operands, PositionTable, QkvBlocks,
        QkvCluster, QkvElem, QkvHeads, QkvSlices, RotRows, ScaleScalar, SlotTable, Tokens, Wide,
    };
    use super::attention::attend_sharded;
    use super::{Config, Groups, Head, Hidden, Input, SCALE};
    use crate::functional::activation::swiglu;
    use crate::functional::attention::full::Pieces;
    use crate::functional::elementwise::add;
    use crate::functional::embedding::Ids;
    use crate::functional::normalization::Spread;
    use crate::functional::rotary::{rotate, turn::Turns};
    use crate::functional::shape::Tiles;
    use crate::models::decoder::QueryHeads;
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
    use crate::tensor::live::{Live, Rows};
    use crate::tensor::memory::{Depth, Dram};
    use crate::tensor::view::{self, Alias};
    use crate::tensor::{alloc, dm, hbm, prelude::*};
    use crate::{Module, Scheduled};
    use core::marker::PhantomData;

    axes![Fills = 8, OneFill = 1, FillPair = 2, SliceQueries = 2];

    const ONE: bf16 = bf16::from_f32(1.0);
    const PEER: &[usize] = &[1, 0];
    const LOWEST: u32 = 0xff7f_0000;

    type FromTwo<Two> = m![{ Two } = 1 # 2];
    type IntoTwo<Two> = m![{ Two } = 1 #{!} 2];
    type Window = Tile<MaxRows, 64>;

    type H<const CFG: Config> = Symbol<Hidden<CFG>>;
    type HalfH<const CFG: Config> = m![{ H<CFG> } / 2];
    type HPart<const CFG: Config> = m![{ H<CFG> } / 64];
    type OStride<const CFG: Config> = m![{ H<CFG> } / 16];
    type DStride<const CFG: Config> = m![{ H<CFG> } / 8];
    type I<const CFG: Config> = Symbol<LocalIntermediate<CFG>>;
    type IBlock<const CFG: Config> = m![{ I<CFG> } / 8];
    type IPart<const CFG: Config> = m![{ I<CFG> } / 64];
    type Q<const CFG: Config> = Symbol<QueryHeads<CFG>>;
    type QHalf<const CFG: Config> = m![{ Q<CFG> } / 2];
    type Qh<const CFG: Config> = Symbol<QkvHeads<CFG>>;
    type QhThird<const CFG: Config> = m![{ Qh<CFG> } / 8];

    type HalfHiddenRows<const CFG: Config> =
        HbmTensor<bf16, Chips, m![MaxRows, { Symbol<LocalHidden<CFG>> }]>;
    type HalfParts<const CFG: Config> = m![{ H<CFG> } % ({ HalfH<CFG> }) / ({ HPart<CFG> })];
    type WideGainHbm<const CFG: Config> = HbmTensor<bf16, Chips, HalfHidden<CFG>>;

    type QkvWeightDm<const CFG: Config> =
        DmTensor<f8e4m3, Chips, QkvCluster<CFG>, QkvSlices<CFG>, QkvElem<CFG>>;
    type OWeightDm<const CFG: Config> =
        DmTensor<f8e4m3, Chips, OCluster<CFG>, OSlices<CFG>, OElem<CFG>>;
    type MlpWeightDm<const CFG: Config> =
        DmTensor<f8e4m3, Chips, MlpCluster<CFG>, MlpSlices<CFG>, MlpElem<CFG>>;
    type DownWeightDm<const CFG: Config> =
        DmTensor<f8e4m3, Chips, DownOwner<CFG>, DownSlices<CFG>, DownElem<CFG>>;

    type TileSlice<T> = m![{ Symbol<T> } / 8 # 64];
    type QkvRed<const CFG: Config, T> = m![{ QkvBlocks<CFG> }, { TileSlice<T> }];
    type ORed<const CFG: Config, T> = m![{ OBlocks<CFG> }, { TileSlice<T> }];
    type MlpRed<const CFG: Config, T> = m![{ MlpBlocks<CFG> }, { TileSlice<T> }];
    type DownRed<const CFG: Config, T> = m![{ DownBlocks<CFG> }, { TileSlice<T> }];

    type HiddenSpillTile<const CFG: Config, T> = HbmTensor<
        f8e4m3,
        Chips,
        m![{ H<CFG> } / ({ HPart<CFG> }), T, { H<CFG> } % ({ HPart<CFG> })],
    >;
    type QkvRepDm<const CFG: Config, T> = DmTensor<
        f8e4m3,
        Chips,
        QkvCluster<CFG>,
        QkvSlices<CFG>,
        m![T, { H<CFG> } % ({ HPart<CFG> })],
    >;
    type QkvTrf<const CFG: Config, T> = TrfTensor<
        f8e4m3,
        Chips,
        QkvCluster<CFG>,
        QkvSlices<CFG>,
        m![T % 8],
        m![{ H<CFG> } % ({ HPart<CFG> }) / 16, T / 8, { H<CFG> } % 16],
    >;
    type QkvScaleDm<const CFG: Config, T> = DmTensor<
        f32,
        Chips,
        QkvCluster<CFG>,
        QkvRed<CFG, T>,
        m![{ Qh<CFG> } % ({ QhThird<CFG> }), Head],
    >;
    type QkvScaleVrf<const CFG: Config, T> = VrfTensor<
        f32,
        Chips,
        QkvCluster<CFG>,
        QkvRed<CFG, T>,
        m![{ Qh<CFG> } % ({ QhThird<CFG> }), Head],
    >;
    type QkvProjDm<const CFG: Config, T> = DmTensor<
        bf16,
        Chips,
        QkvCluster<CFG>,
        QkvRed<CFG, T>,
        m![T % 8, { Qh<CFG> } % ({ QhThird<CFG> }), Head],
    >;

    type QHbm<const CFG: Config, R> =
        HbmTensor<bf16, Chips, m![R, { Symbol<LocalQHeads<CFG>> }, Head]>;
    type KvHbm<R> = HbmTensor<bf16, Chips, m![R, { Symbol<LocalKvHeads> }, Head]>;
    type HeadRows<const CFG: Config, R> = (QHbm<CFG, R>, KvHbm<R>, KvHbm<R>);

    type OSpillTile<const CFG: Config, T> =
        HbmTensor<f8e4m3, Chips, m![{ Q<CFG> }, Head / 64, T, Head % 64]>;
    type ORepDm<const CFG: Config, T> =
        DmTensor<f8e4m3, Chips, OCluster<CFG>, OSlices<CFG>, m![T, Head % 64]>;
    type OTrf<const CFG: Config, T> = TrfTensor<
        f8e4m3,
        Chips,
        OCluster<CFG>,
        OSlices<CFG>,
        m![T % 8],
        m![Head % 64 / 32, T / 8, Head % 32],
    >;
    type OScaleDm<const CFG: Config, T> =
        DmTensor<f32, Chips, OCluster<CFG>, ORed<CFG, T>, ScaleScalar>;
    type OScaleVrf<const CFG: Config, T> =
        VrfTensor<f32, Chips, OCluster<CFG>, ORed<CFG, T>, ScaleScalar>;
    type OProjDm<const CFG: Config, T> = DmTensor<
        bf16,
        Chips,
        OCluster<CFG>,
        ORed<CFG, T>,
        m![T % 8, { H<CFG> } % ({ OStride<CFG> })],
    >;
    type OHbm<const CFG: Config, T> = HbmTensor<
        bf16,
        Chips,
        m![{ OCluster<CFG> }, { OBlocks<CFG> }, T / 8, T % 8, { H<CFG> } % ({ OStride<CFG> })],
    >;

    type MlpRepDm<const CFG: Config, T> = DmTensor<
        f8e4m3,
        Chips,
        MlpCluster<CFG>,
        MlpSlices<CFG>,
        m![T, { H<CFG> } % ({ HPart<CFG> })],
    >;
    type MlpTrf<const CFG: Config, T> = TrfTensor<
        f8e4m3,
        Chips,
        MlpCluster<CFG>,
        MlpSlices<CFG>,
        m![T % 8],
        m![{ H<CFG> } % ({ HPart<CFG> }) / 16, T / 8, { H<CFG> } % 16],
    >;
    type MlpScaleDm<const CFG: Config, T> =
        DmTensor<f32, Chips, MlpCluster<CFG>, MlpRed<CFG, T>, ScaleScalar>;
    type MlpScaleVrf<const CFG: Config, T> =
        VrfTensor<f32, Chips, MlpCluster<CFG>, MlpRed<CFG, T>, ScaleScalar>;
    type MlpOutDm<const CFG: Config, T> = DmTensor<
        f32,
        Chips,
        MlpCluster<CFG>,
        MlpRed<CFG, T>,
        m![T % 8, { I<CFG> } % ({ IBlock<CFG> })],
    >;
    type MlpProdDm<const CFG: Config, T> = DmTensor<
        f8e4m3,
        Chips,
        MlpCluster<CFG>,
        MlpRed<CFG, T>,
        m![
            { I<CFG> } % ({ IBlock<CFG> }) / ({ IPart<CFG> }),
            T % 8,
            { I<CFG> } % ({ IPart<CFG> })
        ],
    >;
    type MlpDownSpillTile<const CFG: Config, T> = HbmTensor<
        f8e4m3,
        Chips,
        m![
            { MlpCluster<CFG> },
            { MlpBlocks<CFG> },
            { I<CFG> } % ({ IBlock<CFG> }) / ({ IPart<CFG> }),
            T / 8,
            T % 8,
            { I<CFG> } % ({ IPart<CFG> })
        ],
    >;
    type MlpDownSpillFull<const CFG: Config> = HbmTensor<
        f8e4m3,
        Chips,
        m![
            Fills,
            { MlpCluster<CFG> },
            { MlpBlocks<CFG> },
            { I<CFG> } % ({ IBlock<CFG> }) / ({ IPart<CFG> }),
            { Symbol<Wide> } / 8,
            { Symbol<Wide> } % 8,
            { I<CFG> } % ({ IPart<CFG> })
        ],
    >;
    type DownRepDm<const CFG: Config, T> = DmTensor<
        f8e4m3,
        Chips,
        DownOwner<CFG>,
        DownSlices<CFG>,
        m![T, { I<CFG> } % ({ IPart<CFG> })],
    >;
    type DownTrf<const CFG: Config, T> = TrfTensor<
        f8e4m3,
        Chips,
        DownOwner<CFG>,
        DownSlices<CFG>,
        m![T % 8],
        m![{ I<CFG> } % ({ IPart<CFG> }) / 16, T / 8, { I<CFG> } % 16],
    >;
    type DownScaleDm<const CFG: Config, T> =
        DmTensor<f32, Chips, DownOwner<CFG>, DownRed<CFG, T>, ScaleScalar>;
    type DownScaleVrf<const CFG: Config, T> =
        VrfTensor<f32, Chips, DownOwner<CFG>, DownRed<CFG, T>, ScaleScalar>;
    type DownOutDm<const CFG: Config, T> = DmTensor<
        bf16,
        Chips,
        DownOwner<CFG>,
        DownRed<CFG, T>,
        m![T % 8, { H<CFG> } % ({ DStride<CFG> })],
    >;
    type DownOwnTile<const CFG: Config, T> = HbmTensor<
        bf16,
        Chips,
        m![{ DownBlocks<CFG> }, T / 8, T % 8, { H<CFG> } % ({ DStride<CFG> })],
    >;
    type DownPeerTile<const CFG: Config, T> = HbmTensor<
        bf16,
        Chips,
        m![{ DownOwner<CFG> }, { DownBlocks<CFG> }, T / 8, T % 8, { H<CFG> } % ({ DStride<CFG> })],
    >;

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
    type RowElem<T> = m![T / ({ FillRows<T> }), T % ({ Symbol<SliceRows<T>> })];

    type NormDm<const CFG: Config, D, T> = DmTensor<
        D,
        Chips,
        RowCluster<T>,
        m![{ RowSlices<T> }, { HalfParts<CFG> }],
        m![{ RowElem<T> }, { H<CFG> } % ({ HPart<CFG> })],
    >;
    type NormVrf<const CFG: Config, T> = VrfTensor<
        f32,
        Chips,
        RowCluster<T>,
        m![{ RowSlices<T> }, { HalfParts<CFG> }],
        m![{ RowElem<T> }, { H<CFG> } % ({ HPart<CFG> })],
    >;
    type RedDm<T> = DmTensor<
        f32,
        Chips,
        RowCluster<T>,
        m![{ RowSlices<T> }, 1 # 32],
        m![{ RowElem<T> }, 1 # 8],
    >;
    type BcastDm<T> =
        DmTensor<f32, Chips, RowCluster<T>, m![{ RowSlices<T> }, 32], m![{ RowElem<T> }, 1 # 8]>;
    type InvRmsVrf<const CFG: Config, T> = VrfTensor<
        f32,
        Chips,
        RowCluster<T>,
        m![{ RowSlices<T> }, { HalfParts<CFG> }],
        m![{ RowElem<T> }, 1 # 8],
    >;
    type RedScaleDm<T> =
        DmTensor<f32, Chips, RowCluster<T>, m![{ RowSlices<T> }, 1 # 32], ScaleScalar>;
    type RedScaleVrf<T> =
        VrfTensor<f32, Chips, RowCluster<T>, m![{ RowSlices<T> }, 1 # 32], ScaleScalar>;
    type GainDm<const CFG: Config, T> = DmTensor<
        bf16,
        Chips,
        RowCluster<T>,
        m![{ RowSlices<T> }, { HalfParts<CFG> }],
        m![{ H<CFG> } % ({ HPart<CFG> })],
    >;
    type GainVrf<const CFG: Config, T> = VrfTensor<
        f32,
        Chips,
        RowCluster<T>,
        m![{ RowSlices<T> }, { HalfParts<CFG> }],
        m![{ H<CFG> } % ({ HPart<CFG> })],
    >;
    type AttnOutDm<const CFG: Config, D, T> = DmTensor<
        D,
        Chips,
        RowCluster<T>,
        m![{ RowSlices<T> }, { Symbol<LocalQHeads<CFG>> }, Head / 64],
        m![{ RowElem<T> }, Head % 64],
    >;
    type AttnInvDm<const CFG: Config, T> = DmTensor<
        f32,
        Chips,
        RowCluster<T>,
        m![{ RowSlices<T> }, { Symbol<LocalQHeads<CFG>> }, Head / 64],
        ScaleScalar,
    >;
    type AttnInvVrf<const CFG: Config, T> = VrfTensor<
        f32,
        Chips,
        RowCluster<T>,
        m![{ RowSlices<T> }, { Symbol<LocalQHeads<CFG>> }, Head / 64],
        ScaleScalar,
    >;

    type RowsAllDm<const CFG: Config, D, T> = DmTensor<
        D,
        Chips,
        RowCluster<T>,
        m![{ RowSlices<T> }, { HalfParts<CFG> }],
        m![Fills, { RowElem<T> }, { H<CFG> } % ({ HPart<CFG> })],
    >;
    type AttendedAllHbm<const CFG: Config, T> = HbmTensor<
        bf16,
        Chips,
        m![
            Fills,
            { OCluster<CFG> },
            { OBlocks<CFG> },
            T / 8,
            T % 8,
            { H<CFG> } % ({ OStride<CFG> })
        ],
    >;

    type Halves<D, E> = (HbmTensor<D, Chips, E>, HbmTensor<D, Chips, E>);
    type Coded<const CFG: Config> =
        Halves<f8e4m3, m![{ HalfParts<CFG> }, { Symbol<Wide> }, { H<CFG> } % ({ HPart<CFG> })]>;
    type Sums<const CFG: Config> = Halves<
        bf16,
        m![
            { DownBlocks<CFG> },
            { Symbol<Wide> } / 8,
            { Symbol<Wide> } % 8,
            { H<CFG> } % ({ DStride<CFG> })
        ],
    >;

    type HeadSpill<const CFG: Config> = HbmTensor<
        f8e4m3,
        Chips,
        m![
            MaxRows / 256,
            { Symbol<LocalKvHeads> },
            { Symbol<Groups<CFG>> },
            Head / 64,
            MaxRows % 256,
            Head % 64
        ],
    >;
    type PairHeads<const CFG: Config> = m![
        MaxRows % 512 / 256,
        { Symbol<LocalKvHeads> },
        { Symbol<Groups<CFG>> },
        Head / 64,
        MaxRows % 256,
        Head % 64
    ];
    type SharedSpill<const CFG: Config> = HbmTensor<
        f8e4m3,
        Chips,
        m![MaxRows / 512, { Q<CFG> } / ({ QHalf<CFG> }), { PairHeads<CFG> }],
    >;
    type Attended<const CFG: Config> = (HeadSpill<CFG>, SharedSpill<CFG>, SharedSpill<CFG>);
    type Chunk<'a, const CFG: Config> = (
        &'a HbmTensor<
            bf16,
            Chips,
            m![MaxRows, { Symbol<LocalKvHeads> }, { Symbol<Groups<CFG>> }, Head],
        >,
        Layer<&'a AttnBlocks>,
        &'a AttnPages<CFG>,
        usize,
        usize,
    );

    type FillPackets<const CFG: Config> = Packets<
        m![{ RowElem<Wide> }, { H<CFG> } % ({ HPart<CFG> }) / 8],
        m![{ H<CFG> } % 8],
        m![{ H<CFG> } % 8],
        m![{ RowElem<Wide> }, { H<CFG> } % ({ HPart<CFG> }) / 16],
        m![{ H<CFG> } % 16],
    >;

    impl<'i, 'c, const CFG: Config, const N: usize, const EPSILON: usize>
        Module<(&'i Input<Operands<CFG>, MaxRows, Chips>, &'c mut AttnBlocks)>
        for Scheduled<ForCausalLM<CFG, N, EPSILON>>
    {
        type Output = Tokens;

        const TOPOLOGY: Topology = Topology { chips: 2, pes: 8 };

        #[inline]
        fn forward(
            &self,
            device: &mut Device,
            (input, cache): (&'i Input<Operands<CFG>, MaxRows, Chips>, &'c mut AttnBlocks),
        ) -> Tokens {
            let Self(model) = self;
            let live = Live::<(), MaxRows>::read(&input.live);
            let mut rows = alloc::<HalfHiddenRows<CFG>>();
            for at in 0..live.count::<Window>() {
                let embedded = lookup::<CFG, _>(device, &model.embed_tokens, &input.tokens, at);
                let tile = Store.forward(device, &embedded);
                Store.forward(device, (&tile, (&mut rows, at)));
            }
            let stride = cache.tokens.len() / N;
            let mut cache = CachePool {
                blocks: cache,
                stride,
            };
            let causal = input.attention.pages.rows.extent::<m![MaxRows]>();
            let input_rows: HalfRows<CFG> = view::relabel(rows);
            let rows_live = live.rows();
            let rot_low = &input.attention.rotation.0;
            let rot_high = &input.attention.rotation.1;
            let slots = &input.attention.slots;
            let items = &input.attention.items;
            let pages = &input.attention.pages;
            let shape = items.shape();
            let (hidden, _) = if rows_live <= 16 {
                run_tile::<CFG, Rows<16>, N, EPSILON>(
                    device,
                    rows_live,
                    causal,
                    &model.layers,
                    input_rows,
                    rot_low,
                    rot_high,
                    cache,
                    slots,
                    items,
                    &shape,
                    pages,
                )
            } else if rows_live <= 64 {
                if rows_live <= 32 {
                    run_tile::<CFG, Rows<32>, N, EPSILON>(
                        device,
                        rows_live,
                        causal,
                        &model.layers,
                        input_rows,
                        rot_low,
                        rot_high,
                        cache,
                        slots,
                        items,
                        &shape,
                        pages,
                    )
                } else {
                    run_tile::<CFG, Rows<64>, N, EPSILON>(
                        device,
                        rows_live,
                        causal,
                        &model.layers,
                        input_rows,
                        rot_low,
                        rot_high,
                        cache,
                        slots,
                        items,
                        &shape,
                        pages,
                    )
                }
            } else if rows_live <= Wide::SIZE {
                if rows_live <= 128 {
                    run_tile::<CFG, Rows<128>, N, EPSILON>(
                        device,
                        rows_live,
                        causal,
                        &model.layers,
                        input_rows,
                        rot_low,
                        rot_high,
                        cache,
                        slots,
                        items,
                        &shape,
                        pages,
                    )
                } else {
                    run_tile::<CFG, Wide, N, EPSILON>(
                        device,
                        rows_live,
                        causal,
                        &model.layers,
                        input_rows,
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
                let stack = &model.layers;
                let pairs = rows_live.div_ceil(2 * Wide::SIZE);
                let fills = 2 * pairs;
                let last = fills - 1;
                let whole = rows_live.div_ceil(Wide::SIZE) - 1;
                let history = pages.history.extent::<m![{ Symbol<CausalReach<CFG>> }]>();

                let mut qkv_w =
                    dma::<QkvWeightDm<CFG>, _>(device, &*Depth::layer(&stack.qkv_codes, 0));
                let mut residual = alloc::<RowsAllDm<CFG, bf16, Wide>>();
                for f in 0..fills {
                    let x = dma::<NormDm<CFG, bf16, Wide>, _>(device, (&input_rows, f));
                    contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                        device,
                        (x.view(), fill_mut(&mut residual, f)),
                    );
                }
                let mut coded;
                (residual, coded) = encode_all::<CFG, MaxRows, EPSILON>(
                    device,
                    residual,
                    &Depth::layer(&stack.input_norm, 0),
                    &Depth::layer(&stack.qkv_inv, 0),
                );

                for l in 0..N {
                    let after = (l + 1).min(N - 1);

                    let scale = dma::<QkvScaleDm<CFG, Wide>, _>(
                        device,
                        &*Depth::layer(&stack.qkv_scale, l),
                    );
                    let scale = register::<QkvScaleVrf<CFG, Wide>, _>(device, &scale);
                    let mut heads: HeadRows<CFG, MaxRows> = (hbm(), hbm(), hbm());
                    let first = send_coded::<CFG>(device, &coded, 0);
                    let second = send_coded::<CFG>(device, &coded, 1);
                    let turns = |device: &mut Device, rows: &RotRows| {
                        let rows: HbmTensorView<
                            '_,
                            bf16,
                            Chips,
                            m![Fills, { Symbol<Wide> }, Head],
                        > = view::relabel(rows.view());
                        dma::<
                            Turns<
                                Chips,
                                QkvCluster<CFG>,
                                QkvRed<CFG, Wide>,
                                Symbol<Fills>,
                                Wide,
                                Head,
                            >,
                            _,
                        >(device, rows)
                    };
                    let low = turns(device, rot_low);
                    let high = turns(device, rot_high);
                    let turns = (&low, &high);
                    let next: QkvRepDm<CFG, Wide> = land_hidden::<CFG, _, _>(device, &first);
                    let trf = register::<QkvTrf<CFG, Wide>, _>(device, &next);
                    let mut y = contract(
                        device,
                        Contract::<QkvProjDm<CFG, Wide>>::new(),
                        (&trf, &qkv_w, &scale),
                    );
                    let mut next: QkvRepDm<CFG, Wide> = land_hidden::<CFG, _, _>(device, &second);
                    (next, y, heads, cache) = walk(
                        device,
                        pairs,
                        (next, y, heads, cache),
                        |device,
                         f,
                         (next, y, _, _): &(
                            QkvRepDm<CFG, Wide>,
                            QkvProjDm<CFG, Wide>,
                            HeadRows<CFG, MaxRows>,
                            CachePool<'_>,
                        )| {
                            let trf = register::<QkvTrf<CFG, Wide>, _>(device, next);
                            let turned = rotate(device, (y, turns, f - 1));
                            (
                                turned,
                                contract(
                                    device,
                                    Contract::<QkvProjDm<CFG, Wide>>::new(),
                                    (&trf, &qkv_w, &scale),
                                ),
                            )
                        },
                        |device, f| send_coded::<CFG>(device, &coded, f),
                        |device,
                         f,
                         (mut next, mut y, mut heads, mut cache),
                         (turned, latest),
                         coming| {
                            if let Some(coming) = coming {
                                next = land_hidden::<CFG, _, _>(device, coming);
                            }
                            heads = store_heads_row::<CFG, MaxRows, Wide>(
                                device,
                                heads,
                                f - 1,
                                (&turned, &y),
                            );
                            y = latest;
                            if f >= 2 && f < whole + 2 {
                                let rows = (&heads.1, &heads.2);
                                cache = Scatter.forward(device, (cache, slots, rows, (l, f - 2)));
                            }
                            (next, y, heads, cache)
                        },
                    );
                    let turned = rotate(device, (&y, turns, last));
                    heads =
                        store_heads_row::<CFG, MaxRows, Wide>(device, heads, last, (&turned, &y));
                    if whole == last {
                        let rows = (&heads.1, &heads.2);
                        cache = Scatter.forward(device, (cache, slots, rows, (l, last - 1)));
                    }
                    let live_tail = whole * Wide::SIZE..rows_live;
                    cache = Scatter
                        .forward(device, (cache, slots, (&heads.1, &heads.2), (l, live_tail)));

                    let q_by_head = by_head::<CFG>(&heads.0);
                    let chunk: Chunk<'_, CFG> = (
                        &*q_by_head,
                        Layer {
                            blocks: &*cache.blocks,
                            entry: l * cache.stride,
                        },
                        pages,
                        rows_live,
                        history,
                    );
                    let (inv, scale) = (
                        Depth::layer(&stack.o_inv, l),
                        Depth::layer(&stack.o_scale, l),
                    );
                    let (gate_w, up_w);
                    if history == 0 {
                        let weight =
                            dma::<OWeightDm<CFG>, _>(device, &*Depth::layer(&stack.o_codes, l));
                        let attended;
                        (attended, (gate_w, up_w)) = streamed::attend::<CFG, { MaxRows::SIZE }, _>(
                            device,
                            chunk,
                            &inv,
                            |device| {
                                (
                                    dma::<MlpWeightDm<CFG>, _>(
                                        device,
                                        &*Depth::layer(&stack.gate_codes, l),
                                    ),
                                    dma::<MlpWeightDm<CFG>, _>(
                                        device,
                                        &*Depth::layer(&stack.up_codes, l),
                                    ),
                                )
                            },
                        );
                        residual = project_heads::<CFG>(
                            device,
                            &attended,
                            (&weight, &scale),
                            pairs,
                            residual,
                        );
                    } else {
                        let attended =
                            resident::attend::<CFG, { MaxRows::SIZE }>(device, chunk, &inv);
                        let weight =
                            dma::<OWeightDm<CFG>, _>(device, &*Depth::layer(&stack.o_codes, l));
                        gate_w = dma::<MlpWeightDm<CFG>, _>(
                            device,
                            &*Depth::layer(&stack.gate_codes, l),
                        );
                        up_w =
                            dma::<MlpWeightDm<CFG>, _>(device, &*Depth::layer(&stack.up_codes, l));
                        residual = project_heads::<CFG>(
                            device,
                            &attended,
                            (&weight, &scale),
                            pairs,
                            residual,
                        );
                    }
                    (residual, coded) = encode_all::<CFG, MaxRows, EPSILON>(
                        device,
                        residual,
                        &Depth::layer(&stack.post_norm, l),
                        &Depth::layer(&stack.mlp_inv, l),
                    );

                    let gate_scale = dma::<MlpScaleDm<CFG, Wide>, _>(
                        device,
                        &*Depth::layer(&stack.gate_scale, l),
                    );
                    let gate_scale = register::<MlpScaleVrf<CFG, Wide>, _>(device, &gate_scale);
                    let up_scale =
                        dma::<MlpScaleDm<CFG, Wide>, _>(device, &*Depth::layer(&stack.up_scale, l));
                    let up_scale = register::<MlpScaleVrf<CFG, Wide>, _>(device, &up_scale);
                    let inv =
                        dma::<MlpScaleDm<CFG, Wide>, _>(device, &*Depth::layer(&stack.down_inv, l));
                    let inv = register::<MlpScaleVrf<CFG, Wide>, _>(device, &inv);
                    let mut products = alloc::<MlpDownSpillFull<CFG>>();
                    let first = send_coded::<CFG>(device, &coded, 0);
                    let second = send_coded::<CFG>(device, &coded, 1);
                    let next: MlpRepDm<CFG, Wide> = land_hidden::<CFG, _, _>(device, &first);
                    let trf = register::<MlpTrf<CFG, Wide>, _>(device, &next);
                    let down_w =
                        dma::<DownWeightDm<CFG>, _>(device, &*Depth::layer(&stack.down_codes, l));
                    let mut gate = contract(
                        device,
                        Contract::<MlpOutDm<CFG, Wide>>::new(),
                        (&trf, &gate_w, &gate_scale),
                    );
                    let mut next: MlpRepDm<CFG, Wide> = land_hidden::<CFG, _, _>(device, &second);
                    let mut up = contract(
                        device,
                        Contract::<MlpOutDm<CFG, Wide>>::new(),
                        (&trf, &up_w, &up_scale),
                    );
                    (next, gate, up, products) = walk(
                        device,
                        pairs,
                        (next, gate, up, products),
                        |device,
                         _,
                         (next, _, _, _): &(
                            MlpRepDm<CFG, Wide>,
                            MlpOutDm<CFG, Wide>,
                            MlpOutDm<CFG, Wide>,
                            MlpDownSpillFull<CFG>,
                        )| {
                            let trf = register::<MlpTrf<CFG, Wide>, _>(device, next);
                            let gated = contract(
                                device,
                                Contract::<MlpOutDm<CFG, Wide>>::new(),
                                (&trf, &gate_w, &gate_scale),
                            );
                            (trf, gated)
                        },
                        |device, f| send_coded::<CFG>(device, &coded, f),
                        |device, f, (mut next, gate, up, mut products), (trf, gated), coming| {
                            if let Some(coming) = coming {
                                next = land_hidden::<CFG, _, _>(device, coming);
                            }
                            products =
                                activate::<CFG, Wide>(device, products, f - 1, (&gate, &up), &inv);
                            let upped = contract(
                                device,
                                Contract::<MlpOutDm<CFG, Wide>>::new(),
                                (&trf, &up_w, &up_scale),
                            );
                            (next, gated, upped, products)
                        },
                    );
                    products = activate::<CFG, Wide>(device, products, last, (&gate, &up), &inv);

                    let scale = dma::<DownScaleDm<CFG, Wide>, _>(
                        device,
                        &*Depth::layer(&stack.down_scale, l),
                    );
                    let mut next = dma::<DownRepDm<CFG, Wide>, _>(device, (&products, 0usize));
                    qkv_w = dma(device, &*Depth::layer(&stack.qkv_codes, after));
                    let scale = register::<DownScaleVrf<CFG, Wide>, _>(device, &scale);
                    let mut landed = (
                        alloc::<RowsAllDm<CFG, bf16, Wide>>(),
                        alloc::<RowsAllDm<CFG, bf16, Wide>>(),
                    );
                    let mut sums: Sums<CFG> = (hbm(), hbm());
                    for p in 0..pairs {
                        #[unroll]
                        for h in 0..2 {
                            let f = 2 * p + h;
                            let trf = register::<DownTrf<CFG, Wide>, _>(device, &next);
                            let y = contract(
                                device,
                                Contract::<DownOutDm<CFG, Wide>>::new(),
                                (&trf, &down_w, &scale),
                            );
                            next = dma(device, (&products, (f + 1).min(last)));
                            if h == 1 || p > 0 {
                                land::<CFG>(device, &sums.0, &mut landed.0, 2 * p + h - 1);
                                land::<CFG>(device, &sums.1, &mut landed.1, 2 * p + h - 1);
                            }
                            let (mut own, mut away): Sums<CFG> = (hbm(), hbm());
                            #[unroll]
                            for chip in 0..2 {
                                #[unroll]
                                for kept in 0..2 {
                                    let to = if kept == 0 { &mut away } else { &mut own };
                                    let from = y
                                        .view()
                                        .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
                                        .cluster_tile::<DownOwner<CFG>, 1, FromTwo<DownOwner<CFG>>>(
                                            (chip + kept + 1) % 2,
                                        );
                                    let into =
                                        to.view_mut().chip_tile::<Chips, 1, IntoTwo<Chips>>(chip);
                                    contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(
                                        device,
                                        (from, into),
                                    );
                                }
                            }
                            let peer = contramap::<
                                HbmTensor<_, _, _>,
                                { Transport::Pdma },
                                Permute<PEER>,
                                _,
                            >(device, &away);
                            sums = (own, peer);
                            if p > 0 {
                                add_fills::<CFG>(
                                    device,
                                    &mut residual,
                                    2 * p + h - 2,
                                    (&landed.0, &landed.1),
                                );
                            }
                        }
                    }
                    land::<CFG>(device, &sums.0, &mut landed.0, last);
                    land::<CFG>(device, &sums.1, &mut landed.1, last);
                    add_fills::<CFG>(device, &mut residual, last - 1, (&landed.0, &landed.1));
                    add_fills::<CFG>(device, &mut residual, last, (&landed.0, &landed.1));
                    (residual, coded) = encode_all::<CFG, MaxRows, EPSILON>(
                        device,
                        residual,
                        &Depth::layer(&stack.input_norm, after),
                        &Depth::layer(&stack.qkv_inv, after),
                    );
                }

                let mut out = alloc::<HalfRows<CFG>>();
                for f in 0..fills {
                    let x = dma::<NormDm<CFG, bf16, Wide>, _>(device, fill_of(&residual, f));
                    out = dma(device, (out, f, &x));
                }
                (out, cache)
            };
            let hidden: HalfHiddenRows<CFG> = view::relabel(hidden);
            let (count, selected) = &input.attention.selected;
            let mut tokens = alloc::<Tokens>();
            for at in 0..Live::<(), MaxRows>::read(count).count::<Window>() {
                let half = lookup::<CFG, _>(device, &hidden, selected, at);
                let half = Store.forward(device, &half);
                let halves = collective::AllGather::<2>.forward(device, &half);
                let halves: HbmTensorView<
                    '_,
                    bf16,
                    Chips,
                    m![{ H<CFG> } / ({ HalfH<CFG> }), { Symbol<Window> }, { H<CFG> } % ({ HalfH<CFG> })],
                > = view::relabel(halves.view());
                let mut whole: HbmTensor<bf16, Chips, m![{ Symbol<Window> }, { H<CFG> }]> = hbm();
                contramap::<_, { Transport::Tdma }, (), _>(device, (halves, whole.view_mut()));
                let rows =
                    contramap::<Spread<Hidden<CFG>, Window, Chips>, { Transport::Tdma }, (), _>(
                        device, &whole,
                    );
                let rows = model.norm.forward(device, &rows);
                let head = model.lm_head.stage(device);
                let chosen = head.forward(device, &rows);
                let chosen = Store.forward(device, &chosen);
                let chosen: HbmTensorView<'_, i32, Chips, m![MaxRows % ({ Symbol<Window> })]> =
                    view::relabel(chosen.view());
                let window = view::tile::<
                    m![MaxRows / ({ Symbol<Window> })],
                    1,
                    m![
                        MaxRows / ({ Symbol<Window> }) = 1 #{!} (MaxRows / ({ Symbol<Window> })),
                        MaxRows % ({ Symbol<Window> })
                    ],
                    _,
                >(tokens.view_mut(), at);
                contramap::<_, { Transport::Tdma }, (), _>(device, (chosen, window));
            }
            tokens
        }
    }

    mod streamed {
        use super::LocalKvHeads as KvHeads;
        use super::*;

        axes![
            Blocks = 4,
            Queries = 512,
            Keys = 512,
            Limits = 3,
            Channels = 160
        ];

        const NONE: usize = 0;
        const DIAGONAL: usize = 1;
        const HIDDEN: Guard = Guard::set(0);

        type Cluster = m![KvHeads / 2];
        type Slices = m![KvHeads % 2, Queries / 4];
        type KeySlices = m![KvHeads % 2, Keys / 4];
        type Rows<const CFG: Config> = m![Queries % 2, { Symbol<Groups<CFG>> }, Queries % 4 / 2];

        type QueriesDm<const CFG: Config> = DmTensor<
            bf16,
            Chips,
            Cluster,
            Slices,
            m![Blocks, Queries % 2, { Symbol<Groups<CFG>> }, Queries % 4 / 2, Head],
        >;
        type Landed = DmTensor<f8e4m3, Chips, Cluster, KeySlices, m![Keys % 4, KeyValue, Head]>;
        type Key = DmTensor<bf16, Chips, Cluster, KeySlices, m![Head / 8, Keys % 4, Head % 8]>;
        type Values = DmTensor<bf16, Chips, Cluster, KeySlices, m![Keys % 4, Channels]>;
        type Scores<const CFG: Config> =
            DmTensor<f32, Chips, Cluster, Slices, m![{ Rows<CFG> }, Keys]>;
        type Tags<const CFG: Config> =
            VrfTensor<i4, Chips, Cluster, Slices, m![{ Rows<CFG> }, Keys]>;
        type Peak<const CFG: Config> =
            DmTensor<f32, Chips, Cluster, Slices, m![{ Rows<CFG> }, 1 # 2]>;
        type Peaks<const CFG: Config> =
            DmTensor<f32, Chips, Cluster, Slices, m![Blocks, { Rows<CFG> }, 1 # 2]>;
        type Top<const CFG: Config> =
            VrfTensor<f32, Chips, Cluster, Slices, m![{ Rows<CFG> }, 1 # 2]>;
        type Weights<const CFG: Config> =
            DmTensor<bf16, Chips, Cluster, Slices, m![{ Rows<CFG> }, Keys]>;
        type Product<const CFG: Config> = DmTensor<
            f32,
            Chips,
            Cluster,
            Slices,
            m![Queries % 4, { Symbol<Groups<CFG>> }, Channels],
        >;
        type Products<const CFG: Config> = DmTensor<
            f32,
            Chips,
            Cluster,
            Slices,
            m![Blocks, Queries % 4, { Symbol<Groups<CFG>> }, Channels],
        >;
        type Excess = DmTensor<i32, Chips, Cluster, Slices, m![Limits, Queries % 4, Keys]>;
        type Spaced = DmTensor<i32, Chips, Cluster, KeySlices, m![Keys % 4]>;
        type Spread = DmTensor<i32, Chips, Cluster, KeySlices, m![Keys % 4, Head]>;
        type State<const CFG: Config> = (
            QueriesDm<CFG>,
            Key,
            Values,
            Excess,
            Peaks<CFG>,
            Products<CFG>,
        );

        fn load_queries<const CFG: Config>(
            device: &mut Device,
            queries: &mut QueriesDm<CFG>,
            chunk: &Chunk<'_, CFG>,
            block: usize,
        ) {
            let from: HbmTensorView<
                '_,
                bf16,
                Chips,
                m![Blocks, Queries, KvHeads, { Symbol<Groups<CFG>> }, Head],
            > = view::relabel(chunk.0.view());
            let from = view::tile::<
                m![Blocks],
                1,
                m![Blocks = 1 # Blocks, Queries, KvHeads, { Symbol<Groups<CFG>> }, Head],
                _,
            >(from, block);
            let into = view::tile::<
                m![Blocks],
                1,
                m![
                    Blocks = 1 #{!} Blocks,
                    Queries % 2,
                    { Symbol<Groups<CFG>> },
                    Queries % 4 / 2,
                    Head
                ],
                _,
            >(queries.view_mut(), block);
            contramap::<_, { Transport::Tdma }, (), _>(device, (from, into));
        }

        fn decode_keys(device: &mut Device, keys: &mut Key, landed: &Landed) {
            map(
                device,
                Map::<DmTensor<bf16, _, _, _, m![Keys % 4, Head]>>::cast(),
                (tokens(landed, 0), keys.view_mut()),
            );
        }

        fn decode_values(device: &mut Device, values: &mut Values, landed: &Landed) {
            map(
                device,
                Map::<DmTensor<bf16, _, _, _, m![Keys % 4, Head]>>::cast(),
                (tokens(landed, 1), channels(values)),
            );
        }

        fn keep_peak<const CFG: Config>(
            device: &mut Device,
            peaks: &mut Peaks<CFG>,
            peak: &Peak<CFG>,
            block: usize,
        ) {
            let into =
                view::tile::<m![Blocks], 1, m![Blocks = 1 #{!} Blocks, { Rows<CFG> }, 1 # 2], _>(
                    peaks.view_mut(),
                    block,
                );
            contramap::<
                DmTensor<_, _, _, _, m![{ Rows<CFG> }, 1 # 2]>,
                { Transport::Direct(Tu::Main) },
                (),
                _,
            >(device, (peak.view(), into));
        }

        fn weigh<const CFG: Config>(
            device: &mut Device,
            values: &Values,
            scale: f32,
            (raw, hidden, top): (&Scores<CFG>, &Tags<CFG>, &Top<CFG>),
        ) -> Product<CFG> {
            type Order = m![Channels / 32, Keys / 4, Keys % 4];
            let weights = zip_with(
                device,
                ZipWith::<Weights<CFG>>::eights(|x, (hidden, top)| {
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
                    m![Queries % 2, { Symbol<Groups<CFG>> }],
                    m![Queries % 4 / 2, Keys],
                >,
                _,
            >(device, weights.view());
            contract(
                device,
                Contract::<
                    Product<CFG>,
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
                                { Symbol<Groups<CFG>> },
                                Channels % 32 / 8
                            ],
                            m![Channels % 8],
                        >,
                    >,
                >::new(LaneMode::Sequential),
                (
                    (
                        values.view(),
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

        fn visit<const CFG: Config>(
            device: &mut Device,
            state: &mut State<CFG>,
            (span, block, limit): (usize, usize, usize),
            keep: bool,
            mut settle: impl FnMut(&mut Device, &Product<CFG>, &mut Products<CFG>),
        ) {
            let scale = f32::from_bits(SCALE as u32);
            let hidden: Tags<CFG> = map(
                device,
                Map::<VrfTensor<i4, _, _, _, _>>::tags([
                    Cmp::Greater(0i32),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]),
                view::tile::<m![Limits], 1, m![Limits = 1 # Limits, Queries % 4, Keys], _>(
                    state.3.view(),
                    limit,
                ),
            );
            let queries = register::<
                TrfTensor<
                    bf16,
                    Chips,
                    Cluster,
                    Slices,
                    m![Queries % 2, { Symbol<Groups<CFG>> }],
                    m![Queries % 4 / 2, Head],
                >,
                _,
            >(
                device,
                view::tile::<
                    m![Blocks],
                    1,
                    m![
                        Blocks = 1 # Blocks,
                        Queries % 2,
                        { Symbol<Groups<CFG>> },
                        Queries % 4 / 2,
                        Head
                    ],
                    _,
                >(state.0.view(), block),
            );
            let raw: Scores<CFG> = contract(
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
                            m![Keys / 4, Queries % 4 / 2, Queries % 2, { Symbol<Groups<CFG>> }],
                            m![Keys % 4 # 8],
                            m![Keys % 4],
                        >,
                    >,
                >::new(LaneMode::Sequential),
                (
                    (
                        state.1.view(),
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
            let peak: Peak<CFG> = reduce(
                device,
                Reduce::<
                    { ReduceOp::Max },
                    DmTensor<f32, _, _, _, _>,
                    Along<
                        Keys,
                        Packets<m![{ Rows<CFG> }, Keys / 8], m![Keys % 8]>,
                        Rows<CFG>,
                        m![1 # 2],
                    >,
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
                let top = register::<Top<CFG>, _>(device, peak.view());
                if keep {
                    keep_peak::<CFG>(device, &mut state.4, &peak, block);
                }
                let product = weigh::<CFG>(device, &state.2, scale, (&raw, &hidden, &top));
                settle(device, &product, &mut state.5);
            } else {
                type Of<const CFG: Config> = m![Blocks = 1 # Blocks, { Rows<CFG> }, 1 # 2];
                let before = register::<Top<CFG>, _>(
                    device,
                    view::tile::<m![Blocks], 1, Of<CFG>, _>(state.4.view(), block),
                );
                let raised = zip_with(
                    device,
                    ZipWith::<Peak<CFG>>::eights(|x, before| x.plain().max(before)),
                    (peak.view(), &before),
                );
                let top = register::<Top<CFG>, _>(device, raised.view());
                let kept = zip_with(
                    device,
                    ZipWith::<Peak<CFG>>::on(|x, top| x.sub(top).exp()),
                    (
                        view::tile::<m![Blocks], 1, Of<CFG>, _>(state.4.view(), block),
                        &top,
                    ),
                );
                if keep {
                    keep_peak::<CFG>(device, &mut state.4, &raised, block);
                }
                let share = register::<
                    VrfTensor<
                        f32,
                        Chips,
                        Cluster,
                        Slices,
                        m![Queries % 4, { Symbol<Groups<CFG>> }, 1 # 8],
                    >,
                    _,
                >(device, kept.view());
                let product = weigh::<CFG>(device, &state.2, scale, (&raw, &hidden, &top));
                let decayed = zip_with(
                    device,
                    ZipWith::<Product<CFG>>::on(|x, share| x.mul(share)),
                    (
                        view::tile::<
                            m![Blocks],
                            1,
                            m![Blocks = 1 # Blocks, Queries % 4, { Symbol<Groups<CFG>> }, Channels],
                            _,
                        >(state.5.view(), block),
                        &share,
                    ),
                );
                let sum = add_products(device, &decayed, &product);
                settle(device, &sum, &mut state.5);
            }
        }

        fn tokens(
            landed: &Landed,
            kv: usize,
        ) -> DmTensorView<'_, f8e4m3, Chips, Cluster, KeySlices, m![Keys % 4, KeyValue = 1 # 2, Head]>
        {
            view::tile::<m![KeyValue], 1, m![Keys % 4, KeyValue = 1 # 2, Head], _>(
                landed.view(),
                kv,
            )
        }

        fn channels(
            values: &mut Values,
        ) -> DmTensorViewMut<'_, bf16, Chips, Cluster, KeySlices, m![Keys % 4, Head #{!} Channels]>
        {
            view::relabel(values.view_mut())
        }

        fn load_span<const CFG: Config>(
            device: &mut Device,
            chunk: &Chunk<'_, CFG>,
            span: usize,
        ) -> Landed {
            let blocks = chunk_span::<CFG, Keys>(chunk.2, span);
            let landed: DmTensor<
                f8e4m3,
                Chips,
                Cluster,
                m![KvHeads % 2, Keys / 16, Block / 4],
                m![Block % 4, KeyValue, Head],
            > = flat_map::<DmTensor<_, _, _, _, _>, (), _>(
                device,
                (Entry::from_layer(chunk.1), &*blocks),
            );
            view::relabel(landed)
        }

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

        pub(super) fn attend<const CFG: Config, const ROWS: usize, Beside>(
            device: &mut Device,
            chunk: Chunk<'_, CFG>,
            inv: &HbmTensor<f32, Chips, ScaleScalar>,
            beside: impl FnOnce(&mut Device) -> Beside,
        ) -> (Attended<CFG>, Beside) {
            const WIDTH: usize = Keys::SIZE;
            const LAST: i32 = WIDTH as i32 - 1;
            const LAST_ODD: i32 = WIDTH as i32 - 2;
            type Plane = m![Limits = 1 #{!} Limits, Queries % 4, Keys];
            let positions = &chunk.2.positions;
            let blocks = chunk.3.div_ceil(WIDTH).min(const { ROWS.div_ceil(WIDTH) });
            let partial = chunk.3 % WIDTH;
            let mut out: Attended<CFG> = (hbm(), hbm(), hbm());

            let mut state: State<CFG> = (
                dm(),
                dm(),
                contramap::<Values, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    Fill::<{ ONE.to_bits() as u32 }>,
                ),
                dm(),
                dm(),
                dm(),
            );
            let inv = dma::<DmTensor<f32, Chips, Cluster, Slices, ScaleScalar>, _>(device, inv);
            let spaced = dma::<Spaced, _>(device, window::<CFG, Keys, WIDTH>(positions, 0));
            let placed = dma::<DmTensor<i32, Chips, Cluster, Slices, m![Queries % 4]>, _>(
                device,
                window::<CFG, Queries, WIDTH>(positions, 0),
            );
            let mut landed = load_span::<CFG>(device, &chunk, 0);
            load_queries::<CFG>(device, &mut state.0, &chunk, 0);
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
                    view::tile::<m![Limits], 1, Plane, _>(state.3.view_mut(), NONE),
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
                    view::tile::<m![Limits], 1, Plane, _>(state.3.view_mut(), DIAGONAL),
                ),
            );

            let finish = |device: &mut Device,
                          product: &Product<CFG>,
                          own: &mut HeadSpill<CFG>,
                          block: usize| {
                store_heads::<
                    CFG,
                    Blocks,
                    Queries,
                    Channels,
                    _,
                    _,
                    _,
                    _,
                    m![{ Symbol<Groups<CFG>> }, Head / 64, Queries % 4, Head % 64],
                >(device, product, &inv, own, block);
            };
            for span in 0..(blocks - 1).min(const { ROWS.div_ceil(WIDTH) - 1 }) {
                decode_keys(device, &mut state.1, &landed);
                decode_values(device, &mut state.2, &landed);
                visit::<CFG>(
                    device,
                    &mut state,
                    (span, span, DIAGONAL),
                    false,
                    |device, product, _| {
                        finish(device, product, &mut out.0, span);
                    },
                );
                share_heads::<CFG>(device, &out.0, &mut out.1, span);
                for at in 0..(blocks - 1 - span).min(const { ROWS.div_ceil(WIDTH) - 1 }) {
                    let block = span + 1 + at;
                    if span == 0 {
                        load_queries::<CFG>(device, &mut state.0, &chunk, block);
                    }
                    visit::<CFG>(
                        device,
                        &mut state,
                        (span, block, NONE),
                        true,
                        |device, product, held| {
                            keep_product(device, product, held, block);
                        },
                    );
                }
                landed = load_span::<CFG>(device, &chunk, span + 1);
            }
            let last = blocks - 1;
            decode_keys(device, &mut state.1, &landed);
            if partial == 0 {
                decode_values(device, &mut state.2, &landed);
            } else {
                let at = WIDTH - partial;
                let odd = at % 2;
                let shifted =
                    dma::<Spaced, _>(device, window::<CFG, Keys, WIDTH>(positions, at - odd));
                let mut grid = alloc::<Spread>();
                if odd == 0 {
                    spread_dead::<LAST>(device, &shifted, &mut grid);
                } else {
                    spread_dead::<LAST_ODD>(device, &shifted, &mut grid);
                }
                let dead =
                    map(
                        device,
                        Map::<VrfTensor<i4, Chips, Cluster, KeySlices, m![Keys % 4, Head]>>::tags(
                            [Cmp::Greater(0i32), Cmp::False, Cmp::False, Cmp::False],
                        ),
                        grid.view(),
                    );
                zip_with(
                    device,
                    ZipWith::<DmTensor<bf16, _, _, _, m![Keys % 4, Head]>>::eights(|x, dead| {
                        x.tagged(dead).and(tag::imm(HIDDEN, 0.0f32))
                    }),
                    (tokens(&landed, 1), &dead, channels(&mut state.2)),
                );
            }
            visit::<CFG>(
                device,
                &mut state,
                (last, last, DIAGONAL),
                false,
                |device, product, _| {
                    finish(device, product, &mut out.0, last);
                },
            );
            share_heads::<CFG>(device, &out.0, &mut out.2, last);
            (out, beside)
        }
    }

    mod resident {
        use super::LocalKvHeads as KvHeads;
        use super::*;

        axes![Blocks = 2, Queries = 1024, Keys = 2048, Channels = 144];

        const CEILING: f32 = 2.5e30;
        const KEY_LEVELS: usize = 5;
        const HIDDEN: Guard = Guard::set(0);
        const CLEARED: Guard = Guard::clear(0);
        const SECOND_CLEARED: Guard = Guard::clear(1);
        const SPREAD: SwitchConfig = SwitchConfig::Broadcast01 {
            slice1: Keys::SIZE / 64,
            slice0: 1,
            time0: 8,
        };

        type Cluster = m![KvHeads / 2];
        type Slices = m![Queries / 128, Keys / 64];
        type RowSlices<const CFG: Config> =
            m![Queries / 128, Queries % 128 / 16, { Symbol<Groups<CFG>> }];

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
        type Query<const CFG: Config> =
            DmTensor<bf16, Chips, Cluster, RowSlices<CFG>, m![Queries % 16, Head]>;
        type Scores<const CFG: Config> = DmTensor<
            bf16,
            Chips,
            Cluster,
            Slices,
            m![{ Symbol<Groups<CFG>> }, Queries % 128, Keys % 64],
        >;
        type Excess = DmTensor<i32, Chips, Cluster, Slices, m![Queries % 128, Keys % 64]>;
        type Tags = VrfTensor<i4, Chips, Cluster, Slices, m![Queries % 128, Keys % 64]>;
        type Peak<const CFG: Config> = DmTensor<
            f32,
            Chips,
            Cluster,
            Slices,
            m![{ Symbol<Groups<CFG>> }, Queries % 128, 1 # 2],
        >;
        type Peaks<const CFG: Config> = DmTensor<
            f32,
            Chips,
            Cluster,
            Slices,
            m![Blocks, KvHeads % 2, { Symbol<Groups<CFG>> }, Queries % 128, 1 # 2],
        >;
        type Base<const CFG: Config> = VrfTensor<
            f32,
            Chips,
            Cluster,
            Slices,
            m![{ Symbol<Groups<CFG>> }, Queries % 128, 1 # 2],
        >;
        type Weights<const CFG: Config> = DmTensor<
            bf16,
            Chips,
            Cluster,
            Slices,
            m![KvHeads % 2, { Symbol<Groups<CFG>> }, Queries % 128, Keys % 64],
        >;
        type Product<const CFG: Config> =
            DmTensor<f32, Chips, Cluster, RowSlices<CFG>, m![KvHeads % 2, Queries % 16, Channels]>;
        type Products<const CFG: Config> = DmTensor<
            f32,
            Chips,
            Cluster,
            RowSlices<CFG>,
            m![Blocks, KvHeads % 2, Queries % 16, Channels],
        >;
        type Span = (Key, Values);
        type Running<const CFG: Config> = (Peaks<CFG>, Products<CFG>);
        type Limits = (
            DmTensor<i32, Chips, Cluster, Slices, m![Keys % 64]>,
            DmTensor<i32, Chips, Cluster, Slices, m![Queries % 128]>,
            (bool, bool),
        );

        type Stream<const CFG: Config> = m![
            Queries % 16 / 2,
            Keys % 64 / 16,
            Queries % 128 / 16,
            { Symbol<Groups<CFG>> },
            Head / 16
        ];
        type Sums<const CFG: Config> = m![
            Queries % 16 / 2,
            Keys % 64 / 16,
            Queries % 128 / 16,
            { Symbol<Groups<CFG>> },
            Keys % 16 / 8
        ];
        type Scoring<const CFG: Config, Dst> = Contract<
            Dst,
            { Transport::Switch(Tu::Main) },
            Nest<
                Routed<
                    Stream<CFG>,
                    Packets<
                        m![{ Stream<CFG> }, Queries % 2],
                        m![Head % 16],
                        m![Head % 16],
                        m![Queries % 16 / 2, Keys % 64 / 16, Head / 16],
                        m![Queries % 2, Head % 16],
                    >,
                >,
                Packets<m![{ Stream<CFG> }, Keys % 16 / 8], m![Queries % 2, Head % 16]>,
                Packets<Sums<CFG>, m![Queries % 2]>,
                Packets<m![{ Sums<CFG> }, Queries % 2], m![Keys % 8]>,
            >,
        >;

        fn load_span<const CFG: Config>(
            device: &mut Device,
            chunk: &Chunk<'_, CFG>,
            at: usize,
            landed: &mut Landed,
        ) {
            let blocks = chunk_span::<CFG, Keys>(chunk.2, at);
            flat_map::<DmTensor<_, _, _, _, _>, (), _>(
                device,
                (Entry::from_layer(chunk.1), &*blocks, landed.view_mut()),
            );
        }

        fn decode_span(device: &mut Device, span: &mut Span, landed: &Landed) {
            let turned = contramap::<
                DmTensor<f8e4m3, Chips, Cluster, Slices, m![KvHeads % 2, Head, Keys % 64]>,
                { Transport::Te(Tu::Main) },
                Columns<f8e4m3, m![KvHeads % 2], m![Head], m![Keys % 64]>,
                _,
            >(device, tokens(landed, 1));
            map(
                device,
                Map::<DmTensor<bf16, _, _, _, m![KvHeads % 2, Keys % 64, Head]>>::eights(|x| {
                    x.compared([
                        Cmp::Less(f32::INFINITY),
                        Cmp::Greater(f32::NEG_INFINITY),
                        Cmp::False,
                        Cmp::False,
                    ])
                    .and(tag::two_imm((CLEARED, 0.0f32), (SECOND_CLEARED, 0.0f32)))
                }),
                (tokens(landed, 0), span.0.view_mut()),
            );
            let channels: DmTensorViewMut<
                '_,
                bf16,
                Chips,
                Cluster,
                Slices,
                m![KvHeads % 2, Head #{!} Channels, Keys % 64],
            > = view::relabel(span.1.view_mut());
            map(
                device,
                Map::<DmTensor<bf16, _, _, _, m![KvHeads % 2, Head, Keys % 64]>>::eights(|x| {
                    x.compared([
                        Cmp::Less(f32::INFINITY),
                        Cmp::Greater(f32::NEG_INFINITY),
                        Cmp::False,
                        Cmp::False,
                    ])
                    .and(tag::two_imm((CLEARED, 0.0f32), (SECOND_CLEARED, 0.0f32)))
                }),
                (turned.view(), channels),
            );
        }

        fn register_keys(device: &mut Device, span: &Span, head: usize) -> KeyRegister {
            register(
                device,
                view::tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Keys % 64, Head], _>(
                    span.0.view(),
                    head,
                ),
            )
        }

        fn register_values(device: &mut Device, span: &Span, head: usize) -> ValueRegister {
            register(
                device,
                view::tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Channels, Keys % 64], _>(
                    span.1.view(),
                    head,
                ),
            )
        }

        fn keep_peak<const CFG: Config>(
            device: &mut Device,
            running: &mut Running<CFG>,
            peak: &Peak<CFG>,
            (block, head): (usize, usize),
        ) {
            let into = view::tile::<
                m![Blocks],
                1,
                m![
                    Blocks = 1 #{!} Blocks,
                    KvHeads % 2,
                    { Symbol<Groups<CFG>> },
                    Queries % 128,
                    1 # 2
                ],
                _,
            >(running.0.view_mut(), block);
            let into = view::tile::<
                m![KvHeads % 2],
                1,
                m![
                    Blocks = 1 #{!} Blocks,
                    KvHeads % 2 = 1 #{!} 2,
                    { Symbol<Groups<CFG>> },
                    Queries % 128,
                    1 # 2
                ],
                _,
            >(into, head);
            contramap::<
                DmTensor<_, _, _, _, m![{ Symbol<Groups<CFG>> }, Queries % 128, 1 # 2]>,
                { Transport::Direct(Tu::Main) },
                (),
                _,
            >(device, (peak.view(), into));
        }

        fn load_base<const CFG: Config>(
            device: &mut Device,
            running: &Running<CFG>,
            (block, head): (usize, usize),
        ) -> Base<CFG> {
            let from = view::tile::<
                m![Blocks],
                1,
                m![
                    Blocks = 1 # Blocks,
                    KvHeads % 2,
                    { Symbol<Groups<CFG>> },
                    Queries % 128,
                    1 # 2
                ],
                _,
            >(running.0.view(), block);
            let from = view::tile::<
                m![KvHeads % 2],
                1,
                m![
                    Blocks = 1 # Blocks,
                    KvHeads % 2 = 1 # 2,
                    { Symbol<Groups<CFG>> },
                    Queries % 128,
                    1 # 2
                ],
                _,
            >(from, head);
            register(device, from)
        }

        fn add_running<const CFG: Config>(
            device: &mut Device,
            running: &Running<CFG>,
            block: usize,
            product: &Product<CFG>,
        ) -> Product<CFG> {
            let before = contramap::<Product<CFG>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                view::tile::<
                    m![Blocks],
                    1,
                    m![Blocks = 1 # Blocks, KvHeads % 2, Queries % 16, Channels],
                    _,
                >(running.1.view(), block),
            );
            add_products(device, &before, product)
        }

        #[inline]
        fn land_limits<const CFG: Config>(
            device: &mut Device,
            pages: &AttnPages<CFG>,
            (keys, rows): (usize, usize),
        ) -> Limits {
            let base = keys.min(rows);
            let (keys, rows) = (keys - base, rows - base);
            (
                dma(
                    device,
                    window::<CFG, Keys, { Keys::SIZE }>(&pages.positions, keys - keys % 2),
                ),
                dma(
                    device,
                    window::<CFG, Queries, { Queries::SIZE }>(&pages.positions, rows - rows % 2),
                ),
                (keys % 2 == 1, rows % 2 == 1),
            )
        }

        #[inline]
        fn tag_limits(device: &mut Device, limits: &Limits, zeros: &Excess) -> Tags {
            let (mut keys, mut rows) = (dm(), dm());
            shift(device, &limits.0, limits.2.0, &mut keys);
            let keys = register::<VrfTensor<i32, Chips, Cluster, Slices, m![Keys % 64]>, _>(
                device,
                keys.view(),
            );
            shift(device, &limits.1, limits.2.1, &mut rows);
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

        fn visit<const CFG: Config>(
            device: &mut Device,
            (span, queries, at, block, ends): (&Span, [Query<CFG>; 2], usize, usize, bool),
            chunk: &Chunk<'_, CFG>,
            running: &mut Running<CFG>,
            mut settle: impl FnMut(&mut Device, &Product<CFG>, &mut Products<CFG>),
        ) {
            let start = chunk.4 + block * Queries::SIZE;
            let keys = at * Keys::SIZE;
            let whole = keys + Keys::SIZE <= start;
            let scale = f32::from_bits(SCALE as u32);
            if at == 0 {
                if whole {
                    type Sampled<const CFG: Config> = DmTensor<
                        bf16,
                        Chips,
                        Cluster,
                        Slices,
                        m![{ Symbol<Groups<CFG>> }, Queries % 128, Keys % 16],
                    >;
                    type SampleStream<const CFG: Config> = m![Queries % 16 / 2, Queries % 128 / 16, { Symbol<Groups<CFG>> }, Head / 16];
                    type SampleSums<const CFG: Config> = m![
                        Queries % 16 / 2,
                        Queries % 128 / 16,
                        { Symbol<Groups<CFG>> },
                        Keys % 16 / 8
                    ];
                    let mut weights = alloc::<Weights<CFG>>();
                    let mut product = alloc::<Product<CFG>>();
                    #[expect(
                        clippy::needless_range_loop,
                        reason = "device unrolling requires indexed loops"
                    )]
                    #[unroll]
                    for head in 0..2 {
                        let sample_keys = view::tile::<
                            m![KvHeads % 2],
                            1,
                            m![KvHeads % 2 = 1 # 2, Keys % 64, Head],
                            _,
                        >(span.0.view(), head);
                        let sample_keys = view::tile::<
                            m![Keys % 64 / 16],
                            1,
                            m![KvHeads % 2 = 1 # 2, Keys % 64 / 16 = 1 # 4, Keys % 16, Head],
                            _,
                        >(sample_keys, 0);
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
                        >(device, sample_keys);
                        let raw = contract(
                            device,
                            Contract::<
                                Sampled<CFG>,
                                { Transport::Switch(Tu::Main) },
                                Nest<
                                    Routed<
                                        SampleStream<CFG>,
                                        Packets<
                                            m![{ SampleStream<CFG> }, Queries % 2],
                                            m![Head % 16],
                                            m![Head % 16],
                                            m![Queries % 16 / 2, Head / 16],
                                            m![Queries % 2, Head % 16],
                                        >,
                                    >,
                                    Packets<
                                        m![{ SampleStream<CFG> }, Keys % 16 / 8],
                                        m![Queries % 2, Head % 16],
                                    >,
                                    Packets<SampleSums<CFG>, m![Queries % 2]>,
                                    Packets<m![{ SampleSums<CFG> }, Queries % 2], m![Keys % 8]>,
                                >,
                            >::then(LaneMode::Interleaved, |x| {
                                x.plain().fp(|x| x.mul(scale))
                            }),
                            ((queries[head].view(), SPREAD), &sample, ()),
                        );
                        let values = register_values(device, span, head);
                        let key = register_keys(device, span, head);
                        let peak = reduce(
                            device,
                            Reduce::<
                                { ReduceOp::Max },
                                Peak<CFG>,
                                Along<
                                    Keys,
                                    Packets<
                                        m![{ Symbol<Groups<CFG>> }, Queries % 128, Keys % 16 / 8],
                                        m![Keys % 8],
                                    >,
                                    m![{ Symbol<Groups<CFG>> }, Queries % 128],
                                    m![1 # 2],
                                >,
                            >::on(|x| x.fours(), |x| x.pad()),
                            raw.view(),
                        );
                        let peak = span_peak::<CFG>(device, &peak);
                        if !ends {
                            keep_peak::<CFG>(device, running, &peak, (block, head));
                        }
                        let base = register::<Base<CFG>, _>(device, peak.view());
                        let operands = (&queries[head], &key, &base);
                        score_visible::<CFG>(device, scale, operands, (&mut weights, head));
                        weigh::<CFG>(device, (&weights, head), values, &mut product);
                    }
                    settle(device, &product, &mut running.1);
                } else {
                    let limits = land_limits::<CFG>(device, chunk.2, (keys, start));
                    let mut weights = alloc::<Weights<CFG>>();
                    let mut product = alloc::<Product<CFG>>();
                    let key = register_keys(device, span, 0);
                    let values = register_values(device, span, 0);
                    let zeros = register::<Excess, _>(device, Fill::<0>);
                    let raw = score::<CFG>(device, scale, &queries[0], &key);
                    let tags = tag_limits(device, &limits, &zeros);
                    let key = register_keys(device, span, 1);
                    let mut exponentiate =
                        |device: &mut Device,
                         raw: &Scores<CFG>,
                         weights: &mut Weights<CFG>,
                         head: usize| {
                            let mut local = alloc::<Peak<CFG>>();
                            #[unroll]
                            for at in 0..4 {
                                let into = view::tile::<
                                    m![{ Symbol<Groups<CFG>> }],
                                    1,
                                    m![{ Symbol<Groups<CFG>> } = 1 #{!} 4, Queries % 128, 1 # 2],
                                    _,
                                >(local.view_mut(), at);
                                reduce(
                                    device,
                                    Reduce::<
                                        { ReduceOp::Max },
                                        Peak<CFG>,
                                        Along<
                                            Keys,
                                            Packets<m![Queries % 128, Keys % 64 / 8], m![Keys % 8]>,
                                            m![Queries % 128],
                                            m![1 # 2],
                                        >,
                                    >::untagged(
                                        |x| {
                                            x.tagged(&tags)
                                                .select(HIDDEN.into(), f32::from_bits(LOWEST))
                                                .fours()
                                        },
                                        |m| m.pad(),
                                    ),
                                    (group::<CFG>(raw, at), into),
                                );
                            }
                            let peak = span_peak::<CFG>(device, &local);
                            let top_of = |device: &mut Device, at: usize| {
                                register::<
                                    VrfTensor<
                                        f32,
                                        Chips,
                                        Cluster,
                                        Slices,
                                        m![Queries % 128, 1 # 2],
                                    >,
                                    _,
                                >(
                                    device,
                                    view::tile::<
                                        m![{ Symbol<Groups<CFG>> }],
                                        1,
                                        m![{ Symbol<Groups<CFG>> } = 1 # 4, Queries % 128, 1 # 2],
                                        _,
                                    >(peak.view(), at),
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
                                    ZipWith::<
                                        DmTensor<
                                            bf16,
                                            Chips,
                                            Cluster,
                                            Slices,
                                            m![Queries % 128, Keys % 64],
                                        >,
                                    >::eights(
                                        |x, (tags, top)| {
                                            x.tagged(tags)
                                                .select(HIDDEN.into(), f32::from_bits(LOWEST))
                                                .fp(|x| x.sub(top).exp())
                                                .min(CEILING)
                                        },
                                    ),
                                    (
                                        group::<CFG>(raw, at),
                                        (&tags, &tops[at]),
                                        group_mut::<CFG>(weights, (head, at)),
                                    ),
                                );
                            }
                            if !ends {
                                keep_peak::<CFG>(device, running, &peak, (block, head));
                            }
                        };
                    exponentiate(device, &raw, &mut weights, 0);
                    weigh::<CFG>(device, (&weights, 0), values, &mut product);
                    let values = register_values(device, span, 1);
                    let raw = score::<CFG>(device, scale, &queries[1], &key);
                    exponentiate(device, &raw, &mut weights, 1);
                    weigh::<CFG>(device, (&weights, 1), values, &mut product);
                    settle(device, &product, &mut running.1);
                }
            } else if whole {
                let mut weights = alloc::<Weights<CFG>>();
                let mut product = alloc::<Product<CFG>>();
                let key = register_keys(device, span, 0);
                let base = load_base::<CFG>(device, running, (block, 0));
                let values = register_values(device, span, 0);
                score_visible::<CFG>(device, scale, (&queries[0], &key, &base), (&mut weights, 0));
                let key = register_keys(device, span, 1);
                weigh::<CFG>(device, (&weights, 0), values, &mut product);
                let base = load_base::<CFG>(device, running, (block, 1));
                let values = register_values(device, span, 1);
                score_visible::<CFG>(device, scale, (&queries[1], &key, &base), (&mut weights, 1));
                weigh::<CFG>(device, (&weights, 1), values, &mut product);
                let sum = add_running::<CFG>(device, running, block, &product);
                settle(device, &sum, &mut running.1);
            } else {
                let limits = land_limits::<CFG>(device, chunk.2, (keys, start));
                let mut weights = alloc::<Weights<CFG>>();
                let mut product = alloc::<Product<CFG>>();
                let key = register_keys(device, span, 0);
                let base = load_base::<CFG>(device, running, (block, 0));
                let values = register_values(device, span, 0);
                let zeros = register::<Excess, _>(device, Fill::<0>);
                let raw = score_hidden::<CFG>(device, scale, (&queries[0], &key, &base));
                let tags = tag_limits(device, &limits, &zeros);
                let key = register_keys(device, span, 1);
                clear_hidden::<CFG>(device, (&raw, &tags), (&mut weights, 0));
                weigh::<CFG>(device, (&weights, 0), values, &mut product);
                let base = load_base::<CFG>(device, running, (block, 1));
                let values = register_values(device, span, 1);
                let raw = score_hidden::<CFG>(device, scale, (&queries[1], &key, &base));
                clear_hidden::<CFG>(device, (&raw, &tags), (&mut weights, 1));
                weigh::<CFG>(device, (&weights, 1), values, &mut product);
                let sum = add_running::<CFG>(device, running, block, &product);
                settle(device, &sum, &mut running.1);
            }
        }

        #[inline]
        fn shift<E: M>(
            device: &mut Device,
            positions: &DmTensor<i32, Chips, Cluster, Slices, E>,
            odd: bool,
            moved: &mut DmTensor<i32, Chips, Cluster, Slices, E>,
        ) {
            if odd {
                map(
                    device,
                    Map::<DmTensor<i32, _, _, _, E>>::words(|x| x.add(1)),
                    (positions.view(), moved.view_mut()),
                );
            } else {
                contramap::<DmTensor<_, _, _, _, E>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    (positions.view(), moved.view_mut()),
                );
            }
        }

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
            let landed: DmTensorView<
                '_,
                f8e4m3,
                Chips,
                Cluster,
                Slices,
                m![Keys % 64, KeyValue, KvHeads % 2, Head],
            > = view::relabel(landed.view());
            view::tile::<m![KeyValue], 1, m![Keys % 64, KeyValue = 1 # 2, KvHeads % 2, Head], _>(
                landed, kv,
            )
        }

        fn score<const CFG: Config>(
            device: &mut Device,
            scale: f32,
            query: &Query<CFG>,
            key: &KeyRegister,
        ) -> Scores<CFG> {
            contract(
                device,
                Scoring::<CFG, Scores<CFG>>::then(LaneMode::Interleaved, |x| {
                    x.plain().fp(|x| x.mul(scale))
                }),
                ((query.view(), SPREAD), key, ()),
            )
        }

        fn score_visible<const CFG: Config>(
            device: &mut Device,
            scale: f32,
            (query, key, base): (&Query<CFG>, &KeyRegister, &Base<CFG>),
            (weights, head): (&mut Weights<CFG>, usize),
        ) {
            contract(
                device,
                Scoring::<CFG, Weights<CFG>>::then(LaneMode::Interleaved, |x| {
                    let weights = x.plain().fp(|x| x.mul_add(-scale, base).neg_exp());
                    weights.min(CEILING)
                }),
                ((query.view(), SPREAD), key, head_mut::<CFG>(weights, head)),
            );
        }

        fn score_hidden<const CFG: Config>(
            device: &mut Device,
            scale: f32,
            (query, key, base): (&Query<CFG>, &KeyRegister, &Base<CFG>),
        ) -> Scores<CFG> {
            contract(
                device,
                Scoring::<CFG, Scores<CFG>>::then(LaneMode::Interleaved, |x| {
                    let weights = x.plain().fp(|x| x.mul_add(-scale, base).neg_exp());
                    weights.min(CEILING)
                }),
                ((query.view(), SPREAD), key, ()),
            )
        }

        fn span_peak<const CFG: Config>(device: &mut Device, local: &Peak<CFG>) -> Peak<CFG> {
            reduce(
                device,
                Reduce::<
                    { ReduceOp::Max },
                    Peak<CFG>,
                    reduce::Slices<
                        Packets<
                            m![{ Symbol<Groups<CFG>> }, Queries % 128 / 4],
                            m![Queries % 4, 1 # 2],
                        >,
                    >,
                >::new()
                .within(KEY_LEVELS),
                local.view(),
            )
        }

        fn clear_hidden<const CFG: Config>(
            device: &mut Device,
            (raw, tags): (&Scores<CFG>, &Tags),
            (weights, head): (&mut Weights<CFG>, usize),
        ) {
            #[unroll]
            for at in 0..4 {
                zip_with(
                    device,
                    ZipWith::<
                        DmTensor<bf16, Chips, Cluster, Slices, m![Queries % 128, Keys % 64]>,
                    >::eights(|x, tags| x.tagged(tags).select(HIDDEN.into(), 0.0f32)),
                    (
                        group::<CFG>(raw, at),
                        tags,
                        group_mut::<CFG>(weights, (head, at)),
                    ),
                );
            }
        }

        fn weigh<const CFG: Config>(
            device: &mut Device,
            (weights, head): (&Weights<CFG>, usize),
            values: ValueRegister,
            product: &mut Product<CFG>,
        ) {
            type Fetch<const CFG: Config> = m![
                Queries % 16,
                Channels / 16,
                Queries % 128 / 16,
                { Symbol<Groups<CFG>> } / 2,
                Keys % 64 / 16
            ];
            type Totals<const CFG: Config> = m![
                Queries % 16,
                Channels / 16,
                Queries % 128 / 16,
                { Symbol<Groups<CFG>> } / 2,
                Channels % 16 / 8
            ];
            let weights = view::tile::<
                m![KvHeads % 2],
                1,
                m![KvHeads % 2 = 1 # 2, { Symbol<Groups<CFG>> }, Queries % 128, Keys % 64],
                _,
            >(weights.view(), head);
            let product = view::tile::<
                m![KvHeads % 2],
                1,
                m![KvHeads % 2 = 1 #{!} 2, Queries % 16, Channels],
                _,
            >(product.view_mut(), head);
            contract(
                device,
                Contract::<
                    Product<CFG>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<
                            m![{ Fetch<CFG> }, { Symbol<Groups<CFG>> } % 2],
                            m![Keys % 16],
                            m![Keys % 16],
                            Fetch<CFG>,
                            m![{ Symbol<Groups<CFG>> } % 2, Keys % 16],
                        >,
                        Packets<
                            m![{ Fetch<CFG> }, Channels % 16 / 8],
                            m![{ Symbol<Groups<CFG>> } % 2, Keys % 16],
                        >,
                        Packets<Totals<CFG>, m![{ Symbol<Groups<CFG>> } % 2]>,
                        Packets<m![{ Totals<CFG> }, { Symbol<Groups<CFG>> } % 2], m![Channels % 8]>,
                    >,
                >::then(LaneMode::Interleaved, |x| {
                    x.reduce_slices::<{ ReduceOp::Sum }, _, m![Queries % 16, Channels / 8]>()
                }),
                (weights, &values, product),
            );
        }

        fn head_mut<const CFG: Config>(
            weights: &mut Weights<CFG>,
            head: usize,
        ) -> DmTensorViewMut<
            '_,
            bf16,
            Chips,
            Cluster,
            Slices,
            m![KvHeads % 2 = 1 #{!} 2, { Symbol<Groups<CFG>> }, Queries % 128, Keys % 64],
        > {
            view::tile::<
                m![KvHeads % 2],
                1,
                m![KvHeads % 2 = 1 #{!} 2, { Symbol<Groups<CFG>> }, Queries % 128, Keys % 64],
                _,
            >(weights.view_mut(), head)
        }

        fn group<const CFG: Config>(
            scores: &Scores<CFG>,
            at: usize,
        ) -> DmTensorView<
            '_,
            bf16,
            Chips,
            Cluster,
            Slices,
            m![{ Symbol<Groups<CFG>> } = 1 # 4, Queries % 128, Keys % 64],
        > {
            view::tile::<
                m![{ Symbol<Groups<CFG>> }],
                1,
                m![{ Symbol<Groups<CFG>> } = 1 # 4, Queries % 128, Keys % 64],
                _,
            >(scores.view(), at)
        }

        fn group_mut<const CFG: Config>(
            weights: &mut Weights<CFG>,
            (head, group): (usize, usize),
        ) -> DmTensorViewMut<
            '_,
            bf16,
            Chips,
            Cluster,
            Slices,
            m![
                KvHeads % 2 = 1 #{!} 2,
                { Symbol<Groups<CFG>> } = 1 #{!} 4,
                Queries % 128,
                Keys % 64
            ],
        > {
            view::tile::<
                m![{ Symbol<Groups<CFG>> }],
                1,
                m![
                    KvHeads % 2 = 1 #{!} 2,
                    { Symbol<Groups<CFG>> } = 1 #{!} 4,
                    Queries % 128,
                    Keys % 64
                ],
                _,
            >(head_mut::<CFG>(weights, head), group)
        }

        #[inline]
        fn load_queries<const CFG: Config>(
            device: &mut Device,
            chunk: &Chunk<'_, CFG>,
            block: usize,
        ) -> [Query<CFG>; 2] {
            let load = |device: &mut Device, head: usize| {
                let rows = view::tile::<
                    m![MaxRows],
                    { Queries::SIZE },
                    m![MaxRows = 1024 # MaxRows, KvHeads, { Symbol<Groups<CFG>> }, Head],
                    _,
                >(chunk.0.view(), block * Queries::SIZE);
                let rows: HbmTensorView<
                    '_,
                    bf16,
                    Chips,
                    m![Queries # MaxRows, KvHeads, { Symbol<Groups<CFG>> }, Head],
                > = view::relabel(rows);
                let rows = view::tile::<
                    m![KvHeads % 2],
                    1,
                    m![
                        Queries # MaxRows,
                        KvHeads / 2,
                        KvHeads % 2 = 1 # 2,
                        { Symbol<Groups<CFG>> },
                        Head
                    ],
                    _,
                >(rows, head);
                dma::<Query<CFG>, _>(device, rows)
            };
            [load(device, 0), load(device, 1)]
        }

        pub(super) fn attend<const CFG: Config, const ROWS: usize>(
            device: &mut Device,
            chunk: Chunk<'_, CFG>,
            inv: &HbmTensor<f32, Chips, ScaleScalar>,
        ) -> Attended<CFG> {
            const SPAN: usize = Keys::SIZE;
            const BLOCK: usize = Queries::SIZE;
            let (_, _, _, rows, history) = chunk;
            let pairs = rows.div_ceil(2 * Wide::SIZE);
            let blocks = rows.div_ceil(BLOCK).min(const { ROWS.div_ceil(BLOCK) });
            let spans = (history + rows)
                .div_ceil(SPAN)
                .min(CausalReach::<CFG>::SIZE / SPAN);
            let ahead = history.div_ceil(BLOCK);
            let mut out: Attended<CFG> = (hbm(), hbm(), hbm());

            let inv =
                dma::<DmTensor<f32, Chips, Cluster, RowSlices<CFG>, ScaleScalar>, _>(device, inv);
            let mut landed = alloc::<Landed>();
            load_span::<CFG>(device, &chunk, 0, &mut landed);
            let mut loaded: Span = (
                alloc::<Key>(),
                register(device, Fill::<{ ONE.to_bits() as u32 }>),
            );
            let mut running: Running<CFG> = (dm(), dm());

            let finish = |device: &mut Device,
                          product: &Product<CFG>,
                          own: &mut HeadSpill<CFG>,
                          block: usize| {
                store_heads::<
                    CFG,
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
                        decode_span(device, &mut loaded, &landed);
                    }
                    let queries = load_queries::<CFG>(device, &chunk, block);
                    if at == 0 {
                        load_span::<CFG>(device, &chunk, span + 1, &mut landed);
                    }
                    visit::<CFG>(
                        device,
                        (&loaded, queries, span, block, ends(block) == span),
                        &chunk,
                        &mut running,
                        |device, product, held| {
                            if ends(block) == span {
                                finish(device, product, &mut out.0, block);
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
                share_heads::<CFG>(device, &out.0, &mut out.1, 2 * block);
                share_heads::<CFG>(device, &out.0, &mut out.1, 2 * block + 1);
            }
            let mut last =
                |device: &mut Device, block: usize, first: bool, out: &mut Attended<CFG>| {
                    if first {
                        decode_span(device, &mut loaded, &landed);
                    }
                    let queries = load_queries::<CFG>(device, &chunk, block);
                    visit::<CFG>(
                        device,
                        (&loaded, queries, span, block, true),
                        &chunk,
                        &mut running,
                        |device, product, _| {
                            finish(device, product, &mut out.0, block);
                        },
                    );
                };
            for at in 0..(blocks - 1 - ended).min(const { ROWS.div_ceil(BLOCK) - 1 }) {
                let block = ended + at;
                last(device, block, at == 0, &mut out);
                share_heads::<CFG>(device, &out.0, &mut out.1, 2 * block);
                share_heads::<CFG>(device, &out.0, &mut out.1, 2 * block + 1);
            }
            let block = blocks - 1;
            last(device, block, block == ended, &mut out);
            if const { ROWS > 2 * Wide::SIZE } {
                share_heads::<CFG>(device, &out.0, &mut out.1, 2 * block);
            }
            share_heads::<CFG>(device, &out.0, &mut out.2, pairs - 1);
            out
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tile<'c, const CFG: Config, T: AxisName, const L: usize, const EPSILON: usize>(
        device: &mut Device,
        rows: usize,
        causal_rows: usize,
        stack: &Layers<CFG, (Depth<L>, Dram)>,
        input: HalfRows<CFG>,
        rot_low: &RotRows,
        rot_high: &RotRows,
        cache: CachePool<'c>,
        slots: &SlotTable,
        items: &DecodeItems<CFG>,
        shape: &DecodeShape,
        pages: &AttnPages<CFG>,
    ) -> (HalfRows<CFG>, CachePool<'c>) {
        let history = pages.history.extent::<m![{ Symbol<CausalReach<CFG>> }]>();
        let mut res = dma::<NormDm<CFG, bf16, T>, _>(device, (&input, 0usize));
        let norm0 = Depth::layer(&stack.input_norm, 0);
        let inv0 = Depth::layer(&stack.qkv_inv, 0);
        let mut coded = rms_norm_encode::<CFG, T, EPSILON>(device, &res, &norm0, &inv0);
        let mut cache = cache;
        for l in 0..L {
            let qkv_w_hbm = Depth::layer(&stack.qkv_codes, l);
            let qkv_sc_hbm = Depth::layer(&stack.qkv_scale, l);
            let qkv_spill = gather::<HiddenSpillTile<CFG, T>, _>(device, &coded);
            let qkv_sc_dm = dma::<QkvScaleDm<CFG, T>, _>(device, &*qkv_sc_hbm);
            let qkv_w = dma::<QkvWeightDm<CFG>, _>(device, &*qkv_w_hbm);
            let qkv_rep = dma::<QkvRepDm<CFG, T>, _>(device, &qkv_spill);
            let qkv_sc = register::<QkvScaleVrf<CFG, T>, _>(device, &qkv_sc_dm);
            let qkv_trf = register::<QkvTrf<CFG, T>, _>(device, &qkv_rep);
            let qkv_dm = contract(
                device,
                Contract::<QkvProjDm<CFG, T>, { Transport::Direct(Tu::Main) }>::new(),
                (&qkv_trf, &qkv_w, &qkv_sc),
            );
            let turns = |device: &mut Device, rows: &RotRows| {
                type All<T> = Symbol<Tiles<MaxRows, T>>;
                let rows: HbmTensorView<'_, bf16, Chips, m![{ All<T> }, T, Head]> =
                    view::relabel(rows.view());
                let row =
                    view::tile::<All<T>, 1, m![{ All<T> } = 1 # ({ All<T> }), T, Head], _>(rows, 0);
                let row: HbmTensorView<'_, bf16, Chips, m![OneFill # ({ All<T> }), T, Head]> =
                    view::relabel(row);
                dma::<Turns<Chips, QkvCluster<CFG>, QkvRed<CFG, T>, Symbol<OneFill>, T, Head>, _>(
                    device, row,
                )
            };
            let low = turns(device, rot_low);
            let high = turns(device, rot_high);
            let o_sc_dm = dma::<OScaleDm<CFG, T>, _>(device, &*Depth::layer(&stack.o_scale, l));
            let o_w = dma::<OWeightDm<CFG>, _>(device, &*Depth::layer(&stack.o_codes, l));
            let turned = rotate(device, (&qkv_dm, (&low, &high), 0));
            let heads = store_heads_row::<CFG, MaxRows, T>(
                device,
                (hbm(), hbm(), hbm()),
                0,
                (&turned, &qkv_dm),
            );
            cache = Scatter.forward(device, (cache, slots, (&heads.1, &heads.2), (l, 0..rows)));

            let o_rep = if causal_rows == 0 {
                let first = view::alias_tile::<
                    m![Fills],
                    1,
                    m![{ Symbol<Wide> }, { Symbol<LocalQHeads<CFG>> }, Head],
                    m![{ Symbol<Wide> }, { Symbol<LocalQHeads<CFG>> }, Head],
                    _,
                    _,
                    _,
                >(&heads.0, 0);
                let out = attend_sharded::<CFG>(device, &*first, &cache, items, shape, l);
                let attn_dm = dma::<AttnOutDm<CFG, bf16, T>, _>(device, (&out, 0usize));
                let o_inv_dm = dma::<AttnInvDm<CFG, T>, _>(device, &*Depth::layer(&stack.o_inv, l));
                let o_inv_vrf = register::<AttnInvVrf<CFG, T>, _>(device, &o_inv_dm);
                let attn_fp8 = map(
                    device,
                    Map::<
                        AttnOutDm<CFG, f8e4m3, T>,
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
                let o_spill = gather::<OSpillTile<CFG, T>, _>(device, &attn_fp8);
                dma::<ORepDm<CFG, T>, _>(device, &o_spill)
            } else {
                let q_by_head = by_head::<CFG>(&heads.0);
                let chunk: Chunk<'_, CFG> = (
                    &*q_by_head,
                    Layer {
                        blocks: &*cache.blocks,
                        entry: l * cache.stride,
                    },
                    pages,
                    causal_rows,
                    history,
                );
                let inv = Depth::layer(&stack.o_inv, l);
                let attended = if history == 0 {
                    streamed::attend::<CFG, { Wide::SIZE }, _>(device, chunk, &inv, |_| ()).0
                } else {
                    resident::attend::<CFG, { Wide::SIZE }>(device, chunk, &inv)
                };
                load_heads::<CFG, T>(device, &attended.2, 0)
            };
            let o_sc = register::<OScaleVrf<CFG, T>, _>(device, &o_sc_dm);
            let o_trf = register::<OTrf<CFG, T>, _>(device, &o_rep);
            let o_dm = contract(
                device,
                Contract::<OProjDm<CFG, T>, { Transport::Direct(Tu::Main) }>::new(),
                (&o_trf, &o_w, &o_sc),
            );
            let o_hbm = dma::<OHbm<CFG, T>, _>(device, &o_dm);
            let o_res_dm = dma::<NormDm<CFG, bf16, T>, _>(device, &o_hbm);
            let res1 = add(device, (res.view(), o_res_dm.view()));
            let post_w = Depth::layer(&stack.post_norm, l);
            let mlp_inv = Depth::layer(&stack.mlp_inv, l);
            let mlp_coded = rms_norm_encode::<CFG, T, EPSILON>(device, &res1, &post_w, &mlp_inv);

            let gate_sc_hbm = Depth::layer(&stack.gate_scale, l);
            let up_sc_hbm = Depth::layer(&stack.up_scale, l);
            let down_inv_hbm = Depth::layer(&stack.down_inv, l);
            let down_sc_hbm = Depth::layer(&stack.down_scale, l);
            let gate_hbm = Depth::layer(&stack.gate_codes, l);
            let up_hbm = Depth::layer(&stack.up_codes, l);
            let down_hbm = Depth::layer(&stack.down_codes, l);

            let mlp_spill = gather::<HiddenSpillTile<CFG, T>, _>(device, &mlp_coded);
            let gate_sc_dm = dma::<MlpScaleDm<CFG, T>, _>(device, &*gate_sc_hbm);
            let up_sc_dm = dma::<MlpScaleDm<CFG, T>, _>(device, &*up_sc_hbm);
            let down_inv_dm = dma::<MlpScaleDm<CFG, T>, _>(device, &*down_inv_hbm);
            let gate_w = dma::<MlpWeightDm<CFG>, _>(device, &*gate_hbm);
            let mlp_rep = dma::<MlpRepDm<CFG, T>, _>(device, &mlp_spill);
            let gate_sc = register::<MlpScaleVrf<CFG, T>, _>(device, &gate_sc_dm);
            let mlp_trf = register::<MlpTrf<CFG, T>, _>(device, &mlp_rep);

            let g = contract(
                device,
                Contract::<MlpOutDm<CFG, T>, { Transport::Direct(Tu::Main) }>::new(),
                (&mlp_trf, &gate_w, &gate_sc),
            );
            let up_w = dma::<MlpWeightDm<CFG>, _>(device, &*up_hbm);
            let up_sc = register::<MlpScaleVrf<CFG, T>, _>(device, &up_sc_dm);
            let down_sc_dm = dma::<DownScaleDm<CFG, T>, _>(device, &*down_sc_hbm);
            let u = contract(
                device,
                Contract::<MlpOutDm<CFG, T>, { Transport::Direct(Tu::Main) }>::new(),
                (&mlp_trf, &up_w, &up_sc),
            );
            let down_w = dma::<DownWeightDm<CFG>, _>(device, &*down_hbm);
            let sw = swiglu(device, (&g, &u));
            let down_inv_vrf = register::<MlpScaleVrf<CFG, T>, _>(device, &down_inv_dm);
            let q: MlpProdDm<CFG, T> =
                encode_product::<CFG, { Tu::Main }, T>(device, &sw, &down_inv_vrf);
            let down_spill = dma::<MlpDownSpillTile<CFG, T>, _>(device, &q);

            let down_rep = dma::<DownRepDm<CFG, T>, _>(device, &down_spill);
            let down_sc = register::<DownScaleVrf<CFG, T>, _>(device, &down_sc_dm);
            let down_trf = register::<DownTrf<CFG, T>, _>(device, &down_rep);
            let d = contract(
                device,
                Contract::<DownOutDm<CFG, T>, { Transport::Direct(Tu::Main) }>::new(),
                (&down_trf, &down_w, &down_sc),
            );
            let down_own: DownOwnTile<CFG, T> = {
                let mut own = hbm();
                let mut copy = |chip: usize| {
                    let from = d
                        .view()
                        .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
                        .cluster_tile::<DownOwner<CFG>, 1, FromTwo<DownOwner<CFG>>>(chip);
                    let into = own.view_mut().chip_tile::<Chips, 1, IntoTwo<Chips>>(chip);
                    contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(
                        device,
                        (from, into),
                    );
                };
                copy(0);
                copy(1);
                own
            };
            let down_peer = {
                let mut sent: DmTensor<
                    bf16,
                    Chips,
                    m![1 # 2],
                    DownRed<CFG, T>,
                    m![T % 8, { H<CFG> } % ({ DStride<CFG> })],
                > = dm();
                let mut copy = |chip: usize| {
                    let from = d
                        .view()
                        .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
                        .cluster_tile::<DownOwner<CFG>, 1, FromTwo<DownOwner<CFG>>>(1 - chip);
                    let into = sent.view_mut().chip_tile::<Chips, 1, IntoTwo<Chips>>(chip);
                    contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                        device,
                        (from, into),
                    );
                };
                copy(0);
                copy(1);
                let mut slots = alloc::<DownPeerTile<CFG, T>>();
                let every: HbmTensorViewMut<
                    '_,
                    bf16,
                    Broadcast<2>,
                    m![
                        { DownOwner<CFG> },
                        { DownBlocks<CFG> },
                        T / 8,
                        T % 8,
                        { H<CFG> } % ({ DStride<CFG> })
                    ],
                > = view::relabel(slots.view_mut());
                let every: HbmTensorViewMut<
                    '_,
                    bf16,
                    Broadcast<2>,
                    m![
                        { Chips },
                        { DownBlocks<CFG> },
                        T / 8,
                        T % 8,
                        { H<CFG> } % ({ DStride<CFG> })
                    ],
                > = view::relabel(every);
                contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    (sent.view(), every),
                );
                slots
            };

            let s0 = dma::<NormDm<CFG, bf16, T>, _>(device, &down_own);
            let s1 = {
                let mut landed = alloc::<NormDm<CFG, bf16, T>>();
                let mut copy = |chip: usize| {
                    let from = view::tile::<
                        DownOwner<CFG>,
                        1,
                        m![
                            { DownOwner<CFG> } = 1 # 2,
                            { DownBlocks<CFG> },
                            T / 8,
                            T % 8,
                            { H<CFG> } % ({ DStride<CFG> })
                        ],
                        _,
                    >(down_peer.view(), 1 - chip)
                    .chip_tile::<Chips, 1, FromTwo<Chips>>(chip);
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
            let prev_vrf = register::<NormVrf<CFG, T>, _>(device, &res1);
            let res2 = zip_with(
                device,
                ZipWith::<
                    NormDm<CFG, bf16, T>,
                    Interleave<m![{ RowElem<T> }, { H<CFG> } % ({ HPart<CFG> }) / 8]>,
                >::eights(|pair| pair.fp(|pair| pair.zip_add()).plus(&prev_vrf)),
                (s0.view(), s1.view()),
            );

            if l + 1 < L {
                let nw = Depth::layer(&stack.input_norm, l + 1);
                let ninv = Depth::layer(&stack.qkv_inv, l + 1);
                coded = rms_norm_encode::<CFG, T, EPSILON>(device, &res2, &nw, &ninv);
                res = res2;
            } else {
                res = res2;
                coded = alloc::<NormDm<CFG, f8e4m3, T>>();
            }
        }

        let out_init = alloc::<HalfRows<CFG>>();
        let out = dma::<HalfRows<CFG>, _>(device, (out_init, 0usize, &res));
        let _ = input;
        (out, cache)
    }

    fn store_heads_row<const CFG: Config, R: AxisName, T: AxisName>(
        device: &mut Device,
        mut heads: HeadRows<CFG, R>,
        at: usize,
        (turned, plain): (&QkvProjDm<CFG, T>, &QkvProjDm<CFG, T>),
    ) -> HeadRows<CFG, R> {
        type All<R, T> = Symbol<Tiles<R, T>>;
        #[unroll]
        for q in 0..2 {
            let q_view: HbmTensorViewMut<
                '_,
                bf16,
                Chips,
                m![{ All<R, T> }, T, { QkvCluster<CFG> }, { QkvBlocks<CFG> }, SliceQueries, Head],
            > = view::relabel(heads.0.view_mut());
            let into = view::tile::<
                All<R, T>,
                1,
                m![
                    { All<R, T> } = 1 #{!} ({ All<R, T> }),
                    T,
                    { QkvCluster<CFG> },
                    { QkvBlocks<CFG> },
                    SliceQueries,
                    Head
                ],
                _,
            >(q_view, at);
            let into = view::tile::<
                m![SliceQueries],
                1,
                m![
                    { All<R, T> } = 1 #{!} ({ All<R, T> }),
                    T,
                    { QkvCluster<CFG> },
                    { QkvBlocks<CFG> },
                    SliceQueries = 1 #{!} 2,
                    Head
                ],
                _,
            >(into, q);
            let from = view::tile::<
                m![{ Qh<CFG> } % ({ QhThird<CFG> })],
                1,
                m![T % 8, { Qh<CFG> } % ({ QhThird<CFG> }) = 1 # 3, Head],
                _,
            >(turned.view(), q);
            contramap::<_, { Transport::Tdma }, (), _>(device, (from, into));
        }
        let last =
            |device: &mut Device, from: &QkvProjDm<CFG, T>, to: &mut KvHbm<R>, cluster: usize| {
                let to_view: HbmTensorViewMut<
                    '_,
                    bf16,
                    Chips,
                    m![{ All<R, T> }, T, { QkvBlocks<CFG> }, Head],
                > = view::relabel(to.view_mut());
                let into = view::tile::<
                    All<R, T>,
                    1,
                    m![{ All<R, T> } = 1 #{!} ({ All<R, T> }), T, { QkvBlocks<CFG> }, Head],
                    _,
                >(to_view, at);
                let from = view::tile::<
                    m![{ Qh<CFG> } % ({ QhThird<CFG> })],
                    1,
                    m![T % 8, { Qh<CFG> } % ({ QhThird<CFG> }) = 1 # 3, Head],
                    _,
                >(
                    from.view()
                        .cluster_tile::<QkvCluster<CFG>, 1, FromTwo<QkvCluster<CFG>>>(cluster),
                    2,
                );
                contramap::<_, { Transport::Tdma }, (), _>(device, (from, into));
            };
        last(device, turned, &mut heads.1, 0);
        last(device, plain, &mut heads.2, 1);
        heads
    }

    fn chunk_span<'a, const CFG: Config, Keys: AxisName>(
        pages: &'a AttnPages<CFG>,
        at: usize,
    ) -> Alias<'a, HbmTensor<i32, Chips, m![{ Symbol<Keys> } / Block]>> {
        type Spans<const CFG: Config, Keys> = m![{ Symbol<Pieces<CausalReach<CFG>, Keys>> }];
        view::alias_tile::<
            Spans<CFG, Keys>,
            1,
            m![{ Symbol<Keys> } / Block],
            m![{ Symbol<Keys> } / Block],
            _,
            _,
            _,
        >(&pages.blocks, at)
    }

    fn window<const CFG: Config, A: AxisName, const N: usize>(
        table: &PositionTable<CFG>,
        at: usize,
    ) -> HbmTensorView<'_, i32, Chips, m![{ Symbol<A> } # ({ Symbol<CausalReach<CFG>> })]> {
        type All<const CFG: Config> = m![{ Symbol<CausalReach<CFG>> }];
        view::relabel(view::tile::<
            All<CFG>,
            N,
            m![{ All<CFG> } = { N } # ({ All<CFG> })],
            _,
        >(table.view(), at))
    }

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

    fn keep_product<C: M, S: M, Blocks: AxisName, R1: M, R2: M, Channels: AxisName>(
        device: &mut Device,
        product: &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, Channels]>,
        sums: &mut DmTensor<f32, Chips, C, S, m![Blocks, { R1 }, { R2 }, Channels]>,
        block: usize,
    ) {
        let into =
            view::tile::<m![Blocks], 1, m![Blocks = 1 #{!} Blocks, { R1 }, { R2 }, Channels], _>(
                sums.view_mut(),
                block,
            );
        contramap::<
            DmTensor<_, _, _, _, m![{ R1 }, { R2 }, Channels]>,
            { Transport::Direct(Tu::Main) },
            (),
            _,
        >(device, (product.view(), into));
    }

    fn store_heads<
        const CFG: Config,
        Blocks: AxisName,
        Queries: AxisName,
        Channels: AxisName,
        C: M,
        S: Cells,
        R1: Cells,
        R2: Cells,
        Grouped: M,
    >(
        device: &mut Device,
        product: &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, Channels]>,
        inv: &DmTensor<f32, Chips, C, S, ScaleScalar>,
        own: &mut HeadSpill<CFG>,
        block: usize,
    ) {
        let ones = view::tile::<m![Channels], 8, m![{ R1 }, { R2 }, Channels = 8 # Channels], _>(
            product.view(),
            Head::SIZE,
        );
        let mass: DmTensorView<'_, f32, Chips, C, S, m![{ R1 }, { R2 }, [1 # 8] # Channels]> =
            view::relabel(ones);
        let mass =
            register::<VrfTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, 1 # 8]>, _>(device, mass);
        let inv = register::<VrfTensor<f32, Chips, C, S, ScaleScalar>, _>(device, inv);
        let values: DmTensorView<'_, f32, Chips, C, S, m![{ R1 }, { R2 }, Head # Channels]> =
            view::relabel(product.view());
        let coded = zip_with(
            device,
            ZipWith::<DmTensor<f8e4m3, Chips, C, S, m![{ R1 }, { R2 }, Head]>>::on(
                |x, (inv, mass)| x.mul(inv).div(mass),
            ),
            (values, (&inv, &mass)),
        );
        let grouped = contramap::<
            DmTensor<f8e4m3, Chips, C, S, Grouped>,
            { Transport::Direct(Tu::Main) },
            (),
            _,
        >(device, coded.view());
        let own_view: HbmTensorViewMut<
            '_,
            f8e4m3,
            Chips,
            m![
                Blocks,
                Queries / 256,
                { Symbol<LocalKvHeads> },
                { Symbol<Groups<CFG>> },
                Head / 64,
                Queries % 256,
                Head % 64
            ],
        > = view::relabel(own.view_mut());
        let into = view::tile::<
            m![Blocks],
            1,
            m![
                Blocks = 1 #{!} Blocks,
                Queries / 256,
                { Symbol<LocalKvHeads> },
                { Symbol<Groups<CFG>> },
                Head / 64,
                Queries % 256,
                Head % 64
            ],
            _,
        >(own_view, block);
        contramap::<_, { Transport::Tdma }, (), _>(device, (grouped.view(), into));
    }

    fn share_heads<const CFG: Config>(
        device: &mut Device,
        own: &HeadSpill<CFG>,
        all: &mut SharedSpill<CFG>,
        at: usize,
    ) {
        type Pairs = m![MaxRows / 512];
        let into: HbmTensorViewMut<
            '_,
            f8e4m3,
            Broadcast<2>,
            m![{ Pairs }, { Q<CFG> } / ({ QHalf<CFG> }), { PairHeads<CFG> }],
        > = view::relabel(all.view_mut());
        let into: HbmTensorViewMut<
            '_,
            f8e4m3,
            Broadcast<2>,
            m![{ Pairs }, { Chips }, { PairHeads<CFG> }],
        > = view::relabel(into);
        let into = view::tile::<
            Pairs,
            1,
            m![{ Pairs } = 1 #{!} ({ Pairs }), { Chips }, { PairHeads<CFG> }],
            _,
        >(into, at);
        let from: HbmTensorView<'_, f8e4m3, Chips, m![{ Pairs }, { PairHeads<CFG> }]> =
            view::relabel(own.view());
        let from = view::tile::<Pairs, 1, m![{ Pairs } = 1 # ({ Pairs }), { PairHeads<CFG> }], _>(
            from, at,
        );
        contramap::<_, { Transport::Pdma }, (), _>(device, (from, into));
    }

    fn load_heads<const CFG: Config, T: AxisName>(
        device: &mut Device,
        all: &SharedSpill<CFG>,
        fill: usize,
    ) -> ORepDm<CFG, T> {
        type Pairs = m![MaxRows / 512];
        type Part<T> = Symbol<Tiles<Wide, T>>;
        type RowSlice<const CFG: Config, T> =
            m![{ Q<CFG> } % ({ QHalf<CFG> }), Head / 64, { Part<T> }, T, Head % 64];
        let pairs: HbmTensorView<
            '_,
            f8e4m3,
            Chips,
            m![{ Pairs }, { Q<CFG> } / ({ QHalf<CFG> }), FillPair, { RowSlice<CFG, T> }],
        > = view::relabel(all.view());
        let pair = view::tile::<
            Pairs,
            1,
            m![
                { Pairs } = 1 # ({ Pairs }),
                { Q<CFG> } / ({ QHalf<CFG> }),
                FillPair,
                { RowSlice<CFG, T> }
            ],
            _,
        >(pairs, fill / 2);
        let half = view::tile::<
            m![FillPair],
            1,
            m![
                { Pairs } = 1 # ({ Pairs }),
                { Q<CFG> } / ({ QHalf<CFG> }),
                FillPair = 1 # 2,
                { RowSlice<CFG, T> }
            ],
            _,
        >(pair, fill % 2);
        let part = view::tile::<
            Part<T>,
            1,
            m![
                { Pairs } = 1 # ({ Pairs }),
                { Q<CFG> } / ({ QHalf<CFG> }),
                FillPair = 1 # 2,
                { Q<CFG> } % ({ QHalf<CFG> }),
                Head / 64,
                { Part<T> } = 1 # ({ Part<T> }),
                T,
                Head % 64
            ],
            _,
        >(half, 0);
        dma(device, part)
    }

    fn dma<Dst, Args>(device: &mut Device, args: Args) -> Dst
    where
        Contramap<Dst, { Transport::Tdma }>: Command<Args, Output = Dst>,
    {
        contramap::<Dst, { Transport::Tdma }, (), _>(device, args)
    }

    fn gather<Dst, Args>(device: &mut Device, args: Args) -> Dst
    where
        Contramap<Dst, { Transport::Tdma }, AllGather>: Command<Args, Output = Dst>,
    {
        contramap::<Dst, { Transport::Tdma }, AllGather, _>(device, args)
    }

    fn fill_of<D: MaterializableScalar, C: M, S: M, E: M>(
        rows: &DmTensor<D, Chips, C, S, m![Fills, { E }]>,
        f: usize,
    ) -> DmTensorView<'_, D, Chips, C, S, m![Fills = 1 # Fills, { E }]> {
        view::tile::<m![Fills], 1, m![Fills = 1 # Fills, { E }], _>(rows.view(), f)
    }

    fn fill_mut<D: MaterializableScalar, C: M, S: M, E: M>(
        rows: &mut DmTensor<D, Chips, C, S, m![Fills, { E }]>,
        f: usize,
    ) -> DmTensorViewMut<'_, D, Chips, C, S, m![Fills = 1 #{!} Fills, { E }]> {
        view::tile::<m![Fills], 1, m![Fills = 1 #{!} Fills, { E }], _>(rows.view_mut(), f)
    }

    fn register_fill<const CFG: Config>(
        device: &mut Device,
        residual: &RowsAllDm<CFG, bf16, Wide>,
        f: usize,
    ) -> NormVrf<CFG, Wide> {
        contramap::<NormVrf<CFG, Wide>, { Transport::Direct(Tu::Sub) }, FillPackets<CFG>, _>(
            device,
            fill_of(residual, f),
        )
    }

    fn add_fill<const CFG: Config>(
        device: &mut Device,
        residual: &mut RowsAllDm<CFG, bf16, Wide>,
        f: usize,
        x: &RowsAllDm<CFG, bf16, Wide>,
    ) {
        let before = register_fill::<CFG>(device, residual, f);
        map(
            device,
            Map::<
                DmTensor<
                    bf16,
                    _,
                    _,
                    _,
                    m![Fills = 1 #{!} Fills, { RowElem<Wide> }, { H<CFG> } % ({ HPart<CFG> })],
                >,
                FillPackets<CFG>,
            >::on(|x| x.plus(&before)),
            (fill_of(x, f), fill_mut(residual, f)),
        );
    }

    fn add_fills<const CFG: Config>(
        device: &mut Device,
        residual: &mut RowsAllDm<CFG, bf16, Wide>,
        f: usize,
        (x, y): (&RowsAllDm<CFG, bf16, Wide>, &RowsAllDm<CFG, bf16, Wide>),
    ) {
        let before = register_fill::<CFG>(device, residual, f);
        zip_with(
            device,
            ZipWith::<
                DmTensor<
                    bf16,
                    _,
                    _,
                    _,
                    m![Fills = 1 #{!} Fills, { RowElem<Wide> }, { H<CFG> } % ({ HPart<CFG> })],
                >,
                Interleave<m![{ RowElem<Wide> }, { H<CFG> } % ({ HPart<CFG> }) / 8]>,
            >::eights(|pair| pair.fp(|pair| pair.zip_add()).plus(&before)),
            (fill_of(x, f), fill_of(y, f), fill_mut(residual, f)),
        );
    }

    fn register<Dst, Args>(device: &mut Device, args: Args) -> Dst
    where
        Contramap<Dst, { Transport::Direct(Tu::Sub) }>: Command<Args, Output = Dst>,
    {
        contramap::<Dst, { Transport::Direct(Tu::Sub) }, (), _>(device, args)
    }

    fn rms_norm_encode<const CFG: Config, T: AxisName, const EPSILON: usize>(
        device: &mut Device,
        res: &NormDm<CFG, bf16, T>,
        gain_hbm: &WideGainHbm<CFG>,
        inv_hbm: &HbmTensor<f32, Chips, ScaleScalar>,
    ) -> NormDm<CFG, f8e4m3, T> {
        let gain_dm = dma::<GainDm<CFG, T>, _>(device, gain_hbm);
        let inv_dm = dma::<RedScaleDm<T>, _>(device, inv_hbm);
        let local_sq = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                RedDm<T>,
                Along<
                    Hidden<CFG>,
                    Packets<
                        m![{ RowElem<T> }, { H<CFG> } % ({ HPart<CFG> }) / 8],
                        m![{ H<CFG> } % 8],
                    >,
                    RowElem<T>,
                    m![1 # 8],
                    true,
                >,
            >::on(|x| x.fours().square(), |sum| sum.pad()),
            res.view(),
        );
        let peer_sq =
            contramap::<RedDm<T>, { Transport::Tdma }, Permute<PEER>, _>(device, &local_sq);
        let inv_vrf = register::<RedScaleVrf<T>, _>(device, &inv_dm);
        let total_sq = add(device, (local_sq.view(), peer_sq.view()));
        type Sums<T> = m![{ Symbol<Flat<m![{ RowElem<T> }, 1 # 8]>> }];
        let sums = view::flatten(total_sq.view());
        let inv_rms = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                DmTensor<f32, Chips, RowCluster<T>, m![{ RowSlices<T> }, 32], Sums<T>>,
                reduce::Slices<Packets<m![{ Sums<T> } / 8], m![{ Sums<T> } % 8]>>,
            >::before(|x| {
                x.fp(|x| {
                    x.mul(const { 1.0 / Hidden::<CFG>::SIZE as f32 })
                        .add(f32::from_bits(EPSILON as u32))
                        .sqrt()
                        .rdiv(&inv_vrf)
                })
            }),
            sums,
        );
        let inv_bcast: BcastDm<T> = view::unflatten(inv_rms);
        let gain_vrf = register::<GainVrf<CFG, T>, _>(device, &gain_dm);
        let inv_rms_vrf = register::<InvRmsVrf<CFG, T>, _>(device, &inv_bcast);
        zip_with(
            device,
            ZipWith::<NormDm<CFG, f8e4m3, T>>::on(|x, (inv_rms, gain)| x.mul(inv_rms).mul1(gain)),
            (res.view(), (&inv_rms_vrf, &gain_vrf)),
        )
    }

    fn encode_product<const CFG: Config, const UNIT: Tu, T: AxisName>(
        device: &mut Device,
        product: &MlpOutDm<CFG, T>,
        inv: &MlpScaleVrf<CFG, T>,
    ) -> MlpProdDm<CFG, T>
    where
        Device: AsMut<TuContext<UNIT>>,
    {
        let product: DmTensorView<
            '_,
            f32,
            Chips,
            MlpCluster<CFG>,
            MlpRed<CFG, T>,
            m![
                T % 8,
                { I<CFG> } % ({ IBlock<CFG> }) / ({ IPart<CFG> }),
                { I<CFG> } % ({ IPart<CFG> })
            ],
        > = view::relabel(product.view());
        map(
            device,
            Map::<
                MlpProdDm<CFG, T>,
                Packets<
                    m![
                        { I<CFG> } % ({ IBlock<CFG> }) / ({ IPart<CFG> }),
                        T % 8,
                        { I<CFG> } % ({ IPart<CFG> }) / 8
                    ],
                    m![{ I<CFG> } % ({ IPart<CFG> }) % 8],
                >,
                UNIT,
            >::fours(|x| x.mul(inv)),
            product,
        )
    }

    fn encode_all<const CFG: Config, T: AxisName, const EPSILON: usize>(
        device: &mut Device,
        all: RowsAllDm<CFG, bf16, Wide>,
        gain: &WideGainHbm<CFG>,
        inv: &HbmTensor<f32, Chips, ScaleScalar>,
    ) -> (RowsAllDm<CFG, bf16, Wide>, RowsAllDm<CFG, f8e4m3, Wide>) {
        let rows: NormDm<CFG, bf16, T> = view::relabel(all);
        let coded = rms_norm_encode::<CFG, T, EPSILON>(device, &rows, gain, inv);
        (view::relabel(rows), view::relabel(coded))
    }

    fn by_head<const CFG: Config>(
        rows: &QHbm<CFG, MaxRows>,
    ) -> Alias<
        '_,
        HbmTensor<
            bf16,
            Chips,
            m![MaxRows, { Symbol<LocalKvHeads> }, { Symbol<Groups<CFG>> }, Head],
        >,
    > {
        view::alias::<m![MaxRows, { Symbol<LocalKvHeads> }, { Symbol<Groups<CFG>> }, Head], _, _, _>(
            rows,
        )
    }

    fn land<const CFG: Config>(
        device: &mut Device,
        sums: &DownOwnTile<CFG, Wide>,
        rows: &mut RowsAllDm<CFG, bf16, Wide>,
        f: usize,
    ) {
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            (sums.view(), fill_mut(rows, f)),
        );
    }

    #[inline]
    fn send_coded<const CFG: Config>(
        device: &mut Device,
        coded: &RowsAllDm<CFG, f8e4m3, Wide>,
        fill: usize,
    ) -> Coded<CFG> {
        let mut own = hbm();
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(
            device,
            (fill_of(coded, fill), own.view_mut()),
        );
        let peer =
            contramap::<HbmTensor<_, _, _>, { Transport::Pdma }, Permute<PEER>, _>(device, &own);
        (own, peer)
    }

    fn land_hidden<const CFG: Config, C: M, B: Cells>(
        device: &mut Device,
        x: &Coded<CFG>,
    ) -> DmTensor<
        f8e4m3,
        Chips,
        C,
        m![{ B }, { H<CFG> } / ({ HPart<CFG> })],
        m![{ Symbol<Wide> }, { H<CFG> } % ({ HPart<CFG> })],
    > {
        let mut out: DmTensor<
            f8e4m3,
            Chips,
            C,
            m![{ B }, { H<CFG> } / ({ HalfH<CFG> }), { HalfParts<CFG> }],
            m![{ Symbol<Wide> }, { H<CFG> } % ({ HPart<CFG> })],
        > = dm();
        #[unroll]
        for chip in 0..2 {
            #[unroll]
            for other in 0..2 {
                let half = if other == 0 { &x.0 } else { &x.1 };
                let from = half.view().chip_tile::<Chips, 1, FromTwo<Chips>>(chip);
                let into = out
                    .view_mut()
                    .chip_tile::<Chips, 1, IntoTwo<Chips>>(chip)
                    .slice_tile::<m![{ H<CFG> } / ({ HalfH<CFG> })], 1, m![
                        { B },
                        { H<CFG> } / ({ HalfH<CFG> }) = 1 #{!} 2,
                        { HalfParts<CFG> }
                    ]>((chip + other) % 2);
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    (from, into),
                );
            }
        }
        view::relabel(out)
    }

    #[inline]
    fn project_heads<const CFG: Config>(
        device: &mut Device,
        attended: &Attended<CFG>,
        (weight, scale): (&OWeightDm<CFG>, &HbmTensor<f32, Chips, ScaleScalar>),
        pairs: usize,
        mut residual: RowsAllDm<CFG, bf16, Wide>,
    ) -> RowsAllDm<CFG, bf16, Wide> {
        let last = 2 * pairs - 1;
        let scale = dma::<OScaleDm<CFG, Wide>, _>(device, scale);
        let scale = register::<OScaleVrf<CFG, Wide>, _>(device, &scale);
        let mut stored = alloc::<AttendedAllHbm<CFG, Wide>>();
        let mut landed = alloc::<RowsAllDm<CFG, bf16, Wide>>();
        let mut step = |device: &mut Device,
                        f: usize,
                        heads: &ORepDm<CFG, Wide>,
                        coming: Option<(&SharedSpill<CFG>, usize)>|
         -> Option<ORepDm<CFG, Wide>> {
            let trf = register::<OTrf<CFG, Wide>, _>(device, heads);
            if f >= 2 {
                add_fill::<CFG>(device, &mut residual, f - 2, &landed);
            }
            let y = contract(
                device,
                Contract::<OProjDm<CFG, Wide>>::new(),
                (&trf, weight, &scale),
            );
            let next = coming.map(|(from, at)| load_heads::<CFG, Wide>(device, from, at));
            let into = view::tile::<
                m![Fills],
                1,
                m![
                    Fills = 1 #{!} Fills,
                    { OCluster<CFG> },
                    { OBlocks<CFG> },
                    { Symbol<Wide> } / 8,
                    { Symbol<Wide> } % 8,
                    { H<CFG> } % ({ OStride<CFG> })
                ],
                _,
            >(stored.view_mut(), f);
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, (y.view(), into));
            let from = view::tile::<
                m![Fills],
                1,
                m![
                    Fills = 1 # Fills,
                    { OCluster<CFG> },
                    { OBlocks<CFG> },
                    { Symbol<Wide> } / 8,
                    { Symbol<Wide> } % 8,
                    { H<CFG> } % ({ OStride<CFG> })
                ],
                _,
            >(stored.view(), f);
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                (from, fill_mut(&mut landed, f)),
            );
            next
        };
        if pairs > 1 {
            let all = &attended.1;
            let mut next = load_heads::<CFG, Wide>(device, all, 0);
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
        let tail = &attended.2;
        let next = load_heads::<CFG, Wide>(device, tail, last - 1);
        if let Some(next) = step(device, last - 1, &next, Some((tail, last))) {
            let _ = step(device, last, &next, None);
        }
        add_fill::<CFG>(device, &mut residual, last - 1, &landed);
        add_fill::<CFG>(device, &mut residual, last, &landed);
        residual
    }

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

    fn activate<const CFG: Config, T: AxisName>(
        device: &mut Device,
        products: MlpDownSpillFull<CFG>,
        fill: usize,
        (gate, up): (&MlpOutDm<CFG, T>, &MlpOutDm<CFG, T>),
        inv: &MlpScaleVrf<CFG, T>,
    ) -> MlpDownSpillFull<CFG> {
        let product = swiglu(device, (gate, up));
        let coded: MlpProdDm<CFG, T> =
            encode_product::<CFG, { Tu::Main }, T>(device, &product, inv);
        dma::<MlpDownSpillFull<CFG>, _>(device, (products, fill, &coded))
    }

    fn lookup<const CFG: Config, Table: AxisName>(
        device: &mut Device,
        table: &HbmTensor<bf16, Chips, m![Table, { Symbol<LocalHidden<CFG>> }]>,
        ids: &Ids<MaxRows, Chips>,
        at: usize,
    ) -> Spread<LocalHidden<CFG>, Window, Chips> {
        type T = Symbol<Window>;
        let mut window: HbmTensor<i32, Chips, m![MaxRows % ({ T })]> = hbm();
        let named: HbmTensorView<'_, i32, Chips, m![MaxRows]> = view::relabel(ids.view());
        let named = view::tile::<
            m![MaxRows / ({ T })],
            1,
            m![MaxRows / ({ T }) = 1 # (MaxRows / ({ T })), MaxRows % ({ T })],
            _,
        >(named, at);
        contramap::<_, { Transport::Tdma }, (), _>(device, (named, window.view_mut()));
        let window = view::relabel(window);
        let rows = Embedding::<Table, LocalHidden<CFG>, Chips, _> {
            weight: table,
            features: PhantomData,
        }
        .forward(device, (&window, Live::<(), Window>::all()));
        rows.into_value()
    }
}

/// A slice's sums, of `Lane` rows in each of `RowGroups`.
type Sums<X, C, S, Out, RowGroups, Lane> = DmTensor<f32, X, C, S, Pair<Out, Pair<RowGroups, Lane>>>;

/// The rows of a launch through the base model, its layers as one program.
#[inline]
fn run<'a, 's, 'b, const C: Config, L: Program<C, E, A>, const N: usize, const E: usize, A>(
    device: &mut Device,
    model: &Base<C, L, N, E>,
    (input, ((embedded, (blocks, slots)), ())): (
        &mut Input<&'a Operands<C>>,
        Body<'s, C, Stack<'b, [A; N]>>,
    ),
) -> Outcome<'a, C> {
    run_body::<C, _, N, E>(
        device,
        (&model.body, &model.rotary_emb),
        (input, embedded, blocks),
        |device, stack, hidden, launch| L::run::<N>(device, (stack, slots), hidden, launch),
    )
}

/// How a size's projections divide over the slices of a cluster.
const fn share(config: Config, blocks: bool, part: Stage) -> usize {
    // Memory moves bursts of 256 bytes, and reads a slice the rest of one that it takes a part of:
    // the widest weights go in runs of whole bursts, or of two at least. Weights in `blocks`, a
    // fourth as wide, multiply few inputs for many outputs: a row lands in few slices.
    let (output, down, down_tile, inter, inter_tile, rows, keys, heads, attended, mlp, gated) =
        match (config.hidden, config.intermediate, blocks) {
            (1024, 3072, false) => (32, 64, 64, 192, 192, 128, 128, 128, 256, 128, 96),
            (2048, 6144, false) => (64, 128, 128, 192, 192, 128, 128, 256, 256, 256, 192),
            (2560, 9728, false) => (80, 160, 80, 304, 152, 128, 256, 512, 256, 256, 512),
            (4096, 12288, false) => (128, 256, 64, 384, 128, 128, 128, 256, 256, 256, 384),
            (4096, 14336, false) => (128, 256, 64, 448, 112, 128, 128, 256, 256, 256, 448),
            (4096, 14336, true) => (512, 512, 512, 896, 448, 128, 64, 256, 64, 128, 224),
            (5120, 16384, false) => (160, 320, 64, 512, 128, 128, 256, 320, 256, 320, 512),
            _ => panic!("no division over the slices is written for these widths"),
        };
    let (hidden, intermediate) = (config.hidden, config.intermediate);
    match part {
        Stage::Output => output,
        Stage::Down => down,
        Stage::DownTile => down_tile,
        Stage::Inter => inter,
        Stage::InterTile => inter_tile,
        Stage::Rows => rows,
        Stage::Keys => keys,
        Stage::Heads => heads,
        Stage::Attended => attended,
        Stage::Mlp => mlp,
        Stage::Gated => gated,
        Stage::RowsParts => (hidden / rows).next_power_of_two(),
        Stage::KeysParts => (hidden / keys).next_power_of_two(),
        Stage::HeadsParts => (hidden / heads).next_power_of_two(),
        Stage::MlpParts => (hidden / mlp).next_power_of_two(),
        Stage::GatedParts => (intermediate / gated).next_power_of_two(),
        Stage::RowsCopies => SLICES / share(config, blocks, Stage::RowsParts),
        Stage::HeadsCopies => {
            SLICES / (4 * config.groups * share(config, blocks, Stage::HeadsParts))
        }
        Stage::KeysCopies => SLICES / (4 * share(config, blocks, Stage::KeysParts)),
        Stage::OutputCopies => 2 * SLICES * output * attended / (hidden * config.query_width()),
        Stage::GateCopies => {
            2 * SLICES * inter / (intermediate * share(config, blocks, Stage::MlpParts))
        }
        Stage::DownCopies => {
            2 * SLICES * down / (hidden * share(config, blocks, Stage::GatedParts))
        }
    }
}

/// Every layer over a launch's live rows: the last layer's rows. A family without `norms` takes its
/// query and key heads as projected.
#[inline]
#[expect(
    clippy::needless_range_loop,
    reason = "a device loop runs over an index"
)]
fn forward<
    const C: Config,
    W: Weights<C>,
    A: Updates<C, W>,
    const DEPTH: usize,
    const EPSILON: usize,
>(
    device: &mut Device,
    (stack, slots): (&Layers<W, DEPTH>, &[A; DEPTH]),
    norms: Option<HeadNorms<'_, DEPTH, EPSILON>>,
    input: HiddenHbm<C>,
    launch: Launch<'_, C>,
) -> HiddenHbm<C> {
    if const { !A::ADDS } && launch.rows <= Rows8::SIZE {
        straight::<C, W, W::Eight, Rows8, DEPTH, EPSILON>(device, stack, norms, input, launch)
    } else if const { !A::ADDS } && launch.rows <= Rows16::SIZE {
        straight::<C, W, W::More, Rows16, DEPTH, EPSILON>(device, stack, norms, input, launch)
    } else {
        let layer = |index: usize| Depth::<DEPTH>::tree::<W>(stack, index);
        let queries = launch.queries();
        let Launch {
            rows,
            rotation,
            mut cache,
            work,
            ..
        } = launch;
        let scales = W::land_scales::<DEPTH>(device, stack);
        let tiles = rows.div_ceil(W::Tile::SIZE);
        let last_rows = tiles - 1;
        let first = layer(0);
        let gain = contramap::<NormGain<C, W, W::Tile>, { Transport::Tdma }, (), _>(
            device,
            first.norms()[0],
        );
        let (mut x_hbm, mut spread) = (alloc::<ResidualHbm<C>>(), alloc::<HiddenHbm<C>>());
        for t in 0..tiles {
            let x =
                contramap::<Act<C, W, W::Tile>, { Transport::Tdma }, (), _>(device, (&input, t));
            let x: Residual<C, W, W::Tile> = Convert::<f32>::new().forward(device, &x);
            x_hbm = contramap::<ResidualHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
            let x = rms_norm(device, (&x, &gain, F32::<EPSILON>));
            spread = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (spread, t, &x));
        }
        let mut ahead = const { !A::ADDS }.then(|| first.heads(device));
        for l in 0..DEPTH {
            let this = layer(l);
            let updates = &slots[l];
            let next = layer((l + 1) % DEPTH);
            // Where the launch holds the tensor scale of this layer's weight of a kind.
            let scale = |kind: Kind| (&scales, kind as usize * DEPTH + l);

            // # Query, key and value heads
            let weights = ahead.unwrap_or_else(|| this.heads(device));
            let u_heads = updates.heads(device);
            let gains = head_gains(device, norms, l);
            let early = const { !A::ADDS && lands_early::<C, W>() }.then(|| landed(device, &*this));
            let weights: HeadWeights<'_, C, W, W::More> = (
                W::More::take(device, scale(Kind::Query), weights.0),
                W::More::take(device, scale(Kind::Key), weights.1),
                W::More::take(device, scale(Kind::Value), weights.2),
            );
            let (mut q_hbm, mut k_hbm, mut v_hbm) = (
                alloc::<QRowsHbm<C>>(),
                alloc::<KvRowsHbm>(),
                alloc::<KvRowsHbm>(),
            );
            let mut query = contramap::<QueryRows<C, W, W::Tile>, { Transport::Tdma }, (), _>(
                device,
                (&spread, 0),
            );
            let mut keys = W::keys::<W::Tile>(device, &spread, 0);
            for t in 0..last_rows {
                let register =
                    contramap::<QueryTrf<C, W, W::Tile>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &query,
                    );
                let key_register = W::fill_keys::<W::Tile>(device, &keys);
                query = contramap::<QueryRows<C, W, W::Tile>, { Transport::Tdma }, (), _>(
                    device,
                    (&spread, t + 1),
                );
                keys = W::keys::<W::Tile>(device, &spread, t + 1);
                let (q, k, v) = turned::<C, W, W::More, A, W::Tile, EPSILON>(
                    device,
                    ((&register, &key_register), &weights),
                    (updates, &u_heads),
                    &gains,
                    (queries, rotation, t),
                );
                q_hbm =
                    contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
                k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
                v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));
            }
            let register =
                contramap::<QueryTrf<C, W, W::Tile>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &query,
                );
            let key_register = W::fill_keys::<W::Tile>(device, &keys);
            let (q, k, v) = turned::<C, W, W::More, A, W::Tile, EPSILON>(
                device,
                ((&register, &key_register), &weights),
                (updates, &u_heads),
                &gains,
                (queries, rotation, last_rows),
            );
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
            let attended =
                attention::attend::<C>(device, (&q_hbm, (&cache, &k_hbm, &v_hbm), work, l));
            let w_o = early.unwrap_or_else(|| landed(device, &*this));
            let u_o = updates.output(device);
            let attended =
                attended.relabel::<Chip, m![{ Symbol<Reach> }, { Symbol<QueryWidth<C>> }]>();

            // # Output projection
            let gain = contramap::<NormGain<C, W, W::Tile>, { Transport::Tdma }, (), _>(
                device,
                this.norms()[1],
            );
            let mut pending = this.gate_up(device, 0);
            let w_o = W::More::take(device, scale(Kind::Output), w_o);
            let mut middle = alloc::<ResidualHbm<C>>();
            let mut rows = contramap::<OutputRows<C, W, W::Tile>, { Transport::Tdma }, (), _>(
                device,
                (&attended, 0),
            );
            let attend = |device: &mut Device,
                          register: &OutputTrf<C, W, W::Tile>,
                          residual: &Residual<C, W, W::Tile>,
                          t: usize| {
                let o: Projected<C, W, W::Tile> = W::More::multiply(device, register, &w_o);
                let o = updates.add(device, o, (register, t), &u_o);
                let o = contramap::<Act<C, W, W::Tile>, { Transport::Tdma }, (), _>(device, &o);
                accumulate(device, residual, &o)
            };
            for t in 0..last_rows {
                let register =
                    contramap::<OutputTrf<C, W, W::Tile>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &rows,
                    );
                let residual = contramap::<Residual<C, W, W::Tile>, { Transport::Tdma }, (), _>(
                    device,
                    (&x_hbm, t),
                );
                rows = contramap::<OutputRows<C, W, W::Tile>, { Transport::Tdma }, (), _>(
                    device,
                    (&attended, t + 1),
                );
                let m = attend(device, &register, &residual, t);
                middle = contramap::<ResidualHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (middle, t, &m),
                );
                let m = rms_norm(device, (&m, &gain, F32::<EPSILON>));
                spread =
                    contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (spread, t, &m));
            }
            let register =
                contramap::<OutputTrf<C, W, W::Tile>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
            let residual = contramap::<Residual<C, W, W::Tile>, { Transport::Tdma }, (), _>(
                device,
                (&x_hbm, last_rows),
            );
            let m = attend(device, &register, &residual, last_rows);
            middle = contramap::<ResidualHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, last_rows, &m),
            );
            let m = rms_norm(device, (&m, &gain, F32::<EPSILON>));
            spread = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (spread, last_rows, &m),
            );

            // # Gated feed-forward
            let mut inter = alloc::<InterHbm<C, W::Tile, PaddedTiles<W::Tile>>>();
            #[unroll]
            for tile in 0..const { InterPart::<C, W>::SIZE / InterTile::<C, W>::SIZE - 1 } {
                let following = this.gate_up(device, tile + 1);
                let u_gate_up = updates.gate_up(device, tile);
                let weights = (
                    W::More::take(device, scale(Kind::Gate), pending.0),
                    W::More::take(device, scale(Kind::Up), pending.1),
                );
                gate_tiles::<C, W, A>(
                    device,
                    (&spread, last_rows),
                    &weights,
                    (updates, &u_gate_up),
                    (&mut inter, tile),
                );
                pending = following;
            }
            let mut lowering = this.down(device, 0);
            let last = const { InterPart::<C, W>::SIZE / InterTile::<C, W>::SIZE - 1 };
            let u_gate_up = updates.gate_up(device, last);
            let weights = (
                W::More::take(device, scale(Kind::Gate), pending.0),
                W::More::take(device, scale(Kind::Up), pending.1),
            );
            gate_tiles::<C, W, A>(
                device,
                (&spread, last_rows),
                &weights,
                (updates, &u_gate_up),
                (&mut inter, last),
            );

            // # Down projection
            let mut down = alloc::<DownOut<C, W, W::Tile, WideTiles<W::Tile>>>();
            let gated = |device: &mut Device, t: usize| -> DownRows<C, W, W::Tile> {
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                inter.view().tile::<PaddedTiles<W::Tile>, 1, InterRead<C, W::Tile, PaddedTiles<W::Tile>>>(t),
            )
            };
            #[unroll]
            for tile in 0..const { DownPart::<C, W>::SIZE / DownTile::<C, W>::SIZE - 1 } {
                let following = this.down(device, tile + 1);
                let weight = W::More::take(device, scale(Kind::Down), lowering);
                let u_down = updates.down(device, tile);
                let mut rows = gated(device, 0);
                for t in 0..last_rows {
                    let register =
                        contramap::<DownTrf<C, W, W::Tile>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, &rows,
                        );
                    rows = gated(device, t + 1);
                    let lowered: Lowered<C, W, W::Tile> =
                        W::More::multiply(device, &register, &weight);
                    let lowered = updates.add(device, lowered, (&register, t), &u_down);
                    store_lowered(device, &lowered, &mut down, (t, tile));
                }
                let register =
                    contramap::<DownTrf<C, W, W::Tile>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &rows,
                    );
                let lowered: Lowered<C, W, W::Tile> = W::More::multiply(device, &register, &weight);
                let lowered = updates.add(device, lowered, (&register, last_rows), &u_down);
                store_lowered(device, &lowered, &mut down, (last_rows, tile));
                lowering = following;
            }
            ahead = const { !A::ADDS }.then(|| next.heads(device));
            let gain = contramap::<NormGain<C, W, W::Tile>, { Transport::Tdma }, (), _>(
                device,
                next.norms()[0],
            );
            let last = const { DownPart::<C, W>::SIZE / DownTile::<C, W>::SIZE - 1 };
            let weight = W::More::take(device, scale(Kind::Down), lowering);
            let u_down = updates.down(device, last);
            let mut rows = gated(device, 0);
            let mut register =
                contramap::<DownTrf<C, W, W::Tile>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
            rows = gated(device, 1);
            let lowered: Lowered<C, W, W::Tile> = W::More::multiply(device, &register, &weight);
            let lowered = updates.add(device, lowered, (&register, 0), &u_down);
            store_lowered(device, &lowered, &mut down, (0, last));
            register = contramap::<DownTrf<C, W, W::Tile>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &rows,
            );
            // A tile's rows past the layer: its residual and all its output tiles.
            let fed = |device: &mut Device,
                       down: &DownOut<C, W, W::Tile, WideTiles<W::Tile>>,
                       t| {
                let residual = contramap::<Residual<C, W, W::Tile>, { Transport::Tdma }, (), _>(
                    device,
                    (&middle, t),
                );
                let mut rows = alloc::<Act<C, W, W::Tile>>();
                contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    down.view().tile::<WideTiles<W::Tile>, 1, LoweredRead<C, W, W::Tile, WideTiles<W::Tile>>>(t),
                    rows.view_mut(),
                ),
            );
                accumulate(device, &residual, &rows)
            };
            // The next layer's norm of a tile runs here too: its own loop would leave `Main` idle.
            for t in 0..last_rows {
                rows = gated(device, t + 2);
                let lowered: Lowered<C, W, W::Tile> = W::More::multiply(device, &register, &weight);
                let lowered = updates.add(device, lowered, (&register, t + 1), &u_down);
                let sum = fed(device, &down, t);
                register = contramap::<DownTrf<C, W, W::Tile>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
                let normed = rms_norm(device, (&sum, &gain, F32::<EPSILON>));
                x_hbm = contramap::<ResidualHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (x_hbm, t, &sum),
                );
                spread = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (spread, t, &normed),
                );
                store_lowered(device, &lowered, &mut down, (t + 1, last));
            }
            let sum = fed(device, &down, last_rows);
            let normed = rms_norm(device, (&sum, &gain, F32::<EPSILON>));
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
            let x = contramap::<Residual<C, W, W::Tile>, { Transport::Tdma }, (), _>(
                device,
                (&x_hbm, t),
            );
            let x: Act<C, W, W::Tile> = Convert::<bf16>::new().forward(device, &x);
            output = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (output, t, &x));
        }
        output
    }
}

/// Every layer over a launch of one tile of at most `R` rows, whose weights meet them as `F`.
#[inline]
fn straight<
    const C: Config,
    W: Weights<C>,
    F: Form<C, W>,
    R: AxisName,
    const DEPTH: usize,
    const EPSILON: usize,
>(
    device: &mut Device,
    stack: &Layers<W, DEPTH>,
    norms: Option<HeadNorms<'_, DEPTH, EPSILON>>,
    input: HiddenHbm<C>,
    launch: Launch<'_, C>,
) -> HiddenHbm<C> {
    let layer = |index: usize| Depth::<DEPTH>::tree::<W>(stack, index);
    let queries = launch.queries();
    let Launch {
        rotation,
        mut cache,
        work,
        ..
    } = launch;
    let scales = W::land_scales::<DEPTH>(device, stack);
    let t = 0;
    let x = contramap::<Act<C, W, R>, { Transport::Tdma }, (), _>(device, (&input, t));
    let mut x: Residual<C, W, R> = Convert::<f32>::new().forward(device, &x);
    let mut ahead = layer(0).heads(device);
    for l in 0..DEPTH {
        let this = layer(l);
        let next = layer((l + 1) % DEPTH);
        // Where the launch holds the tensor scale of this layer's weight of a kind.
        let scale = |kind: Kind| (&scales, kind as usize * DEPTH + l);
        let weights = ahead;
        let mut spread = alloc::<HiddenHbm<C>>();

        // # Query, key and value heads
        let gain =
            contramap::<NormGain<C, W, R>, { Transport::Tdma }, (), _>(device, this.norms()[0]);
        let gains = head_gains(device, norms, l);
        let rows = rms_norm(device, (&x, &gain, F32::<EPSILON>));
        spread = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (spread, t, &rows));
        let query =
            contramap::<QueryRows<C, W, R>, { Transport::Tdma }, (), _>(device, (&spread, t));
        let keys = W::keys::<R>(device, &spread, t);
        let gain =
            contramap::<NormGain<C, W, R>, { Transport::Tdma }, (), _>(device, this.norms()[1]);
        let weights: HeadWeights<'_, C, W, F> = (
            F::take(device, scale(Kind::Query), weights.0),
            F::take(device, scale(Kind::Key), weights.1),
            F::take(device, scale(Kind::Value), weights.2),
        );
        let query =
            contramap::<QueryTrf<C, W, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &query);
        let keys = W::fill_keys::<R>(device, &keys);
        let (q, k, v) = turned::<C, W, F, (), R, EPSILON>(
            device,
            ((&query, &keys), &weights),
            (&(), &((), (), ())),
            &gains,
            (queries, rotation, t),
        );
        let q_hbm = contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(
            device,
            (alloc::<QRowsHbm<C>>(), t, &q),
        );
        let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(
            device,
            (alloc::<KvRowsHbm>(), t, &k),
        );
        let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(
            device,
            (alloc::<KvRowsHbm>(), t, &v),
        );

        // # Attention over the cache
        cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
        // The output projection's weights land once the last history read is in flight, as the
        // scores that follow need no transfer, or behind scores that leave them no room.
        let (attended, w_o) = if const { lands_early::<C, W>() } {
            let mut attended = alloc::<QRowsHbm<C>>();
            let mut weight = W::unlanded();
            let mut transfers = this.output_transfers(&mut weight);
            attention::attend_early::<C, true, _, _, _, _, _, _, _, _, _, _>(
                device,
                (&q_hbm, (&cache, &k_hbm, &v_hbm), work, l),
                &mut transfers,
                &mut attended,
            );
            (attended, weight)
        } else {
            let attended =
                attention::attend::<C>(device, (&q_hbm, (&cache, &k_hbm, &v_hbm), work, l));
            (attended, landed(device, &*this))
        };
        let attended = attended.relabel::<Chip, m![{ Symbol<Reach> }, { Symbol<QueryWidth<C>> }]>();

        // # Output projection
        let rows =
            contramap::<OutputRows<C, W, R>, { Transport::Tdma }, (), _>(device, (&attended, t));
        let mut pending = this.gate_up(device, 0);
        let w_o = F::take(device, scale(Kind::Output), w_o);
        let rows =
            contramap::<OutputTrf<C, W, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
        let o: Projected<C, W, R> = F::multiply(device, &rows, &w_o);
        let o = contramap::<Act<C, W, R>, { Transport::Tdma }, (), _>(device, &o);
        let middle = accumulate(device, &x, &o);

        // # Gated feed-forward, an output tile at a time
        let rows = rms_norm(device, (&middle, &gain, F32::<EPSILON>));
        spread = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (spread, t, &rows));
        let rows = contramap::<GateRows<C, W, R>, { Transport::Tdma }, (), _>(device, (&spread, t));
        let rows =
            contramap::<GateTrf<C, W, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
        let mut inter = alloc::<InterHbm<C, R, m![1]>>();
        let last = const { InterPart::<C, W>::SIZE / InterTile::<C, W>::SIZE - 1 };
        #[unroll]
        for tile in 0..const { InterPart::<C, W>::SIZE / InterTile::<C, W>::SIZE - 1 } {
            let following = this.gate_up(device, tile + 1);
            let weights: GateWeights<'_, C, W, F> = (
                F::take(device, scale(Kind::Gate), pending.0),
                F::take(device, scale(Kind::Up), pending.1),
            );
            gate::<C, W, F, (), R, m![1]>(
                device,
                &rows,
                &weights,
                (&(), &((), ())),
                (&mut inter, t, tile),
            );
            pending = following;
        }
        let mut lowering = this.down(device, 0);
        let weights: GateWeights<'_, C, W, F> = (
            F::take(device, scale(Kind::Gate), pending.0),
            F::take(device, scale(Kind::Up), pending.1),
        );
        gate::<C, W, F, (), R, m![1]>(
            device,
            &rows,
            &weights,
            (&(), &((), ())),
            (&mut inter, t, last),
        );

        // # Down projection, an output tile at a time
        let rows = contramap::<DownRows<C, W, R>, { Transport::Tdma }, (), _>(
            device,
            inter.view().tile::<m![1], 1, InterRead<C, R, m![1]>>(t),
        );
        let rows =
            contramap::<DownTrf<C, W, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
        let mut down = alloc::<DownOut<C, W, R, m![1]>>();
        let last = const { DownPart::<C, W>::SIZE / DownTile::<C, W>::SIZE - 1 };
        #[unroll]
        for tile in 0..const { DownPart::<C, W>::SIZE / DownTile::<C, W>::SIZE - 1 } {
            let following = this.down(device, tile + 1);
            let weight = F::take(device, scale(Kind::Down), lowering);
            let lowered: Lowered<C, W, R> = F::multiply(device, &rows, &weight);
            store_lowered(device, &lowered, &mut down, (t, tile));
            lowering = following;
        }
        ahead = next.heads(device);
        let weight = F::take(device, scale(Kind::Down), lowering);
        let lowered: Lowered<C, W, R> = F::multiply(device, &rows, &weight);
        store_lowered(device, &lowered, &mut down, (t, last));
        let down = contramap::<Act<C, W, R>, { Transport::Tdma }, (), _>(device, &down);
        x = accumulate(device, &middle, &down);
    }
    let x: Act<C, W, R> = Convert::<bf16>::new().forward(device, &x);
    contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (input, t, &x))
}

/// The heads of a tile's rows, the queries and keys normed where the family norms them and turned.
#[inline]
fn turned<
    const C: Config,
    W: Weights<C>,
    F: Form<C, W>,
    A: Updates<C, W>,
    R: AxisName,
    const EPSILON: usize,
>(
    device: &mut Device,
    (rows, weights): (
        (&QueryTrf<C, W, R>, &W::KeyRegister<R>),
        &HeadWeights<'_, C, W, F>,
    ),
    updates: (&A, &HeadUpdates<C, W, A>),
    (gain_q, gain_k): &HeadGains<C, W, R>,
    ((query_low, query_high), (low, high), tile): ((&RotHbm, &RotHbm), (&RotHbm, &RotHbm), usize),
) -> (QStore<C, W, R>, KvStore<C, W, R>, KvStore<C, W, R>) {
    let (q, k, v) = W::project::<F, A, R>(device, (rows, tile), weights, updates);
    let q = normalize::<_, _, EPSILON>(device, q, gain_q);
    let q = Rotary::<Head, Head>::new().forward(device, (&q, query_low, query_high, tile));
    let k = normalize::<_, _, EPSILON>(device, k, gain_k);
    let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, tile));
    (q, k, v)
}

/// The gated product of every live tile of the normed rows `spread`, of one output tile.
#[inline]
fn gate_tiles<const C: Config, W: Weights<C>, A: Updates<C, W>>(
    device: &mut Device,
    (spread, last_rows): (&HiddenHbm<C>, usize),
    weights: &GateWeights<'_, C, W, W::More>,
    updates: (&A, &GateUpdates<C, W, A>),
    (inter, tile): (&mut InterHbm<C, W::Tile, PaddedTiles<W::Tile>>, usize),
) {
    let mut rows =
        contramap::<GateRows<C, W, W::Tile>, { Transport::Tdma }, (), _>(device, (spread, 0));
    for t in 0..last_rows {
        let register = contramap::<GateTrf<C, W, W::Tile>, { Transport::Direct(Tu::Sub) }, (), _>(
            device, &rows,
        );
        rows = contramap::<GateRows<C, W, W::Tile>, { Transport::Tdma }, (), _>(
            device,
            (spread, t + 1),
        );
        gate::<C, W, W::More, A, _, _>(device, &register, weights, updates, (&mut *inter, t, tile));
    }
    let register =
        contramap::<GateTrf<C, W, W::Tile>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
    gate::<C, W, W::More, A, _, _>(
        device,
        &register,
        weights,
        updates,
        (inter, last_rows, tile),
    );
}

/// The gated product of a tile's rows into row tile `row` and output tile `tile` of `inter`.
#[inline]
fn gate<
    const C: Config,
    W: Weights<C>,
    F: Form<C, W>,
    A: Updates<C, W>,
    R: AxisName,
    Tiles: M + Count + 'static,
>(
    device: &mut Device,
    rows: &GateTrf<C, W, R>,
    (w_gate, w_up): &GateWeights<'_, C, W, F>,
    (updates, (u_gate, u_up)): (&A, &GateUpdates<C, W, A>),
    (inter, row, tile): (&mut InterHbm<C, R, Tiles>, usize, usize),
) {
    let gate: MlpOut<C, W, R> = F::multiply(device, rows, w_gate);
    let gate = updates.add(device, gate, (rows, row), u_gate);
    let up: MlpOut<C, W, R> = F::multiply(device, rows, w_up);
    let up = updates.add(device, up, (rows, row), u_up);
    let product = swiglu(device, (&gate, &up));
    let place = (inter.view_mut())
        .tile::<Tiles, 1, InterRow<C, R, Tiles>>(row)
        .tile::<InterTiles<C, W>, 1, InterPlace<C, W, R, Tiles>>(tile);
    contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
}

/// One output tile of a row tile's down projection, in its place.
#[inline]
fn store_lowered<const C: Config, W: Weights<C>, R: AxisName, Tiles: M + Count + 'static>(
    device: &mut Device,
    lowered: &Lowered<C, W, R>,
    down: &mut DownOut<C, W, R, Tiles>,
    (row, tile): (usize, usize),
) {
    let place = (down.view_mut())
        .tile::<Tiles, 1, LoweredRow<C, W, R, Tiles>>(row)
        .tile::<DownTiles<C, W>, 1, LoweredPlace<C, W, R, Tiles>>(tile);
    contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
}

/// Whether the output projection's weights land before the scores of the attention before it: those
/// of a prompt chunk leave a slice two pages for them.
const fn lands_early<const C: Config, W: Weights<C>>() -> bool {
    OPart::<C, W>::SIZE * PartSize::<C, W, { Stage::Attended }>::SIZE * size_of::<bf16>()
        <= 2 * PAGE
}

/// The output projection's weights.
#[inline]
fn landed<const C: Config, W: Weights<C>>(device: &mut Device, layer: &W) -> OutputWeight<C, W> {
    let mut place = W::unlanded();
    layer.land_output(device, &mut place);
    place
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
    let query = contramap::<Scale<Head>, { Transport::Tdma }, (), _>(device, &*query);
    let key = Depth::layer(&key.weight.tensor, layer);
    let key = contramap::<Scale<Head>, { Transport::Tdma }, (), _>(device, &*key);
    // SAFETY: every slice holds the same gain, whatever its coordinates are called.
    unsafe { (Some(query.reshape()), Some(key.reshape())) }
}

/// The FP32 rows of a residual and what a block adds to them, not rounded: that waits in registers.
#[inline]
fn accumulate<C: M, S: M, Elem: M + 'static>(
    device: &mut Device,
    residual: &DmTensor<f32, Chip, C, S, Elem>,
    added: &DmTensor<bf16, Chip, C, S, Elem>,
) -> DmTensor<f32, Chip, C, S, Elem> {
    const { assert!(Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8)) };
    let added = contramap::<VrfTensor<f32, Chip, C, S, Elem>, { Transport::Direct(Tu::Sub) }, (), _>(
        device, added,
    );
    map(
        device,
        Map::<DmTensor<f32, _, _, _, _>, Packets<m![{ Elem } / 8], m![{ Elem } % 8]>>::fours(|x| {
            x.add(&added)
        }),
        residual.view(),
    )
}

/// Output tile `tile` of the rows of `term`, the gate's or the up projection's.
fn gate_up_tile<'w, const C: Config, W: Weights<C>, D: Scalar, Row: M>(
    rows: HbmTensorView<'w, D, Chip, GateUpSource<C, Row>>,
    term: usize,
    tile: usize,
) -> HbmTensorView<'w, D, Chip, GateUpTile<C, W, Row>> {
    rows.tile::<m![Term], 1, m![Term = 1 # Term, { Symbol<Intermediate<C>> }, { Row }]>(term)
        .tile::<InterTiles<C, W>, 1, GateUpTile<C, W, Row>>(tile)
}

/// The codes and the scales of a weight, each output's scale in every slice that holds it.
#[inline]
fn land<Cl: M, S: M, Out: M + 'static, In: M + 'static, Codes: M, Scales: M>(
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

/// Every layer over a launch's live rows: the last layer's rows. `Down` is how a register of 128
/// rows holds the inputs of the down projection, [`Paired`] or [`Shared`].
#[inline]
fn forward_coded<const C: Config, Down: Operand, Qkv, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    stack: &CodedLayer<C, Qkv, EPSILON, (Depth<DEPTH>, Dram)>,
    (weights, norms): CodedHeads<'_, C, DEPTH, EPSILON>,
    mut x_hbm: HiddenHbm<C>,
    launch: Launch<'_, C>,
) -> HiddenHbm<C> {
    let Launch {
        rows,
        rotation: (low, high),
        mut cache,
        work,
        ..
    } = launch;
    if rows <= Rows8::SIZE {
        narrow::<C, Rows8, _, DEPTH, EPSILON>(
            device,
            stack,
            (weights, norms),
            x_hbm,
            ((low, high), cache, work),
        )
    } else if rows <= Rows32::SIZE {
        narrow::<C, Rows32, _, DEPTH, EPSILON>(
            device,
            stack,
            (weights, norms),
            x_hbm,
            ((low, high), cache, work),
        )
    } else if rows <= Rows64::SIZE {
        narrow::<C, Rows64, _, DEPTH, EPSILON>(
            device,
            stack,
            (weights, norms),
            x_hbm,
            ((low, high), cache, work),
        )
    } else if rows <= Rows128::SIZE {
        // # One whole tile
        use wide::*;

        let t = 0;
        let fetch = |device: &mut Device, layer: usize| {
            (
                contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&weights.q_proj, layer),
                ),
                contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&weights.k_proj, layer),
                ),
                contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&weights.v_proj, layer),
                ),
            )
        };
        let mut ahead = fetch(device, 0);
        for l in 0..DEPTH {
            let (w_q, w_k, w_v) = ahead;

            // # Query, key and value heads
            let q_hbm = alloc::<QRowsHbm<C>>();
            let k_hbm = alloc::<KvRowsHbm>();
            let v_hbm = alloc::<KvRowsHbm>();

            let x = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let residual =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, l),
            );
            let (q_gain, k_gain): (QNorm<C>, KNorm<C>) = layer_gains(device, norms, l);

            let x = rms_norm(device, (&x, &gain, F32::<EPSILON>));
            let x: HiddenCodes<C> = quantize(device, &x);
            let codes = contramap::<HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &x.codes);
            let w_o = contramap::<OWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.self_attn.o_proj, l),
            );
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );
            let rows =
                contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            let scales =
                contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(device, &x.scales);
            let (q_hbm, k_hbm, v_hbm) = heads::<C, R, _, _, EPSILON>(
                device,
                (&rows, &scales),
                (&w_q, &w_k, &w_v),
                (&q_gain, &k_gain),
                (low, high),
                (q_hbm, k_hbm, v_hbm),
            );

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended =
                attention::attend::<C>(device, (&q_hbm, (&cache, &k_hbm, &v_hbm), work, l));

            // # Output projection
            let a =
                contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let a: AttendedCodes<C> = quantize(device, &a);
            let codes = contramap::<AttendedRoute<C>, { Transport::Tdma }, (), _>(device, &a.codes);
            let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.gate_proj, l),
            );
            let rows =
                contramap::<AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            let scales =
                contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(device, &a.scales);
            let residual = output::<C, R, _, _, _>(device, (&rows, &scales), &w_o, &residual);

            // # Gated feed-forward
            let m = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, &residual);
            let m = rms_norm(device, (&m, &gain, F32::<EPSILON>));
            let m: HiddenCodes<C> = quantize(device, &m);
            let codes = contramap::<HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &m.codes);
            let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.up_proj, l),
            );
            let w_down = contramap::<DownWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.down_proj, l),
            );
            let rows =
                contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            let scales =
                contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(device, &m.scales);
            let (codes, scales, _) = feed::<C, R, _, _>(device, (&rows, &scales), (&w_gate, &w_up));

            // # Down projection
            let scales =
                contramap::<StoredScales, { Transport::Switch(Tu::Sub) }, (), _>(device, &scales);
            let codes_hbm = contramap::<InterCodesHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (alloc::<InterCodesHbm<C>>(), t, &codes),
            );
            let scales_hbm = contramap::<RowScalesHbm, { Transport::Tdma }, (), _>(
                device,
                (alloc::<RowScalesHbm>(), t, &scales),
            );
            let codes =
                contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&codes_hbm, t));
            let scales =
                contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&scales_hbm, t));
            ahead = if l + 1 < DEPTH {
                fetch(device, l + 1)
            } else {
                (
                    QWeightDm::<C>::unwritten(),
                    KvWeightDm::<C>::unwritten(),
                    KvWeightDm::<C>::unwritten(),
                )
            };
            let rows = contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &codes,
            );
            let by = contramap::<
                RowFactors<ClCoded<C>, OutHiddenS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let x = add(device, On::<{ Tu::Sub }, _>((residual.view(), down.view())));
            x_hbm = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
        }
        x_hbm
    } else if rows <= <Capacity>::SIZE - Rows128::SIZE {
        // # Tiles of 128 rows
        use wide::*;
        let last = rows.div_ceil(R::SIZE) - 1;
        let before = last - 1;
        let fetch = |device: &mut Device, layer: usize| {
            (
                contramap::<pair::QWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&weights.q_proj, layer),
                ),
                contramap::<pair::KvWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&weights.k_proj, layer),
                ),
                contramap::<pair::KvWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&weights.v_proj, layer),
                ),
            )
        };
        let mut ahead = fetch(device, 0);
        for l in 0..DEPTH {
            // # Query, key and value heads
            let (w_q, w_k, w_v) = ahead;
            let mut q_hbm = alloc::<QRowsHbm<C>>();
            let mut k_hbm = alloc::<KvRowsHbm>();
            let mut v_hbm = alloc::<KvRowsHbm>();
            let mut middle = alloc::<pair::MiddleHbm<C>>();
            let mut codes_hbm = alloc::<InterCodesHbm<C>>();
            let mut scales_hbm = alloc::<RowScalesHbm>();

            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, l),
            );
            let (q_gain, k_gain): (pair::QNorm<C>, pair::KNorm<C>) = layer_gains(device, norms, l);
            let prepare = |device: &mut Device, t: usize| {
                let x = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
                let x = rms_norm(device, (&x, &gain, F32::<EPSILON>));
                let x: HiddenCodes<C> = quantize(device, &x);
                let codes =
                    contramap::<pair::HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &x.codes);
                (codes, x.scales)
            };
            let (codes, scales) = prepare(device, 0);
            let (mut codes_next, mut scales_next) = prepare(device, 1);
            let mut rows = contramap::<pair::HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &codes,
            );
            let mut scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &scales,
            );

            for t in 0..before {
                let by_q =
                    contramap::<ByHead<pair::QScaleS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                let out_q = contramap::<pair::QOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_q,
                );
                let by_kv =
                    contramap::<ByHead<pair::KvScaleS>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                let out_k = contramap::<pair::KvOutFactors, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_k,
                );
                let out_v = contramap::<pair::KvOutFactors, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_v,
                );
                let x =
                    contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, t + 2));
                let low = contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (low, t));
                let high = contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (high, t));
                let q = contract(
                    device,
                    Contract::<pair::QHeads<C>>::new(),
                    (&rows, &by_q, &w_q, &out_q),
                );
                let rows_next =
                    contramap::<pair::HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                        device,
                        &codes_next,
                    );
                let k = contract(
                    device,
                    Contract::<pair::KvHeadRows>::new(),
                    (&rows, &by_kv, &w_k, &out_k),
                );
                let v = contract(
                    device,
                    Contract::<pair::KvHeadRows>::new(),
                    (&rows, &by_kv, &w_v, &out_v),
                );
                v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));
                scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &scales_next,
                );
                let x = rms_norm(device, (&x, &gain, F32::<EPSILON>));
                let x: HiddenCodes<C> = quantize(device, &x);
                codes_next =
                    contramap::<pair::HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &x.codes);
                let q = normalize::<_, _, EPSILON>(device, q, &q_gain);
                let q = rotate(device, (&q, &low, &high));
                q_hbm =
                    contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
                let k = normalize::<_, _, EPSILON>(device, k, &k_gain);
                let k = rotate(device, (&k, &low, &high));
                k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
                (rows, scales_next) = (rows_next, x.scales);
            }
            let by_q = contramap::<ByHead<pair::QScaleS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out_q = contramap::<pair::QOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_q,
            );
            let by_kv = contramap::<ByHead<pair::KvScaleS>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out_k = contramap::<pair::KvOutFactors, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_k,
            );
            let out_v = contramap::<pair::KvOutFactors, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_v,
            );
            let low_before =
                contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (low, before));
            let high_before =
                contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (high, before));
            let q = contract(
                device,
                Contract::<pair::QHeads<C>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let rows_last = contramap::<pair::HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &codes_next,
            );
            let k = contract(
                device,
                Contract::<pair::KvHeadRows>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<pair::KvHeadRows>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &scales_next,
            );
            v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, before, &v));
            let low_last = contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (low, last));
            let high_last =
                contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (high, last));
            let q = normalize::<_, _, EPSILON>(device, q, &q_gain);
            let q = rotate(device, (&q, &low_before, &high_before));
            q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, before, &q));
            let k = normalize::<_, _, EPSILON>(device, k, &k_gain);
            let k = rotate(device, (&k, &low_before, &high_before));
            k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, before, &k));

            let w_o = contramap::<pair::OWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.self_attn.o_proj, l),
            );
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );
            let by_q = contramap::<ByHead<pair::QScaleS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let by_kv = contramap::<ByHead<pair::KvScaleS>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let rows = rows_last;
            let q = contract(
                device,
                Contract::<pair::QHeads<C>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let k = contract(
                device,
                Contract::<pair::KvHeadRows>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<pair::KvHeadRows>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let q = normalize::<_, _, EPSILON>(device, q, &q_gain);
            let q = rotate(device, (&q, &low_last, &high_last));
            let k = normalize::<_, _, EPSILON>(device, k, &k_gain);
            let k = rotate(device, (&k, &low_last, &high_last));
            let v_hbm =
                contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, last, &v));
            let q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, last, &q));
            let k_hbm =
                contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, last, &k));

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended =
                attention::attend::<C>(device, (&q_hbm, (&cache, &k_hbm, &v_hbm), work, l));

            // # Output projection
            let (codes, scales) = attended_codes(device, &attended, 0);
            let mut next = attended_codes(device, &attended, 1);
            let mut registers = (
                contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &codes,
                ),
                contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &scales,
                ),
            );
            for t in 0..before {
                (registers, next, middle) = attended_tile(
                    device,
                    (&x_hbm, &attended, &w_o),
                    (registers, next),
                    (middle, t),
                );
            }
            let ((rows, scales), (codes_next, scales_next)) = (registers, next);
            let m = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&middle, 0));
            let m_next =
                contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&middle, 1));
            let residual_before = contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(
                device,
                (&x_hbm, before),
            );
            let residual_last =
                contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, last));
            let prepare = |device: &mut Device, m: &HiddenRows<C>| {
                let m = rms_norm(device, (m, &gain, F32::<EPSILON>));
                let m: HiddenCodes<C> = quantize(device, &m);
                let codes =
                    contramap::<HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &m.codes);
                (codes, m.scales)
            };
            let (inter_codes, inter_scales) = prepare(device, &m);
            let (mut inter_codes_next, mut inter_scales_next) = prepare(device, &m_next);
            let by =
                contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &scales,
                );
            let out = contramap::<pair::OOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_o,
            );
            let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.gate_proj, l),
            );
            let rows_last = contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &codes_next,
            );
            let o = contract(
                device,
                Contract::<pair::OutHidden<C>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &scales_next,
            );
            let sum = add(device, (residual_before.view(), o.view()));
            middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, before, &sum),
            );
            let by =
                contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &scales,
                );
            let rows = rows_last;
            let o = contract(
                device,
                Contract::<pair::OutHidden<C>>::new(),
                (&rows, &by, &w_o, &out),
            );

            // # Gated feed-forward
            let mut rows = contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &inter_codes,
            );
            let mut scales = contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &inter_scales,
            );
            let sum = add(device, (residual_last.view(), o.view()));
            let middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, last, &sum),
            );
            let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.up_proj, l),
            );

            for t in 0..before {
                let by =
                    contramap::<ByHead<InterScalesS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_gate,
                );
                let m = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&middle, t + 2),
                );
                let gate = contract(
                    device,
                    Contract::<InterOut<C, R>>::new(),
                    (&rows, &by, &w_gate, &out),
                );
                let rows_next = contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &inter_codes_next,
                );
                let m = rms_norm(device, (&m, &gain, F32::<EPSILON>));
                let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_up,
                );
                let up = contract(
                    device,
                    Contract::<InterOut<C, R>>::new(),
                    (&rows, &by, &w_up, &out),
                );
                scales = contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &inter_scales_next,
                );
                let m: HiddenCodes<C> = quantize(device, &m);
                inter_codes_next =
                    contramap::<HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &m.codes);
                let (codes, by_tile, _) = encoded(device, &gate, &up);
                let stored = contramap::<StoredScales, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &by_tile,
                );
                codes_hbm = contramap::<InterCodesHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (codes_hbm, t, &codes),
                );
                scales_hbm = contramap::<RowScalesHbm, { Transport::Tdma }, (), _>(
                    device,
                    (scales_hbm, t, &stored),
                );
                (rows, inter_scales_next) = (rows_next, m.scales);
            }
            let w_down = contramap::<DownWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.down_proj, l),
            );
            let by = contramap::<ByHead<InterScalesS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let rows_last = contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &inter_codes_next,
            );
            let scales = contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &inter_scales_next,
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );
            let (codes, by_tile, _) = encoded(device, &gate, &up);
            let stored =
                contramap::<StoredScales, { Transport::Switch(Tu::Sub) }, (), _>(device, &by_tile);
            let codes_hbm = contramap::<InterCodesHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (codes_hbm, before, &codes),
            );
            let scales_hbm = contramap::<RowScalesHbm, { Transport::Tdma }, (), _>(
                device,
                (scales_hbm, before, &stored),
            );
            let by = contramap::<ByHead<InterScalesS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let down_codes =
                contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&codes_hbm, 0));
            let down_scales =
                contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&scales_hbm, 0));
            let rows = rows_last;
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );
            let down_codes_next =
                contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&codes_hbm, 1));
            let (codes, by_tile, _) = encoded(device, &gate, &up);
            let stored =
                contramap::<StoredScales, { Transport::Switch(Tu::Sub) }, (), _>(device, &by_tile);
            let codes_hbm = contramap::<InterCodesHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (codes_hbm, last, &codes),
            );
            let scales_hbm = contramap::<RowScalesHbm, { Transport::Tdma }, (), _>(
                device,
                (scales_hbm, last, &stored),
            );

            // # Down projection
            let rows = contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                &down_codes,
            );
            let mut lowering = (rows, down_scales, down_codes_next);
            for t in 0..before {
                (lowering, x_hbm) = lowered_tile(
                    device,
                    (&middle, &w_down, (&codes_hbm, &scales_hbm)),
                    lowering,
                    (x_hbm, t),
                );
            }
            let (rows, down_scales, down_codes_next) = lowering;
            let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                &down_scales,
            );
            let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let residual_before =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, before));
            let down_scales =
                contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&scales_hbm, last));
            let residual_last =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, last));
            ahead = if l + 1 < DEPTH {
                fetch(device, l + 1)
            } else {
                (
                    pair::QWeightDm::<C>::unwritten(),
                    pair::KvWeightDm::<C>::unwritten(),
                    pair::KvWeightDm::<C>::unwritten(),
                )
            };
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let rows = contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                &down_codes_next,
            );
            let sum = add(device, (residual_before.view(), down.view()));
            x_hbm = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (x_hbm, before, &sum),
            );
            let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                &down_scales,
            );
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let sum = add(device, (residual_last.view(), down.view()));
            x_hbm =
                contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, last, &sum));
        }
        x_hbm
    } else {
        // # Eight live tiles
        use wave::*;
        use wide::*;
        const {
            assert!(
                <Capacity>::SIZE == Wave::SIZE * Quarter::SIZE * R::SIZE,
                "a full launch is two waves of four tiles"
            )
        };
        const LAST: usize = Tiles::SIZE - 1;
        const BEFORE: usize = LAST - 1;
        // Half `half` of a layer's query weights.
        let query_half = |device: &mut Device, layer: usize, half: usize| -> QWeightHalf<C> {
            let codes = Depth::layer(&weights.q_proj.codes, layer);
            let halves = (codes.view()).relabel::<Chip, QWeightPairs<C>>();
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                halves.tile::<m![Pick], 1, QWeightPick<C>>(half),
            )
        };
        // A half of a layer's gate or up weight.
        let inter_half = |device: &mut Device,
                          weight: &CodedMlp<C, (Depth<DEPTH>, Dram)>,
                          layer: usize,
                          half: usize|
         -> HalfWeight<C> {
            let codes = Depth::layer(&weight.codes, layer);
            let halves = codes.view().relabel::<Chip, WeightHalves<C>>();
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                halves.tile::<HalfOf<C>, 1, WeightHalf<C>>(half),
            )
        };
        // Wave `wave` of the normed rows, as codes and scales in HBM.
        let coded = |device: &mut Device,
                     mut into: WaveCodes<C>,
                     wave: usize,
                     x: &NormRows<C>|
         -> WaveCodes<C> {
            let x: NormCodes<C> = quantize(device, On::<{ Tu::Sub }, _>(x));
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    x.codes.view(),
                    (into.codes.view_mut()).tile::<m![Wave], 1, OneWaveMut<C>>(wave),
                ),
            );
            let stored =
                contramap::<StoredScale, { Transport::Switch(Tu::Sub) }, (), _>(device, &x.scales);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    stored.view(),
                    (into.scales.view_mut()).tile::<m![Wave], 1, OneWaveScalesMut>(wave),
                ),
            );
            into
        };
        // Wave `wave` in place of the staged one, which its register holds by then.
        let stage = |device: &mut Device,
                     mut into: Staged<C>,
                     from: &WaveCodes<C>,
                     wave: usize|
         -> Staged<C> {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    (from.codes.view()).tile::<m![Wave], 1, OneWave<C>>(wave),
                    into.rows.view_mut(),
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    (from.scales.view()).tile::<m![Wave], 1, OneWaveScales>(wave),
                    into.scales.view_mut(),
                ),
            );
            into
        };

        // The registers of a staged wave, and what each weight sums over its rows.
        let fill = |device: &mut Device, staged: &Staged<C>| {
            let rows = contramap::<RowsTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                staged.rows.view(),
            );
            let by =
                contramap::<ByRow, { Transport::Direct(Tu::Sub) }, (), _>(device, &staged.scales);
            (rows, by)
        };
        let query_sums = |device: &mut Device, rows: &RowsTrf<C>, weight: &QWeightHalf<C>| {
            contract(
                device,
                Contract::<QSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                (rows, weight),
            )
        };
        let head_sums = |device: &mut Device, rows: &RowsTrf<C>, weight: &KvWeightHalves<C>| {
            contract(
                device,
                Contract::<KvSums, { Transport::Switch(Tu::Main) }>::new(),
                (rows, weight),
            )
        };
        let inter_sums = |device: &mut Device, rows: &RowsTrf<C>, weight: &HalfWeight<C>| {
            contract(
                device,
                Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                (rows, weight),
            )
        };

        // A register refilled while it is read alternates its halves only in a counted loop.
        let before = rows.div_ceil(R::SIZE) - 2;
        let mut ahead = {
            let staged = Staged::unwritten();
            let waves = x_hbm.view().relabel::<Chip, WaveRows<C>>();
            let x = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                device,
                waves.tile::<m![Wave], 1, OneWave<C>>(0),
            );
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, 0),
            );
            let query = query_half(device, 0, 0);
            let x = rms_norm(device, On::<{ Tu::Sub }, _>((&x, &gain, F32::<EPSILON>)));
            let codes = coded(device, WaveCodes::new(), 0, &x);
            let staged = stage(device, staged, &codes, 0);
            (codes, staged, query)
        };
        for l in 0..DEPTH {
            // # Query, key and value heads
            // `Main` multiplies one projection while `Sub` norms and turns the heads of the one
            // before: the queries first, whose passes are the longest. A slice of the
            // contraction holds 16 rows of half a key or value head, and the switch gathers 8
            // rows' whole heads.
            let ((q_hbm, k_hbm, v_hbm), w_o) = {
                let (q_gain, k_gain): (Option<HeadGainDm<QSlices<C>>>, Option<HeadGainDm<Whole>>) =
                    layer_gains(device, norms, l);
                let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&stack.input_layernorm.weight.tensor, l),
                );
                let q_scales = contramap::<QScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    &*Depth::layer(&weights.q_proj.scales, l),
                );
                let k_scales = contramap::<KvScales, { Transport::Tdma }, (), _>(
                    device,
                    &*Depth::layer(&weights.k_proj.scales, l),
                );
                let v_scales = contramap::<KvScales, { Transport::Tdma }, (), _>(
                    device,
                    &*Depth::layer(&weights.v_proj.scales, l),
                );

                let query = |device: &mut Device, (sums, by): (&QSums<C>, &ByRow), half: usize| {
                    let out = half_of(device, &q_scales, half);
                    let q = dm::<bf16, _, _, _, m![1, { Row16 }, Head]>();
                    let q: QHalf<C> = descale(device, q, 0, (sums, by, &out)).relabel();
                    normalize_aside::<_, _, EPSILON>(device, q, &q_gain)
                };
                let halves = |device: &mut Device,
                              (sums, by): (&KvSums, &ByRow),
                              scales: &KvScales| {
                    let out =
                        contramap::<KvByOut, { Transport::Direct(Tu::Sub) }, (), _>(device, scales);
                    let halves = dm::<bf16, _, _, _, m![1, { Row16 }, Head % 64]>();
                    let halves: KvHalves = descale(device, halves, 0, (sums, by, &out)).relabel();
                    contramap::<KvWhole, { Transport::Switch(Tu::Sub) }, (), _>(device, &halves)
                };
                // A wave's rotations, for the queries' slices and for the keys'.
                let turns = |device: &mut Device, wave: usize| {
                    let of = |device: &mut Device, table: &RotHbm| -> (QTurn, KTurn) {
                        let rows = table
                            .view()
                            .relabel::<Chip, TurnWaves>()
                            .tile::<m![Wave], 1, TurnWave>(wave);
                        (
                            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                                device,
                                rows.clone(),
                            ),
                            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                                device, rows,
                            ),
                        )
                    };
                    let (low_q, low_k) = of(device, low);
                    let (high_q, high_k) = of(device, high);
                    ((low_q, high_q), (low_k, high_k))
                };
                let (mut q_hbm, mut k_hbm, mut v_hbm) = (
                    alloc::<QRowsHbm<C>>(),
                    alloc::<KvRowsHbm>(),
                    alloc::<KvRowsHbm>(),
                );
                let store_query = |device: &mut Device,
                                   mut q_hbm: QRowsHbm<C>,
                                   q: &QHalf<C>,
                                   wave: usize,
                                   half: usize| {
                    let rows = (q_hbm.view_mut())
                        .tile::<m![{ Symbol<Reach> }], 512, QWaveMut<C>>(wave * 512)
                        .relabel::<Chip, QHalfRows<C>>();
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (q.view(), rows.tile::<m![Pick], 1, QHalfRow<C>>(half)),
                    );
                    q_hbm
                };
                let store =
                    |device: &mut Device, mut hbm: KvRowsHbm, heads: &KvWhole, wave: usize| {
                        let rows = (hbm.view_mut())
                            .tile::<m![{ Symbol<Reach> }], 512, KvWaveMut>(wave * 512)
                            .relabel::<Chip, KvWaveRows>();
                        contramap::<_, { Transport::Tdma }, (), _>(device, (heads.view(), rows));
                        hbm
                    };

                let (codes, staged, w_low) = ahead;
                let waves = x_hbm.view().relabel::<Chip, WaveRows<C>>();
                let x = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    waves.tile::<m![Wave], 1, OneWave<C>>(1),
                );
                let w_high = query_half(device, l, 1);
                let w_k = contramap::<KvWeightHalves<C>, { Transport::Tdma }, (), _>(
                    device,
                    &*Depth::layer(&weights.k_proj.codes, l),
                );
                let w_v = contramap::<KvWeightHalves<C>, { Transport::Tdma }, (), _>(
                    device,
                    &*Depth::layer(&weights.v_proj.codes, l),
                );
                let ((low_q, high_q), (low_k, high_k)) = turns(device, 0);

                // The first wave, beside the second one's norm.
                let (rows, by) = fill(device, &staged);
                let q_low = query_sums(device, &rows, &w_low);
                let x = rms_norm(device, On::<{ Tu::Sub }, _>((&x, &gain, F32::<EPSILON>)));
                let q_high = query_sums(device, &rows, &w_high);
                let codes = coded(device, codes, 1, &x);
                let staged = stage(device, staged, &codes, 1);
                let low = query(device, (&q_low, &by), 0);
                let k = head_sums(device, &rows, &w_k);
                let low = rotate(device, On::<{ Tu::Sub }, _>((&low, &low_q, &high_q)));
                q_hbm = store_query(device, q_hbm, &low, 0, 0);
                let v = head_sums(device, &rows, &w_v);
                let high = query(device, (&q_high, &by), 1);

                // The second one, beside the first one's heads.
                let (rows, by_next) = fill(device, &staged);
                let w_o = contramap::<pair::OWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&stack.self_attn.o_proj, l),
                );
                let q_low = query_sums(device, &rows, &w_low);
                let high = rotate(device, On::<{ Tu::Sub }, _>((&high, &low_q, &high_q)));
                q_hbm = store_query(device, q_hbm, &high, 0, 1);
                let v = halves(device, (&v, &by), &v_scales);
                v_hbm = store(device, v_hbm, &v, 0);
                let q_high = query_sums(device, &rows, &w_high);
                let k = halves(device, (&k, &by), &k_scales);
                let k = normalize_aside::<_, _, EPSILON>(device, k, &k_gain);
                let k = rotate(device, On::<{ Tu::Sub }, _>((&k, &low_k, &high_k)));
                k_hbm = store(device, k_hbm, &k, 0);
                let ((low_q, high_q), (low_k, high_k)) = turns(device, 1);
                let low = query(device, (&q_low, &by_next), 0);
                let k = head_sums(device, &rows, &w_k);
                let low = rotate(device, On::<{ Tu::Sub }, _>((&low, &low_q, &high_q)));
                q_hbm = store_query(device, q_hbm, &low, 1, 0);
                let v = head_sums(device, &rows, &w_v);
                let high = query(device, (&q_high, &by_next), 1);
                let high = rotate(device, On::<{ Tu::Sub }, _>((&high, &low_q, &high_q)));
                q_hbm = store_query(device, q_hbm, &high, 1, 1);
                let k = halves(device, (&k, &by_next), &k_scales);
                let k = normalize_aside::<_, _, EPSILON>(device, k, &k_gain);
                let k = rotate(device, On::<{ Tu::Sub }, _>((&k, &low_k, &high_k)));
                k_hbm = store(device, k_hbm, &k, 1);
                // The values last: a vector pass on `Sub` leaves state that corrupts the tags
                // `Main` logs next, and their switch clears it.
                let v = halves(device, (&v, &by_next), &v_scales);
                v_hbm = store(device, v_hbm, &v, 1);
                ((q_hbm, k_hbm, v_hbm), w_o)
            };
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended =
                attention::attend::<C>(device, (&q_hbm, (&cache, &k_hbm, &v_hbm), work, l));

            // # Output projection
            let mut middle = alloc::<pair::MiddleHbm<C>>();
            let (codes, scales) = attended_codes(device, &attended, 0);
            let mut next = attended_codes(device, &attended, 1);
            let mut registers = (
                contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &codes,
                ),
                contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &scales,
                ),
            );
            let gate_low = inter_half(device, &stack.mlp.gate_proj, l, 0);
            for t in 0..before {
                (registers, next, middle) = attended_tile(
                    device,
                    (&x_hbm, &attended, &w_o),
                    (registers, next),
                    (middle, t),
                );
            }
            let ((rows, scales), (codes_next, scales_next)) = (registers, next);
            let residual_before = contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(
                device,
                (&x_hbm, BEFORE),
            );
            let residual_last =
                contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, LAST));
            // The feed-forward's first wave, beside the last two tiles.
            let waves = middle.view().relabel::<Chip, MiddleWaves<C>>();
            let m = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                device,
                waves.tile::<m![Wave], 1, MiddleWave<C>>(0),
            );
            let m = rms_norm(device, On::<{ Tu::Sub }, _>((&m, &gain, F32::<EPSILON>)));
            let wave_codes = coded(device, WaveCodes::new(), 0, &m);
            // A new buffer: attention takes the pages of the one its heads read.
            let staged = stage(device, Staged::unwritten(), &wave_codes, 0);
            let by =
                contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &scales,
                );
            let out = contramap::<pair::OOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_o,
            );
            let rows_last = contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &codes_next,
            );
            let o = contract(
                device,
                Contract::<pair::OutHidden<C>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &scales_next,
            );
            let sum = add(device, (residual_before.view(), o.view()));
            middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, BEFORE, &sum),
            );
            let by =
                contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &scales,
                );
            let o = contract(
                device,
                Contract::<pair::OutHidden<C>>::new(),
                (&rows_last, &by, &w_o, &out),
            );
            let sum = add(device, (residual_last.view(), o.view()));
            let middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, LAST, &sum),
            );

            // # Gated feed-forward
            // The switch brings each group of slices its weights: the contraction leaves the
            // vector engine free, so `Sub` norms the next wave's rows and gates the last one's
            // while `Main` multiplies. Weights come in halves of a slice's outputs, each behind
            // the contraction before its own.
            let (codes_hbm, scales_hbm, w_down, (codes, codes_next), scales, staged) = {
                // The first half of the gate's weight is freed with this stage.
                let (codes, gate_low) = (wave_codes, gate_low);
                let value = |device: &mut Device,
                             values: InterValues<C>,
                             half: usize,
                             (sums, by): (&InterSums<C>, &ByRow),
                             scales: &OutScales<C>| {
                    let out = half_of(device, scales, half);
                    descale(device, values, half, (sums, by, &out))
                };
                let store = |device: &mut Device,
                             (mut codes_hbm, mut scales_hbm): (PartsHbm<C>, RowScalesHbm),
                             wave: usize,
                             (gate, up): (InterValues<C>, InterValues<C>)|
                 -> (PartsHbm<C>, RowScalesHbm) {
                    let (gate, up): (InPartRows<C, bf16>, InPartRows<C, bf16>) =
                        (gate.relabel(), up.relabel());
                    let product = swiglu(device, On::<{ Tu::Sub }, _>((&gate, &up)));
                    // A slice's outputs lie in parts, each part's rows in one run.
                    let max = reduce(
                        device,
                        Reduce::<
                            { ReduceOp::Max },
                            OutMax<C>,
                            Along<
                                Intermediate<C>,
                                Packets<
                                    m![
                                        { Row16 },
                                        { InParts<C> },
                                        { InPart<C> } / 8
                                    ],
                                    m![{ InPart<C> } % 8],
                                >,
                                Row16,
                                order::Dense,
                            >,
                            { Tu::Sub },
                        >::on(|x| x.abs().fours(), |largest| largest.pad()),
                        product.view(),
                    );
                    let max = contramap::<GroupMax<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                        device, &max,
                    );
                    let max = max_slices::<{ Tu::Sub }, Intermediate<C>, _, _, _, _>(device, &max);
                    let peer =
                        contramap::<InterMax<C>, { Transport::Tdma }, ClusterSwap, _>(device, &max);
                    let max: WaveMax = max_clusters::<{ Tu::Sub }, Intermediate<C>, _, _, _, _>(
                        device, &max, &peer,
                    );
                    let scales = scale::<{ Tu::Sub }, _, _, _>(device, &max);
                    let everywhere = contramap::<ScalesDm, { Transport::Switch(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                    let factors = contramap::<InterFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device,
                        &everywhere,
                    );
                    let codes = encode::<{ Tu::Sub }, _, _, _, _, _>(device, &product, &factors);
                    let stored = contramap::<StoredMax, { Transport::Switch(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                    let (codes_place, scales_place) = (
                        codes_hbm.view_mut().relabel::<Chip, PartWaves<C>>(),
                        scales_hbm.view_mut().relabel::<Chip, WaveScales>(),
                    );
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            codes.view(),
                            codes_place.tile::<m![Wave], 1, PartWaveMut<C>>(wave),
                        ),
                    );
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            stored.view(),
                            scales_place.tile::<m![Wave], 1, OneWaveScalesMut>(wave),
                        ),
                    );
                    (codes_hbm, scales_hbm)
                };

                let gate_scales = contramap::<OutScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    &*Depth::layer(&stack.mlp.gate_proj.scales, l),
                );
                let up_scales = contramap::<OutScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    &*Depth::layer(&stack.mlp.up_proj.scales, l),
                );

                // A contraction is issued before the passes over the last one's sums: each has
                // a place.
                let (rows, by) = fill(device, &staged);
                let gate_high = inter_half(device, &stack.mlp.gate_proj, l, 1);
                let sums = inter_sums(device, &rows, &gate_low);
                let waves = middle.view().relabel::<Chip, MiddleWaves<C>>();
                let x = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    waves.tile::<m![Wave], 1, MiddleWave<C>>(1),
                );
                let x = rms_norm(device, On::<{ Tu::Sub }, _>((&x, &gain, F32::<EPSILON>)));
                let codes = coded(device, codes, 1, &x);
                let staged = stage(device, staged, &codes, 1);
                let next = inter_sums(device, &rows, &gate_high);
                let gate = value(
                    device,
                    alloc::<InterValues<C>>(),
                    0,
                    (&sums, &by),
                    &gate_scales,
                );
                let up_low = inter_half(device, &stack.mlp.up_proj, l, 0);
                let sums = inter_sums(device, &rows, &up_low);
                let gate = value(device, gate, 1, (&next, &by), &gate_scales);
                let up_high = inter_half(device, &stack.mlp.up_proj, l, 1);
                let next = inter_sums(device, &rows, &up_high);
                let up = value(
                    device,
                    alloc::<InterValues<C>>(),
                    0,
                    (&sums, &by),
                    &up_scales,
                );

                let (rows, by_next) = fill(device, &staged);
                let sums = inter_sums(device, &rows, &gate_low);
                let up = value(device, up, 1, (&next, &by), &up_scales);
                let inter = (alloc::<PartsHbm<C>>(), alloc::<RowScalesHbm>());
                let inter = store(device, inter, 0, (gate, up));
                let next = inter_sums(device, &rows, &gate_high);
                let gate = value(
                    device,
                    alloc::<InterValues<C>>(),
                    0,
                    (&sums, &by_next),
                    &gate_scales,
                );
                let w_down = contramap::<DownWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&stack.mlp.down_proj, l),
                );
                let down_scales =
                    contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&inter.1, 0));
                let down_rows = (
                    contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&inter.0, 0)),
                    contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&inter.0, 1)),
                );
                let sums = inter_sums(device, &rows, &up_low);
                let gate = value(device, gate, 1, (&next, &by_next), &gate_scales);
                let next = inter_sums(device, &rows, &up_high);
                let up = value(
                    device,
                    alloc::<InterValues<C>>(),
                    0,
                    (&sums, &by_next),
                    &up_scales,
                );
                let up = value(device, up, 1, (&next, &by_next), &up_scales);
                let (codes_hbm, scales_hbm) = store(device, inter, 1, (gate, up));
                (
                    codes_hbm,
                    scales_hbm,
                    w_down,
                    down_rows,
                    down_scales,
                    staged,
                )
            };

            // # Down projection
            let rows = contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Main) }, (), _>(
                device, &codes,
            );
            let mut lowering = (rows, scales, codes_next);
            for t in 0..BEFORE {
                (lowering, x_hbm) = lowered_tile(
                    device,
                    (&middle, &w_down, (&codes_hbm, &scales_hbm)),
                    lowering,
                    (x_hbm, t),
                );
            }
            let (rows, scales, codes_next) = lowering;
            let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let residual_before =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, BEFORE));
            let scales =
                contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&scales_hbm, LAST));
            let residual_last =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, LAST));
            ahead = if l + 1 < DEPTH {
                let waves = x_hbm.view().relabel::<Chip, WaveRows<C>>();
                let x = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    waves.tile::<m![Wave], 1, OneWave<C>>(0),
                );
                let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&stack.input_layernorm.weight.tensor, l + 1),
                );
                let query = query_half(device, l + 1, 0);
                let x = rms_norm(device, On::<{ Tu::Sub }, _>((&x, &gain, F32::<EPSILON>)));
                let codes = coded(device, WaveCodes::new(), 0, &x);
                let staged = stage(device, staged, &codes, 0);
                (codes, staged, query)
            } else {
                // What the last layer leaves is never read.
                (WaveCodes::new(), staged, alloc::<QWeightHalf<C>>())
            };
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let rows = contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                &codes_next,
            );
            let sum = add(device, (residual_before.view(), down.view()));
            x_hbm = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (x_hbm, BEFORE, &sum),
            );
            let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let sum = add(device, (residual_last.view(), down.view()));
            x_hbm =
                contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, LAST, &sum));
        }
        x_hbm
    }
}

/// A tile of attended rows coded, as the switch takes them to their register.
#[inline]
fn attended_codes<const C: Config>(
    device: &mut Device,
    attended: &QRowsHbm<C>,
    tile: usize,
) -> pair::AttendedNext<C> {
    use wide::*;
    let a = contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(device, (attended, tile));
    let a: AttendedCodes<C> = quantize(device, &a);
    let codes = contramap::<pair::AttendedRoute<C>, { Transport::Tdma }, (), _>(device, &a.codes);
    (codes, a.scales)
}

/// Tile `t` past the output projection into `middle`, while the next one fills its register and the
/// one after it is coded.
#[inline]
fn attended_tile<const C: Config>(
    device: &mut Device,
    (x_hbm, attended, w_o): (&HiddenHbm<C>, &QRowsHbm<C>, &pair::OWeightDm<C>),
    ((rows, scales), (codes_next, scales_next)): (pair::AttendedNow<C>, pair::AttendedNext<C>),
    (middle, t): (pair::MiddleHbm<C>, usize),
) -> (
    pair::AttendedNow<C>,
    pair::AttendedNext<C>,
    pair::MiddleHbm<C>,
) {
    use wide::*;
    let by = contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
        device, &scales,
    );
    let out = contramap::<pair::OOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(device, w_o);
    let residual = contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(device, (x_hbm, t));
    let a = contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(device, (attended, t + 2));
    let rows_next = contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
        device,
        &codes_next,
    );
    let o = contract(
        device,
        Contract::<pair::OutHidden<C>>::new(),
        (&rows, &by, w_o, &out),
    );
    let everywhere =
        contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(device, &scales_next);
    let a: AttendedCodes<C> = quantize(device, &a);
    let codes = contramap::<pair::AttendedRoute<C>, { Transport::Tdma }, (), _>(device, &a.codes);
    let sum = add(device, (residual.view(), o.view()));
    let middle =
        contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(device, (middle, t, &sum));
    ((rows_next, everywhere), (codes, a.scales), middle)
}

/// Tile `t` past the down projection into `x_hbm`, while the codes of the next one fill their
/// register and those of the one after it load.
#[inline]
fn lowered_tile<const C: Config, Down: Operand, Codes: M + 'static>(
    device: &mut Device,
    (middle, w_down, (codes_hbm, scales_hbm)): (
        &pair::MiddleHbm<C>,
        &DownWeightDm<C>,
        (
            &HbmTensor<f8e4m3, Chip, Pair<Symbol<wide::Tiles>, Codes>>,
            &wide::RowScalesHbm,
        ),
    ),
    (rows, scales, codes): wide::Lowering<C, Down>,
    (x_hbm, t): (HiddenHbm<C>, usize),
) -> (wide::Lowering<C, Down>, HiddenHbm<C>) {
    use wide::*;
    let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
        device, &scales,
    );
    let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, w_down);
    let residual = contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (middle, t));
    let scales =
        contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (scales_hbm, t + 1));
    let down = contract(
        device,
        Contract::<OutHidden<C, R>>::new(),
        (&rows, &by, w_down, &out),
    );
    let rows =
        contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Main) }, (), _>(device, &codes);
    let sum = add(device, (residual.view(), down.view()));
    let x_hbm = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &sum));
    let codes = contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (codes_hbm, t + 2));
    ((rows, scales, codes), x_hbm)
}

/// Every layer over a launch of one tile of at most `R` rows, 64 or fewer: every operand of the tile
/// stays in DM from its producer to its reader.
#[inline]
fn narrow<const C: Config, R: AxisName, Qkv, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    stack: &CodedLayer<C, Qkv, EPSILON, (Depth<DEPTH>, Dram)>,
    (weights, norms): CodedHeads<'_, C, DEPTH, EPSILON>,
    mut x_hbm: HiddenHbm<C>,
    ((low, high), mut cache, work): ((&RotHbm, &RotHbm), LayerCache<'_>, &LayerWork<'_, C>),
) -> HiddenHbm<C> {
    use narrow::*;
    let t = 0;
    let mut ahead =
        contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.q_proj, 0));
    for l in 0..DEPTH {
        let w_q = ahead;

        // # Query, key and value heads
        let q_hbm = alloc::<QRowsHbm<C>>();
        let k_hbm = alloc::<KvRowsHbm>();
        let v_hbm = alloc::<KvRowsHbm>();

        let x = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
        let residual =
            contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
        let gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
            device,
            (&stack.input_layernorm.weight.tensor, l),
        );
        let (q_gain, k_gain): (QNorm<C, R>, KNorm<C, R>) = layer_gains(device, norms, l);
        let mlp_gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
            device,
            (&stack.post_attention_layernorm.weight.tensor, l),
        );
        // Not with the query's, behind the last layer's down projection: its rows would
        // wait for them.
        let w_k =
            contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.k_proj, l));
        let w_v =
            contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.v_proj, l));

        let x = rms_norm(device, (&x, &gain, F32::<EPSILON>));
        let x: HiddenCodes<C, R> = quantize(device, &x);
        let rows = if const { R::SIZE <= Rows8::SIZE } {
            // One row group spreads quicker by DMA, which moves a flit of it at a time.
            let codes =
                contramap::<HiddenRoute<C, R>, { Transport::Tdma }, (), _>(device, &x.codes);
            contramap::<HiddenTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &codes)
        } else {
            contramap::<HiddenTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &x.codes)
        };
        let scales = contramap::<Everywhere<EachCluster, R>, { Transport::Switch(Tu::Sub) }, (), _>(
            device, &x.scales,
        );
        let (q_hbm, k_hbm, v_hbm) = heads::<C, R, _, _, EPSILON>(
            device,
            (&rows, &scales),
            (&w_q, &w_k, &w_v),
            (&q_gain, &k_gain),
            (low, high),
            (q_hbm, k_hbm, v_hbm),
        );

        // # Attention over the cache
        cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
        // The weights land once the last history read is in flight: the scores that follow need no
        // transfer.
        let mut w_o = OWeightDm::<C>::unwritten();
        let mut attended = alloc::<QRowsHbm<C>>();
        let weight = &stack.self_attn.o_proj;
        let codes = Depth::layer(&weight.codes, l);
        let scales = Depth::layer(&weight.scales, l);
        let mut transfers = (
            Some((codes.view(), &mut w_o.codes)),
            Some((scales.view(), &mut w_o.scales)),
        );
        attention::attend_early::<C, true, _, _, _, _, _, _, _, _, _, _>(
            device,
            (&q_hbm, (&cache, &k_hbm, &v_hbm), work, l),
            &mut transfers,
            &mut attended,
        );

        // # Output projection
        let a = contramap::<AttendedRows<C, R>, { Transport::Tdma }, (), _>(device, (&attended, t));
        let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
            device,
            (&stack.mlp.gate_proj, l),
        );
        let a: AttendedCodes<C, R> = quantize(device, &a);
        let rows =
            contramap::<AttendedTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &a.codes);
        let scales = contramap::<Everywhere<ClCoded<C>, R>, { Transport::Switch(Tu::Sub) }, (), _>(
            device, &a.scales,
        );
        let residual = output::<C, R, _, _, _>(device, (&rows, &scales), &w_o, &residual);

        // # Gated feed-forward
        let m = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, &residual);
        let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
            device,
            (&stack.mlp.up_proj, l),
        );
        let w_down = contramap::<DownWeightIn<C>, { Transport::Tdma }, (), _>(
            device,
            (&stack.mlp.down_proj, l),
        );
        let m = rms_norm(device, (&m, &mlp_gain, F32::<EPSILON>));
        let m: HiddenCodes<C, R> = quantize(device, &m);
        let rows =
            contramap::<HiddenTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &m.codes);
        let scales = contramap::<Everywhere<EachCluster, R>, { Transport::Switch(Tu::Sub) }, (), _>(
            device, &m.scales,
        );
        let (codes, _, scales) = feed::<C, R, _, _>(device, (&rows, &scales), (&w_gate, &w_up));

        // # Down projection
        let rows = if const { R::SIZE <= Rows8::SIZE } {
            let codes = contramap::<InterRoute<C, R>, { Transport::Tdma }, (), _>(device, &codes);
            contramap::<InterTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &codes)
        } else {
            let codes = contramap::<InterParts<C, R>, { Transport::Tdma }, (), _>(device, &codes);
            contramap::<InterTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes)
        };
        ahead = if l + 1 < DEPTH {
            contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.q_proj, l + 1))
        } else {
            QWeightDm::<C>::unwritten()
        };
        let by = contramap::<
            RowFactors<ClInter<C>, DownOutS<C, R>, R>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, &scales);
        let out = contramap::<DownOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
            device, &w_down,
        );
        let part = contract(
            device,
            Contract::<DownPart<C, R>>::new(),
            (&rows, &by, &w_down, &out),
        );
        let peer = contramap::<DownPart<C, R>, { Transport::Tdma }, ClusterSwap, _>(device, &part);
        let down = add(device, (part.view(), peer.view()));
        let down: DownFull<C, R> = joined::<Intermediate<C>, _, _, _, _, _>(down);
        let down = contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, &down);
        let x = add(device, On::<{ Tu::Sub }, _>((residual.view(), down.view())));
        x_hbm = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
    }
    x_hbm
}

/// The query, key and value heads of a tile's rows, turned and in their places.
#[inline]
fn heads<const C: Config, R, RowE, Spread, const EPSILON: usize>(
    device: &mut Device,
    (rows, scales): (
        &RowCodes<EachCluster, m![OutGroups, { Symbol<Hidden<C>> } / 128], R, RowE>,
        &RowScales<EachCluster, Spread, R>,
    ),
    (w_q, w_k, w_v): (&QWeightDm<C>, &KvWeightDm<C>, &KvWeightDm<C>),
    (q_gain, k_gain): (
        &Option<HeadGainDm<QHeadS<C, R>>>,
        &Option<HeadGainDm<KvHeadS<R>>>,
    ),
    (low, high): (&RotHbm, &RotHbm),
    (q_hbm, k_hbm, v_hbm): (QRowsHbm<C>, KvRowsHbm, KvRowsHbm),
) -> (QRowsHbm<C>, KvRowsHbm, KvRowsHbm)
where
    R: AxisName,
    RowE: Operand,
    Spread: M,
{
    let t = 0;
    let by_q = contramap::<
        RowFactors<EachCluster, QScaleS<C, R>, R>,
        { Transport::Direct(Tu::Sub) },
        (),
        _,
    >(device, scales);
    let out_q = contramap::<QOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, w_q);
    let by_kv = contramap::<
        RowFactors<EachCluster, KvScaleS<R>, R>,
        { Transport::Direct(Tu::Sub) },
        (),
        _,
    >(device, scales);
    let out_k = contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, w_k);
    let out_v = contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, w_v);
    let q = contract(
        device,
        Contract::<QHeads<C, R>>::new(),
        (rows, &by_q, w_q, &out_q),
    );
    let k = contract(
        device,
        Contract::<KvHeadRows<R>>::new(),
        (rows, &by_kv, w_k, &out_k),
    );
    let v = contract(
        device,
        Contract::<KvHeadRows<R>>::new(),
        (rows, &by_kv, w_v, &out_v),
    );
    let q = normalize::<_, _, EPSILON>(device, q, q_gain);
    let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
    let q_hbm = contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
    let k = normalize::<_, _, EPSILON>(device, k, k_gain);
    let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
    let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
    let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));
    (q_hbm, k_hbm, v_hbm)
}

/// The residual of a tile's rows past the output projection of the attended `rows`.
#[inline]
fn output<const C: Config, R: AxisName, RowE: Operand, Cl: M, Spread: M>(
    device: &mut Device,
    (rows, scales): (
        &RowCodes<ClCoded<C>, OS<C>, R, RowE>,
        &RowScales<Cl, Spread, R>,
    ),
    w_o: &OWeightDm<C>,
    residual: &OutHidden<C, R>,
) -> OutHidden<C, R> {
    let by = contramap::<
        RowFactors<ClCoded<C>, OutHiddenS<C, R>, R>,
        { Transport::Direct(Tu::Sub) },
        (),
        _,
    >(device, scales);
    let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, w_o);
    let o = contract(
        device,
        Contract::<OutHidden<C, R>>::new(),
        (rows, &by, w_o, &out),
    );
    add(device, On::<{ Tu::Sub }, _>((residual.view(), o.view())))
}

/// The codes of a tile's gated product, each row's scale, and the same in every slice.
#[inline]
fn feed<const C: Config, R: AxisName, RowE: Operand, Spread: M>(
    device: &mut Device,
    (rows, scales): (
        &RowCodes<EachCluster, m![OutGroups, { Symbol<Hidden<C>> } / 128], R, RowE>,
        &RowScales<EachCluster, Spread, R>,
    ),
    (w_gate, w_up): (&InterWeightDm<C>, &InterWeightDm<C>),
) -> (InterCodes<C, R>, TileScales<R>, SliceScales<R>) {
    let by = contramap::<
        RowFactors<EachCluster, InterScalesS<C, R>, R>,
        { Transport::Direct(Tu::Sub) },
        (),
        _,
    >(device, scales);
    let out =
        contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, w_gate);
    let gate = contract(
        device,
        Contract::<InterOut<C, R>>::new(),
        (rows, &by, w_gate, &out),
    );
    let out =
        contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, w_up);
    let up = contract(
        device,
        Contract::<InterOut<C, R>>::new(),
        (rows, &by, w_up, &out),
    );
    encoded(device, &gate, &up)
}

/// The gated product of a tile, its rows scaled across both clusters: its codes, each row's scale,
/// and the same in every slice.
#[inline]
fn encoded<const C: Config, R: AxisName>(
    device: &mut Device,
    gate: &InterOut<C, R>,
    up: &InterOut<C, R>,
) -> (InterCodes<C, R>, TileScales<R>, SliceScales<R>) {
    let product = swiglu(device, (gate, up));
    let max: SliceMax<C, R> = {
        type K<const C: Config> =
            m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)];
        reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                SliceMax<C, R>,
                Along<
                    Intermediate<C>,
                    Packets<m![R % 8, { K<C> } / 8], m![{ K<C> } % 8]>,
                    m![R % 8],
                    order::Dense,
                >,
            >::on(|x| x.abs().fours(), |largest| largest.pad()),
            product.view(),
        )
    };
    let max = contramap::<TileMax<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &max);
    let max = max_slices::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max);
    let peer = contramap::<ClusterMax<C, R>, { Transport::Tdma }, ClusterSwap, _>(device, &max);
    let max: TileScales<R> =
        max_clusters::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max, &peer);
    let scales = scale::<{ Tu::Main }, _, _, _>(device, &max);
    let everywhere =
        contramap::<SliceScales<R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &scales);
    let factors = contramap::<
        RowFactors<ClInter<C>, InterOutS<C, R>, R>,
        { Transport::Direct(Tu::Sub) },
        (),
        _,
    >(device, &everywhere);
    let codes = encode::<{ Tu::Main }, _, _, _, _, _>(device, &product, &factors);
    (codes, scales, everywhere)
}

/// The gains of layer `layer`'s query and key heads, in the slices `Q` and `K` that hold them.
#[inline]
fn layer_gains<Q: M, K: M, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    norms: Option<[&Norm<Head, EPSILON, (Depth<DEPTH>, Dram)>; 2]>,
    layer: usize,
) -> (Option<HeadGainDm<Q>>, Option<HeadGainDm<K>>)
where
    Contramap<HeadGainDm<Q>, { Transport::Tdma }>:
        for<'a> Command<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<Q>>,
    Contramap<HeadGainDm<K>, { Transport::Tdma }>:
        for<'a> Command<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<K>>,
{
    let Some([query, key]) = norms else {
        return (None, None);
    };
    let query = Depth::layer(&query.weight.tensor, layer);
    let query = contramap::<HeadGainDm<Q>, { Transport::Tdma }, (), _>(device, &query);
    let key = Depth::layer(&key.weight.tensor, layer);
    let key = contramap::<HeadGainDm<K>, { Transport::Tdma }, (), _>(device, &key);
    (Some(query), Some(key))
}

/// The heads `rows` normed on `Sub`, beside the contraction that `Main` runs; as they are where
/// the family has no norm.
#[inline]
fn normalize_aside<S: Cells, Rows: Cells, const EPSILON: usize>(
    device: &mut Device,
    rows: DmTensor<bf16, Chip, ClQ, S, m![{ Rows }, Head]>,
    gain: &Option<HeadGainDm<S>>,
) -> DmTensor<bf16, Chip, ClQ, S, m![{ Rows }, Head]> {
    match gain {
        Some(gain) => rms_norm(device, On::<{ Tu::Sub }, _>((&rows, gain, F32::<EPSILON>))),
        None => rows,
    }
}

/// Fills the registers of a wave's rows with half `half` of every slice's scales, `[Half, Rest]`.
fn half_of<Cluster: M, Slice: M, Half: M + 'static, Rest: M>(
    device: &mut Device,
    scales: &DmTensor<f32, Chip, Cluster, Slice, m![{ Half }, { Rest }]>,
    half: usize,
) -> VrfTensor<f32, Chip, EachCluster, wave::RowS, m![1, { Rest }]> {
    const {
        assert!(
            Cluster::SIZE == EachCluster::SIZE
                && Slice::SIZE == wave::RowS::SIZE
                && Half::SIZE == 2,
            "a slice of rows holds the two halves of its scales"
        );
    }
    // SAFETY: as many slices hold the scales as the rows, and each keeps its own.
    let halves = unsafe {
        scales
            .view()
            .reshape::<Chip, EachCluster, wave::RowS, m![{ Half }, { Rest }]>()
    }
    .tile::<Half, 1, m![{ Half } = 1 # 2, { Rest }]>(half);
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(device, halves)
}

/// The scale of each largest magnitude, which takes it to the largest finite code, floored.
fn scale<const UNIT: Tu, C: M, S: M, Rows: M + 'static>(
    device: &mut Device,
    maxima: &DmTensor<f32, Chip, C, S, Rows>,
) -> DmTensor<f32, Chip, C, S, Rows>
where
    Device: AsMut<TuContext<UNIT>>,
{
    type Rowwise<Rows> = m![{ Symbol<Flat<Rows>> }];
    const { assert!(Rows::SIZE > 0 && Rows::SIZE.is_multiple_of(8)) };
    let scales = map(
        device,
        Map::<
            DmTensor<f32, Chip, C, S, Rowwise<Rows>>,
            Packets<m![{ Rowwise<Rows> } / 8], m![{ Rowwise<Rows> } % 8]>,
            UNIT,
        >::on(|largest| {
            (largest.fp(|largest| largest.div(f8e4m3::LARGEST))).max(LEAST_SCALE)
        }),
        view::flatten(maxima.view()),
    );
    view::unflatten(scales)
}

/// RowsCoded of the rows under the scales that a register holds.
fn encode<const UNIT: Tu, C: M, S: M, Rows: M, K: M + 'static, V: M>(
    device: &mut Device,
    values: &DmTensor<bf16, Chip, C, S, Pair<Rows, K>>,
    scales: &VrfTensor<f32, Chip, C, S, V>,
) -> DmTensor<f8e4m3, Chip, C, S, Pair<Rows, K>>
where
    Device: AsMut<TuContext<UNIT>>,
{
    type Order<Rows, K> = Packets<
        m![{ Rows }, { K } / 8],
        m![{ K } % 8],
        m![{ K } % 8],
        m![{ Rows }, { K } / ({ Symbol<FetchWidth<bf16, K>> })],
        m![{ K } % ({ Symbol<FetchWidth<bf16, K>> })],
    >;
    const { assert!(K::SIZE >= 8 && K::SIZE.is_multiple_of(8)) };
    map(
        device,
        Map::<DmTensor<f8e4m3, Chip, C, S, Pair<Rows, K>>, Order<Rows, K>, UNIT>::on(|x| {
            x.fp(|x| x.div(scales))
        }),
        values.view(),
    )
}

/// Sums of codes as values, each times its row's and its output's scale, in place `slot`.
fn descale<X, C, S, ScaleC, ScaleS, RowScale, OutScale, Out, RowGroups, Lane, Slots, Elem>(
    device: &mut Device,
    mut dst: DmTensor<bf16, X, C, S, Pair<Slots, Elem>>,
    slot: usize,
    (sums, rows, outputs): (
        &Sums<X, C, S, Out, RowGroups, Lane>,
        &VrfTensor<f32, X, ScaleC, ScaleS, RowScale>,
        &VrfTensor<f32, X, ScaleC, ScaleS, OutScale>,
    ),
) -> DmTensor<bf16, X, C, S, Pair<Slots, Elem>>
where
    X: M,
    C: M,
    S: M,
    ScaleC: M,
    ScaleS: M,
    RowScale: M,
    OutScale: M,
    Out: M + 'static,
    RowGroups: M + 'static,
    Lane: M + 'static,
    Slots: M + 'static,
    Elem: M + 'static,
{
    const {
        assert!(
            C::SIZE == ScaleC::SIZE && S::SIZE == ScaleS::SIZE,
            "sums and their scales lie on the same slices"
        );
    }
    // SAFETY: as many clusters and slices, under the names the scales have.
    let (sums, places) = (
        unsafe { (sums.view()).reshape::<X, ScaleC, ScaleS, Pair<Out, Pair<RowGroups, Lane>>>() },
        unsafe { (dst.view_mut()).reshape::<X, ScaleC, ScaleS, Pair<Slots, Elem>>() },
    );
    let place = places.tile::<Slots, 1, m![1 #{!} ({ Symbol<SizeOf<Slots>> }), { Elem }]>(slot);
    map(
        device,
        Map::<
            DmTensor<bf16, X, ScaleC, ScaleS, m![1]>,
            Packets<
                m![{ Out }, { RowGroups }],
                Lane,
                Turned<m![{ Out } / 4, { RowGroups }, { Lane }], m![{ Out } % 4]>,
            >,
            { Tu::Sub },
        >::fours(|x| x.mul(outputs).mul1(rows)),
        (sums, place),
    );
    dst
}

/// The largest of each row's maxima over the slices that hold parts of `Over`.
fn max_slices<const UNIT: Tu, Over: AxisName, C: M, SrcS: M + 'static, DstS: M + 'static, Rows: M>(
    device: &mut Device,
    maxima: &DmTensor<f32, Chip, C, SrcS, Rows>,
) -> DmTensor<f32, Chip, C, DstS, Rows>
where
    Device: AsMut<TuContext<UNIT>>,
{
    const {
        assert!(
            only_axis::<Over>(SrcS::CONST, DstS::CONST),
            "slices join over the reduced axis alone"
        );
    }
    reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            DmTensor<f32, Chip, C, DstS, Rows>,
            Slices<Packets<m![{ Rows } / 8], m![{ Rows } % 8]>>,
            UNIT,
        >::new(),
        maxima.view(),
    )
}

/// The larger of each row's two maxima, a cluster's own and its peer's.
fn max_clusters<
    const UNIT: Tu,
    Over: AxisName,
    SrcC: M + 'static,
    DstC: M + 'static,
    S: M,
    Rows: M,
>(
    device: &mut Device,
    own: &DmTensor<f32, Chip, SrcC, S, Rows>,
    peer: &DmTensor<f32, Chip, SrcC, S, Rows>,
) -> DmTensor<f32, Chip, DstC, S, Rows>
where
    Device: AsMut<TuContext<UNIT>>,
{
    let largest = zip_with(
        device,
        ZipWith::<DmTensor<f32, Chip, SrcC, S, Rows>, Interleave<m![{ Rows } / 8]>, UNIT>::eights(
            |pair| pair.zip_max(),
        ),
        (own.view(), peer.view()),
    );
    joined::<Over, _, _, _, _, _>(largest)
}

/// What each cluster reduced over `Over` with its peer, which is now the same in both.
fn joined<
    Over: AxisName,
    D: MaterializableScalar,
    SrcC: M + 'static,
    DstC: M + 'static,
    S: M,
    E: M,
>(
    reduced: DmTensor<D, Chip, SrcC, S, E>,
) -> DmTensor<D, Chip, DstC, S, E> {
    const {
        assert!(
            only_axis::<Over>(SrcC::CONST, DstC::CONST),
            "clusters join over the reduced axis alone"
        );
    }
    // SAFETY: both clusters hold the same values.
    unsafe { reduced.reshape() }
}
