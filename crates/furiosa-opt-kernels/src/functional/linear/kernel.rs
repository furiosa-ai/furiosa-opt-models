use super::panels::Count;
use super::tiling::{BAND, Routing, Shape};
use crate::functional::linear::{Groups, Matrix};
use crate::functional::linear::{Linear, linear};
use crate::functional::normalization;
use crate::functional::normalization::{Part, Spread};
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::contramap::SwitchConfig;
use crate::primitives::hardware::engine::{SLICES, TRF};
use crate::primitives::hardware::ve::{self, Packets, Routed, Sink, Turned};
use crate::primitives::stage;
use crate::primitives::stage::{StashState, VectorInitTensor};
use crate::primitives::{Contract, Map, Transport, contract, contramap, map};
use crate::tensor::{
    Parameter, dm, layout, layout::RowGroups as Layout, live::Live, prelude, prelude::*,
    scalar::Float, scalar::Multiplied, view,
};
use core::borrow::Borrow;
use core::marker::PhantomData;
use std::marker::ConstParamTy;

/// A projection's tiling: the measured choices and the geometry they fix.
struct BlockConfig {
    /// Input features one contraction part holds.
    chunk: usize,
    /// Output features one block holds.
    block: usize,
    /// The odd factor of the blocks per pass and cluster, carved as the most significant output
    /// digit.
    top: usize,
    /// Slices the top digit occupies, its next power of two.
    padded: usize,
    /// Weight slabs loaded one after another.
    passes: usize,
    routing: Routing,
}

impl BlockConfig {
    /// The tiling of `(chunk, block, passes, routing)` for `shape`: the remaining
    /// geometry follows from them, and a choice the slice layout cannot hold is refused.
    const fn new(
        shape: Shape,
        (chunk, block, passes, routing): (usize, usize, usize, Routing),
    ) -> Self {
        let output = shape.output;
        assert!(
            output.is_multiple_of(2 * passes * block),
            "the passes and blocks split the outputs over both clusters"
        );
        let top = shape.top(block, passes);
        assert!(
            top == 1 || passes == 1,
            "the top digit and the slab index are one digit"
        );
        Self {
            chunk,
            block,
            top,
            padded: top.next_power_of_two(),
            passes,
            routing,
        }
    }
}

impl<In: AxisName, Out: AxisName> Contraction<In, Out> {
    const SHAPE: Shape = Shape {
        input: In::SIZE,
        output: Out::SIZE,
    };

    /// The tiling of `(In, Out)` and the geometry it fixes.
    const fn config() -> BlockConfig {
        BlockConfig::new(Self::SHAPE, Self::SHAPE.tile())
    }
}

#[derive(Clone, Debug)]
pub struct Contraction<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for Contraction<In, Out> {
    const NAME: Ident = Ident::new("Contraction");

    const SIZE: usize = {
        let c = Contraction::<In, Out>::config();
        c.chunk
    };
}

pub(crate) type Chunk<In, Out> = Symbol<Contraction<In, Out>>;

/// A size that the tiling of a projection fixes, each a field of its [`BlockConfig`] or made of them.
#[derive(Clone, Copy, PartialEq, Eq, ConstParamTy)]
pub enum BlockDim {
    Block,
    Carve,
    Top,
    Padded,
    Passes,
    /// Output rows of a block one restoration scales: a power of two dividing the block, at most 64,
    /// so their FP32 scales take at most 2 KiB of the VRF.
    Restored,
}

/// The [`BlockDim`] of the projection of `In` to `Out`.
#[derive(Clone, Debug)]
pub struct Tiled<In, Out, const CHOICE: BlockDim>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName, const CHOICE: BlockDim> AxisName for Tiled<In, Out, CHOICE> {
    const NAME: Ident = Ident::new("Tiled");

    const SIZE: usize = {
        let c = Contraction::<In, Out>::config();
        match CHOICE {
            BlockDim::Block => c.block,
            BlockDim::Carve => c.top * c.passes,
            BlockDim::Top => c.top,
            BlockDim::Padded => c.padded,
            BlockDim::Passes => c.passes,
            BlockDim::Restored => {
                let mut rows = 64;
                while !c.block.is_multiple_of(rows) {
                    rows /= 2;
                }
                rows
            }
        }
    };
}

pub(crate) type Block<In, Out> = Symbol<Tiled<In, Out, { BlockDim::Block }>>;
pub(crate) type Carve<In, Out> = Symbol<Tiled<In, Out, { BlockDim::Carve }>>;
pub(crate) type Top<In, Out> = Symbol<Tiled<In, Out, { BlockDim::Top }>>;
pub(crate) type Padded<In, Out> = Symbol<Tiled<In, Out, { BlockDim::Padded }>>;
pub(crate) type Passes<In, Out> = Symbol<Tiled<In, Out, { BlockDim::Passes }>>;
type RestoredRows<In, Out> = Symbol<Tiled<In, Out, { BlockDim::Restored }>>;

type Parts<In, Out> = m![In / ({ Chunk<In, Out> })];
type Chunked<In, Out> = m![In % ({ Chunk<In, Out> })];

pub(crate) type Cluster<In, Out> =
    m![Out % (Out / ({ Carve<In, Out> })) / ((Out / ({ Carve<In, Out> })) / 2)];

type Blocks<In, Out> = m![Out % ((Out / ({ Carve<In, Out> })) / 2) / ({ Block<In, Out> })];
type Idle<In, Out> = m![256 / ({ Blocks<In, Out> }) / ({ Parts<In, Out> }) / ({ Padded<In, Out> })];
type ProjectionSlices<In, Out> = m![
    Out / (Out / ({ Top<In, Out> })) # ({ Padded<In, Out> }),
    { Blocks<In, Out> },
    1 # ({ Idle<In, Out> }),
    { Parts<In, Out> }
];
pub(crate) type Reduced<In, Out> = m![
    Out / (Out / ({ Top<In, Out> })) # ({ Padded<In, Out> }),
    { Blocks<In, Out> },
    1 # ({ Idle<In, Out> }),
    1 # ({ Parts<In, Out> })
];
type SlabIndex<In, Out> = m![Out / (Out / ({ Passes<In, Out> }))];
type SlabSelected<In, Out> = m![{ SlabIndex<In, Out> } = 1 #{!} ({ SlabIndex<In, Out> })];

pub(crate) type Element<In, Out, Rows> =
    m![{ SlabIndex<In, Out> }, Rows, Out % ({ Block<In, Out> }) / 4, Out % 4];

pub(crate) type Result<In, Out, Rows, X = m![1]> =
    DmTensor<bf16, X, Cluster<In, Out>, Reduced<In, Out>, Element<In, Out, Rows>>;

type Resident<In, Out, X = m![1]> = DmTensor<
    bf16,
    X,
    Cluster<In, Out>,
    ProjectionSlices<In, Out>,
    m![Out % ({ Block<In, Out> }), In % ({ Chunk<In, Out> })],
>;

/// Rows one contraction pass carries: every row while their lanes fit the TRF beside the
/// weight, otherwise one lane group.
#[derive(Clone, Debug)]
pub(crate) struct Batch<In, Out, Rows>(PhantomData<(In, Out, Rows)>);

impl<In: AxisName, Out: AxisName, Rows: AxisName> AxisName for Batch<In, Out, Rows> {
    const NAME: Ident = Ident::new("Batch");

    const SIZE: usize = {
        let inputs = <Chunked<In, Out> as M>::SIZE;
        let lanes = layout::Lanes::<Rows>::SIZE;
        // Each pass fetches the whole weight slab once, so it carries the most rows that fit.
        if Rows::SIZE <= 32 && Rows::SIZE * inputs * 2 <= TRF {
            Rows::SIZE
        } else {
            let mut batch = 32 / lanes * lanes;
            while batch > lanes && !(Rows::SIZE.is_multiple_of(batch) && batch * inputs * 2 <= TRF)
            {
                batch -= lanes;
            }
            batch
        }
    };
}

/// The rows of a band, which one staging writes beside a resident weight slab: the same axis in every
/// envelope, under a name that no envelope has.
#[derive(Clone, Debug)]
pub(crate) struct Line;

impl AxisName for Line {
    const NAME: Ident = Ident::new("Line");
    const SIZE: usize = BAND;
}

/// The bands of an HBM envelope of `Rows`, in row order.
type Of<Rows> = Symbol<Count<Rows, Line>>;

/// An HBM envelope's rows as its bands.
type Banded<Rows, Width> = m![{ Of<Rows> }, Line, Width];

/// Lane groups in one batch of `B` rows.
type LaneGroups<Rows, B> = m![Rows % B / ({ Symbol<layout::Lanes<Rows>> })];

type Lanes<In, Out, Rows, B, X = m![1]> = TrfTensor<
    bf16,
    X,
    Cluster<In, Out>,
    ProjectionSlices<In, Out>,
    m![{ Layout<Rows>::Lanes }],
    m![{ LaneGroups<Rows, B> }, { Chunked<In, Out> }],
>;

/// The inputs of one switch packet: 16 for each lane.
type Packet<Rows> = m![(16, { Layout<Rows>::Lanes }) / 1];

/// The elements of `D` in one DMA packet.
type Word<D> = Symbol<layout::Packet<D>>;

/// The elements of `D` one contraction step takes: two DMA packets.
#[derive(Clone, Debug)]
struct Step<D>(PhantomData<D>);

impl<D: Scalar> AxisName for Step<D> {
    const NAME: Ident = Ident::new("Step");
    const SIZE: usize = 2 * <layout::Packet<D> as AxisName>::SIZE;
}

type Replicated<In, Out, Rows, X = m![1]> =
    DmTensor<bf16, X, Cluster<In, Out>, ProjectionSlices<In, Out>, m![Rows, { Chunked<In, Out> }]>;

/// The inputs a transposed route takes together.
#[derive(Clone, Copy, PartialEq, Eq, ConstParamTy)]
pub(crate) enum Reach {
    /// All of them, spread over the slices.
    Inputs,
    /// A part's.
    Part,
    /// A part's rounded up to whole packets.
    Packets,
}

/// The inputs in `REACH` of a transposed route, or of one that fills the slices with one packet's
/// where the projection cannot take it.
#[derive(Clone, Debug)]
pub(crate) struct Reached<In, Out, Rows, const REACH: Reach>(PhantomData<(In, Out, Rows)>);

impl<In: AxisName, Out: AxisName, Rows: AxisName, const REACH: Reach> AxisName
    for Reached<In, Out, Rows, REACH>
{
    const NAME: Ident = Ident::new("Reached");
    const SIZE: usize = {
        let part = <Chunked<In, Out> as M>::SIZE;
        let packet = <Packet<Rows> as M>::SIZE;
        // A transposed route needs a part's lanes and whole packets to fill the slices.
        let transposes =
            <Parts<In, Out> as M>::SIZE * layout::Lanes::<Rows>::SIZE * part.div_ceil(packet)
                == SLICES;
        match (REACH, transposes) {
            (Reach::Inputs, true) => In::SIZE,
            (Reach::Part, true) => part,
            (Reach::Packets, true) => part.next_multiple_of(packet),
            (Reach::Inputs | Reach::Part, false) => 16,
            (Reach::Packets, false) => 16 * SLICES,
        }
    };
}

type RoutedPart<In, Out, Rows> = Symbol<Reached<In, Out, Rows, { Reach::Part }>>;

/// A part's inputs in whole packets. The compiler checks this mapping for every tiling, though
/// only a part that needs no padding routes transposed, so any other fills the slices with padding.
type Packeted<In, Out, Rows> = m![
    In % ({ RoutedPart<In, Out, Rows> }) # ({ Symbol<Reached<In, Out, Rows, { Reach::Packets }>> })
];

type Transposed<In, Out, Rows, X = m![1]> = DmTensor<
    bf16,
    X,
    Cluster<In, Out>,
    m![
        In % ({ Symbol<Reached<In, Out, Rows, { Reach::Inputs }>> })
            / ({ RoutedPart<In, Out, Rows> }),
        { Layout<Rows>::Lanes },
        { Packeted<In, Out, Rows> } / ({ Packet<Rows> })
    ],
    m![1, { Groups<Rows> }, { Packeted<In, Out, Rows> } % ({ Packet<Rows> })],
>;

type Ring<In, Out, Rows, X = m![1]> =
    DmTensor<bf16, X, Cluster<In, Out>, m![In / 16 # 256], m![1, Rows, In % 16]>;

type ChunkRows<In, Out, Rows, X = m![1]> = DmTensor<
    bf16,
    X,
    Cluster<In, Out>,
    m![{ Parts<In, Out> } # 256],
    m![1, Rows, { Chunked<In, Out> }],
>;

/// The rows of a projection, where its route starts.
pub(crate) enum Staged<In: AxisName, Out: AxisName, Rows: AxisName, X: M = m![1]> {
    Replicated(Replicated<In, Out, Rows, X>),
    Transposed(Transposed<In, Out, Rows, X>),
    Ring(Ring<In, Out, Rows, X>),
    Chunk(ChunkRows<In, Out, Rows, X>),
}

/// The route a batch of `B` of the `Rows` takes. A transposed broadcast serves one lane group
/// only, and a chunk fetch grows with the lanes, so either takes the ring past its reach.
impl<In: AxisName, Out: AxisName, Rows: AxisName, X: M> Staged<In, Out, Rows, X> {
    const fn route<B: AxisName>() -> Routing {
        match Contraction::<In, Out>::config().routing {
            Routing::Transposed if B::SIZE > layout::Lanes::<Rows>::SIZE => Routing::Ring,
            Routing::Chunk if layout::Lanes::<Rows>::SIZE > 1 => Routing::Ring,
            routing => routing,
        }
    }
}

/// A view of a contraction's input rows, on chip or in HBM, that a stage copies from.
pub(crate) trait Input {
    type Chips: M;

    fn copy<'a, C: M, S: M, E: M>(
        self,
        device: &mut Device,
        into: DmTensorViewMut<'a, bf16, Self::Chips, C, S, E>,
    ) where
        Self: 'a;
}

impl<'v, X: M, ViewCluster: M, ViewSlices: M, ViewElements: M> Input
    for DmTensorView<'v, bf16, X, ViewCluster, ViewSlices, ViewElements>
{
    type Chips = X;

    fn copy<'a, C: M, S: M, E: M>(
        self,
        device: &mut Device,
        into: DmTensorViewMut<'a, bf16, X, C, S, E>,
    ) where
        Self: 'a,
    {
        contramap::<_, { Transport::Tdma }, (), _>(device, (self, into));
    }
}

impl<'v, X: M, ViewElements: M> Input for HbmTensorView<'v, bf16, X, ViewElements> {
    type Chips = X;

    fn copy<'a, C: M, S: M, E: M>(
        self,
        device: &mut Device,
        into: DmTensorViewMut<'a, bf16, X, C, S, E>,
    ) where
        Self: 'a,
    {
        contramap::<_, { Transport::Tdma }, (), _>(device, (self, into));
    }
}

impl<In: AxisName, Out: AxisName, Rows: AxisName, X: M> Staged<In, Out, Rows, X> {
    /// Batch `at` of `B` rows in the register file.
    fn lanes<B: AxisName>(&self, device: &mut Device, at: usize) -> Lanes<In, Out, Rows, B, X> {
        match self {
            Self::Replicated(input) => {
                contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    view::tile::<
                        m![Rows / B],
                        1,
                        m![Rows / B = 1 # (Rows / B), Rows % B, { Chunked<In, Out> }],
                        _,
                    >(input.view(), at),
                )
            }

            Self::Transposed(input) => contramap::<
                TrfTensor<_, _, _, ProjectionSlices<In, Out>, _, _>,
                { Transport::Switch(Tu::Sub) },
                Routed<
                    m![
                        { Layout<Rows>::Lanes },
                        { LaneGroups<Rows, B> },
                        { Packeted<In, Out, Rows> } / ({ Packet<Rows> })
                    ],
                    Packets<
                        m![
                            { Layout<Rows>::Lanes },
                            { LaneGroups<Rows, B> },
                            { Chunked<In, Out> } / 16
                        ],
                        m![In % 16],
                        m![In % 16],
                        m![1],
                        m![{ Packeted<In, Out, Rows> } % ({ Packet<Rows> })],
                    >,
                >,
                _,
            >(
                &mut *device,
                (
                    view::tile::<
                        Layout<Rows>::Groups,
                        1,
                        m![ 1, { Layout<Rows>::Selected }, { Packeted<In, Out, Rows> } % ({ Packet<Rows> }) ],
                        _,
                    >(input.view(), at),
                    SwitchConfig::TransposedBroadcast1 {
                        slice1: <Parts<In, Out> as M>::SIZE,
                        slice0: <Packeted<In, Out, Rows> as M>::SIZE / 16,
                    },
                ),
            ),

            Self::Ring(input) => contramap::<
                TrfTensor<_, _, _, ProjectionSlices<In, Out>, _, _>,
                { Transport::Switch(Tu::Sub) },
                Packets<
                    m![
                        { Layout<Rows>::Lanes },
                        { LaneGroups<Rows, B> },
                        { Chunked<In, Out> } / 16
                    ],
                    m![In % 16],
                    m![In % 16],
                    m![{ Layout<Rows>::Lanes }, { LaneGroups<Rows, B> }],
                    m![In % 16],
                >,
                _,
            >(
                &mut *device,
                (
                    view::tile::<
                        m![Rows / B],
                        1,
                        m![ 1, Rows / B = 1 # (Rows / B), Rows % B, In % 16 ],
                        _,
                    >(input.view(), at),
                    SwitchConfig::CustomBroadcast { ring_size: 256 },
                ),
            ),

            Self::Chunk(input) => contramap::<
                TrfTensor<_, _, _, ProjectionSlices<In, Out>, _, _>,
                { Transport::Switch(Tu::Sub) },
                Packets<
                    m![
                        { Layout<Rows>::Lanes },
                        { LaneGroups<Rows, B> },
                        { Chunked<In, Out> } / 16
                    ],
                    m![In % 16],
                    m![In % 16],
                    m![
                        { Layout<Rows>::Lanes },
                        { LaneGroups<Rows, B> },
                        { Chunked<In, Out> } / 16
                    ],
                    m![In % 16],
                >,
                _,
            >(
                &mut *device,
                (
                    view::tile::<
                        m![Rows / B],
                        1,
                        m![ 1, Rows / B = 1 # (Rows / B), Rows % B, { Chunked<In, Out> } ],
                        _,
                    >(input.view(), at),
                    SwitchConfig::CustomBroadcast { ring_size: 256 },
                ),
            ),
        }
    }
}

impl<In: AxisName, Out: AxisName, Rows: AxisName> Staged<In, Out, Rows> {
    /// The live rows, group `at` of eight read by `group(at)`.
    pub(crate) fn of<U: Input<Chips = m![1]>>(
        device: &mut Device,
        live: Live<(), Rows>,
        group: impl Fn(usize) -> U,
    ) -> Self {
        match const { Staged::<In, Out, Rows>::route::<layout::Lanes<Rows>>() } {
            Routing::Replicated => {
                let mut rows: Replicated<In, Out, Rows> = dm();
                for at in 0..live.count::<layout::Lanes<Rows>>() {
                    group(at).copy(
                        &mut *device,
                        view::tile::<
                            Layout<Rows>::Groups,
                            1,
                            Layout<Rows>::GroupMut<Chunked<In, Out>>,
                            _,
                        >(rows.view_mut(), at),
                    );
                }
                Staged::<In, Out, Rows>::Replicated(rows)
            }
            Routing::Transposed => {
                let mut rows: Transposed<In, Out, Rows> = dm();
                for at in 0..live.count::<layout::Lanes<Rows>>() {
                    group(at).copy(
                        &mut *device,
                        view::tile::<Layout<Rows>::Groups, 1, m![ 1, { Layout<Rows>::SelectedMut }, { Packeted<In, Out, Rows> } % ({ Packet<Rows> }) ], _>(rows.view_mut(), at),
                    );
                }
                Staged::<In, Out, Rows>::Transposed(rows)
            }
            Routing::Ring => {
                let mut rows: Ring<In, Out, Rows> = dm();
                for at in 0..live.count::<layout::Lanes<Rows>>() {
                    group(at).copy(
                        &mut *device,
                        view::tile::<
                            Layout<Rows>::Groups,
                            1,
                            m![1, { Layout<Rows>::GroupMut<m![In % 16]> }],
                            _,
                        >(rows.view_mut(), at),
                    );
                }
                Staged::<In, Out, Rows>::Ring(rows)
            }
            Routing::Chunk => {
                let mut rows: ChunkRows<In, Out, Rows> = dm();
                for at in 0..live.count::<layout::Lanes<Rows>>() {
                    group(at).copy(
                        &mut *device,
                        view::tile::<
                            Layout<Rows>::Groups,
                            1,
                            m![1, { Layout<Rows>::GroupMut<Chunked<In, Out>> }],
                            _,
                        >(rows.view_mut(), at),
                    );
                }
                Staged::<In, Out, Rows>::Chunk(rows)
            }
        }
    }

    /// The rows as another projection of the same features reads them.
    #[expect(dead_code, reason = "no schedule calls it since each holds its own")]
    pub(crate) fn share<Other: AxisName>(self) -> Staged<In, Other, Rows> {
        const {
            assert!(
                Contraction::<In, Out>::SIZE == Contraction::<In, Other>::SIZE,
                "projections that share their rows hold the same part of them a slice"
            )
        };
        match self {
            Self::Replicated(rows) => Staged::Replicated(view::relabel(rows)),
            Self::Transposed(_) | Self::Ring(_) | Self::Chunk(_) => {
                unreachable!("only replicated rows are shared")
            }
        }
    }
}

/// The first weight slab of a projection.
pub(crate) type Landed<In, Out> = Resident<In, Out>;

/// How a contraction holds a weight tile: the clusters and slices it spreads over, the rows and
/// inputs each slice keeps, and the restorations that scale those rows.
pub(crate) trait Tiling<In: AxisName, Out: AxisName>: 'static {
    type Cluster: M;
    type Slices: M;
    /// Output rows of a tile one slice keeps.
    type Rows: M;
    /// Inputs of a row one slice keeps.
    type Inputs: M;
    /// The restorations of a slice's rows, each few enough rows that their FP32 scales fit the VRF.
    type Restorations: prelude::Count;
    /// Rows one restoration scales.
    type Restored: M;

    /// Tile `at` of an `[Out, K]` tensor, `K` a row's inputs or its scales, each slice keeping
    /// `E`: its rows' share of `K`.
    fn stage<D: MaterializableScalar, X: M, K: M, E: M>(
        device: &mut Device,
        tensor: &HbmTensor<D, X, m![Out, { K }]>,
        at: usize,
    ) -> DmTensor<D, X, Self::Cluster, Self::Slices, E>;
}

/// Rows in HBM as a contraction reads and writes them a band of [`BAND`] rows at a time: a band
/// whole, which it stages at once when all its rows are live, or one lane group of it.
pub(crate) trait Stored {
    /// The envelope's rows.
    type Rows: AxisName;
    /// A band's cells.
    type Band: M;
    /// A lane group's cells.
    type Group: M;
    /// A band's cells, to write.
    type BandMut: M;

    /// Band `at` of the envelope.
    fn band(&self, at: usize) -> HbmTensorView<'_, bf16, m![1], Self::Band>;

    /// Lane group `at` of band `band`.
    fn group(&self, band: usize, at: usize) -> HbmTensorView<'_, bf16, m![1], Self::Group>;

    /// Band `at` of the envelope, to write.
    fn band_mut(&mut self, at: usize) -> HbmTensorViewMut<'_, bf16, m![1], Self::BandMut>;
}

/// Row-major rows: a lane group's rows, each with all its features.
impl<Rows: AxisName, In: AxisName> Stored for HbmTensor<bf16, m![1], m![Rows, In]> {
    type Rows = Rows;
    type Band = m![{ Of<Rows> } = 1 # ({ Of<Rows> }), Line, In];
    type BandMut = m![{ Of<Rows> } = 1 #{!} ({ Of<Rows> }), Line, In];
    type Group = m![
        { Of<Rows> } = 1 # ({ Of<Rows> }),
        { Layout<Line>::Selected },
        { Layout<Line>::Lanes },
        In
    ];

    fn band(&self, at: usize) -> HbmTensorView<'_, bf16, m![1], Self::Band> {
        view::tile::<m![{ Of<Rows> }], 1, Self::Band, _>(
            view::relabel::<HbmTensorView<_, m![1], m![{ Of<Rows> }, Line, In]>, _>(self.view()),
            at,
        )
    }

    fn group(&self, band: usize, at: usize) -> HbmTensorView<'_, bf16, m![1], Self::Group> {
        view::tile::<Layout<Line>::Groups, 1, Self::Group, _>(
            view::tile::<
                m![{ Of<Rows> }],
                1,
                m![ { Of<Rows> } = 1 # ({ Of<Rows> }), { Layout<Line>::Groups }, { Layout<Line>::Lanes }, In ],
                _,
            >(
                view::relabel::<
                    HbmTensorView<
                        _,
                        m![1],
                        m![ { Of<Rows> }, { Layout<Line>::Groups }, { Layout<Line>::Lanes }, In ],
                    >,
                    _,
                >(self.view()),
                band,
            ),
            at,
        )
    }

    fn band_mut(&mut self, at: usize) -> HbmTensorViewMut<'_, bf16, m![1], Self::BandMut> {
        view::tile::<m![{ Of<Rows> }], 1, Self::BandMut, _>(
            view::relabel::<HbmTensorViewMut<_, m![1], m![{ Of<Rows> }, Line, In]>, _>(
                self.view_mut(),
            ),
            at,
        )
    }
}

/// Rows stored in groups of eight, a norm's feature chunk a block: a lane group's rows of one block
/// are contiguous.
impl<Rows: AxisName, In: AxisName> Stored
    for HbmTensor<bf16, m![1], m![Rows / 8, { Part<In> }, Rows % 8, { normalization::Offset<In> }]>
{
    type Rows = Rows;
    type Band = m![
        { Of<Rows> } = 1 # ({ Of<Rows> }),
        { Layout<Line>::Groups },
        { Part<In> },
        { Layout<Line>::Lanes },
        { normalization::Offset<In> }
    ];
    type BandMut = m![
        { Of<Rows> } = 1 #{!} ({ Of<Rows> }),
        { Layout<Line>::Groups },
        { Part<In> },
        { Layout<Line>::Lanes },
        { normalization::Offset<In> }
    ];
    type Group = m![
        { Of<Rows> } = 1 # ({ Of<Rows> }),
        { Layout<Line>::Selected },
        { Part<In> },
        { Layout<Line>::Lanes },
        { normalization::Offset<In> }
    ];

    fn band(&self, at: usize) -> HbmTensorView<'_, bf16, m![1], Self::Band> {
        const { assert!(layout::Lanes::<Line>::SIZE == 8) };
        view::tile::<m![{ Of<Rows> }], 1, Self::Band, _>(
            view::relabel::<
                HbmTensorView<
                    _,
                    m![1],
                    m![ { Of<Rows> }, { Layout<Line>::Groups }, { Part<In> }, { Layout<Line>::Lanes }, { normalization::Offset<In> } ],
                >,
                _,
            >(self.view()),
            at,
        )
    }

    fn group(&self, band: usize, at: usize) -> HbmTensorView<'_, bf16, m![1], Self::Group> {
        view::tile::<Layout<Line>::Groups, 1, Self::Group, _>(self.band(band), at)
    }

    fn band_mut(&mut self, at: usize) -> HbmTensorViewMut<'_, bf16, m![1], Self::BandMut> {
        view::tile::<m![{ Of<Rows> }], 1, Self::BandMut, _>(
            view::relabel::<
                HbmTensorViewMut<
                    _,
                    m![1],
                    m![ { Of<Rows> }, { Layout<Line>::Groups }, { Part<In> }, { Layout<Line>::Lanes }, { normalization::Offset<In> } ],
                >,
                _,
            >(self.view_mut()),
            at,
        )
    }
}

/// The contraction tiles the tiling names: they divide the widths, fill the slices and fit a
/// slice's registers and data memory.
impl<In: AxisName, Out: AxisName> Contraction<In, Out> {
    const TILED: () = {
        let c = Self::config();
        assert!(Self::SHAPE.legal((c.chunk, c.block, c.passes)));
    };
}

/// Each slice keeps one output block of a tile over one contraction part; tile `at` is the
/// `at`-th of the passes.
impl<In: AxisName, Out: AxisName> Tiling<In, Out> for Contraction<In, Out> {
    type Cluster = Cluster<In, Out>;
    type Slices = ProjectionSlices<In, Out>;
    type Rows = m![Out % ({ Block<In, Out> })];
    type Inputs = Chunked<In, Out>;
    type Restorations = Restorations<In, Out>;
    type Restored = m![Out % ({ RestoredRows<In, Out> })];

    fn stage<D: MaterializableScalar, X: M, K: M, E: M>(
        device: &mut Device,
        tensor: &HbmTensor<D, X, m![Out, { K }]>,
        at: usize,
    ) -> DmTensor<D, X, Cluster<In, Out>, ProjectionSlices<In, Out>, E> {
        const { Self::TILED };
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            view::tile::<
                SlabIndex<In, Out>,
                1,
                m![Out % (Out / ({ Passes<In, Out> })) # Out, { K }],
                _,
            >(tensor.view(), at),
        )
    }
}

/// The restorations of a slice's block.
type Restorations<In, Out> = m![Out % ({ Block<In, Out> }) / ({ RestoredRows<In, Out> })];

/// A slice's weights, and the lanes in its registers.
type Operands<'a, D, X, C, S, Rows, Inputs, Time, Lane> = (
    &'a DmTensor<D, X, C, S, m![{ Rows }, { Inputs }]>,
    &'a TrfTensor<D, X, C, S, Lane, m![{ Time }, { Inputs }]>,
);

/// The packets of a weight slab against `Time` groups of lanes, whose sums leave in the order
/// `Sums`.
type Loops<D, In, Rows, Inputs, Time, Sums> = Nest<
    Packets<m![{ Rows }, { Inputs } / ({ Word<D> })], m![In % ({ Word<D> })]>,
    Packets<
        m![{ Rows }, { Inputs } / ({ Symbol<Step<D>> }), { Time }],
        m![In % ({ Symbol<Step<D>> })],
    >,
    Packets<m![{ Rows }, { Time }], m![1]>,
    Sums,
>;

impl<In: AxisName, Out: AxisName> Contraction<In, Out> {
    /// A weight slab against one batch's lanes: each slice's `Rows` outputs for each `Time` group
    /// of `Lane` lanes, streamed a `D` packet and contracted two at a time.
    pub(crate) fn contract<D, C: M, S: M, Rows: M, Inputs: M, Time: M, Lane: M, X: M, Elem: M, K>(
        device: &mut Device,
        (weight, lanes): Operands<'_, D, X, C, S, Rows, Inputs, Time, Lane>,
        sink: K,
    ) -> K::Output
    where
        D: Multiplied,
        K: Sink<f32, X, C, S, Elem>,
    {
        contract(
            device,
            Contract::<
                DmTensor<f32, X, C, S, Elem>,
                { Transport::Direct(Tu::Main) },
                Loops<D, In, Rows, Inputs, Time, Packets<m![{ Rows }, { Time }], m![{ Lane } # 8]>>,
            >::new(LaneMode::Interleaved),
            (weight.view(), lanes, sink),
        )
    }

    /// [`contract`](Self::contract), `f` of the sums, whose packets are then laid as `Kept`.
    pub(crate) fn contract_then<
        Kept,
        To: M,
        Elem: M,
        T,
        D,
        C: M,
        S: M,
        Rows: M,
        Inputs: M,
        Time: M,
        Lane: M,
        X: M,
        F,
        Left: M,
        Stage: stage::Stage,
        Stashed: StashState,
        const ORDER: stage::VeOrder,
        K,
    >(
        device: &mut Device,
        (weight, lanes): Operands<'_, D, X, C, S, Rows, Inputs, Time, Lane>,
        f: F,
        sink: K,
    ) -> K::Output
    where
        Kept: ve::Lays<T, m![{ Lane } # 8]>,
        D: Multiplied,
        T: Float,
        F: for<'l> Fn(
            VectorInitTensor<
                'l,
                { Tu::Main },
                f32,
                X,
                C,
                S,
                m![{ Rows }, { Time }],
                m![{ Lane } # 8],
            >,
        ) -> ve::Eight<
            'l,
            { Tu::Main },
            Stage,
            X,
            C,
            To,
            Left,
            m![{ Lane } # 8],
            f32,
            Stashed,
            stage::Standalone,
            ORDER,
        >,
        K: Sink<T, X, C, To, Elem>,
    {
        contract(
            device,
            Contract::<
                DmTensor<T, X, C, To, Elem>,
                { Transport::Direct(Tu::Main) },
                Loops<
                    D,
                    In,
                    Rows,
                    Inputs,
                    Time,
                    Packets<m![{ Rows }, { Time }], m![{ Lane } # 8], Kept>,
                >,
            >::then(LaneMode::Interleaved, f),
            (weight.view(), lanes, sink),
        )
    }

    /// Every batch of `B` of the staged rows against weight slab `slab`, each pass's sums written
    /// by `epilogue`.
    fn batches<Rows: AxisName, B: AxisName, X: M, E: Epilogue<In, Out, Rows, B, X>>(
        device: &mut Device,
        rows: &Staged<In, Out, Rows, X>,
        weight: &Resident<In, Out, X>,
        epilogue: &E,
        result: &mut E::Result,
        slab: usize,
    ) {
        #[unroll]
        for at in 0..<m![Rows / ({ Symbol<B> })] as M>::SIZE {
            let lanes = rows.lanes::<B>(&mut *device, at);
            epilogue.store(device, (weight, &lanes), result, (slab, at));
        }
    }

    /// Every row of `input`, staged once, against every slab of `weight`; `epilogue(slab)` writes
    /// that slab's sums.
    fn resident<Rows: AxisName, V: Input, W, E>(
        device: &mut Device,
        weight: &W,
        input: V,
        mut epilogue: impl FnMut(&mut Device, usize) -> E,
    ) -> Result<In, Out, Rows, V::Chips>
    where
        W: Matrix<Chips = V::Chips, In = In, Out = Out>,
        E: Epilogue<
                In,
                Out,
                Rows,
                Batch<In, Out, Rows>,
                V::Chips,
                Result = Result<In, Out, Rows, V::Chips>,
            >,
    {
        let rows = Staged::<In, Out, Rows, _>::whole::<Batch<In, Out, Rows>, _>(device, input);
        let mut pass = |device: &mut Device,
                        weight: &Resident<In, Out, V::Chips>,
                        result: &mut Result<In, Out, Rows, V::Chips>,
                        slab: usize| {
            let epilogue = epilogue(device, slab);
            Self::batches(device, &rows, weight, &epilogue, result, slab);
        };
        let mut result = dm();
        #[unroll]
        for slab in 0..<Passes<In, Out> as M>::SIZE {
            let weight = weight.tile::<Self>(device, slab);
            pass(device, &weight, &mut result, slab);
        }
        result
    }
}

/// How a pass writes its sums over the contraction parts in its result.
trait Epilogue<In: AxisName, Out: AxisName, Rows: AxisName, B: AxisName, X: M> {
    type Result;

    /// Contracts a weight slab with a batch's lanes into the cells of slab `slab` and batch `at`.
    fn store(
        &self,
        device: &mut Device,
        operands: (&Resident<In, Out, X>, &Lanes<In, Out, Rows, B, X>),
        result: &mut Self::Result,
        at: (usize, usize),
    );
}

/// The sums rounded once to BF16, four outputs a packet.
struct Rounded;

impl<In: AxisName, Out: AxisName, Rows: AxisName, B: AxisName, X: M> Epilogue<In, Out, Rows, B, X>
    for Rounded
{
    type Result = Result<In, Out, Rows, X>;

    fn store(
        &self,
        device: &mut Device,
        operands: (&Resident<In, Out, X>, &Lanes<In, Out, Rows, B, X>),
        result: &mut Self::Result,
        (slab, at): (usize, usize),
    ) {
        Contraction::<In, Out>::contract_then::<
            Turned<
                m![Out % ({ Block<In, Out> }) / 4, { LaneGroups<Rows, B> }, { Layout<Rows>::Lanes }],
                m![Out % 4],
            >,
            Reduced<In, Out>,
            m![1],
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(
            device,
            operands,
            |x| {
                x.reduce_slices::<{ ReduceOp::Sum }, _, m![
                    Out % ({ Block<In, Out> }),
                    { LaneGroups<Rows, B> }
                ]>()
            },
            Contraction::<In, Out>::cells::<Rows, B, bf16, X, 4>(result.view_mut(), slab, at),
        )
    }
}

/// Each contraction part's share of an FP32 offset added to its sums, then rounded once to BF16.
struct Offset<In: AxisName, Out: AxisName, X: M>(Offsets<In, Out, X>);

impl<In: AxisName, Out: AxisName, Rows: AxisName, B: AxisName, X: M> Epilogue<In, Out, Rows, B, X>
    for Offset<In, Out, X>
{
    type Result = Result<In, Out, Rows, X>;

    fn store(
        &self,
        device: &mut Device,
        operands: (&Resident<In, Out, X>, &Lanes<In, Out, Rows, B, X>),
        result: &mut Self::Result,
        (slab, at): (usize, usize),
    ) {
        Contraction::<In, Out>::contract_then::<
            Turned<
                m![Out % ({ Block<In, Out> }) / 4, { LaneGroups<Rows, B> }, { Layout<Rows>::Lanes }],
                m![Out % 4],
            >,
            Reduced<In, Out>,
            m![1],
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(
            device,
            operands,
            |x| {
                x.plain()
                    .plus(&self.0)
                    .reduce_slices::<{ ReduceOp::Sum }, _, m![
                        Out % ({ Block<In, Out> }),
                        { LaneGroups<Rows, B> }
                    ]>()
            },
            Contraction::<In, Out>::cells::<Rows, B, bf16, X, 4>(result.view_mut(), slab, at),
        )
    }
}

/// The FP32 sums, two outputs a packet.
struct Unrounded;

impl<In: AxisName, Out: AxisName, Rows: AxisName, B: AxisName, X: M> Epilogue<In, Out, Rows, B, X>
    for Unrounded
{
    type Result = Wide<In, Out, Rows, X>;

    fn store(
        &self,
        device: &mut Device,
        operands: (&Resident<In, Out, X>, &Lanes<In, Out, Rows, B, X>),
        result: &mut Self::Result,
        (slab, at): (usize, usize),
    ) {
        Contraction::<In, Out>::contract_then::<
            Turned<
                m![Out % ({ Block<In, Out> }) / 2, { LaneGroups<Rows, B> }, { Layout<Rows>::Lanes }],
                m![Out % 2],
            >,
            Reduced<In, Out>,
            m![1],
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(
            device,
            operands,
            |x| {
                x.reduce_slices::<{ ReduceOp::Sum }, _, m![
                    Out % ({ Block<In, Out> }),
                    { LaneGroups<Rows, B> }
                ]>()
            },
            Contraction::<In, Out>::cells::<Rows, B, f32, X, 2>(result.view_mut(), slab, at),
        )
    }
}

/// A weight slab's per-output offsets, each part's share in every slice of that part: the parts'
/// sums carry the whole offset once they are reduced.
type Offsets<In, Out, X = m![1]> = VrfTensor<
    f32,
    X,
    Cluster<In, Out>,
    ProjectionSlices<In, Out>,
    m![Out % ({ Block<In, Out> }), 1 # 8],
>;

/// The result cells weight slab `slab` writes for batch `at` of `B` rows, `P` outputs a packet.
impl<In: AxisName, Out: AxisName> Contraction<In, Out> {
    fn cells<Rows: AxisName, B: AxisName, D: Scalar, X: M, const P: usize>(
        output: DmTensorViewMut<
            '_,
            D,
            X,
            Cluster<In, Out>,
            Reduced<In, Out>,
            m![{ SlabIndex<In, Out> }, Rows, Out % ({ Block<In, Out> }) / { P }, Out % { P }],
        >,
        slab: usize,
        at: usize,
    ) -> DmTensorViewMut<
        '_,
        D,
        X,
        Cluster<In, Out>,
        Reduced<In, Out>,
        m![
            { SlabSelected<In, Out> },
            Rows / B = 1 #{!} (Rows / B),
            Rows % B,
            Out % ({ Block<In, Out> }) / { P },
            Out % { P }
        ],
    > {
        view::tile::<m![Rows / B], 1, _, _>(
            view::tile::<
                SlabIndex<In, Out>,
                1,
                m![ { SlabSelected<In, Out> }, Rows, Out % ({ Block<In, Out> }) / { P }, Out % { P } ],
                _,
            >(output, slab),
            at,
        )
    }
}

/// FP32 sums of a weight slab's outputs, two to a packet.
type Wide<In, Out, Rows, X = m![1]> = DmTensor<
    f32,
    X,
    Cluster<In, Out>,
    Reduced<In, Out>,
    m![{ SlabIndex<In, Out> }, Rows, Out % ({ Block<In, Out> }) / 2, Out % 2],
>;

impl<In: AxisName, Out: AxisName> Contraction<In, Out> {
    /// Issues the first slab of `weight`, before the rows it meets are ready.
    #[inline(always)]
    #[expect(dead_code, reason = "no schedule calls it since each holds its own")]
    pub(crate) fn land(
        device: &mut Device,
        weight: &impl Matrix<Chips = m![1], In = In, Out = Out>,
    ) -> Landed<In, Out> {
        weight.tile::<Contraction<In, Out>>(device, 0)
    }
}

/// The live rows of `staged` through `weight`, whose first slab has `landed`: each slab issues
/// before the one before it contracts, so it arrives meanwhile.
impl<In: AxisName, Out: AxisName, Rows: AxisName, W: Matrix<Chips = m![1], In = In, Out = Out>>
    Linear
    for (
        Live<&Staged<In, Out, Rows>, Rows>,
        (&W, Landed<In, Out>),
        &(),
    )
{
    type Output = Result<In, Out, Rows>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Result<In, Out, Rows> {
        let (live, (weight, landed), ()) = self;
        let staged = *live.value();
        let mut result = dm();
        let mut run = |device: &mut Device, weight: &Resident<In, Out>, slab: usize| {
            for group in 0..live.count::<layout::Lanes<Rows>>() {
                let lanes = staged.lanes::<layout::Lanes<Rows>>(device, group);
                Rounded.store(&mut *device, (weight, &lanes), &mut result, (slab, group));
            }
        };
        let mut next = landed;
        #[unroll]
        for slab in 1..<Passes<In, Out> as M>::SIZE {
            let held = next;
            next = weight.tile::<Contraction<In, Out>>(device, slab);
            run(device, &held, slab - 1);
        }
        run(device, &next, const { <Passes<In, Out> as M>::SIZE - 1 });
        result
    }
}

/// The live row groups of an input through the contraction, given whole and by a function of the
/// group: every row at once when all are live, else each live group in its lanes.
impl<In, Out, Rows, V, U, W, Group> Linear for (Live<(V, Group), Rows>, &W, &())
where
    In: AxisName,
    Out: AxisName,
    Rows: AxisName,
    V: Input<Chips = m![1]>,
    U: Input<Chips = m![1]>,
    W: Matrix<Chips = m![1], In = In, Out = Out>,
    Group: Fn(usize) -> U,
{
    type Output = Result<In, Out, Rows>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Result<In, Out, Rows> {
        let (input, weight, ()) = self;
        let live = input.with(());
        let (input, group) = input.into_value();
        if live.count::<layout::Lanes<Rows>>() == <Groups<Rows> as M>::SIZE {
            return Contraction::<In, Out>::resident(device, weight, input, |_, _| Rounded);
        }
        let rows = Staged::<In, Out, Rows>::of(device, live, group);
        let mut result = dm();
        #[unroll]
        for slab in 0..<Passes<In, Out> as M>::SIZE {
            let weight = weight.tile::<Contraction<In, Out>>(device, slab);
            for group in 0..live.count::<layout::Lanes<Rows>>() {
                let lanes = rows.lanes::<layout::Lanes<Rows>>(&mut *device, group);
                Rounded.store(&mut *device, (&weight, &lanes), &mut result, (slab, group));
            }
        }
        result
    }
}

/// The live rows of a launch on chip, each group of rows read where it lies.
impl<In, Out, Rows, C: M, S: M, F: M, W> Linear
    for (
        Live<&DmTensor<bf16, m![1], C, S, m![Rows, { F }]>, Rows>,
        &W,
        &(),
    )
where
    In: AxisName,
    Out: AxisName,
    Rows: AxisName,
    W: Matrix<Chips = m![1], In = In, Out = Out>,
{
    type Output = Result<In, Out, Rows>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (live, weight, bias) = self;
        let input = *live.value();
        let rows = live.with((input.view(), |at| {
            layout::RowGroups::<Rows>::group(input.view(), at)
        }));
        linear(device, (rows, weight, bias))
    }
}

/// Rows on chip, all of them live, by a matrix that names its axes.
impl<In, Out, Rows, C: M, S: M, F: M, T> Linear
    for (
        &DmTensor<bf16, m![1], C, S, m![Rows, { F }]>,
        &Parameter<m![Out, In], m![1], T>,
        &(),
    )
where
    In: AxisName,
    Out: AxisName,
    Rows: AxisName,
    T: Matrix<Chips = m![1], In = In, Out = Out>,
{
    type Output = Result<In, Out, Rows>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        linear(device, (Live::all().with(input), &weight.tensor, bias))
    }
}

/// The same rows into the feature slices the next projection reads, which keep them live.
impl<In, Out, Rows, C: M, S: M, F: M, W> Linear
    for (
        &Live<DmTensor<bf16, m![1], C, S, m![Rows, { F }]>, Rows>,
        &W,
        &(),
    )
where
    In: AxisName,
    Out: AxisName,
    Rows: AxisName,
    W: Matrix<Chips = m![1], In = In, Out = Out>,
{
    type Output = Live<Spread<Out, Rows>, Rows>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        let mut output = dm();
        let projected = linear(&mut *device, (input.with(input.value()), weight, bias));
        contramap::<_, { Transport::Tdma }, (), _>(device, (projected.view(), output.view_mut()));
        input.with(output)
    }
}

/// The live rows of an HBM envelope projected into BF16 rows of a window of it, a band of rows at
/// a time: the dense live contraction stages each band's live lane groups from where they are
/// stored, and the projected rows are written at their rows of the window, which starts with the
/// live rows' first band. The live rows start at a band, and a band past them costs nothing, so a
/// few live rows of a wide envelope cost one band.
impl<In, Out, Rows, Window, S, O, W> Linear for (Live<&S, Rows>, &W, &(), &mut O)
where
    In: AxisName,
    Out: AxisName,
    Rows: AxisName,
    Window: AxisName,
    S: Stored<Rows = Rows>,
    O: Stored<Rows = Window>,
    W: Matrix<Chips = m![1], In = In, Out = Out>,
{
    type Output = ();

    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let (live, weight, bias, output) = self;
        let input = *live.value();
        let (first, bands) = live.groups::<Line>();
        for band in 0..bands {
            let rows = live.subrange(band * BAND, BAND).rows();
            let projected = linear(
                &mut *device,
                (
                    Live::<(), Line>::all()
                        .subrange(0, rows)
                        .with((input.band(first + band), |at| input.group(first + band, at))),
                    weight,
                    bias,
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (projected.view(), output.band_mut(band)),
            );
        }
    }
}

/// Every row of an HBM envelope into `output` as unrounded FP32 sums: each weight tile `tile(at)`
/// loads once, and every band of rows is written beside it.
impl<In: AxisName, Out: AxisName, Chips: M, Rows: AxisName, W> Linear
    for (
        &HbmTensor<bf16, Chips, m![Rows, In]>,
        &W,
        &(),
        &mut HbmTensor<f32, Chips, m![Rows, Out]>,
    )
where
    W: Borrow<HbmTensor<bf16, Chips, m![Out, In]>>,
{
    type Output = ();

    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let (input, weight, (), output) = self;
        let weight = weight.borrow();
        type Slab<In, Out, Rows> = m![
            { SlabIndex<In, Out> } = 1 # ({ SlabIndex<In, Out> }),
            Rows,
            Out % ({ Block<In, Out> }) / 2,
            Out % 2
        ];
        let input = view::relabel::<HbmTensorView<_, Chips, Banded<Rows, In>>, _>(input.view());
        for at in 0..<Passes<In, Out> as M>::SIZE {
            let weight = weight.tile::<Contraction<In, Out>>(device, at);
            for band in 0..<Of<Rows> as M>::SIZE {
                let rows = Staged::<In, Out, Line, _>::whole::<Batch<In, Out, Line>, _>(
                    device,
                    view::tile::<
                        m![{ Of<Rows> }],
                        1,
                        m![ { Of<Rows> } = 1 # ({ Of<Rows> }), Line, In ],
                        _,
                    >(input.clone(), band),
                );
                let mut result: Wide<In, Out, Line, Chips> = dm();
                Contraction::<In, Out>::batches::<_, Batch<In, Out, Line>, _, _>(
                    device,
                    &rows,
                    &weight,
                    &Unrounded,
                    &mut result,
                    at,
                );
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        view::tile::<SlabIndex<In, Out>, 1, Slab<In, Out, Line>, _>(
                            result.view(),
                            at,
                        ),
                        view::tile::<
                            SlabIndex<In, Out>,
                            1,
                            m![ { Of<Rows> } = 1 #{!} ({ Of<Rows> }), Line, { SlabSelected<In, Out> }, Out % (Out / ({ Passes<In, Out> })) ],
                            _,
                        >(
                            view::tile::<
                                m![{ Of<Rows> }],
                                1,
                                m![ { Of<Rows> } = 1 #{!} ({ Of<Rows> }), Line, Out ],
                                _,
                            >(
                                view::relabel::<HbmTensorViewMut<_, Chips, Banded<Rows, Out>>, _>(
                                    output.view_mut(),
                                ),
                                band,
                            ),
                            at,
                        ),
                    ),
                );
            }
        }
    }
}

impl<In: AxisName, Out: AxisName> Contraction<In, Out> {
    /// Row group `at` of a projection's rows.
    #[inline(always)]
    #[expect(dead_code, reason = "no schedule calls it since each holds its own")]
    pub(crate) fn group<Rows: AxisName>(
        projected: &Result<In, Out, Rows>,
        at: usize,
    ) -> DmTensorView<
        '_,
        bf16,
        m![1],
        Cluster<In, Out>,
        Reduced<In, Out>,
        m![
            { SlabIndex<In, Out> },
            { Layout<Rows>::Selected },
            { Layout<Rows>::Lanes },
            Out % ({ Block<In, Out> }) / 4,
            Out % 4
        ],
    > {
        view::tile::<Layout<Rows>::Groups, 1, _, _>(projected.view(), at)
    }
}

/// Each output `bf16(x . w + bias)` with the bias added to the FP32 sum, so the output rounds
/// once; each offset is an eight-element FP32 vector.
impl<Rows: AxisName, In: AxisName, Out: AxisName, Chips: M, S: M, E: M, X: M> Linear
    for (
        Live<DmTensorView<'_, bf16, X, Chips, S, E>, Rows>,
        &HbmTensor<bf16, X, m![Out, In]>,
        &HbmTensor<f32, X, m![Out, 1 # 8]>,
    )
{
    type Output = Result<In, Out, Rows, X>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Result<In, Out, Rows, X> {
        let (input, weight, bias) = self;
        Contraction::<In, Out>::resident(device, weight, input.into_value(), |device, slab| {
            let in_dm: DmTensor<
                f32,
                X,
                Cluster<In, Out>,
                ProjectionSlices<In, Out>,
                m![Out % ({ Block<In, Out> }), 1 # 8],
            > = Contraction::<In, Out>::stage(device, bias, slab);
            Offset(
                map(
                    device,
                    Map::<
                        VrfTensor<f32, _, _, _, _>,
                        Packets<m![Out % ({ Block<In, Out> })], m![1 # 8]>,
                    >::on(|x| {
                        x.first()
                            .mul(const { 1.0 / <Parts<In, Out> as M>::SIZE as f32 })
                            .pad()
                    }),
                    in_dm.view(),
                ),
            )
        })
    }
}

impl<In: AxisName, Out: AxisName, Rows: AxisName, X: M> Staged<In, Out, Rows, X> {
    /// Every row of `input`, as batches of `B` read them.
    #[inline(always)]
    fn whole<B: AxisName, V: Input<Chips = X>>(device: &mut Device, input: V) -> Self {
        match const { Self::route::<B>() } {
            Routing::Replicated => {
                let mut rows = dm();
                input.copy(device, rows.view_mut());
                Self::Replicated(rows)
            }

            Routing::Transposed => {
                let mut rows = dm();
                input.copy(device, rows.view_mut());
                Self::Transposed(rows)
            }

            Routing::Ring => {
                let mut rows = dm();
                input.copy(device, rows.view_mut());
                Self::Ring(rows)
            }

            Routing::Chunk => {
                let mut rows = dm();
                input.copy(device, rows.view_mut());
                Self::Chunk(rows)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::normalization::tests::random;
    use crate::modules::linear::Linear;
    use crate::tensor::{live::tests::count, scalar::Index};
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Envelope = 256, Hidden = 4096, Narrow = 1024, Wide = 6144];

    type RowMajor<W> = HbmTensor<bf16, m![1], m![Envelope, W]>;
    type Grouped<W> = HbmTensor<
        bf16,
        m![1],
        m![Envelope / 8, { Part<W> }, Envelope % 8, { normalization::Offset<W> }],
    >;
    type Weight<In, Out> = Linear<HbmTensor<bf16, m![1], m![Out, In]>, ()>;

    /// The live rows from row `first` of `rows` projected over `before`'s rows.
    #[device(chip = 1)]
    fn grouped(
        device: &mut Device,
        weight: &Weight<Hidden, Narrow>,
        first: &Index,
        rows: &Index,
        input: &Grouped<Hidden>,
        before: &RowMajor<Narrow>,
    ) -> RowMajor<Narrow> {
        let live = Live::<(), Envelope>::all().subrange(
            Live::<(), Envelope>::read(first).rows(),
            Live::<(), Envelope>::read(rows).rows(),
        );
        let mut output = RowMajor::new();
        contramap::<_, { Transport::Tdma }, (), _>(device, (before.view(), output.view_mut()));
        weight.forward(&mut *device, (live.with(input), &mut output));
        output
    }

    /// As [`grouped`], from row-major rows into grouped ones.
    #[device(chip = 1)]
    fn row_major(
        device: &mut Device,
        weight: &Weight<Narrow, Wide>,
        first: &Index,
        rows: &Index,
        input: &RowMajor<Narrow>,
        before: &Grouped<Wide>,
    ) -> Grouped<Wide> {
        let live = Live::<(), Envelope>::all().subrange(
            Live::<(), Envelope>::read(first).rows(),
            Live::<(), Envelope>::read(rows).rows(),
        );
        let mut output = Grouped::new();
        contramap::<_, { Transport::Tdma }, (), _>(device, (before.view(), output.view_mut()));
        weight.forward(&mut *device, (live.with(input), &mut output));
        output
    }

    /// Each live row projected over `weight` (`[out, in]`) in FP64, at its row of the window that
    /// starts with the live rows' first band.
    fn expected(x: &[bf16], weight: &[bf16], (first, rows): (usize, usize)) -> Vec<f64> {
        let inputs = x.len() / Envelope::SIZE;
        x.chunks_exact(inputs)
            .skip(first)
            .take(rows)
            .flat_map(|x| {
                weight.chunks_exact(inputs).map(move |w| {
                    w.iter()
                        .zip(x)
                        .map(|(w, x)| f64::from(w.to_f32()) * f64::from(x.to_f32()))
                        .sum()
                })
            })
            .collect()
    }

    /// The live rows of an envelope, read and written in either stored layout, project as the
    /// FP64 reference does within one BF16 rounding into the window that starts with their first
    /// band, and only their bands of it are written: one row, rows from a later band into the
    /// next, and the whole envelope.
    #[tokio::test(flavor = "current_thread")]
    async fn projects_only_the_live_bands() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        async fn upload<Out: AxisName, In: AxisName>(
            device: &mut Device,
            values: &[bf16],
        ) -> Weight<In, Out> {
            Linear::new(
                HostTensor::<bf16, m![Out, In]>::from_vec(values.to_vec())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                (),
            )
        }
        let sentinel = 7.0;
        // The window's rows from `offset` hold the reference, its rows past `written` the sentinel.
        let check = |got: &[bf16], width: usize, reference: Vec<f64>, (offset, written)| {
            let rows = reference.len() / width;
            for (index, (got, expected)) in got[offset * width..].iter().zip(&reference).enumerate()
            {
                let got = f64::from(got.to_f32());
                assert!(
                    (got - expected).abs() <= expected.abs() / 128.0 + 1e-2,
                    "{rows} live rows from {offset}, cell {index}: {got} vs {expected}"
                );
            }
            for row in written..Envelope::SIZE {
                assert!(
                    got[row * width..][..width]
                        .iter()
                        .all(|v| v.to_f32() == sentinel),
                    "{rows} live rows from {offset}: row {row} past their bands was written"
                );
            }
        };
        let narrow = random(Narrow::SIZE * Hidden::SIZE, 0x51);
        let wide = random(Wide::SIZE * Narrow::SIZE, 0x52);
        let x = random(Envelope::SIZE * Hidden::SIZE, 0x53);
        let y = random(Envelope::SIZE * Narrow::SIZE, 0x54);
        let narrow_weight = upload::<Narrow, Hidden>(&mut device, &narrow).await;
        let wide_weight = upload::<Wide, Narrow>(&mut device, &wide).await;
        let grouped_x: Grouped<Hidden> =
            HostTensor::<bf16, m![Envelope, Hidden]>::from_vec(x.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let rows_y: RowMajor<Narrow> =
            HostTensor::<bf16, m![Envelope, Narrow]>::from_vec(y.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let filled = |width| vec![bf16::from_f32(sentinel); Envelope::SIZE * width];
        let before_narrow: RowMajor<Narrow> =
            HostTensor::<bf16, m![Envelope, Narrow]>::from_vec(filled(Narrow::SIZE))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let before_wide: Grouped<Wide> =
            HostTensor::<bf16, m![Envelope, Wide]>::from_vec(filled(Wide::SIZE))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        for live in [(0, 1), (64, 70), (0, Envelope::SIZE)] {
            let first = count(live.0).to_hbm(&mut device.pdma).await.unwrap();
            let rows_live = count(live.1).to_hbm(&mut device.pdma).await.unwrap();
            let got = launch(
                grouped,
                (
                    &mut device,
                    &narrow_weight,
                    &first,
                    &rows_live,
                    &grouped_x,
                    &before_narrow,
                ),
            )
            .await
            .unwrap()
            .to_host::<m![Envelope, Narrow]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
            let offset = live.0 % BAND;
            let written = (offset + live.1).div_ceil(BAND) * BAND;
            check(
                &got,
                Narrow::SIZE,
                expected(&x, &narrow, live),
                (offset, written),
            );
            let got = launch(
                row_major,
                (
                    &mut device,
                    &wide_weight,
                    &first,
                    &rows_live,
                    &rows_y,
                    &before_wide,
                ),
            )
            .await
            .unwrap()
            .to_host::<m![Envelope, Wide]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
            check(
                &got,
                Wide::SIZE,
                expected(&y, &wide, live),
                (offset, written),
            );
        }
    }
}
