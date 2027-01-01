//! The model's steps on eight chips, each as one flat program.
//!
//! - A chip attends its own rows. A wave of 128 rows is split over the clusters and over eight
//!   slice groups, whose 32 slices each hold a part of the features.
//! - The experts of a row run on the chips that hold them, and every chip sums what it receives.

use std::marker::PhantomData;

use super::{
    AccumFields, AllInHalf, AttendBlocks, Attended, Attention, Bisections, BlockEntries,
    BlockScales, Blocks, CandidatePages, Candidates, Chips, CoarseBlocks, CoarsePositions,
    CoarseRows, CoarseSpans, CoarseSteps, Config, Count, Decode, DeepseekV4ForCausalLM,
    DispatchTables, DownInputs, DownKib, DownOutputs, DownRecord, Draw, DrawParams, DrawTables,
    EPSILON, EntryPair, ExpertBlocks, ExpertCount, ExpertGroups, ExpertSlices, FLASH, Fed,
    FineCloses, FinePool, FinePositions, FineRows, GateUpKib, GateUpRecord, Gated, GlobalRows,
    GroupRows, GroupTable, GroupWidth, Groups, GroupsAndSpare, Half, HalfHeadRows, HalfKib,
    HalfRecord, Halves, HashStep, Head, HeadDim, HeadRows, HeadTile, Heads, Hidden, Ids, InHalf,
    IndexChunks, IndexDim, IndexPages, IndexTop, IndexWidth, Inter, Joined, KeyPages, KeyPair, Kib,
    Lane, LaneAccums, LaneRows, Lanes, Launch, LocalExperts, LocalVocabulary, Mix, OGroups, OLora,
    Offers, OutputWidth, Owners, PageEntries, PairKeys, PairRows, PairSources, Panels, Peer4,
    Peer8, Phase, PickedLanes, PickedRows, Plan, Pool, PoolTerms, Prefill, PublishedLanes, QLora,
    Quads, QueryWidth, ReachBlocks, Rotation, RouteLanes, RoutedStep, Routes, Rows, ScatterRows,
    Selected, Selection, Sequency, SharedExperts, Site, SiteMix, SiteTerms, Slots, SourceWidth,
    Spans, SpareRows, State, StreamRows, StreamWidth, Streams, Table, TailState, TailStep,
    Vocabulary, WaveRows, WordBits,
};
use crate::module::{Module, Scheduled};
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::contramap::{Fill, SwitchConfig};
use crate::primitives::order::{self, Lanes as _, Looked, Packets, Routed, Turned};
use crate::primitives::reduce::{Along, Down, DownFirst, Slices};
use crate::primitives::stage::Stash;
use crate::primitives::tag::{self, Guard};
use crate::primitives::zip_with::{Interleave, Unzip};
use crate::primitives::{
    Contract, Keyed, Lengths, Map, Pass, Passing, Prefix, Reduce, Transport, ZipWith, contract,
    contramap, flat_map, map, reduce, zip_with,
};
use crate::tensor::layout::Cells;
use crate::tensor::memory::{Depth, Dram};
use crate::tensor::quantization::Quantization;
use crate::tensor::scalar::{Float, Readable, Registered};
use crate::tensor::{alloc, prelude::*, view};

type Hid = Hidden<{ FLASH }>;
type Str = Streams<{ FLASH }>;
type Mixes = Mix<{ FLASH }>;
type Hds = Heads<{ FLASH }>;
type Dim = HeadDim<{ FLASH }>;
type Idx = IndexDim<{ FLASH }>;
type Experts = ExpertCount<{ FLASH }>;
type Picks = Selected<{ FLASH }>;

axes![
    EmbedRows = 64, // rows whose embeddings one gather reads
    TileRows = 512, // rows that take a slice each
    RowWaves = 4,   // the waves of those rows
    SiteGroups = 6, // the streams' weights into the branch, the branch's back, then stream to stream
    Sources = 4,
    SiteInputs = 5,
    TurnHalves = 2, // the features of a slice that stay, then those that turn
    TurnTerms = 2,
    Outputs = 2,
    Planes = 32,
    Gates = 2,      // the gate projection, then the up projection
    Inputs = 64,    // the inputs of an expert that one of its slices holds
    Features = 512, // the features of an expert that one of four chips holds
    Outs = 512,     // the outputs of an expert that one of its slice groups makes
    CodeHalves = 2,
    WideFeatures = 1024, // the features of an expert that one chip of a pair holds
    Projections = 3,     // gate, up and down
    RecordParts = 4,     // the codes of each projection, then the scales
    CodeRuns = 2048,     // runs of 16 codes of a projection
    RunCodes = 16,
    RowHalves = 2,
    RowQuads = 4,
    Sides = 2,        // the two switches
    BlockWide = 256,  // rows that a chip combines at once
    ScaleBlock = 256, // features that share a scale
    ScaleParts = 8,
    ScalePairs = 1024, // places of two scales in a record, and of one
    ScalePackets = 2048,
    JoinedPart = 512, // a slice's part of the features of every stream
    HeadTiles = 16,   // tiles of a chip's vocabulary
    TokenBlocks = 4,
    BlockTokens = 512,
    Fourths = 4,
    FourthTokens = 128,
    TokenGroups = 8, // runs of a block, each of which offers its best two tokens
    GroupTokens = 64,
    GroupPair = 2,
    OfferRanks = 2,
    QuarterOffers = 256, // what the groups of every tile offer in one of four slices
    OfferBlocks = 16,
    BlockOffers = 16
];
const _: () = {
    assert!(TokenGroups::SIZE * GroupTokens::SIZE == BlockTokens::SIZE);
    assert!(HeadTiles::SIZE * OfferRanks::SIZE * TokenGroups::SIZE == QuarterOffers::SIZE);
    assert!(TokenBlocks::SIZE * QuarterOffers::SIZE == Candidates::SIZE);
};
const _: () = assert!(TokenBlocks::SIZE * BlockTokens::SIZE == HeadTile::SIZE);
const _: () = assert!(HeadTiles::SIZE * HeadTile::SIZE == LocalVocabulary::<{ FLASH }>::SIZE);
const _: () = assert!(JoinedPart::SIZE == Str::SIZE * Hid::SIZE / 32);

/// The clusters and slices of a wave whose features are split 32 ways.
type WaveCluster = m![WaveRows / 64];
type WaveSlice = m![WaveRows % 64 / 8, Hid / 128];
/// [`WaveSlice`] once its 32 parts are summed, which all of them hold.
type WaveSum = m![WaveRows % 64 / 8, 32];

type WaveDm<D, E> = DmTensor<D, Chips, WaveCluster, WaveSlice, E>;
type WaveVrf<E> = VrfTensor<f32, Chips, WaveCluster, WaveSlice, E>;
type SumDm<E> = DmTensor<f32, Chips, WaveCluster, WaveSum, E>;

type StreamTile = WaveDm<bf16, m![WaveRows % 8, Str, Hid % 128]>;
type FeatureTile<D> = WaveDm<D, m![WaveRows % 8, Hid % 128]>;
/// Codes of rows in runs of 256 bytes, the shortest that HBM writes whole: two slices of 128
/// features each take all 256 of four of their eight rows.
type CodeSlice<W> = m![WaveRows % 64 / 8, W / 256, WaveRows % 8 / 4];
type CodeRow<W> = m![WaveRows % 4, W % 256];
/// The streams of a tile of rows, which stay in data memory from their mix to the input of the next
/// branch.
type HeldStreams = WaveDm<bf16, m![RowWaves, WaveRows % 8, Str, Hid % 128]>;
type HeldWave<'a> = DmTensorView<
    'a,
    bf16,
    Chips,
    WaveCluster,
    WaveSlice,
    m![RowWaves = 1 # 4, WaveRows % 8, Str, Hid % 128],
>;
/// The streams of a wave, then its branch.
type TermsTile = WaveDm<bf16, m![WaveRows % 8, SiteInputs, Hid % 128]>;
type GatherTile = WaveDm<f32, m![WaveRows % 8, SiteTerms]>;
type SpreadTile = WaveDm<f32, m![WaveRows % 8, SiteTerms, Str]>;
type LogitTile = SumDm<m![WaveRows % 8, Mixes]>;
type SiteWeight =
    TrfTensor<bf16, Chips, WaveCluster, WaveSlice, m![Mixes % 8], m![Mixes / 8, Str, Hid % 128]>;

type SiteDm<E> = DmTensor<f32, Chips, m![TileRows / 256], m![TileRows % 256], E>;
type SiteVrf<E> = VrfTensor<f32, Chips, m![TileRows / 256], m![TileRows % 256], E>;
type SourceScale = SiteVrf<m![Sources, 1 # 8]>;
type StreamScale = SiteVrf<m![Str # 8]>;
type OverStreams = Along<Str, Packets<m![Sources], m![Str # 8]>, m![Sources]>;
type OverSources = DownFirst<Sources, Packets<m![Sources], m![Str # 8]>, m![1], m![Str # 8]>;

/// Rounds that balance the stream-to-stream weights.
const BALANCE_ROUNDS: usize = 20;
/// The largest finite value of FP8.
const FP8_MAX: f32 = 448.0;
const RMS_EPSILON: f32 = f32::from_bits(EPSILON as u32);

/// The 128-output blocks of a projection that one slice holds: as few as let 256 slices hold them
/// all, or half of them where the clusters split the outputs.
#[derive(Clone, Debug)]
struct SliceOutputs<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for SliceOutputs<I, O> {
    const NAME: Ident = Ident::new("SliceOutputs");
    const SIZE: usize = {
        let (groups, blocks) = (256 / (I::SIZE / 128), O::SIZE / 128);
        assert!(blocks <= groups || blocks.is_multiple_of(groups));
        let held = blocks.div_ceil(groups);
        128 * if held > 4 { 4 } else { held }
    };
}

type OutputGroups<I, O> = m![O / ({ Symbol<SliceOutputs<I, O>> }) # (256 / (I / 128))];
type ProjectSlice<I, O> = m![{ OutputGroups<I, O> }, I / 128];
/// The slices of an owner that take a sum: sixteen, so that each stores 256 bytes of a row at least.
type ProjectSum<I, O> = m![{ OutputGroups<I, O> }, 1 # (I / 2048), WaveRows / 8];
type HeldOutputs<I, O> = m![O % ({ Symbol<SliceOutputs<I, O>> })];
/// The slices of [`ProjectSlice`] as the inputs land, in runs of 256 bytes.
type LandSlice<I, O> = m![{ OutputGroups<I, O> }, { PairedSlice<I> }];
/// Two slices of 128 inputs, each with all 256 of every other eight rows.
type PairedSlice<I> = m![I / 256, WaveRows % 16 / 8];
type PairedRows<I> = m![WaveRows / 16, WaveRows % 8, I % 256];
/// Rows of [`PairedRows`] on their way to the registers of the slices that project them.
type Unpaired<I> = Routed<
    m![WaveRows % 8, I % 128 / 64, WaveRows / 8],
    Packets<
        m![WaveRows % 8, I % 128 / 64, WaveRows / 8, I % 64 / 32],
        m![I % 32],
        m![I % 32],
        m![WaveRows % 8, I % 128 / 64, WaveRows / 16, I % 256 / 128],
        m![I % 64],
    >,
>;
/// Swaps a digit between two neighbouring slices and time.
const SWAP_PAIR: SwitchConfig = SwitchConfig::InterTranspose {
    slice1: 2,
    slice0: 1,
    time0: 1,
};

/// Two waves, one on each cluster.
type PairCluster = m![Lane];
type PairDm<D, S, E> = DmTensor<D, Chips, PairCluster, S, E>;

type ProjectWeight<I, O> = PairDm<f8e4m3, ProjectSlice<I, O>, m![{ HeldOutputs<I, O> }, I % 128]>;
type ProjectScale<I, O> = PairDm<f32, ProjectSlice<I, O>, m![{ HeldOutputs<I, O> } / 128, 1 # 8]>;
type ProjectScaleRegister<I, O> =
    VrfTensor<f32, Chips, PairCluster, ProjectSlice<I, O>, m![{ HeldOutputs<I, O> } / 128, 1 # 8]>;
type ProjectPair<I, O> = PairDm<f8e4m3, LandSlice<I, O>, PairedRows<I>>;
type ProjectRows<I, O> = TrfTensor<
    f8e4m3,
    Chips,
    PairCluster,
    ProjectSlice<I, O>,
    m![WaveRows % 8],
    m![I % 128 / 64, WaveRows / 8, I % 64],
>;
type Projected<D, I, O> = PairDm<D, ProjectSum<I, O>, m![WaveRows % 8, { HeldOutputs<I, O> }]>;

/// A row on four slices, each with a quarter of a head's features.
type AttendSlice = m![WaveRows % 64, Dim / 128];
/// The same slices, each with a quarter of a block's entries.
type ScoreSlice = m![WaveRows % 64, BlockEntries / 32];

type AttendDm<D, E> = DmTensor<D, Chips, WaveCluster, AttendSlice, E>;
type ScoreDm<D, E> = DmTensor<D, Chips, WaveCluster, ScoreSlice, E>;

type QueryTile = AttendDm<f8e4m3, m![Hds, Dim % 128]>;
/// A row on four slices in runs of 256 bytes.
type HeadBursts = DmTensor<
    f8e4m3,
    Chips,
    WaveCluster,
    m![WaveRows % 64, Dim / 256, Hds % 2],
    m![Hds / 2, Dim % 256],
>;
/// A block of cached rows as it lands, in runs of 256 bytes, then each half of a slice's features
/// together.
type EntryRows = DmTensor<
    f8e4m3,
    Chips,
    WaveCluster,
    m![WaveRows % 64, Dim / 256, BlockEntries / 64],
    m![BlockEntries % 64, Dim % 256],
>;
type EntryTile = AttendDm<f8e4m3, m![Dim % 128 / 64, BlockEntries, Dim % 64]>;
type KeyRegister = TrfTensor<
    f8e4m3,
    Chips,
    WaveCluster,
    AttendSlice,
    m![BlockEntries % 8],
    m![BlockEntries / 8, Dim % 128],
>;
/// The entries of `B` blocks, each feature's together.
type ValueTile<B> = AttendDm<
    f8e4m3,
    m![
        Dim % 128 / 64,
        Dim % 64 / 32,
        Dim % 32 / 8,
        B,
        BlockEntries / 8,
        Dim % 8,
        BlockEntries % 8
    ],
>;
type ScoreTile<B> = ScoreDm<f32, m![Hds, B, BlockEntries % 32]>;

/// The entries of `B` blocks that one slice holds.
#[derive(Clone, Debug)]
struct SliceEntries<B>(PhantomData<B>);

impl<B: AxisName> AxisName for SliceEntries<B> {
    const NAME: Ident = Ident::new("SliceEntries");
    const SIZE: usize = B::SIZE * BlockEntries::SIZE / 4;
}

/// [`AttendSlice`] or [`ScoreSlice`] after a row's four slices are combined.
type AttendSum = m![WaveRows % 64, 4];
type HeadDm = DmTensor<f32, Chips, WaveCluster, AttendSum, m![Hds, 1 # 8]>;
type HeadVrf<S> = VrfTensor<f32, Chips, WaveCluster, S, m![Hds, 1 # 8]>;
type ShareTile<B> = ScoreDm<f8e4m3, m![Hds, B, BlockEntries % 32]>;

/// How the shares of a softmax are rounded: every score times `score`, every share times `share`,
/// and `output` over the sum of the shares.
#[derive(Clone, Copy)]
struct Shares {
    score: f32,
    share: f32,
    output: f32,
}

impl Shares {
    /// Those of cached rows that take `part` of [`KV_SCALE`]'s inverse.
    const fn over(part: f32) -> Self {
        Self {
            score: part,
            share: SHARE_SCALE,
            output: OUT_SCALE * part,
        }
    }
}

type ShareRegister<B> = TrfTensor<
    f8e4m3,
    Chips,
    WaveCluster,
    AttendSlice,
    m![Hds % 8],
    m![Hds % 32 / 8, B, BlockEntries],
>;
type InverseRegister = VrfTensor<f32, Chips, WaveCluster, AttendSlice, m![Hds % 32]>;

type RowPart<D> = AttendDm<D, m![Dim % 128]>;
type RowPartRegister = VrfTensor<f32, Chips, WaveCluster, AttendSlice, m![Dim % 128]>;
type RowPackets = Packets<m![Dim % 128 / 8], m![Dim % 8]>;
/// The running softmax of an entry: its highest gate, the sum of its shares, and that of its values.
type AccumTile = AttendDm<f32, m![AccumFields, Dim % 128]>;

/// Drops an operand where the first comparison holds.
const UNLESS_FIRST: Guard = Guard::clear(0);

/// A slice's coefficients of either term, for the two outputs of each plane.
type TurnRegister = VrfTensor<f32, Chips, WaveCluster, AttendSlice, m![Outputs, Planes]>;

/// A projection of two waves at once.
struct Projection<I: AxisName, O: AxisName> {
    weight: ProjectWeight<I, O>,
    scales: ProjectScaleRegister<I, O>,
}

impl<I: AxisName, O: AxisName> Projection<I, O> {
    fn load(
        device: &mut Device,
        codes: &HbmTensor<f8e4m3, Chips, Blocks<I, O>>,
        scales: &HbmTensor<f32, Chips, BlockScales<I, O>>,
    ) -> Self {
        let weight = contramap::<ProjectWeight<I, O>, { Transport::Tdma }, (), _>(device, codes);
        let scales = contramap::<ProjectScale<I, O>, { Transport::Tdma }, (), _>(device, scales);
        let scales = contramap::<
            ProjectScaleRegister<I, O>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![{ HeldOutputs<I, O> } / 128], m![1 # 8]>,
            _,
        >(device, scales.view());
        Self { weight, scales }
    }

    /// Projects a pair of waves, scaled by `scale`.
    fn run<Out: Float>(
        &self,
        device: &mut Device,
        rows: &ProjectRows<I, O>,
        scale: f32,
    ) -> Projected<Out, I, O> {
        Self::project(device, &self.weight, &self.scales, rows, scale)
    }
}

type Low = QLora<{ FLASH }>;
/// Eight rows on eight slices, each with an eighth of a query's bottleneck.
type LowSlice = m![1 # 4, WaveRows % 64 / 8, Low / 128];
type LowSum = m![1 # 4, WaveRows % 64 / 8, 8];
type LowDm<D, E> = DmTensor<D, Chips, WaveCluster, LowSlice, E>;

/// A row on four slices, each with a quarter of the pages that the row scores.
type IndexSlice = m![WaveRows % 64, Quads];
type IndexDm<D, E> = DmTensor<D, Chips, WaveCluster, IndexSlice, E>;

/// Keys of a chunk, two coordinates a byte.
type IndexKeys = IndexDm<i8, m![PageEntries, Idx / 2]>;
type IndexQueries = TrfTensor<
    f8e4m3,
    Chips,
    WaveCluster,
    IndexSlice,
    m![Hds % 8],
    m![Idx / 64, Hds / 32, Hds % 32 / 8, Idx % 64],
>;
type IndexWeights = VrfTensor<f32, Chips, WaveCluster, IndexSlice, m![Hds / 8, Hds % 8]>;

type RouteDm<D, E> = DmTensor<D, Chips, m![TileRows / 256], m![TileRows % 256], E>;
type RouteVrf<D, E> = VrfTensor<D, Chips, m![TileRows / 256], m![TileRows % 256], E>;
type RouteWord<D> = RouteDm<D, m![1 # 8]>;
/// A value for each expert that a row routes to.
type RoutePicks<D> = RouteDm<D, m![Picks, 1 # 2]>;
type EachExpert = Packets<m![Experts / 8], m![Experts % 8]>;
type EachPick = Packets<m![Picks], m![1 # 8], m![1 # 2], m![Picks], m![1 # 2]>;
type OverExperts<Kept = m![1 # 8]> = Along<Experts, EachExpert, m![1], Kept>;

const EQUALS_ZERO: [Cmp<i32>; 4] = [Cmp::Equal(0), Cmp::False, Cmp::False, Cmp::False];
/// Takes an operand where the first comparison holds, or the second.
const IF_FIRST: Guard = Guard::set(0);
const IF_SECOND: Guard = Guard::set(1);
/// What the weights of a row's experts sum to.
const ROUTE_SCALE: f32 = 1.5;
/// Keeps the sum of a row's scores from zero.
const ROUTE_FLOOR: f32 = 1e-20;

/// Eight rows on every eighth slice.
type PackSlice = m![TileRows % 256 / 8, 1 # 8];
type PackDm<D, E> = DmTensor<D, Chips, m![TileRows / 256], PackSlice, E>;
type PackVrf<E> = VrfTensor<i32, Chips, m![TileRows / 256], PackSlice, E>;
type PackRow = Packets<m![TileRows % 8], m![1 # 8]>;
/// A pick in a lane of its own, two to a stored packet, ahead of `PAD` lanes.
type PackPicks<const PAIRS: usize> = m![TileRows % 8, Picks / 2 # { PAIRS }, Picks % 2];
type PackOrder = Packets<
    m![TileRows % 8, Picks],
    m![1 # 8],
    Turned<m![TileRows % 8, Picks / 2], m![Picks % 2]>,
    m![TileRows % 8, Picks],
    m![1 # 2],
>;

/// A key's expert starts here; below it lie the row and the pick.
const KEY_SHIFT: i32 = 16;
/// Past the key of every expert.
const NO_EXPERT: i32 = (2 * Experts::SIZE as i32) << KEY_SHIFT;

type MaskCluster<G> = m![G / (G / 2)];
type MaskSlice<G> = m![G % (G / 2) / (G / 512)];
type MaskDm<D, G, E = m![Lanes]> =
    DmTensor<D, Chips, MaskCluster<G>, MaskSlice<G>, m![G % (G / 512), { E }]>;

/// Axes whose sizes follow from a phase.
macro_rules! phase_axes {
    ($p:ident; $($(#[$doc:meta])* $name:ident = $size:expr;)+) => {$(
        $(#[$doc])*
        #[derive(Clone, Debug)]
        struct $name<$p>(PhantomData<$p>);

        impl<$p: Phase<{ FLASH }>> AxisName for $name<$p> {
            const NAME: Ident = Ident::new(stringify!($name));
            const SIZE: usize = $size;
        }
    )+};
}

phase_axes! { P;
    /// Parts of the rows of all chips, each filtered by a slice for every expert.
    Chunks = 512 / LocalExperts::<{ FLASH }, P>::SIZE;
    ChunkRows = GlobalRows::<{ FLASH }, P>::SIZE / Chunks::<P>::SIZE;
    ChunkKeys = ChunkRows::<P>::SIZE * Lanes::SIZE;
    /// Rows of a chunk that one slice loads, and those of the slices that the switch joins first.
    LoadRows = ChunkRows::<P>::SIZE / (LocalExperts::<{ FLASH }, P>::SIZE / 2);
    JoinSlices = LocalExperts::<{ FLASH }, P>::SIZE / 16;
    JoinRows = LoadRows::<P>::SIZE * JoinSlices::<P>::SIZE;
    /// The rows of all chips, still in chunks.
    ChunkedRows = GlobalRows::<{ FLASH }, P>::SIZE;
    /// Rows of a [`Part`], and runs of eight of them.
    RowsInPart = Rows::<{ FLASH }, P>::SIZE / Part::COUNT;
    EightsInPart = RowsInPart::<P>::SIZE / Lanes::SIZE;
    /// Rows of the slot table, those of all chips first.
    SlotRows = GlobalRows::<{ FLASH }, P>::SIZE + SpareRows::SIZE;
    /// The experts again, each against every other.
    Rivals = LocalExperts::<{ FLASH }, P>::SIZE;
    /// Places of the groups, and with those of the spare group.
    Places = P::GROUPS * P::JOINED;
    PlacesAndSpare = (P::GROUPS + 1) * P::JOINED;
    /// The runs of 128 features that all kept sources are made of.
    SourceChunks = PairSources::<{ FLASH }, P>::SIZE * Halves::SIZE * Lane::SIZE * SourceParts::SIZE;
    /// A staged row's parts of its own entry and of the next.
    StagedHalves = FineRows::<{ FLASH }, P>::SIZE * Halves::SIZE;
}

/// The experts that a chip holds, a slice each.
type Local<P> = Symbol<LocalExperts<{ FLASH }, P>>;
type AllRows<P> = Symbol<GlobalRows<{ FLASH }, P>>;
type ExpertCluster<P> = m![{ Local<P> } % 2];
type ExpertSlice<P> = m![{ Local<P> } / 2 # 256];
type ExpertDm<P, E> = DmTensor<i32, Chips, ExpertCluster<P>, ExpertSlice<P>, E>;
type ExpertVrf<P, E> = VrfTensor<i32, Chips, ExpertCluster<P>, ExpertSlice<P>, E>;
/// The rows that route to each expert, one after another.
type RowList<P> = ExpertDm<P, AllRows<P>>;

type ChunkSlice<P> = m![{ Symbol<Chunks<P>> }, { Local<P> } / 2];
type ChunkDm<P, E> = DmTensor<i32, Chips, ExpertCluster<P>, ChunkSlice<P>, E>;

/// `log2` of the bytes of a row of FP8 activations.
const ROW_SHIFT: i32 = Hid::SIZE.ilog2() as i32;

/// Values that one slice holds.
type LoneDm<E> = DmTensor<i32, Chips, m![1 # 2], m![1 # 256], E>;
type LoneVrf<E> = VrfTensor<i32, Chips, m![1 # 2], m![1 # 256], E>;
type EachLocal<P> = Packets<m![{ Local<P> } / 8], m![{ Local<P> } % 8]>;
type RowBlocks<P> = Symbol<ExpertBlocks<{ FLASH }, P>>;
/// A value for each block of each expert.
type BlockDm<P> = LoneDm<m![{ Local<P> }, { RowBlocks<P> }]>;

/// `log2` of the bytes of a place's words.
const WORD_SHIFT: i32 = (SpareRows::SIZE * 4).ilog2() as i32;

/// `f` of each word.
macro_rules! words {
    ($device:expr, $dst:ty, $source:expr, |$x:ident| $body:expr) => {
        map($device, Map::<$dst>::words(|$x| $body), $source.view())
    };
}

/// The place of every block of every expert, and its word: its rows, then the expert's number in
/// the low byte. Full blocks come first, then the partial ones, the longest first; a block without
/// rows takes a place of the spare group.
struct Placement<P: Phase<{ FLASH }>> {
    places: BlockDm<P>,
    words: BlockDm<P>,
    /// Blocks in use, and the most of one expert.
    live: LoneDm<m![1 # 8]>,
    rounds: HbmTensor<i32, Chips, m![1 # 8]>,
}

type InGroup<P> = Symbol<Joined<{ FLASH }, P>>;
type AllGroups<P> = Symbol<Groups<{ FLASH }, P>>;
type WithSpare<P> = Symbol<GroupsAndSpare<{ FLASH }, P>>;
type BlockRows<P> = Symbol<GroupRows<{ FLASH }, P>>;
type StoreRows<P> = Symbol<ScatterRows<{ FLASH }, P>>;
type EveryPlace<P> = Symbol<PlacesAndSpare<P>>;
/// A value for each place of each group.
type PlaceDm<P> = LoneDm<m![{ AllGroups<P> }, { InGroup<P> }]>;

type Eight = InGroup<Decode>;
type EightRows = BlockRows<Decode>;
type EightCluster = m![{ Eight } / 4];
type UpSlice = m![{ Eight } % 4, ExpertSlices];
type UpSum = m![
    { Eight } % 4,
    { EightRows } / 8 % 4,
    Features % 64 / 32,
    Features / 64
];
type DownSlice = m![{ Eight } % 4, DownOutputs, Features / 64];
type DownSum = m![
    { Eight } % 4,
    DownOutputs,
    { EightRows } / 8 % 4,
    Outs / 256
];
/// Tiles of 32 rows, of which a group runs as many as its longest expert has.
type RowTiles = m![{ EightRows } / 32];

type EightDm<D, S, E> = DmTensor<D, Chips, EightCluster, S, E>;
type EightTrf<S, Lane, E> = TrfTensor<f8e4m3, Chips, EightCluster, S, Lane, E>;
type EightVrf<S, E> = VrfTensor<f32, Chips, EightCluster, S, E>;

type UpRecords = EightDm<i8, UpSlice, m![GateUpKib # 64, Kib]>;
type DownRecords = EightDm<i8, DownSlice, m![DownKib # 32, Kib]>;
type UpWeight = m![Gates, Features, Inputs];
type DownWeight = m![Outs / 2, Features % 64 / 32, Outs % 2, Features % 32];
type UpRows = EightDm<
    f8e4m3,
    m![{ Eight } % 4, ExpertSlices / 8, { EightRows } / 8 % 8],
    m![
        { EightRows } / 64,
        { EightRows } % 8,
        ExpertSlices % 8,
        Inputs
    ],
>;
type UpSums = EightDm<f32, UpSum, m![{ RowTiles }, Gates, { EightRows } % 8, Features % 32]>;
type MidRows = EightDm<f8e4m3, UpSum, m![{ RowTiles }, { EightRows } % 8, Features % 32]>;
type DownRows = EightDm<f8e4m3, DownSum, m![{ RowTiles }, { EightRows } % 8, Outs % 256]>;

/// The scale of the FP8 activations that enter a projection.
// APPROX: one fixed scale, so values past 56 clip; the reference scales each 128 features.
const ACT_SCALE: f32 = 8.0;
/// Bounds the gate and the up projection of an expert.
const SWIGLU_LIMIT: f32 = 10.0;
/// The scale of the FP8 rows between an expert's projections, and of its outputs.
// APPROX: fixed scales, where the reference scales each 128 features and sums outputs in FP32.
const MID_SCALE: f32 = 4.0;
const SLOT_SCALE: f32 = 0.25;
/// The packet of a gate and up record that starts its tensor scales.
const SCALE_PACKET: usize = 36 * Kib::SIZE / 32;

type Four = InGroup<Prefill>;
type FourRows = BlockRows<Prefill>;
type FourTiles = m![{ FourRows } / 32];
type FourCluster = m![{ Four } / 2];
type HalfSlice = m![{ Four } % 2, WideFeatures / 32 % 2, ExpertSlices];
type HalfSum = m![
    { Four } % 2,
    WideFeatures / 32 % 2,
    { FourRows } / 8 % 4,
    WideFeatures / 64
];
type WideSlice = m![{ Four } % 2, DownOutputs, WideFeatures / 64];
type WideSum = m![
    { Four } % 2,
    DownOutputs,
    { FourRows } % 64 / 32,
    Outs / 256,
    { FourRows } / 8 % 4
];

type FourDm<D, S, E> = DmTensor<D, Chips, FourCluster, S, E>;
type FourTrf<S, Lane, E> = TrfTensor<f8e4m3, Chips, FourCluster, S, Lane, E>;
type HalfRecords = FourDm<i8, HalfSlice, m![HalfKib # 64, Kib]>;
type HalfWeights = FourDm<f8e4m3, HalfSlice, m![Projections, CodeRuns, RunCodes]>;
type HalfRows = FourDm<
    f8e4m3,
    m![
        { Four } % 2,
        WideFeatures / 32 % 2,
        ExpertSlices / 4,
        { FourRows } / 8 % 4
    ],
    m![{ FourRows } % 8, { FourTiles }, ExpertSlices % 4, Inputs],
>;
type HalfSums = FourDm<f32, HalfSum, m![{ FourTiles }, Gates, { FourRows } % 8, WideFeatures % 32]>;
type HalfMids = FourDm<f8e4m3, HalfSum, m![{ FourTiles }, { FourRows } % 8, WideFeatures % 32]>;
type HalfOuts = FourDm<f8e4m3, WideSum, m![{ FourRows } / 64, { FourRows } % 8, Outs % 256]>;
type HalfScales<E> = VrfTensor<f32, Chips, FourCluster, HalfSum, E>;

/// The packets of a record that hold its bounds and tensor scales.
const UPPER_PACKET: usize = 3 * 512 + 193;
const OUTPUT_PACKET: usize = UPPER_PACKET + 1;
const GATE_PACKET: usize = UPPER_PACKET + 2;
const LOWER_PACKET: usize = UPPER_PACKET + 3;
/// The down codes hold an eighth of their value, and the record's scale is 4096 times its own.
const DOWN_SCALE: f32 = 8.0 / 4096.0;

type OwnRows<P> = Symbol<Rows<{ FLASH }, P>>;
type WideCluster = m![BlockWide / 128];
type WideCombine = m![BlockWide % 128 / 4, Hid / 512];
type WideDm<D, E> = DmTensor<D, Chips, WideCluster, WideCombine, E>;
type WideVrf<E> = VrfTensor<f32, Chips, WideCluster, WideCombine, E>;
/// The outputs of a block's experts, and the weight of each.
type SlotBlock = WideDm<f8e4m3, m![BlockWide % 4, Picks, Hid % 512]>;
type SlotWeights = WideDm<f32, m![BlockWide % 4, RouteLanes]>;
/// What a slice holds of the sum of a block.
type BlockSum<D> = WideDm<D, m![BlockWide % 4, Hid % 512]>;
/// The parts of a slice's rows that share a scale, and their scales beside each other.
type Scaled256 = m![BlockWide % 4, Hid % 512 / 256];
type WideScales = WideDm<f32, m![Hid % 512 / 256, BlockWide % 4]>;
/// Every scale of eight rows on one slice, to be stored in one run.
type ScaleRuns = DmTensor<
    f32,
    Chips,
    WideCluster,
    m![BlockWide % 128 / 8, 1 # 16],
    m![Hid / 256, BlockWide % 8],
>;
type ByScale = Packets<
    m![{ Scaled256 }, ScaleBlock / 8],
    m![ScaleBlock % 8],
    m![ScaleBlock % 8],
    m![{ Scaled256 }, ScaleBlock / 16],
    m![ScaleBlock % 16],
>;
/// The features and the scales of a block. A scale's rows lie eight in a run, since a DMA writes
/// eight bytes at least.
type BlockCodes = m![BlockWide, Hid];
type BlockScale = m![BlockWide / 8, Hid / 256, BlockWide % 8];
type Side = Symbol<Sides>;
/// The blocks of `R` rows that each of `Of` has of each of `Each`.
type SideBlocks<Of, Each, R, E> = m![{ Of }, { Each }, { R } / 256, { E }];

/// The sums of the four chips of a switch for a block: FP8, or INT8 codes and their scales.
type EightParts = WideDm<f8e4m3, m![{ Peer4 }, BlockWide % 4, Hid % 512]>;
type FourParts = (
    WideDm<i8, m![{ Peer4 }, BlockWide % 4, Hid % 512]>,
    WideDm<f32, m![{ Peer4 }, Hid % 512 / 256, BlockWide % 4]>,
);

/// Keeps the scale of a block of zeros from zero.
const SCALE_FLOOR: f32 = 4.768_371_6e-7;

/// The rows of a [`Part`], the same eight at once, and the scales of eight.
type PartRows<P> = Symbol<RowsInPart<P>>;
type PartEights<P> = Symbol<EightsInPart<P>>;
type EightScales = m![Hid / 256, Lanes];

/// What a chip sends to a chip of each `Peer` of the rows of a [`Part`], or has from it.
type PartRow<Peer, P> = m![{ Peer }, { PartRows<P> }, { Symbol<Hid> }];
/// The scales of the same rows, one for 256 features.
type PartScale<Peer, P> = m![{ Peer }, { PartEights<P> }, { EightScales }];

/// Sums that a chip holds for a chip of each switch, or has from one of each: INT8 codes, and a
/// scale for 256 features of a row.
struct Sums<P: Phase<{ FLASH }>> {
    codes: HbmTensor<i8, Chips, m![RowHalves, { PartRow<Side, P> }]>,
    scales: HbmTensor<f32, Chips, m![RowHalves, { PartScale<Side, P> }]>,
}

impl<P: Phase<{ FLASH }>> Sums<P> {
    fn new() -> Self {
        Self {
            codes: alloc(),
            scales: alloc(),
        }
    }

    fn part(&self, part: Part) -> PartSums<P> {
        (part_of(&self.codes, part), part_of(&self.scales, part))
    }
}

/// [`Sums`] of the rows of a [`Part`].
type PartSums<P> = (
    HbmTensor<i8, Chips, PartRow<Side, P>>,
    HbmTensor<f32, Chips, PartScale<Side, P>>,
);

/// The sums of both switches for a wave, their scales on both slices of 256 features, and what the
/// shared experts made of it.
type SumCodes = WaveDm<i8, m![{ Side }, WaveRows % 8, Hid % 128]>;
type SumScales = DmTensor<
    f32,
    Chips,
    WaveCluster,
    m![WaveRows % 64 / 8, Hid / 256, 2],
    m![{ Side }, WaveRows % 8],
>;
type SumParts = (SumCodes, SumScales, FeatureTile<bf16>);

/// Block `at` of the rows of `side`.
macro_rules! side_block {
    ($view:expr, [$side:ty; $count:literal, $each:ty, $rows:ty, $e:ty], ($($pad:tt)+), $peer:expr, $at:expr) => {
        view::tile::<m![{ $rows } / 256], 1, m![
                { $side } = 1 $($pad)+ $count,
                { $each },
                { $rows } / 256 = 1 $($pad)+ ({ $rows } / 256),
                { $e }
            ], _>(view::tile::<$side, 1, m![
                { $side } = 1 $($pad)+ $count,
                { $each },
                { $rows } / 256,
                { $e }
            ], _>($view, $peer), $at)
    };
}

type Wid = StreamWidth<{ FLASH }>;
type JoinedDm<D, E> = DmTensor<D, Chips, WaveCluster, m![Wid / 64], E>;
/// The streams of a wave joined into one axis, 64 features a slice.
type JoinedTile = JoinedDm<bf16, m![WaveRows % 64, Wid % 64]>;
/// A value for each row and stream of a wave, in every slice.
type GateDm<E> = DmTensor<f32, Chips, WaveCluster, m![256], E>;
type GateRegister = VrfTensor<f32, Chips, WaveCluster, m![256], m![Str # 8]>;
type JoinedRegister<E> = VrfTensor<f32, Chips, WaveCluster, m![Wid / 64], E>;

/// What weighs the final streams of a row.
struct HeadGate {
    weight: JoinedRegister<m![Str, Wid % 64]>,
    scale: GateRegister,
    base: GateRegister,
}

impl HeadGate {
    fn load(device: &mut Device, head: &Head<{ FLASH }, Dram>) -> Self {
        type OneRow = Packets<m![1], m![Str # 8]>;
        let weight = contramap::<JoinedDm<f32, m![Str, Wid % 64]>, { Transport::Tdma }, (), _>(
            device,
            &head.hc_fn,
        );
        let weight = contramap::<
            JoinedRegister<m![Str, Wid % 64]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![Str, Wid % 64 / 8], m![Wid % 8]>,
            _,
        >(device, weight.view());
        let scale =
            contramap::<GateDm<m![Str]>, { Transport::Tdma }, (), _>(device, &head.hc_scale);
        let base = contramap::<GateDm<m![Str]>, { Transport::Tdma }, (), _>(device, &head.hc_base);
        Self {
            weight,
            scale: contramap::<GateRegister, { Transport::Direct(Tu::Sub) }, OneRow, _>(
                device,
                scale.view(),
            ),
            base: contramap::<GateRegister, { Transport::Direct(Tu::Sub) }, OneRow, _>(
                device,
                base.view(),
            ),
        }
    }
}

phase_axes! { P;
    /// Rows of a switch scored in one pass over the vocabulary, and those of a cluster.
    PassRows = if HalfHeadRows::<{ FLASH }, P>::SIZE > 1024 {
        1024
    } else {
        HalfHeadRows::<{ FLASH }, P>::SIZE
    };
    PassPart = PassRows::<P>::SIZE / 2;
    /// Rows of a chip that draw together, and those of a cluster.
    DrawRows = if HeadRows::<{ FLASH }, P>::SIZE > 256 {
        256
    } else {
        HeadRows::<{ FLASH }, P>::SIZE
    };
    DrawPart = DrawRows::<P>::SIZE / 2;
    /// Groups of eight of a chip's rows, for which candidates move together.
    OfferRows = HeadRows::<{ FLASH }, P>::SIZE / Lanes::SIZE;
    /// Rows of a switch that a cluster merges.
    MergePart = HalfHeadRows::<{ FLASH }, P>::SIZE / 2;
}

type GroupCluster = m![OGrp % 2];
type GroupSlice = m![OGrp / 2, OLow / 512, GWidth / 128];
type GroupCodes = DmTensor<
    f8e4m3,
    Chips,
    GroupCluster,
    GroupSlice,
    m![OLow % 512 / 128, OLow % 128, GWidth % 128],
>;
type GroupScales = DmTensor<f32, Chips, GroupCluster, GroupSlice, m![OLow % 512 / 128, 1 # 8]>;
/// The weight of `wo_a`: its codes and their scales.
type GroupWeight = (GroupCodes, GroupScales);

type OutCluster = m![Hid / 2048];
type OutSlice = m![Hid % 2048 / 512, OOut / 128];
type OutCodes = DmTensor<f8e4m3, Chips, OutCluster, OutSlice, m![Hid % 512, OOut % 128]>;
type OutScales = DmTensor<f32, Chips, OutCluster, OutSlice, m![Hid % 512 / 128, 1 # 8]>;
/// The weight of `wo_b`: its codes and their scales.
type OutWeight = (OutCodes, OutScales);

type SwitchRows<P> = Symbol<HalfHeadRows<{ FLASH }, P>>;
type PassRow<P> = Symbol<PassRows<P>>;
type PassCluster<P> = m![{ PassRow<P> } / ({ Symbol<PassPart<P>> })];
type InPart<P> = m![{ PassRow<P> } % ({ Symbol<PassPart<P>> })];
type PassLane<P> = m![{ PassRow<P> } % 8];
/// The slices that hold a tile of the vocabulary, then those that its scores land in.
type TokenSlice = m![TokenBlocks, Hid / 64];
type LogitSlice<P> = m![TokenBlocks, { InPart<P> } / 8 # 64];
type LogitDm<P, D, E> = DmTensor<D, Chips, PassCluster<P>, LogitSlice<P>, E>;
type LogitVrf<P, E> = VrfTensor<f32, Chips, PassCluster<P>, LogitSlice<P>, E>;
type TokenTile<P> = DmTensor<f8e4m3, Chips, PassCluster<P>, TokenSlice, m![BlockTokens, Hid % 64]>;
type PassRegister<P> = TrfTensor<
    f8e4m3,
    Chips,
    PassCluster<P>,
    TokenSlice,
    PassLane<P>,
    m![{ InPart<P> } / 8, Hid % 64],
>;
/// The rows of a pass, in the slices of every block.
type PassTile<P> = DmTensor<f8e4m3, Chips, PassCluster<P>, TokenSlice, m![{ InPart<P> }, Hid % 64]>;
type TokenScores<P> = LogitDm<P, f32, m![BlockTokens, { PassLane<P> }]>;
/// [`LogitSlice`] after its four blocks are joined.
type MergedSlice<P> = m![1 # 4, { InPart<P> } / 8 # 64];
/// The best score of each tile, and its rank.
type TileBest<P> = [LogitDm<P, f32, m![HeadTiles, { PassLane<P> }]>; 2];

/// The last token of the padded vocabulary, from which ranks count down.
const LAST_TOKEN: i32 = <Vocabulary<{ FLASH }> as AxisName>::SIZE as i32 - 1;
/// The tile of a chip's vocabulary that ends in padding.
const LAST_TILE: usize = HeadTiles::SIZE - 1;
/// The bits of an I32 before its point. FP32 holds every rank exactly.
const INTEGER_BITS: u32 = 31;

/// Zero where `$x` is `$top`, else below every rank.
macro_rules! below_top {
    ($x:expr, $top:expr) => {
        $x.bits()
            .xor($top)
            .stash()
            .shr(1)
            .or(Stash)
            .and(i32::MAX)
            .rsub(0)
            .shr1(31)
            .mul(const { -2 * (LAST_TOKEN + 1) })
            .from_fixed(INTEGER_BITS)
    };
}

/// What names the tokens of a tile, counted down so that a maximum keeps the first of equal ones.
struct Ranks<P: Phase<{ FLASH }>> {
    /// Those of a block's first quarter, how far each quarter is past it, and each tile.
    tokens: LogitVrf<P, m![FourthTokens, { PassLane<P> }]>,
    fourths: LogitVrf<P, m![Fourths, { PassLane<P> }]>,
    tiles: LogitVrf<P, m![HeadTiles, { PassLane<P> }]>,
}

impl<P: Phase<{ FLASH }>> Ranks<P> {
    fn load(device: &mut Device, head: &Head<{ FLASH }, Dram>) -> Self {
        // SAFETY: a tile is its blocks one after another.
        let ranks = contramap::<LogitDm<P, i32, m![BlockTokens, Lanes]>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<HbmTensorView<_, Chips, m![TokenBlocks, BlockTokens, Lanes]>, _>(
                head.reversed.view(),
            ),
        );
        let ranks = map(
            device,
            Map::<LogitDm<P, f32, m![BlockTokens, Lanes]>, Packets<m![BlockTokens], m![Lanes]>>::words(
                |x| x.from_fixed(INTEGER_BITS),
            ),
            ranks.view(),
        );
        // SAFETY: a rank repeats over the lanes, and the quarters of a block follow one another.
        let ranks: LogitDm<P, f32, m![Fourths, FourthTokens, { PassLane<P> }]> =
            view::relabel(ranks);
        let first =
            view::tile::<m![Fourths], 1, m![Fourths = 1 # 4, FourthTokens, { PassLane<P> }], _>(
                ranks.view(),
                0,
            );
        let tokens = contramap::<
            LogitVrf<P, m![FourthTokens, { PassLane<P> }]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![FourthTokens], PassLane<P>>,
            _,
        >(device, first.clone());
        let origin = contramap::<
            LogitVrf<P, PassLane<P>>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![1], PassLane<P>>,
            _,
        >(
            device,
            view::tile::<
                m![FourthTokens],
                1,
                m![
                    Fourths = 1 # 4,
                    FourthTokens = 1 # 128,
                    { PassLane<P> }
                ],
                _,
            >(first.clone(), 0),
        );
        let fourths =
            map(
                device,
                Map::<
                    LogitDm<P, f32, m![Fourths, { PassLane<P> }]>,
                    Packets<m![Fourths], PassLane<P>>,
                >::on(|x| x.fp(|x| x.sub(&origin))),
                view::tile::<
                    m![FourthTokens],
                    1,
                    m![Fourths, FourthTokens = 1 # 128, { PassLane<P> }],
                    _,
                >(ranks.view(), 0),
            );
        // Token `n` is `n` below the first, and tile `n` that many tiles.
        let tiles = map(
            device,
            Map::<
                LogitDm<P, f32, m![FourthTokens = 16, { PassLane<P> }]>,
                Packets<m![FourthTokens = 16], PassLane<P>>,
            >::on(|x| x.fp(|x| x.sub(&origin).mul(const { HeadTile::SIZE as f32 }))),
            view::tile::<
                m![FourthTokens],
                16,
                m![
                    Fourths = 1 # 4,
                    FourthTokens = 16 # 128,
                    { PassLane<P> }
                ],
                _,
            >(first, 0),
        );
        let tiles: LogitDm<P, f32, m![HeadTiles, { PassLane<P> }]> = view::relabel(tiles);
        Self {
            tokens,
            fourths: contramap::<
                LogitVrf<P, m![Fourths, { PassLane<P> }]>,
                { Transport::Direct(Tu::Sub) },
                Packets<m![Fourths], PassLane<P>>,
                _,
            >(device, fourths.view()),
            tiles: contramap::<
                LogitVrf<P, m![HeadTiles, { PassLane<P> }]>,
                { Transport::Direct(Tu::Sub) },
                Packets<m![HeadTiles], PassLane<P>>,
                _,
            >(device, tiles.view()),
        }
    }
}

/// What scoring a tile reads besides its weight and the rows.
// APPROX: the head is FP8 at one scale for its whole weight, where the reference multiplies BF16
// weights in FP32.
struct Scorer<P: Phase<{ FLASH }>> {
    scale: LogitVrf<P, m![1 # 8]>,
    mask: TokenScores<P>,
}

impl<P: Phase<{ FLASH }>> Scorer<P> {
    fn load(device: &mut Device, head: &Head<{ FLASH }, Dram>) -> Self {
        let scale = contramap::<LogitDm<P, f32, m![1 # 8]>, { Transport::Tdma }, (), _>(
            device,
            &head.scale,
        );
        let scale = contramap::<
            LogitVrf<P, m![1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![1], m![1 # 8]>,
            _,
        >(device, scale.view());
        // SAFETY: a tile is its blocks one after another.
        let mask = contramap::<LogitDm<P, f32, m![BlockTokens, Lanes]>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<HbmTensorView<_, Chips, m![TokenBlocks, BlockTokens, Lanes]>, _>(
                head.mask.view(),
            ),
        );
        let mask: TokenScores<P> = view::relabel(mask);
        Self { scale, mask }
    }

    /// The scores of the tile `weight`.
    fn score(
        &self,
        device: &mut Device,
        weight: &TokenTile<P>,
        rows: &PassRegister<P>,
    ) -> TokenScores<P> {
        Self::score_tokens(device, weight, rows, &self.scale)
    }

    /// [`score`](Self::score) of the last tile, whose padding it masks.
    fn score_last(
        &self,
        device: &mut Device,
        weight: &TokenTile<P>,
        rows: &PassRegister<P>,
    ) -> TokenScores<P> {
        let scores = self.score(device, weight, rows);
        zip_with(
            device,
            ZipWith::<TokenScores<P>, Interleave<m![BlockTokens]>>::eights(|x| {
                x.fp(|x| x.zip_add())
            }),
            (scores.view(), self.mask.view()),
        )
    }
}

type Every = Depth<{ FLASH.layers }>;
type FineDepth = Depth<{ FLASH.fine_layers() }>;

type QOut = QueryWidth<{ FLASH }>;
type OGrp = OGroups<{ FLASH }>;
type GWidth = GroupWidth<{ FLASH }>;
type OLow = OLora<{ FLASH }>;
type OOut = OutputWidth<{ FLASH }>;
type Mid = Inter<{ FLASH }>;
type IdxOut = IndexWidth<{ FLASH }>;
type Seq = Sequency<{ FLASH }>;
type Top = IndexTop<{ FLASH }>;
type Entries = EntryPair<{ FLASH }>;
type Keys = KeyPair<{ FLASH }>;
type SrcW = SourceWidth<{ FLASH }>;

axes![
    SingleBlock = 1,
    NearBlocks = 2, // the window, then the first block of coarse entries
    FineBlocks = 5,
    WaveMaskCap = 134_217_728, // values of the bits of the waves
    SourceParts = 5,           // runs of 128 features: four of an entry, then one of its key
    SourceChunk = 128,
    NibblePair = 2,
    KeyBytes = 64,
    PackWaves = 4,
    PageTokens = 32,
    Pair512 = 1024
];

const ATTN_SCALE: f32 = 0.044_194_174;
// APPROX: cached rows are FP8 at a fixed scale of 8, or 16 where a layer needs it; the reference
// scales each 64 features and leaves the last 64 unquantized.
const KV_SCALE: f32 = 8.0;
const SCORE_SCALE: f32 = ATTN_SCALE / (ACT_SCALE * KV_SCALE);
// APPROX: attention outputs enter `wo_a` as FP8, where the reference keeps BF16.
const OUT_SCALE: f32 = ACT_SCALE / KV_SCALE;
// APPROX: attention weights are FP8, which the reference does not quantize.
const SHARE_SCALE: f32 = 256.0;
const INDEX_WEIGHT_SCALE: f32 = 0.011_048_543;
// APPROX: index keys are FP4 at one fixed scale, where the reference scales each 32 features.
const KEY_CLIP: f32 = 6.0;
const BF16_MAX: f32 = f32::from_bits(0x7f7f_0000);
/// The score of an entry that takes no share.
const LOWEST_SCORE: f32 = -1e30;

/// Outputs of a BF16 panel projection held by each slice.
#[derive(Clone, Debug)]
struct PanelOut<O>(PhantomData<O>);

impl<O: AxisName> AxisName for PanelOut<O> {
    const NAME: Ident = Ident::new("PanelOut");
    const SIZE: usize = if O::SIZE <= 128 { O::SIZE } else { O::SIZE / 2 };
}

type PanelSlice<O> = m![O / ({ Symbol<PanelOut<O>> }) # 2, Hid / 32];
/// The slices that take a sum over the 128 input panels: as few as store 256 bytes of a row each.
type PanelSum<O> = m![
    O / ({ Symbol<PanelOut<O>> }) # 2,
    1 # (1024 / ({ Symbol<PanelOut<O>> })),
    O % ({ Symbol<PanelOut<O>> }) / 64,
    WaveRows % 64 / 8
];
type PanelWeight<O> =
    DmTensor<bf16, Chips, WaveCluster, PanelSlice<O>, m![O % ({ Symbol<PanelOut<O>> }), Hid % 32]>;
/// The slices of [`PanelSlice`] as rows land on them, in runs of 512 bytes.
type PanelLand<O> = m![O / ({ Symbol<PanelOut<O>> }) # 2, Hid / 256, WaveRows % 64 / 8];
type PanelRows = m![WaveRows % 8, Hid % 256];
type PanelAct<O> = DmTensor<bf16, Chips, WaveCluster, PanelLand<O>, PanelRows>;
type PanelTrf<O> = TrfTensor<
    bf16,
    Chips,
    WaveCluster,
    PanelSlice<O>,
    m![WaveRows % 8],
    m![WaveRows % 64 / 8, Hid % 32],
>;
type PanelOutDm<O> = DmTensor<f32, Chips, WaveCluster, PanelSum<O>, m![WaveRows % 8, O % 64]>;

/// Two spans, one on each cluster, whose tokens and features the slices split.
type SpanSlice = m![Dim / 64, BlockEntries / 4];
type SpanSum = m![Dim / 64, 32];
type SpanDm<S, E> = DmTensor<f32, Chips, PairCluster, S, E>;
type SpanRegister<S, E> = VrfTensor<f32, Chips, PairCluster, S, E>;
type SpanTile = SpanDm<SpanSlice, m![BlockEntries % 4, Dim % 64]>;
type SpanTotal = SpanDm<SpanSum, m![Dim % 64]>;
type SpanPackets = Packets<m![Dim % 64 / 8], m![Dim % 8]>;
type EachToken = Packets<m![BlockEntries % 4, Dim % 64 / 8], m![Dim % 8]>;

/// The gates or the values of the terms of an entry, over the 128 features that a slice holds.
type TermTile<S> = DmTensor<f32, Chips, WaveCluster, S, m![PoolTerms, SourceChunk]>;
/// A row on every fourth slice, with all features of an index key.
type KeySlice = m![WaveRows % 64, 1 # 4];
type KeyDm<D, E> = DmTensor<D, Chips, WaveCluster, KeySlice, E>;
type ChunkPackets = Packets<m![SourceChunk / 8], m![SourceChunk % 8]>;

/// The fine pool's weights and tables in `layer` of its stack.
type FineWeights = FinePool<{ FLASH }, { Quantization::FP8_BLOCK }, (FineDepth, Dram)>;
type SourceTable<P> =
    HbmTensor<f32, Chips, m![FineDepth, { Symbol<PairSources<{ FLASH }, P>> }, Halves, Lane, SrcW]>;

/// A row's part of the entry it lies in, and of the next, on a slice each.
type SourceSlice = m![WaveRows % 64, Halves, 1 # 2];
type SourceDm<E> = DmTensor<f32, Chips, WaveCluster, SourceSlice, E>;
type SourceRecord = SourceDm<m![Lane, SourceParts, SourceChunk]>;
/// The gates and values of rows: of their entries, then of the entries' keys.
type SourceRows = ([SourceDm<m![Dim]>; 2], [SourceDm<m![Idx]>; 2]);

/// The part of a record that one side has of an entry, or of its key.
macro_rules! record_part {
    ($record:expr, $side:expr, Dim, ($($pad:tt)+)) => {
        record_part!(@ $record, $side, Dim, 4, 0, ($($pad)+))
    };
    ($record:expr, $side:expr, Idx, ($($pad:tt)+)) => {
        record_part!(@ $record, $side, Idx, 1, 4, ($($pad)+))
    };
    (@ $record:expr, $side:expr, $width:ident, $parts:literal, $first:literal, ($($pad:tt)+)) => {
        // SAFETY: a record is the features of an entry, then those of its key.
        unsafe { view::tile::<m![SourceParts], $parts, m![
                Lane = 1 $($pad)+ 2,
                SourceParts = $parts $($pad)+ 5,
                SourceChunk
            ], _>(view::tile::<m![Lane], 1, m![Lane = 1 $($pad)+ 2, SourceParts, SourceChunk], _>($record, $side), $first).reshape::<Chips, WaveCluster, SourceSlice, m![Lane = 1 $($pad)+ 2, $width $($pad)+ SrcW]>() }
    };
}

/// Rows of the Hadamard matrix by the coordinate of a stored byte that each makes, eight at once.
type MixRegister<C, S> = TrfTensor<bf16, Chips, C, S, m![Seq / 2 % 8], m![Seq % 2, Seq / 16, Idx]>;
/// Index vectors `L` spread over the rows of the Hadamard matrix.
type MixOrder<L> = Nest<
    Packets<m![{ L }, Idx / 16], m![Idx % 16]>,
    Packets<m![{ L }, Idx / 32, Seq % 2, Seq / 16], m![Idx % 32]>,
    Packets<m![{ L }, Seq % 2, Seq / 16], m![1]>,
    Packets<m![{ L }, Seq % 2, Seq / 16], m![Seq / 2 % 8]>,
>;

type KeyTurn = VrfTensor<f32, Chips, WaveCluster, KeySlice, m![1, Outputs, Planes]>;

/// Four waves of rows, a row on a slice each, which chooses among all pages that the row scores.
type PickSlice = m![WaveRows % 64, PackWaves];
type PickDm<D, E> = DmTensor<D, Chips, WaveCluster, PickSlice, E>;
type PickRegister<E> = VrfTensor<i32, Chips, WaveCluster, PickSlice, E>;
type Chosen = PickDm<i32, m![Top]>;
/// The entries of a chunk: those of each page, for each quarter of the row's pages.
type ChunkEntries = m![Quads, KeyPages, PageTokens];
/// The entries that a row chooses among, `N` blocks of [`Top`].
type RivalDm<const N: usize> = PickDm<i32, m![{ Symbol<RivalBlocks<N>> }, Top]>;
type EachEntry = Packets<m![Quads, KeyPages, PageTokens / 8], m![PageTokens % 8]>;
type EachTop = Packets<m![Top / 8], m![Top % 8]>;
type EachRival<const N: usize> =
    Packets<m![{ Symbol<RivalEntries<N>> } / 8], m![{ Symbol<RivalEntries<N>> } % 8]>;
type OneWord = Packets<m![1], m![1 # 8]>;

/// Blocks of a chunk, and of the best entries so far with those of the next chunk.
const CHUNK_BLOCKS: usize = ChunkEntries::SIZE / Top::SIZE;
const NEXT_BLOCKS: usize = 1 + CHUNK_BLOCKS;

/// What a pack scored of a chunk, and the pages behind it.
type ScoredChunk = (
    PickDm<bf16, m![{ ChunkEntries }]>,
    PickDm<i32, m![Quads, KeyPages]>,
);

/// `N` blocks of [`Top`] entries, then the same entries on one axis.
#[derive(Clone, Copy, Debug)]
struct RivalBlocks<const N: usize>;

impl<const N: usize> AxisName for RivalBlocks<N> {
    const NAME: Ident = Ident::new("RivalBlocks");
    const SIZE: usize = N;
}

#[derive(Clone, Copy, Debug)]
struct RivalEntries<const N: usize>;

impl<const N: usize> AxisName for RivalEntries<N> {
    const NAME: Ident = Ident::new("RivalEntries");
    const SIZE: usize = N * Top::SIZE;
}

/// As many places as [`RivalEntries`], for those that tie.
#[derive(Clone, Copy, Debug)]
struct Ties<const N: usize>;

impl<const N: usize> AxisName for Ties<N> {
    const NAME: Ident = Ident::new("Ties");
    const SIZE: usize = N * Top::SIZE;
}

/// The scores of a pack's rows for the keys of every chunk.
type ChunkScores = HbmTensor<bf16, Chips, m![IndexChunks, PackWaves, WaveRows, Quads, PageEntries]>;

/// Chunks whose pages lie in a table of their own.
const NEAR_CHUNKS: usize = 2;

/// Which waves share a pool, and which read past the first chunk of keys and the second.
#[derive(Clone, Copy)]
struct WaveBits(usize);

impl WaveBits {
    /// Bits of one kind, a wave each.
    const WAVES: usize = 8;

    fn of<P: Phase<{ FLASH }>>(plan: &Plan<{ FLASH }, P>) -> Self {
        Self(plan.counts.waves.extent::<m![WaveMaskCap]>())
    }

    /// Bit `at` of the byte `kind`.
    fn has(self, kind: usize, at: usize) -> bool {
        let byte = match kind {
            0 => self.0,
            1 => self.0 / (1 << Self::WAVES),
            _ => self.0 / (1 << (2 * Self::WAVES)),
        };
        let bit = match at {
            0 => byte,
            1 => byte / 2,
            2 => byte / 4,
            3 => byte / 8,
            4 => byte / 16,
            5 => byte / 32,
            6 => byte / 64,
            _ => byte / 128,
        };
        bit % 2 != 0
    }

    fn shares(self, wave: usize) -> bool {
        self.has(0, wave)
    }

    /// The chunks of index keys, of the `most` that a wave reads, that wave `at` does.
    fn chunks(self, at: usize, most: usize) -> usize {
        if self.has(2, at) {
            most
        } else if self.has(1, at) {
            most.min(NEAR_CHUNKS)
        } else {
            1
        }
    }

    /// As [`chunks`](Self::chunks), of the waves of pack `at`, which choose together.
    fn chunks_of(self, at: usize, most: usize) -> usize {
        let far = self.0 / (1 << (2 * Self::WAVES));
        let far = if at == 0 {
            far
        } else {
            far / const { 1 << PackWaves::SIZE }
        };
        let far = far % const { 1 << PackWaves::SIZE } != 0;
        if far { most } else { most.min(NEAR_CHUNKS) }
    }
}

/// How many blocks of coarse entries each wave attends past the first.
#[derive(Clone, Copy)]
struct Reach(usize);

impl Reach {
    fn of<P: Phase<{ FLASH }>>(plan: &Plan<{ FLASH }, P>) -> Self {
        Self(plan.counts.coarse_blocks.extent::<m![WaveMaskCap]>())
    }

    /// The blocks of wave `at`, three bits of the count.
    fn past_first(self, at: usize) -> usize {
        let from = match at {
            0 => self.0,
            1 => self.0 / 0o10,
            2 => self.0 / 0o100,
            3 => self.0 / 0o1000,
            4 => self.0 / 0o1_0000,
            5 => self.0 / 0o10_0000,
            6 => self.0 / 0o100_0000,
            _ => self.0 / 0o1000_0000,
        };
        from % const { CoarseBlocks::SIZE }
    }
}

/// What choosing the entries of a pack reads beside their scores.
struct Picker {
    /// The number of each entry in its page, and its bytes past the page's first.
    ranks: PickRegister<m![KeyPages, PageTokens]>,
    strides: PickRegister<m![KeyPages, PageTokens]>,
    steps: PickDm<i32, m![Bisections, 1 # 8]>,
    reversed: Chosen,
    blank: PickRegister<m![Top]>,
}

impl Picker {
    fn load(device: &mut Device, tables: &Selection<{ FLASH }, Dram>) -> Self {
        type EachRank = Packets<m![KeyPages, PageTokens / 8], m![PageTokens % 8]>;
        type Ranks = PickDm<i32, m![KeyPages, PageTokens]>;
        let (ranks, steps) = (
            view::relabel::<
                HbmTensorView<_, Chips, m![WaveRows, PackWaves, KeyPages, PageTokens]>,
                _,
            >(tables.ranks.view()),
            view::relabel::<HbmTensorView<_, Chips, m![WaveRows, PackWaves, Bisections, 1 # 8]>, _>(
                tables.bisection.view(),
            ),
        );
        let ranks = contramap::<Ranks, { Transport::Tdma }, (), _>(device, ranks);
        let strides = map(
            device,
            Map::<Ranks>::words(|x| x.shl(const { Dim::SIZE.ilog2() as i32 })),
            ranks.view(),
        );
        let mut hold = |rows: &Ranks| {
            contramap::<
                PickRegister<m![KeyPages, PageTokens]>,
                { Transport::Direct(Tu::Sub) },
                EachRank,
                _,
            >(device, rows.view())
        };
        let (ranks, strides) = (hold(&ranks), hold(&strides));
        let steps = contramap::<PickDm<i32, m![Bisections, 1 # 8]>, { Transport::Tdma }, (), _>(
            device, steps,
        );
        let reversed = contramap::<Chosen, { Transport::Tdma }, (), _>(device, &tables.reversed);
        let blank = contramap::<Chosen, { Transport::Tdma }, (), _>(device, &tables.blank);
        let blank = hold_top(device, blank.view());
        Self {
            ranks,
            strides,
            steps,
            reversed,
            blank,
        }
    }

    /// Writes a key and the byte offset of each entry of a chunk from block `first` on. A key is the
    /// score's bits in an order that integers have, and zero past the entries of a page.
    fn encode<const N: usize>(
        &self,
        device: &mut Device,
        (scores, pages): &ScoredChunk,
        (keys, offsets): (&mut RivalDm<N>, &mut RivalDm<N>),
        first: usize,
    ) {
        /// A page's offset and how many of its entries the row may choose share a word.
        const OFFSET: i32 = 0x7fff_f000;
        const LIVE: i32 = 0x3f;
        /// Spreads the high half of a word, a score's bits, over all but its sign.
        const KEY_BITS: i32 = 15;
        type EachPage = Packets<m![Quads], m![KeyPages], Turned<m![Quads, KeyPages], m![1 # 8]>>;
        /// The two blocks of a chunk.
        fn chunk_of<const N: usize>(
            table: &mut RivalDm<N>,
            first: usize,
        ) -> DmTensorViewMut<
            '_,
            i32,
            Chips,
            WaveCluster,
            PickSlice,
            m![{ ChunkEntries } #{!} ({ Symbol<RivalEntries<N>> })],
        > {
            // SAFETY: the entries of a chunk take two blocks in order.
            unsafe {
                view::tile::<
                    m![{ Symbol<RivalBlocks<N>> }],
                    2,
                    m![
                        { Symbol<RivalBlocks<N>> } = 2 #{!} ({ Symbol<RivalBlocks<N>> }),
                        Top
                    ],
                    _,
                >(table.view_mut(), first)
                .reshape()
            }
        }
        let mut field = |bits: i32| {
            let words = map(
                device,
                Map::<PickDm<i32, m![Quads, KeyPages, 1 # 8]>, EachPage>::words(|x| x.and(bits)),
                pages.view(),
            );
            contramap::<
                PickRegister<m![Quads, KeyPages, 1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                Packets<m![Quads, KeyPages], m![1 # 8]>,
                _,
            >(device, words.view())
        };
        let (base, live) = (field(OFFSET), field(LIVE));
        let mask = map(
            device,
            Map::<PickDm<i32, m![{ ChunkEntries }]>, EachEntry>::on(|x| {
                x.bits().and(0).or(&self.ranks).sub(&live).sar(31)
            }),
            scores.view(),
        );
        map(
            device,
            Map::<PickDm<i32, m![{ ChunkEntries }]>, EachEntry>::tagged(
                [Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False],
                |x| {
                    x.and(0)
                        .or(tag::reg(IF_FIRST, &base))
                        .plus(tag::imm(UNLESS_FIRST, 0).rf(IF_FIRST.into(), &self.strides))
                },
            ),
            (mask.view(), chunk_of(offsets, first)),
        );
        let mask = contramap::<
            PickRegister<m![{ ChunkEntries }]>,
            { Transport::Direct(Tu::Sub) },
            EachEntry,
            _,
        >(device, mask.view());
        map(
            device,
            Map::<PickDm<i32, m![{ ChunkEntries }]>, EachEntry>::tagged(
                [Cmp::Less(0.0f32), Cmp::False, Cmp::False, Cmp::False],
                |x| {
                    x.bits()
                        .xor(tag::imm(IF_FIRST, -0x1_0000))
                        .or(tag::imm(UNLESS_FIRST, i32::MIN))
                        .and(&mask)
                        .shr1(KEY_BITS)
                },
            ),
            (scores.view(), chunk_of(keys, first)),
        );
    }

    /// The highest key of which each row has fewer than [`Top`] rivals at or above it, plus one.
    fn threshold<const N: usize>(
        &self,
        device: &mut Device,
        keys: &RivalDm<N>,
    ) -> PickRegister<m![1 # 8]> {
        type Word = PickDm<i32, m![1 # 8]>;
        let hold = |device: &mut Device, word: DmTensorView<'_, i32, _, _, _, _>| {
            contramap::<PickRegister<m![1 # 8]>, { Transport::Direct(Tu::Sub) }, OneWord, _>(
                device, word,
            )
        };
        let mut bound =
            contramap::<Word, { Transport::Direct(Tu::Sub) }, (), _>(device, Fill::<{ 1 << 16 }>);
        for round in 0..Bisections::SIZE {
            let tried = hold(device, bound.view());
            let step =
                contramap::<PickRegister<m![1 # 8]>, { Transport::Direct(Tu::Sub) }, OneWord, _>(
                    device,
                    view::tile::<m![Bisections], 1, m![Bisections = 1 # 16, 1 # 8], _>(
                        self.steps.view(),
                        round,
                    ),
                );
            let below = reduce(
                device,
                Reduce::<{ ReduceOp::Sum }, Word, Along<RivalEntries<N>, EachRival<N>, m![1]>>::words(
                    |x| x.sub_sat(&tried).sar(31).fours(),
                    |x| x.pad(),
                ),
                rivals(keys),
            );
            map(
                device,
                Map::<Word, OneWord>::tagged(
                    // Keys below the threshold count down: past this, too few are left.
                    [
                        Cmp::Less(const { Top::SIZE as i32 - RivalEntries::<N>::SIZE as i32 }),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ],
                    |x| {
                        x.and(0)
                            .or(tag::reg(UNLESS_FIRST, &step))
                            .sub(tag::imm(UNLESS_FIRST, 0).rf(IF_FIRST.into(), &step))
                            .plus(&tried)
                    },
                ),
                (below.view(), bound.view_mut()),
            );
        }
        hold(device, bound.view())
    }

    /// `values` of the [`Top`] rivals of the highest keys, the first of those that tie for the last
    /// places, then zeros.
    fn keep<const N: usize>(
        &self,
        device: &mut Device,
        keys: &RivalDm<N>,
        values: &RivalDm<N>,
        bound: &PickRegister<m![1 # 8]>,
    ) -> Chosen {
        type Blocks<const N: usize> = Symbol<RivalBlocks<N>>;
        type Block<const N: usize> = m![{ Blocks<N> } = 1 # ({ Blocks<N> }), Top];
        type BlockMut<const N: usize> = m![{ Blocks<N> } = 1 #{!} ({ Blocks<N> }), Top];
        type Side = m![Lane = 1 #{!} 2, Top];
        type Front<Of, Kept> = Passing<Of, m![{ Kept } / 8], m![{ Kept } % 8]>;
        const POSITIVE: [Cmp<i32>; 4] = [Cmp::Greater(0), Cmp::False, Cmp::False, Cmp::False];
        const NEGATIVE: [Cmp<i32>; 4] = [Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False];
        // A rival above the bound keeps its value, one just below it takes a sign too.
        let mut marked = alloc::<RivalDm<N>>();
        for block in 0..N {
            let above = map(
                device,
                Map::<Chosen>::words(|x| x.sub_sat(bound)),
                view::tile::<Blocks<N>, 1, Block<N>, _>(keys.view(), block),
            );
            let held = hold_top(
                device,
                view::tile::<Blocks<N>, 1, Block<N>, _>(values.view(), block),
            );
            map(
                device,
                Map::<Chosen>::tagged(
                    [Cmp::Greater(-2), Cmp::Equal(-1), Cmp::False, Cmp::False],
                    |x| {
                        x.and(0)
                            .or(tag::reg(IF_FIRST, &held))
                            .add(tag::imm(IF_SECOND, i32::MIN))
                    },
                ),
                (
                    above.view(),
                    view::tile::<Blocks<N>, 1, BlockMut<N>, _>(marked.view_mut(), block),
                ),
            );
        }
        let mut kept = contramap::<PickDm<i32, m![Lane, Top]>, { Transport::Direct(Tu::Sub) }, (), _>(
            device, Fill::<0>,
        );
        flat_map::<Chosen, Front<EachRival<N>, m![Top]>, _>(
            device,
            (
                rivals(&marked),
                (POSITIVE, IF_FIRST),
                view::tile::<m![Lane], 1, Side, _>(kept.view_mut(), 0),
            ),
        );
        let ties = flat_map::<PickDm<i32, Symbol<Ties<N>>>, Front<EachRival<N>, Symbol<Ties<N>>>, _>(
            device,
            (
                rivals(&marked),
                (NEGATIVE, IF_FIRST, Pass::mapped(|x| x.and(i32::MAX))),
            ),
        );
        let count = reduce(
            device,
            Reduce::<{ ReduceOp::Sum }, PickDm<i32, m![1 # 8]>, Along<Top, EachTop, m![1]>>::words(
                |x| x.and(0).or(tag::imm(IF_FIRST, 1)).fours(),
                |x| x.pad(),
            )
            .tagged(POSITIVE),
            view::tile::<m![Lane], 1, m![Lane = 1 # 2, Top], _>(kept.view(), 0),
        );
        let count = contramap::<PickRegister<m![1 # 8]>, { Transport::Direct(Tu::Sub) }, OneWord, _>(
            device,
            count.view(),
        );
        let left = map(
            device,
            Map::<Chosen>::words(|x| x.sub_sat(&count)),
            self.reversed.view(),
        );
        // SAFETY: a row has no more places left than the first block of its ties.
        let ties = hold_top(
            device,
            view::tile::<Blocks<N>, 1, Block<N>, _>(
                view::relabel::<
                    DmTensorView<_, Chips, WaveCluster, PickSlice, m![{ Blocks<N> }, Top]>,
                    _,
                >(ties.view()),
                0,
            ),
        );
        map(
            device,
            Map::<Chosen>::tagged(NEGATIVE, |x| x.and(0).or(tag::reg(UNLESS_FIRST, &ties))),
            (
                left.view(),
                view::tile::<m![Lane], 1, Side, _>(kept.view_mut(), 1),
            ),
        );
        let mut packed =
            contramap::<Chosen, { Transport::Direct(Tu::Sub) }, (), _>(device, Fill::<0>);
        let kept = view::relabel::<DmTensorView<_, Chips, WaveCluster, PickSlice, m![Pair512]>, _>(
            kept.view(),
        );
        flat_map::<Chosen, Front<Packets<m![Pair512 / 8], m![Pair512 % 8]>, m![Top]>, _>(
            device,
            (kept, (EQUALS_ZERO, UNLESS_FIRST), packed.view_mut()),
        );
        packed
    }

    /// The entries of the first chunks, as many as `N` blocks hold, that `read` loads.
    fn gather<const N: usize>(
        &self,
        device: &mut Device,
        read: impl Fn(&mut Device, usize) -> ScoredChunk,
    ) -> (RivalDm<N>, RivalDm<N>) {
        let (mut keys, mut offsets) = (alloc::<RivalDm<N>>(), alloc::<RivalDm<N>>());
        #[unroll]
        for chunk in 0..N / CHUNK_BLOCKS {
            let scored = read(device, chunk);
            let into = (&mut keys, &mut offsets);
            self.encode(device, &scored, into, chunk * CHUNK_BLOCKS);
        }
        (keys, offsets)
    }

    /// The best entries so far, then those of a chunk.
    fn join(
        &self,
        device: &mut Device,
        best: &(Chosen, Chosen),
        scored: &ScoredChunk,
    ) -> (RivalDm<NEXT_BLOCKS>, RivalDm<NEXT_BLOCKS>) {
        type Blocks = Symbol<RivalBlocks<NEXT_BLOCKS>>;
        type First = m![{ Blocks } = 1 #{!} ({ Blocks }), Top];
        let mut keys = alloc::<RivalDm<NEXT_BLOCKS>>();
        let mut offsets = alloc::<RivalDm<NEXT_BLOCKS>>();
        contramap::<Chosen, { Transport::Direct(Tu::Sub) }, EachTop, _>(
            device,
            (
                best.0.view(),
                view::tile::<Blocks, 1, First, _>(keys.view_mut(), 0),
            ),
        );
        contramap::<Chosen, { Transport::Direct(Tu::Sub) }, EachTop, _>(
            device,
            (
                best.1.view(),
                view::tile::<Blocks, 1, First, _>(offsets.view_mut(), 0),
            ),
        );
        self.encode(device, scored, (&mut keys, &mut offsets), 1);
        (keys, offsets)
    }

    /// The byte offsets of the best of `rivals`.
    fn best<const N: usize>(
        &self,
        device: &mut Device,
        (keys, offsets): &(RivalDm<N>, RivalDm<N>),
    ) -> Chosen {
        let bound = self.threshold(device, keys);
        self.keep(device, keys, offsets, &bound)
    }

    /// As [`best`](Self::best), after their keys.
    fn best_keyed<const N: usize>(
        &self,
        device: &mut Device,
        (keys, offsets): &(RivalDm<N>, RivalDm<N>),
    ) -> (Chosen, Chosen) {
        let bound = self.threshold(device, keys);
        (
            self.keep(device, keys, keys, &bound),
            self.keep(device, keys, offsets, &bound),
        )
    }

    /// The byte offsets of the best entries of `chunks` chunks that `read` loads, for `store`.
    ///
    /// Up to four chunks take one search. Each later one takes another, with the best so far.
    fn choose(
        &self,
        device: &mut Device,
        chunks: usize,
        read: impl Fn(&mut Device, usize) -> ScoredChunk,
        mut store: impl FnMut(&mut Device, &Chosen),
    ) {
        /// Chunks that one search takes, and the blocks they fill.
        const AT_ONCE: usize = 4;
        const ALL: usize = AT_ONCE * CHUNK_BLOCKS;
        if chunks <= 2 {
            let rivals = self.gather::<{ 2 * CHUNK_BLOCKS }>(device, &read);
            let best = self.best(device, &rivals);
            store(device, &best);
        } else if chunks == 3 {
            let rivals = self.gather::<{ 3 * CHUNK_BLOCKS }>(device, &read);
            let best = self.best(device, &rivals);
            store(device, &best);
        } else if chunks == AT_ONCE {
            let rivals = self.gather::<ALL>(device, &read);
            let best = self.best(device, &rivals);
            store(device, &best);
        } else {
            let rivals = self.gather::<ALL>(device, &read);
            let mut best = self.best_keyed(device, &rivals);
            for later in 0..chunks - const { AT_ONCE + 1 } {
                let scored = read(device, AT_ONCE + later);
                let rivals = self.join(device, &best, &scored);
                best = self.best_keyed(device, &rivals);
            }
            let scored = read(device, chunks - 1);
            let rivals = self.join(device, &best, &scored);
            let best = self.best(device, &rivals);
            store(device, &best);
        }
    }
}

/// How a phase runs what it lays out its own way.
trait Phased: Phase<{ FLASH }> + Sized {
    /// Adds the launch's rows to the pool `fine`.
    fn pool_fine(
        device: &mut Device,
        model: &Model<Self>,
        launch: &mut Launch<'_, { FLASH }, Self>,
        fine: usize,
        waves: usize,
    );

    /// Keeps in the pool `fine` what no row of the launch reads.
    fn keep_fine(
        device: &mut Device,
        model: &Model<Self>,
        launch: &mut Launch<'_, { FLASH }, Self>,
        fine: usize,
    );

    /// Runs the experts of `layer` at `places`, sums their outputs for the first `rows` rows of each
    /// chip, and shares the sums within a switch.
    fn run_groups(
        device: &mut Device,
        model: &Model<Self>,
        launch: &mut Launch<'_, { FLASH }, Self>,
        layer: usize,
        rows: usize,
        places: &PlaceDm<Self>,
    );

    /// What the four chips of a switch made of a block of a part for the chip of a side.
    type Near;

    fn load_near(
        device: &mut Device,
        received: &Self::Partials<Peer8, Chips>,
        part: Part,
        at: (usize, usize),
    ) -> Self::Near;

    fn sum_near(device: &mut Device, parts: &Self::Near) -> BlockSum<bf16>;
}

impl Phased for Decode {
    /// The closing entries read every term from the kept sources.
    fn pool_fine(
        device: &mut Device,
        model: &Model<Self>,
        launch: &mut Launch<'_, { FLASH }, Self>,
        fine: usize,
        waves: usize,
    ) {
        type Own = Rows<{ FLASH }, Decode>;
        type Staged = FineRows<{ FLASH }, Decode>;
        type Sources = Symbol<PairSources<{ FLASH }, Decode>>;
        type Chunked = m![FineDepth = 1 # FineDepth, { Symbol<SourceChunks<Decode>> }, SourceChunk];
        let (weights, closes) = (&model.layers.fine, &launch.plan.fine_closes);
        let (state, pool) = (&mut *launch.state, &mut *launch.pool);
        project_fine(device, weights, fine, state, waves);
        let (entry, key) = (&state.pooling.entry, &state.pooling.key);
        let entries = [&entry.gates, &entry.values].map(halves_of::<Staged, Entries, Dim>);
        let keys = [&key.gates, &key.values].map(halves_of::<Staged, Keys, Idx>);
        keep_sources::<Decode>(
            device,
            weights,
            fine,
            closes,
            launch.plan.counts.rows.extent::<OwnRows<Decode>>(),
            |device, at| {
                let [gates, values] = &entries;
                let entries = [
                    contramap::<_, { Transport::Tdma }, (), _>(device, wave(gates, at)),
                    contramap::<_, { Transport::Tdma }, (), _>(device, wave(values, at)),
                ];
                let [gates, values] = &keys;
                let keys = [
                    contramap::<_, { Transport::Tdma }, (), _>(device, wave(gates, at)),
                    contramap::<_, { Transport::Tdma }, (), _>(device, wave(values, at)),
                ];
                (entries, keys)
            },
            &mut pool.sources,
        );
        let sources = || {
            view::relabel::<HbmTensorView<_, Chips, Chunked>, _>(view::tile::<
                m![FineDepth],
                1,
                m![
                    FineDepth = 1 # FineDepth,
                    { Sources },
                    Halves,
                    Lane,
                    SrcW
                ],
                _,
            >(
                pool.sources.view(), fine
            ))
        };
        type Term =
            Keyed<m![FineDepth = 1 # FineDepth, { Symbol<SourceChunks<Decode>> }], m![SourceChunk]>;
        let terms = &closes.terms;
        close_entries::<Decode>(
            device,
            weights,
            fine,
            closes,
            |device, at| {
                let mut load = |offsets| {
                    let at = wave_of::<Own, _, m![Dim / 128, PoolTerms]>(offsets, at);
                    flat_map::<TermTile<AttendSlice>, Term, _>(device, (sources(), at.view()))
                };
                (load(&terms.entry_gates), load(&terms.entry_values))
            },
            &mut pool.pairs,
        );
        close_keys::<Decode>(
            device,
            weights,
            fine,
            &model.selection.hadamard,
            closes,
            |device, at| {
                let mut load = |offsets| {
                    let at = wave_of::<Own, _, m![PoolTerms]>(offsets, at);
                    flat_map::<TermTile<KeySlice>, Term, _>(device, (sources(), at.view()))
                };
                (load(&terms.key_gates), load(&terms.key_values))
            },
            &mut pool.pair_keys,
        );
    }

    /// Nothing: a closing entry reads its own row's part from the pool.
    fn keep_fine(_: &mut Device, _: &Model<Self>, _: &mut Launch<'_, { FLASH }, Self>, _: usize) {}

    /// Each expert is split over the four chips of a switch.
    fn run_groups(
        device: &mut Device,
        model: &Model<Self>,
        launch: &mut Launch<'_, { FLASH }, Self>,
        layer: usize,
        rows: usize,
        places: &PlaceDm<Self>,
    ) {
        let (state, exchange) = (&mut *launch.state, &mut *launch.exchange);
        let groups = &mut state.groups[0];
        let [gate_up, down] = &mut groups.starts;
        store_starts::<Decode>(
            device,
            places,
            const { <GateUpRecord as M>::SIZE as i32 },
            gate_up,
        );
        store_starts::<Decode>(
            device,
            places,
            const { <DownRecord as M>::SIZE as i32 },
            down,
        );
        let experts = &model.layers.every.experts;
        groups.run_eights(
            device,
            &layer_of(&experts.gate_up, layer),
            &layer_of(&experts.down, layer),
            &exchange.global_x8,
            &mut state.slots_fp8,
        );
        each_part::<Decode>(device, rows, |device, part| {
            let mut sent = alloc();
            part.combine_eights(device, &state.slots_fp8, &exchange.weights, &mut sent);
            share_near::<_, PartRows<Decode>, Symbol<Hid>, _, _>(
                device,
                &sent,
                (part, part.rows),
                &mut exchange.received,
            );
        });
    }

    type Near = EightParts;

    fn load_near(
        device: &mut Device,
        received: &Self::Partials<Peer8, Chips>,
        part: Part,
        at: (usize, usize),
    ) -> Self::Near {
        let received: &HbmTensor<f8e4m3, Peer8, PartRow<Chips, Decode>> = &part_of(received, part);
        let (side, block) = at;
        // SAFETY: a chip is the one that the others sent to, and names them in order.
        let parts = unsafe {
            received
                .view()
                .reshape::<Chips, SideBlocks<Side, Peer4, PartRows<Decode>, BlockCodes>>()
        };
        contramap::<EightParts, { Transport::Tdma }, (), _>(
            device,
            side_block!(parts, [Side; 2, Peer4, PartRows<Decode>, BlockCodes], (#), side, block),
        )
    }

    fn sum_near(device: &mut Device, parts: &Self::Near) -> BlockSum<bf16> {
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                BlockSum<bf16>,
                Down<
                    Owners<4>,
                    Packets<
                        m![BlockWide % 4, Hid % 512 / 32, { Peer4 }, Hid % 32 / 8],
                        m![Hid % 8],
                        m![Hid % 8],
                        m![BlockWide % 4, Hid % 512 / 32, { Peer4 }],
                        m![Hid % 32],
                    >,
                    m![BlockWide % 4, Hid % 512 / 32, Hid % 32 / 8],
                    m![Hid % 8],
                >,
            >::on(
                |x| x.fours().mul(const { 1.0 / SLOT_SCALE }),
                |sum| sum.eights(),
            ),
            parts.view(),
        )
    }
}

impl Phased for Prefill {
    /// Most terms are of the launch's own rows: the others are staged after them, and only the rows
    /// that tokens to come still need are kept.
    fn pool_fine(
        device: &mut Device,
        model: &Model<Self>,
        launch: &mut Launch<'_, { FLASH }, Self>,
        fine: usize,
        waves: usize,
    ) {
        type Own = Rows<{ FLASH }, Prefill>;
        type Staged = FineRows<{ FLASH }, Prefill>;
        type Sources = Symbol<PairSources<{ FLASH }, Prefill>>;
        type StoredRow = m![Halves, Lane, SrcW];
        let (weights, closes) = (&model.layers.fine, &launch.plan.fine_closes);
        let (state, pool) = (&mut *launch.state, &mut *launch.pool);
        let terms = &closes.terms;
        project_fine(device, weights, fine, state, waves);
        let previous = terms.live_previous.extent::<OwnRows<Prefill>>();
        for at in 0..previous.div_ceil(WaveRows::SIZE) {
            let offsets = wave_of::<Own, _, m![1]>(&terms.previous, at);
            let record = flat_map::<
                SourceDm<m![Lane, SrcW]>,
                Keyed<m![FineDepth = 1 # FineDepth, { Sources }], StoredRow>,
                _,
            >(
                device,
                (
                    view::tile::<
                        m![FineDepth],
                        1,
                        m![
                            FineDepth = 1 # FineDepth,
                            { Sources },
                            Halves,
                            Lane,
                            SrcW
                        ],
                        _,
                    >(pool.sources.view(), fine),
                    offsets.view(),
                ),
            );
            let record: SourceRecord = view::relabel(record);
            macro_rules! stage {
            ($width:ident, $side:literal, $table:expr) => {
                let (part, table) = (
                        record_part!(record.view(), $side, $width, (#)),
                        view::tile::<m![{ Symbol<Staged> } / 128], 1, m![
                                { Symbol<Staged> } / 128 = 1 #{!} ({ Symbol<Staged> } / 128),
                                WaveRows,
                                Halves,
                                $width
                            ], _>(view::relabel::<HbmTensorViewMut<_, Chips, m![{ Symbol<Staged> } / 128, WaveRows, Halves, $width]>, _>($table
                            .view_mut()), const { Own::SIZE / WaveRows::SIZE } + at),
                    );
                contramap::<_, { Transport::Tdma }, (), _>(device, (part, table));
            };
        }
            stage!(Dim, 0, state.pooling.entry.gates);
            stage!(Dim, 1, state.pooling.entry.values);
            stage!(Idx, 0, state.pooling.key.gates);
            stage!(Idx, 1, state.pooling.key.values);
        }
        let (entry, key) = (&state.pooling.entry, &state.pooling.key);
        // SAFETY: a term is half a staged row, and nothing writes the rows while they are read.
        let (entries, keys) = unsafe {
            (
                [&entry.gates, &entry.values].map(|table| {
                    view::relabel::<
                        HbmTensorView<_, Chips, m![{ Symbol<StagedHalves<Prefill>> }, Dim]>,
                        _,
                    >(table.view())
                    .alias::<Chips, m![{ Symbol<StagedHalves<Prefill>> }, Dim]>()
                }),
                [&key.gates, &key.values].map(|table| {
                    view::relabel::<
                        HbmTensorView<_, Chips, m![{ Symbol<StagedHalves<Prefill>> }, Idx]>,
                        _,
                    >(table.view())
                    .alias::<Chips, m![{ Symbol<StagedHalves<Prefill>> }, Idx]>()
                }),
            )
        };
        let bias = contramap::<
            AttendDm<f32, m![Halves, FinePositions, Dim % 128]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &layer_of(&weights.entry.ape, fine));
        let bias: TermTile<AttendSlice> = view::relabel(bias);
        close_entries::<Prefill>(
            device,
            weights,
            fine,
            closes,
            |device, at| {
                let offsets = wave_of::<Own, _, m![PoolTerms]>(&terms.entries, at);
                let mut load = |table: &HbmTensor<_, _, _>| {
                    let rows = flat_map::<
                        AttendDm<f32, m![PoolTerms, Dim % 128]>,
                        Keyed<m![{ Symbol<StagedHalves<Prefill>> }], m![Dim]>,
                        _,
                    >(device, (table, &offsets));
                    view::relabel(rows)
                };
                let [gates, values] = &entries;
                let (gates, values): (TermTile<AttendSlice>, TermTile<AttendSlice>) =
                    (load(gates), load(values));
                (bias_terms(device, &gates, &bias, &terms.fresh, at), values)
            },
            &mut pool.pairs,
        );
        let bias =
            contramap::<KeyDm<f32, m![Halves, FinePositions, Idx]>, { Transport::Tdma }, (), _>(
                device,
                &layer_of(&weights.key.ape, fine),
            );
        let bias: TermTile<KeySlice> = view::relabel(bias);
        close_keys::<Prefill>(
            device,
            weights,
            fine,
            &model.selection.hadamard,
            closes,
            |device, at| {
                let offsets = wave_of::<Own, _, m![PoolTerms]>(&terms.keys, at);
                let mut load = |table: &HbmTensor<_, _, _>| {
                    let rows = flat_map::<
                        KeyDm<f32, m![PoolTerms, Idx]>,
                        Keyed<m![{ Symbol<StagedHalves<Prefill>> }], m![Idx]>,
                        _,
                    >(device, (table, &offsets));
                    view::relabel(rows)
                };
                let [gates, values] = &keys;
                let (gates, values): (TermTile<KeySlice>, TermTile<KeySlice>) =
                    (load(gates), load(values));
                (bias_terms(device, &gates, &bias, &terms.fresh, at), values)
            },
            &mut pool.pair_keys,
        );
    }

    /// Once the closing entries have read theirs: one may take the place of another.
    fn keep_fine(
        device: &mut Device,
        model: &Model<Self>,
        launch: &mut Launch<'_, { FLASH }, Self>,
        fine: usize,
    ) {
        type Own = Rows<{ FLASH }, Prefill>;
        type Staged = FineRows<{ FLASH }, Prefill>;
        let (weights, closes) = (&model.layers.fine, &launch.plan.fine_closes);
        let (pooling, terms) = (&launch.state.pooling, &closes.terms);
        let (entry, key) = (&pooling.entry, &pooling.key);
        let entries = [&entry.gates, &entry.values].map(halves_of::<Staged, Entries, Dim>);
        let keys = [&key.gates, &key.values].map(halves_of::<Staged, Keys, Idx>);
        keep_sources::<Prefill>(
            device,
            weights,
            fine,
            closes,
            terms.live_kept.extent::<OwnRows<Prefill>>(),
            |device, at| {
                let rows = wave_of::<Own, _, m![1]>(&terms.kept_entries, at);
                let [gates, values] = &entries;
                let entries = [gates, values].map(|table| {
                    flat_map::<SourceDm<m![Dim]>, Keyed<m![Staged], m![Halves, Dim]>, _>(
                        device,
                        (table, &rows),
                    )
                });
                let rows = wave_of::<Own, _, m![1]>(&terms.kept_keys, at);
                let [gates, values] = &keys;
                let keys = [gates, values].map(|table| {
                    flat_map::<SourceDm<m![Idx]>, Keyed<m![Staged], m![Halves, Idx]>, _>(
                        device,
                        (table, &rows),
                    )
                });
                (entries, keys)
            },
            &mut launch.pool.sources,
        );
    }

    /// Each expert is split over a pair of chips.
    fn run_groups(
        device: &mut Device,
        model: &Model<Self>,
        launch: &mut Launch<'_, { FLASH }, Self>,
        layer: usize,
        rows: usize,
        places: &PlaceDm<Self>,
    ) {
        let (state, exchange) = (&mut *launch.state, &mut *launch.exchange);
        let groups = &mut state.groups[0];
        store_starts::<Prefill>(
            device,
            places,
            const { <HalfRecord as M>::SIZE as i32 },
            &mut groups.starts,
        );
        groups.run_fours(
            device,
            &layer_of(&model.layers.every.experts.record, layer),
            &exchange.global_x8,
            &mut state.slots_fp8,
        );
        each_part::<Prefill>(device, rows, |device, part| {
            let mut sent = (alloc(), alloc());
            part.combine_fours(device, &state.slots_fp8, &exchange.weights, &mut sent);
            share_near::<_, PartRows<Prefill>, Symbol<Hid>, _, _>(
                device,
                &sent.0,
                (part, part.rows),
                &mut exchange.received.0,
            );
            share_near::<_, PartEights<Prefill>, EightScales, _, _>(
                device,
                &sent.1,
                (part, part.rows.div_ceil(8)),
                &mut exchange.received.1,
            );
        });
    }

    type Near = FourParts;

    fn load_near(
        device: &mut Device,
        received: &Self::Partials<Peer8, Chips>,
        part: Part,
        at: (usize, usize),
    ) -> Self::Near {
        let codes: HbmTensor<i8, Peer8, PartRow<Chips, Prefill>> = part_of(&received.0, part);
        let scales: HbmTensor<f32, Peer8, PartScale<Chips, Prefill>> = part_of(&received.1, part);
        let (side, block) = at;
        let (codes, scales) = (
            // SAFETY: a chip is the one that the others sent to, and names them in order.
            unsafe {
                codes
                    .view()
                    .reshape::<Chips, SideBlocks<Side, Peer4, PartRows<Prefill>, BlockCodes>>()
            },
            // SAFETY: as above.
            unsafe {
                scales
                    .view()
                    .reshape::<Chips, SideBlocks<Side, Peer4, PartRows<Prefill>, BlockScale>>()
            },
        );
        let codes = contramap::<
            WideDm<i8, m![{ Peer4 }, BlockWide % 4, Hid % 512]>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            side_block!(codes, [Side; 2, Peer4, PartRows<Prefill>, BlockCodes], (#), side, block),
        );
        let scales = contramap::<
            WideDm<f32, m![{ Peer4 }, Hid % 512 / 256, BlockWide % 4]>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            side_block!(scales, [Side; 2, Peer4, PartRows<Prefill>, BlockScale], (#), side, block),
        );
        (codes, scales)
    }

    fn sum_near(device: &mut Device, parts: &Self::Near) -> BlockSum<bf16> {
        let (codes, scales) = parts;
        let scales = contramap::<
            WideVrf<m![{ Peer4 }, { Scaled256 }, 1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![{ Peer4 }, { Scaled256 }], m![1 # 8]>,
            _,
        >(device, scales.view());
        let sum = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                WideDm<bf16, m![{ Scaled256 }, ScaleBlock]>,
                Down<
                    Owners<4>,
                    Packets<m![{ Scaled256 }, ScaleBlock / 8, { Peer4 }], m![ScaleBlock % 8]>,
                    m![{ Scaled256 }, ScaleBlock / 8],
                    m![ScaleBlock % 8],
                >,
            >::words(
                |x| x.from_fixed(31).fours().mul(&scales),
                |sum| sum.eights(),
            ),
            view::relabel::<
                DmTensorView<
                    _,
                    Chips,
                    WideCluster,
                    WideCombine,
                    m![{ Peer4 }, { Scaled256 }, ScaleBlock],
                >,
                _,
            >(codes.view()),
        );
        view::relabel(sum)
    }
}

const TOPOLOGY: Topology = Topology { chips: 8, pes: 8 };

/// The model that the steps of phase `P` run.
type Model<P> = DeepseekV4ForCausalLM<{ FLASH }, { Quantization::FP8_BLOCK }, Dram, P>;

impl Module<TailStep<'_, { FLASH }, Decode>> for Scheduled<Model<Decode>> {
    type Output = ();

    const TOPOLOGY: Topology = TOPOLOGY;

    #[inline]
    fn forward(&self, device: &mut Device, step: TailStep<'_, { FLASH }, Decode>) {
        type Own = OwnRows<Decode>;
        let TailStep {
            streams,
            state,
            plan,
            mut draw,
        } = step;
        let rows = plan.counts.rows.extent::<Own>();
        let picked = plan.counts.head_rows.extent::<SwitchRows<Decode>>();
        if rows == 0 || picked == 0 {
            return;
        }
        let joined = join_streams(streams);
        collapse_picked(
            device,
            &self.0.head,
            state,
            rows.div_ceil(WaveRows::SIZE),
            |device, at| {
                contramap::<JoinedTile, { Transport::Tdma }, (), _>(device, wave(&joined, at))
            },
            |device, at| {
                contramap::<StreamTile, { Transport::Tdma }, (), _>(device, wave(streams, at))
            },
        );
        share_half::<_, HeadRows<{ FLASH }, Decode>, _, _>(
            device,
            &state.rows_fp8,
            rows,
            &mut state.half_fp8,
        );
        let rows = |device: &mut Device, state: &TailState<{ FLASH }, Decode>, pass: usize| {
            // SAFETY: passes are contiguous, and nothing writes them while they are read.
            let at = unsafe {
                view::tile::<
                    m![{ SwitchRows<Decode> } / ({ PassRow<Decode> })],
                    1,
                    m![
                        { SwitchRows<Decode> } / ({ PassRow<Decode> }) = 1 # 2,
                        { PassRow<Decode> }
                    ],
                    _,
                >(
                    view::relabel::<
                        HbmTensorView<
                            _,
                            Chips,
                            m![
                                { SwitchRows<Decode> } / ({ PassRow<Decode> }),
                                { PassRow<Decode> }
                            ],
                        >,
                        _,
                    >(plan.head_rows.view()),
                    pass,
                )
                .alias::<Chips, PassRow<Decode>>()
            };
            let once = flat_map::<
                DmTensor<
                    f8e4m3,
                    Chips,
                    PassCluster<Decode>,
                    m![1 # 4, Hid / 64],
                    m![{ InPart<Decode> }, Hid % 64],
                >,
                Keyed<SwitchRows<Decode>, m![Hid]>,
                _,
            >(device, (&state.half_fp8, &at));
            // A gather writes a row once, and every block of the vocabulary reads it.
            let staged = contramap::<
                HbmTensor<f8e4m3, Chips, m![{ PassRow<Decode> }, Hid]>,
                { Transport::Tdma },
                (),
                _,
            >(device, &once);
            let rows = contramap::<PassTile<Decode>, { Transport::Tdma }, (), _>(device, &staged);
            hold_pass(device, &rows)
        };
        pick_tokens(device, &self.0.head, (state, &mut draw), picked, rows);
    }
}

impl Module<TailStep<'_, { FLASH }, Prefill>> for Scheduled<Model<Prefill>> {
    type Output = ();

    const TOPOLOGY: Topology = TOPOLOGY;

    #[inline]
    fn forward(&self, device: &mut Device, step: TailStep<'_, { FLASH }, Prefill>) {
        type Picked = Symbol<PickedRows<{ FLASH }, Prefill>>;
        type Own = OwnRows<Prefill>;
        let TailStep {
            streams,
            state,
            plan,
            mut draw,
        } = step;
        let picked = plan.counts.head_rows.extent::<Picked>();
        if picked == 0 {
            return;
        }
        let joined = join_streams(streams);
        let at = wave_of::<PickedRows<{ FLASH }, Prefill>, _, m![1]>(&plan.head_rows, 0);
        collapse_picked(
            device,
            &self.0.head,
            state,
            1,
            |device, _| flat_map::<JoinedTile, Keyed<Own, m![Wid]>, _>(device, (&joined, &at)),
            |device, _| flat_map::<StreamTile, Keyed<Own, m![Str, Hid]>, _>(device, (streams, &at)),
        );
        share_half::<_, HeadRows<{ FLASH }, Prefill>, _, _>(
            device,
            &state.rows_fp8,
            picked,
            &mut state.half_fp8,
        );
        let rows = |device: &mut Device, state: &TailState<{ FLASH }, Prefill>, _: usize| {
            let rows = view::relabel::<HbmTensorView<_, Chips, m![{ PassRow<Prefill> }, Hid]>, _>(
                state.half_fp8.view(),
            );
            let rows = contramap::<PassTile<Prefill>, { Transport::Tdma }, (), _>(device, rows);
            hold_pass(device, &rows)
        };
        pick_tokens(device, &self.0.head, (state, &mut draw), picked, rows);
    }
}

impl Module<HashStep<'_, { FLASH }, Decode, Fed<'_, { FLASH }, Decode>>>
    for Scheduled<Model<Decode>>
{
    type Output = ();

    const TOPOLOGY: Topology = TOPOLOGY;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        step: HashStep<'_, { FLASH }, Decode, Fed<'_, { FLASH }, Decode>>,
    ) {
        let HashStep {
            mut launch,
            tokens:
                Fed {
                    tokens,
                    picked,
                    feed,
                },
        } = step;
        Fed {
            tokens: &mut *tokens,
            picked,
            feed,
        }
        .resolve_tokens(device);
        run_hash(device, &self.0, &mut launch, tokens);
    }
}

impl Module<HashStep<'_, { FLASH }, Prefill, &Ids<Rows<{ FLASH }, Prefill>>>>
    for Scheduled<Model<Prefill>>
{
    type Output = ();

    const TOPOLOGY: Topology = TOPOLOGY;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        step: HashStep<'_, { FLASH }, Prefill, &Ids<Rows<{ FLASH }, Prefill>>>,
    ) {
        let HashStep { mut launch, tokens } = step;
        run_hash(device, &self.0, &mut launch, tokens);
    }
}

impl Module<RoutedStep<'_, { FLASH }, Decode>> for Scheduled<Model<Decode>> {
    type Output = ();

    const TOPOLOGY: Topology = TOPOLOGY;

    #[inline]
    fn forward(&self, device: &mut Device, step: RoutedStep<'_, { FLASH }, Decode>) {
        let RoutedStep { mut launch } = step;
        run_routed(device, &self.0, &mut launch);
    }
}

impl Module<RoutedStep<'_, { FLASH }, Prefill>> for Scheduled<Model<Prefill>> {
    type Output = ();

    const TOPOLOGY: Topology = TOPOLOGY;

    #[inline]
    fn forward(&self, device: &mut Device, step: RoutedStep<'_, { FLASH }, Prefill>) {
        let RoutedStep { mut launch } = step;
        run_routed(device, &self.0, &mut launch);
    }
}

/// The best two scores of every [`GroupTokens`] of a tile, for each row, and what names them: the
/// number of each in its group.
type Offered<P, D> = LogitDm<P, D, m![HeadTiles, OfferRanks, TokenGroups, { PassLane<P> }]>;
/// The place of tile `at` and of one rank in [`Offered`].
type OfferPlace<P> = m![
    HeadTiles = 1 #{!} 16,
    OfferRanks = 1 #{!} 2,
    TokenGroups,
    { PassLane<P> }
];

/// What names the tokens of a group.
struct Numbers<P: Phase<{ FLASH }>> {
    /// The number of each token, for two groups, and its negative, whose maximum is the first.
    pair: LogitDm<P, i32, m![GroupPair, GroupTokens, { PassLane<P> }]>,
    down: LogitVrf<P, m![GroupTokens, { PassLane<P> }]>,
    /// The first token of each group of the first tile, and how far each tile is past it.
    groups: LogitDm<P, i32, m![TokenGroups, { PassLane<P> }]>,
    tiles: LogitDm<P, i32, m![HeadTiles, { PassLane<P> }]>,
}

impl<P: Phase<{ FLASH }>> Numbers<P> {
    fn load(device: &mut Device, head: &Head<{ FLASH }, Dram>) -> Self {
        type Group<P> = m![TokenGroups = 1 # 8, GroupTokens, { PassLane<P> }];
        // SAFETY: a tile is its blocks one after another, and a block its groups.
        let ranks = contramap::<
            LogitDm<P, i32, m![TokenGroups, GroupTokens, Lanes]>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::relabel::<
                HbmTensorView<_, Chips, m![TokenBlocks, TokenGroups, GroupTokens, Lanes]>,
                _,
            >(head.reversed.view()),
        );
        // SAFETY: a rank repeats over the lanes, which are the rows.
        let ranks: LogitDm<P, i32, m![TokenGroups, GroupTokens, { PassLane<P> }]> =
            view::relabel(ranks);
        let groups = map(
            device,
            Map::<LogitDm<P, i32, m![TokenGroups, { PassLane<P> }]>>::words(|x| x.rsub(LAST_TOKEN)),
            view::tile::<
                m![GroupTokens],
                1,
                m![TokenGroups, GroupTokens = 1 # 64, { PassLane<P> }],
                _,
            >(ranks.view(), 0),
        );
        let first = view::tile::<m![TokenGroups], 1, Group<P>, _>(ranks.view(), 0);
        let origin = contramap::<
            VrfTensor<i32, Chips, PassCluster<P>, LogitSlice<P>, PassLane<P>>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![1], PassLane<P>>,
            _,
        >(
            device,
            view::tile::<
                m![GroupTokens],
                1,
                m![
                    TokenGroups = 1 # 8,
                    GroupTokens = 1 # 64,
                    { PassLane<P> }
                ],
                _,
            >(first.clone(), 0),
        );
        let numbers = map(
            device,
            Map::<LogitDm<P, i32, m![GroupTokens, { PassLane<P> }]>>::words(|x| x.rsub(&origin)),
            first,
        );
        let down = map(
            device,
            Map::<
                LogitDm<P, f32, m![GroupTokens, { PassLane<P> }]>,
                Packets<m![GroupTokens], PassLane<P>>,
            >::words(|x| x.rsub(0).from_fixed(INTEGER_BITS)),
            numbers.view(),
        );
        let tiles = map(
            device,
            Map::<LogitDm<P, i32, m![GroupTokens = 16, { PassLane<P> }]>>::words(|x| {
                x.mul(const { HeadTile::SIZE as i32 })
            }),
            view::tile::<m![GroupTokens], 16, m![GroupTokens = 16 # 64, { PassLane<P> }], _>(
                numbers.view(),
                0,
            ),
        );
        let mut pair = alloc::<LogitDm<P, i32, m![GroupPair, GroupTokens, { PassLane<P> }]>>();
        #[unroll]
        for at in 0..GroupPair::SIZE {
            contramap::<
                LogitDm<P, i32, m![GroupTokens, { PassLane<P> }]>,
                { Transport::Direct(Tu::Main) },
                (),
                _,
            >(
                device,
                (
                    numbers.view(),
                    view::tile::<
                        m![GroupPair],
                        1,
                        m![
                            GroupPair = 1 #{!} 2,
                            GroupTokens,
                            { PassLane<P> }
                        ],
                        _,
                    >(pair.view_mut(), at),
                ),
            );
        }
        Self {
            pair,
            down: contramap::<
                LogitVrf<P, m![GroupTokens, { PassLane<P> }]>,
                { Transport::Direct(Tu::Sub) },
                Packets<m![GroupTokens], PassLane<P>>,
                _,
            >(device, down.view()),
            groups,
            tiles: view::relabel(tiles),
        }
    }

    /// Writes the best two scores of each group of tile `at`, and their numbers.
    fn best_two(
        &self,
        device: &mut Device,
        scores: TokenScores<P>,
        (tops, names): (&mut Offered<P, f32>, &mut Offered<P, i32>),
        at: usize,
    ) {
        // SAFETY: a block is its groups one after another.
        let scores: LogitDm<P, f32, m![TokenGroups, GroupTokens, { PassLane<P> }]> =
            view::relabel(scores);
        self.best(device, &scores, (tops, names), (at, 0));
        let others = self.others(device, &scores, names, at);
        self.best(device, &others, (tops, names), (at, 1));
    }

    /// Writes the best score of each group of tile `at` as that of `rank`, and its number: the
    /// first of equal ones.
    fn best(
        &self,
        device: &mut Device,
        scores: &LogitDm<P, f32, m![TokenGroups, GroupTokens, { PassLane<P> }]>,
        (tops, names): (&mut Offered<P, f32>, &mut Offered<P, i32>),
        (at, rank): (usize, usize),
    ) {
        type ByGroup<P> = Down<
            GroupTokens,
            Packets<m![TokenGroups, GroupTokens], PassLane<P>>,
            m![TokenGroups],
            PassLane<P>,
        >;
        type Best<P, D> = LogitDm<P, D, m![TokenGroups, { PassLane<P> }]>;
        type AtTile<P> = m![HeadTiles = 1 #{!} 16, OfferRanks, TokenGroups, { PassLane<P> }];
        let top = reduce(
            device,
            Reduce::<{ ReduceOp::Max }, Best<P, f32>, ByGroup<P>>::on(
                |x| x.fours(),
                |top| top.eights(),
            ),
            scores.view(),
        );
        // SAFETY: the bits of FP32 are an I32.
        let bits = contramap::<
            VrfTensor<i32, Chips, PassCluster<P>, LogitSlice<P>, m![TokenGroups, { PassLane<P> }]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![TokenGroups], PassLane<P>>,
            _,
        >(device, unsafe {
            top.view()
                .reinterpret::<i32, m![TokenGroups, { PassLane<P> }]>()
        });
        reduce(
            device,
            Reduce::<{ ReduceOp::Max }, Best<P, i32>, ByGroup<P>>::on(
                |x| below_top!(x, &bits).fours().add(&self.down),
                |down| down.div(-1.0).eights().to_fixed(INTEGER_BITS),
            ),
            (
                scores.view(),
                view::tile::<m![OfferRanks], 1, OfferPlace<P>, _>(
                    view::tile::<m![HeadTiles], 1, AtTile<P>, _>(names.view_mut(), at),
                    rank,
                ),
            ),
        );
        contramap::<
            Best<P, f32>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![TokenGroups], PassLane<P>>,
            _,
        >(
            device,
            (
                top.view(),
                view::tile::<m![OfferRanks], 1, OfferPlace<P>, _>(
                    view::tile::<m![HeadTiles], 1, AtTile<P>, _>(tops.view_mut(), at),
                    rank,
                ),
            ),
        );
    }

    /// `scores` with the lowest in place of the best of each group, which `names` has for tile `at`.
    fn others(
        &self,
        device: &mut Device,
        scores: &LogitDm<P, f32, m![TokenGroups, GroupTokens, { PassLane<P> }]>,
        names: &Offered<P, i32>,
        at: usize,
    ) -> LogitDm<P, f32, m![TokenGroups, GroupTokens, { PassLane<P> }]> {
        type Pairs = m![TokenGroups / 2];
        type Scores<P> = m![{ Pairs }, GroupPair, GroupTokens, { PassLane<P> }];
        let mut others = alloc::<LogitDm<P, f32, m![TokenGroups, GroupTokens, { PassLane<P> }]>>();
        #[unroll]
        for pair in 0..4 {
            let (best, held) = (
                view::tile::<
                    Pairs,
                    1,
                    m![
                        HeadTiles = 1 # 16,
                        OfferRanks = 1 # 2,
                        { Pairs } = 1 # 4,
                        GroupPair,
                        { PassLane<P> }
                    ],
                    _,
                >(
                    view::tile::<
                        m![OfferRanks],
                        1,
                        m![
                            HeadTiles = 1 # 16,
                            OfferRanks = 1 # 2,
                            { Pairs },
                            GroupPair,
                            { PassLane<P> }
                        ],
                        _,
                    >(
                        view::tile::<
                            m![HeadTiles],
                            1,
                            m![
                                HeadTiles = 1 # 16,
                                OfferRanks,
                                { Pairs },
                                GroupPair,
                                { PassLane<P> }
                            ],
                            _,
                        >(
                            view::relabel::<
                                DmTensorView<
                                    _,
                                    Chips,
                                    PassCluster<P>,
                                    LogitSlice<P>,
                                    m![
                                        HeadTiles,
                                        OfferRanks,
                                        { Pairs },
                                        GroupPair,
                                        { PassLane<P> }
                                    ],
                                >,
                                _,
                            >(names.view()),
                            at,
                        ),
                        0,
                    ),
                    pair,
                ),
                view::tile::<
                    Pairs,
                    1,
                    m![
                        { Pairs } = 1 # 4,
                        GroupPair,
                        GroupTokens,
                        { PassLane<P> }
                    ],
                    _,
                >(
                    view::relabel::<
                        DmTensorView<_, Chips, PassCluster<P>, LogitSlice<P>, Scores<P>>,
                        _,
                    >(scores.view()),
                    pair,
                ),
            );
            let best = contramap::<
                VrfTensor<
                    i32,
                    Chips,
                    PassCluster<P>,
                    LogitSlice<P>,
                    m![GroupPair, { PassLane<P> }],
                >,
                { Transport::Direct(Tu::Sub) },
                Packets<m![GroupPair], PassLane<P>>,
                _,
            >(device, best);
            let held = contramap::<
                LogitVrf<P, m![GroupPair, GroupTokens, { PassLane<P> }]>,
                { Transport::Direct(Tu::Sub) },
                Packets<m![GroupPair, GroupTokens], PassLane<P>>,
                _,
            >(device, held);
            // SAFETY: as above.
            let into = view::tile::<
                Pairs,
                1,
                m![{ Pairs } = 1 #{!} 4, GroupPair, GroupTokens, { PassLane<P> }],
                _,
            >(
                view::relabel::<
                    DmTensorViewMut<_, Chips, PassCluster<P>, LogitSlice<P>, Scores<P>>,
                    _,
                >(others.view_mut()),
                pair,
            );
            // The lowest FP32 where the numbers are equal and the highest elsewhere, then the least
            // of that and the score.
            map(
                device,
                Map::<
                    LogitDm<P, f32, m![GroupPair, GroupTokens, { PassLane<P> }]>,
                    Packets<m![GroupPair, GroupTokens], PassLane<P>>,
                >::words(|x| {
                    x.xor(&best)
                        .rsub(0)
                        .shr1(31)
                        .shl1(31)
                        .plus(const { f32::MIN.to_bits() as i32 })
                        .floats()
                        .min(&held)
                }),
                (self.pair.view(), into),
            );
        }
        others
    }

    /// The tokens that `names` has for every tile.
    fn tokens(&self, device: &mut Device, names: &Offered<P, i32>) -> Offered<P, i32> {
        let hold = |device: &mut Device,
                    groups: &LogitDm<P, i32, m![TokenGroups, { PassLane<P> }]>| {
            contramap::<
                VrfTensor<
                    i32,
                    Chips,
                    PassCluster<P>,
                    LogitSlice<P>,
                    m![TokenGroups, { PassLane<P> }],
                >,
                { Transport::Direct(Tu::Sub) },
                Packets<m![TokenGroups], PassLane<P>>,
                _,
            >(device, groups.view())
        };
        let groups = hold(device, &self.groups);
        let tiles = contramap::<
            VrfTensor<i32, Chips, PassCluster<P>, LogitSlice<P>, m![HeadTiles, { PassLane<P> }]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![HeadTiles], PassLane<P>>,
            _,
        >(device, self.tiles.view());
        map(
            device,
            Map::<Offered<P, i32>>::words(|x| x.add(&groups).plus(&tiles)),
            names.view(),
        )
    }
}

/// A row's candidates are spread over sixteen slices, of each chip of the switch and each quarter
/// of its vocabulary, and eight rows share those.
type DrawRow<P> = Symbol<DrawRows<P>>;
type DrawCluster<P> = m![{ DrawRow<P> } / ({ Symbol<DrawPart<P>> })];
type DrawGroup<P> = m![{ DrawRow<P> } % ({ Symbol<DrawPart<P>> }) / 8 # 16];
type DrawLane<P> = m![{ DrawRow<P> } % 8];
type DrawSlice<P> = m![{ DrawGroup<P> }, { Peer4 }, TokenBlocks];
/// The same slices once they hold one value of a row.
type DrawSum<P> = m![{ DrawGroup<P> }, 16];
type DrawDm<P, D, E> = DmTensor<D, Chips, DrawCluster<P>, DrawSlice<P>, E>;
type DrawVrf<P, D, E> = VrfTensor<D, Chips, DrawCluster<P>, DrawSlice<P>, E>;
/// A value of each row, and one of each candidate.
type Each<P, D> = DrawDm<P, D, DrawLane<P>>;
type EachOffer<P, D> = DrawDm<P, D, m![QuarterOffers, { DrawLane<P> }]>;
type ByOffer<P> = Packets<m![QuarterOffers], DrawLane<P>>;
/// A search's bits from the highest down.
type SearchBits<P> = DrawDm<P, i32, m![WordBits, { DrawLane<P> }]>;

/// What `$f` makes of a value for each `$of`, combined over all slices of a row.
macro_rules! over_row {
    ($device:expr, $by:expr, $of:ty, $input:expr, $kind:ident, $as:ty, $f:expr) => {{
        let value = reduce(
            $device,
            Reduce::<
                { $by },
                DmTensor<$as, Chips, DrawCluster<P>, DrawSum<P>, DrawLane<P>>,
                Down<$of, Packets<m![$of], DrawLane<P>>, m![1], DrawLane<P>, true>,
            >::$kind($f, |x| x.eights()),
            $input,
        );
        let value: Each<P, $as> = view::relabel(value);
        value
    }};
}

/// How each row of a wave draws.
struct RowDraws<P: Phase<{ FLASH }>> {
    inverse_temperature: Each<P, f32>,
    top_p: Each<P, f32>,
    top_k: Each<P, i32>,
    uniform: Each<P, f32>,
}

impl<P: Phase<{ FLASH }>> RowDraws<P> {
    fn load(device: &mut Device, params: &DrawParams<{ FLASH }, P>, at: usize) -> Self {
        fn each<P: Phase<{ FLASH }>, D: MaterializableScalar>(
            device: &mut Device,
            rows: &HbmTensor<D, Chips, Symbol<HeadRows<{ FLASH }, P>>>,
            at: usize,
        ) -> Each<P, D> {
            type Waves<P> = m![{ Symbol<HeadRows<{ FLASH }, P>> } / ({ DrawRow<P> })];
            let rows = view::relabel::<HbmTensorView<_, Chips, m![{ Waves<P> }, { DrawRow<P> }]>, _>(
                rows.view(),
            );
            contramap::<Each<P, D>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<Waves<P>, 1, m![{ Waves<P> } = 1 # ({ Waves<P> }), { DrawRow<P> }], _>(
                    rows, at,
                ),
            )
        }
        Self {
            inverse_temperature: each(device, &params.inverse_temperature, at),
            top_p: each(device, &params.top_p, at),
            top_k: each(device, &params.top_k, at),
            uniform: each(device, &params.uniform, at),
        }
    }
}

/// Draws the tokens of a wave of rows.
struct Drawing<P: Phase<{ FLASH }>> {
    bits: SearchBits<P>,
    /// The number of each candidate, those of a slice after those of the one before.
    numbers: EachOffer<P, i32>,
}

impl<P: Phase<{ FLASH }>> Drawing<P> {
    fn load(device: &mut Device, tables: &DrawTables) -> Self {
        let numbers = view::relabel::<
            HbmTensorView<_, Chips, m![{ Peer4 }, TokenBlocks, QuarterOffers, Lanes]>,
            _,
        >(tables.numbers.view());
        let numbers =
            contramap::<DrawDm<P, i32, m![QuarterOffers, Lanes]>, { Transport::Tdma }, (), _>(
                device, numbers,
            );
        let bits = contramap::<DrawDm<P, i32, m![WordBits, Lanes]>, { Transport::Tdma }, (), _>(
            device,
            &tables.bits,
        );
        Self {
            bits: view::relabel(bits),
            numbers: view::relabel(numbers),
        }
    }

    /// The highest sum of `FROM` and bits `rounds` of a word, tried from the highest, at which
    /// `judge` gives no negative value. It judges from higher sums to lower ones alike.
    fn search<const FROM: u32>(
        &self,
        device: &mut Device,
        rounds: core::ops::Range<usize>,
        judge: impl Fn(&mut Device, &DrawVrf<P, i32, DrawLane<P>>) -> Each<P, i32>,
    ) -> Each<P, i32> {
        let mut found =
            contramap::<Each<P, i32>, { Transport::Direct(Tu::Sub) }, (), _>(device, Fill::<FROM>);
        for round in rounds {
            let bit = hold_each(
                device,
                view::tile::<m![WordBits], 1, m![WordBits = 1 # 32, { DrawLane<P> }], _>(
                    self.bits.view(),
                    round,
                ),
            );
            let tried = map(
                device,
                Map::<Each<P, i32>>::words(|x| x.add(&bit)),
                found.view(),
            );
            let tried = hold_each(device, tried.view());
            let left = judge(device, &tried);
            map(
                device,
                Map::<Each<P, i32>>::words(|x| x.sar(31).mul(&bit).plus(&tried)),
                (left.view(), found.view_mut()),
            );
        }
        found
    }

    /// `weights` above `bound`, and zero elsewhere.
    fn above(
        device: &mut Device,
        weights: &EachOffer<P, f32>,
        bound: &Each<P, i32>,
    ) -> EachOffer<P, f32> {
        let bound = hold_each(device, bound.view());
        map(
            device,
            Map::<EachOffer<P, f32>, ByOffer<P>>::on(|x| {
                x.bits().stash().rsub(&bound).shr1(31).mul(Stash).floats()
            }),
            weights.view(),
        )
    }

    /// The weights of the candidates that each row may draw: of its highest `top_k`, those that
    /// first sum to `top_p` of the total. Equal weights stay or go together.
    fn weigh(
        &self,
        device: &mut Device,
        (scores, top): (&EachOffer<P, f32>, &Each<P, f32>),
        rows: &RowDraws<P>,
    ) -> EachOffer<P, f32> {
        let top = hold_each(device, top.view());
        let inverse = hold_each(device, rows.inverse_temperature.view());
        let weights = map(
            device,
            Map::<EachOffer<P, f32>, ByOffer<P>>::on(|x| x.fp(|x| x.sub(&top).mul(&inverse).exp())),
            scores.view(),
        );
        // A weight is at most one, whose bits are below bit 30.
        const { assert!(1f32.to_bits() < 1 << 30) };
        let count = hold_each(device, rows.top_k.view());
        let bound = self.search::<{ -1_i32 as u32 }>(device, 2..32, |device, tried| {
            let above = over_row!(
                device,
                ReduceOp::Sum,
                QuarterOffers,
                weights.view(),
                on,
                i32,
                |x| x.bits().rsub(tried).shr1(31).fours()
            );
            map(
                device,
                Map::<Each<P, i32>>::words(|x| x.sub(&count)),
                above.view(),
            )
        });
        let weights = Self::above(device, &weights, &bound);
        let total = over_row!(
            device,
            ReduceOp::Sum,
            QuarterOffers,
            weights.view(),
            on,
            f32,
            |x| x.fours()
        );
        let part = hold_each(device, rows.top_p.view());
        let wanted = map(
            device,
            Map::<Each<P, f32>, Packets<m![1], DrawLane<P>>>::on(|x| x.fp(|x| x.mul(&part))),
            total.view(),
        );
        let wanted = hold_each(device, bits_of(&wanted));
        let bound = self.search::<{ -1_i32 as u32 }>(device, 2..32, |device, tried| {
            let above = over_row!(
                device,
                ReduceOp::Sum,
                QuarterOffers,
                weights.view(),
                on,
                f32,
                |x| {
                    (x.bits().stash().rsub(tried).shr1(31).mul(Stash))
                        .floats()
                        .fours()
                }
            );
            map(
                device,
                Map::<Each<P, i32>>::words(|x| x.sub(&wanted)),
                bits_of(&above),
            )
        });
        Self::above(device, &weights, &bound)
    }

    /// The number of the candidate up to which the weights sum past `uniform` of their total.
    fn place(
        &self,
        device: &mut Device,
        weights: &EachOffer<P, f32>,
        uniform: &Each<P, f32>,
    ) -> Each<P, i32> {
        type Blocks<P> = m![OfferBlocks, { DrawLane<P> }];
        type Inside<P> = m![BlockOffers, { DrawLane<P> }];
        let (blocked, numbers) = (
            view::relabel::<
                DmTensorView<
                    _,
                    Chips,
                    DrawCluster<P>,
                    DrawSlice<P>,
                    m![
                        OfferBlocks,
                        BlockOffers,
                        { DrawLane<P> }
                    ],
                >,
                _,
            >(weights.view()),
            view::relabel::<
                DmTensorView<
                    _,
                    Chips,
                    DrawCluster<P>,
                    DrawSlice<P>,
                    m![
                        OfferBlocks,
                        BlockOffers,
                        { DrawLane<P> }
                    ],
                >,
                _,
            >(self.numbers.view()),
        );
        let sums = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                DrawDm<P, f32, Blocks<P>>,
                Down<
                    BlockOffers,
                    Packets<m![OfferBlocks, BlockOffers], DrawLane<P>>,
                    m![OfferBlocks],
                    DrawLane<P>,
                >,
            >::on(|x| x.fours(), |sum| sum.eights()),
            blocked.clone(),
        );
        let total = over_row!(
            device,
            ReduceOp::Sum,
            OfferBlocks,
            sums.view(),
            on,
            f32,
            |x| x.fours()
        );
        let uniform = hold_each(device, uniform.view());
        let target = map(
            device,
            Map::<Each<P, f32>, Packets<m![1], DrawLane<P>>>::on(|x| {
                x.fp(|x| x.mul(&uniform).mul1(const { 1.0 - DRAW_MARGIN }))
            }),
            total.view(),
        );
        let bits = hold_each(device, bits_of(&target));
        // SAFETY: the bits of FP32 are an I32.
        let sums = contramap::<
            DrawVrf<P, i32, Blocks<P>>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![OfferBlocks], DrawLane<P>>,
            _,
        >(device, unsafe {
            sums.view().reinterpret::<i32, Blocks<P>>()
        });
        let firsts = view::tile::<
            m![BlockOffers],
            1,
            m![OfferBlocks, BlockOffers = 1 # 16, { DrawLane<P> }],
            _,
        >(numbers.clone(), 0);
        let before = |device: &mut Device, tried: &DrawVrf<P, i32, DrawLane<P>>| {
            over_row!(
                device,
                ReduceOp::Sum,
                OfferBlocks,
                firsts.clone(),
                words,
                f32,
                |x| x.sub(tried).shr1(31).mul(&sums).floats().fours()
            )
        };
        let block = self.search::<0>(device, 20..28, |device, tried| {
            let sum = before(device, tried);
            map(
                device,
                Map::<Each<P, i32>>::words(|x| x.rsub(&bits)),
                bits_of(&sum),
            )
        });
        let block = hold_each(device, block.view());
        // What of the target is left for the block.
        let sum = before(device, &block);
        let target = hold_each(device, target.view());
        let left = map(
            device,
            Map::<Each<P, f32>, Packets<m![1], DrawLane<P>>>::on(|x| x.fp(|x| x.rsub(&target))),
            sum.view(),
        );
        let bits = hold_each(device, bits_of(&left));

        // The weights of that block, in every slice of the row.
        let is_block = map(
            device,
            Map::<DrawDm<P, i32, Blocks<P>>>::words(|x| x.xor(&block).rsub(0).sar(31).plus(1)),
            firsts,
        );
        let is_block = contramap::<
            DrawVrf<P, i32, Blocks<P>>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![OfferBlocks], DrawLane<P>>,
            _,
        >(device, is_block.view());
        let inside = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                DmTensor<i32, Chips, DrawCluster<P>, DrawSum<P>, Inside<P>>,
                Down<
                    OfferBlocks,
                    Packets<m![BlockOffers, OfferBlocks], DrawLane<P>>,
                    m![BlockOffers],
                    DrawLane<P>,
                    true,
                >,
            >::on(|x| x.bits().mul(&is_block).fours(), |x| x.eights()),
            blocked,
        );
        let inside: DrawDm<P, i32, Inside<P>> = view::relabel(inside);
        let inside = contramap::<
            DrawVrf<P, i32, Inside<P>>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![BlockOffers], DrawLane<P>>,
            _,
        >(device, inside.view());
        let places = map(
            device,
            Map::<DrawDm<P, i32, Inside<P>>>::words(|x| {
                x.and(const { BlockOffers::SIZE as i32 - 1 })
            }),
            view::tile::<
                m![OfferBlocks],
                1,
                m![OfferBlocks = 1 # 16, BlockOffers, { DrawLane<P> }],
                _,
            >(numbers, 0),
        );
        let place = self.search::<0>(device, 28..32, |device, tried| {
            let sum = reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    Each<P, f32>,
                    Down<BlockOffers, Packets<m![BlockOffers], DrawLane<P>>, m![1], DrawLane<P>>,
                >::words(
                    |x| x.sub(tried).shr1(31).mul(&inside).floats().fours(),
                    |sum| sum.eights(),
                ),
                places.view(),
            );
            map(
                device,
                Map::<Each<P, i32>>::words(|x| x.rsub(&bits)),
                bits_of(&sum),
            )
        });
        map(
            device,
            Map::<Each<P, i32>>::words(|x| x.add(&block)),
            place.view(),
        )
    }

    /// The token of each row: the drawn one, or the first of its best where it draws none.
    fn draw(
        &self,
        device: &mut Device,
        (scores, tokens): (&EachOffer<P, f32>, &EachOffer<P, i32>),
        rows: &RowDraws<P>,
    ) -> Each<P, i32> {
        /// `of` where `mask` is all ones, and zero elsewhere.
        fn only<P: Phase<{ FLASH }>>(
            device: &mut Device,
            mask: &EachOffer<P, i32>,
            of: DmTensorView<
                '_,
                i32,
                Chips,
                DrawCluster<P>,
                DrawSlice<P>,
                m![QuarterOffers, { DrawLane<P> }],
            >,
        ) -> EachOffer<P, i32> {
            zip_with(
                device,
                ZipWith::<EachOffer<P, i32>, Interleave<m![QuarterOffers]>>::words(|pair| {
                    pair.zip_and()
                }),
                (mask.view(), of),
            )
        }
        let top = over_row!(
            device,
            ReduceOp::Max,
            QuarterOffers,
            scores.view(),
            on,
            f32,
            |x| x.fours()
        );
        let weights = self.weigh(device, (scores, &top), rows);
        let place = self.place(device, &weights, &rows.uniform);
        let place = hold_each(device, place.view());
        let is_place = map(
            device,
            Map::<EachOffer<P, i32>>::words(|x| x.xor(&place).sub(1).sar(31)),
            self.numbers.view(),
        );
        // SAFETY: the bits of FP32 are an I32.
        let weight = only(device, &is_place, unsafe { weights.view().reinterpret() });
        let weight = over_row!(
            device,
            ReduceOp::Sum,
            QuarterOffers,
            weight.view(),
            words,
            i32,
            |x| x.fours()
        );
        let drawn = only(device, &is_place, tokens.view());
        let drawn = over_row!(
            device,
            ReduceOp::Sum,
            QuarterOffers,
            drawn.view(),
            words,
            i32,
            |x| x.fours()
        );
        // Tokens counted down to one, so that the highest is the first.
        let down = map(
            device,
            Map::<EachOffer<P, i32>>::words(|x| x.rsub(const { LAST_TOKEN + 1 })),
            tokens.view(),
        );
        let top = hold_each(device, bits_of(&top));
        let is_top = map(
            device,
            Map::<EachOffer<P, i32>, ByOffer<P>>::on(|x| {
                (x.bits().xor(&top).stash().shr(1).or(Stash).and(i32::MAX))
                    .sub(1)
                    .sar(31)
            }),
            scores.view(),
        );
        let best = only(device, &is_top, down.view());
        let best = over_row!(
            device,
            ReduceOp::Max,
            QuarterOffers,
            best.view(),
            words,
            i32,
            |x| x.fours()
        );
        let best = map(
            device,
            Map::<Each<P, i32>>::words(|x| x.rsub(const { LAST_TOKEN + 1 })),
            best.view(),
        );
        // A place without weight is where the sums rounded the last one off.
        let drawn = where_positive(device, weight.view(), (&drawn, &best));
        where_positive(device, bits_of(&rows.inverse_temperature), (&drawn, &best))
    }
}

/// The part of the total weight that no draw reaches: more than its sums round off.
const DRAW_MARGIN: f32 = 1e-5;

/// What the scores of a block take, a quarter of its entries on each slice of a row.
type MaskTile = ScoreDm<f32, m![BlockEntries % 32]>;
type MaskRegister = VrfTensor<f32, Chips, WaveCluster, ScoreSlice, m![BlockEntries % 32]>;
type TurnTile = AttendDm<f32, m![Outputs, Planes]>;
/// A block of coarse entries as each cluster reads it once.
type OnceRows = DmTensor<
    f8e4m3,
    Chips,
    m![Halves],
    m![1 # 4, BlockEntries % 16, Dim / 128],
    m![BlockEntries / 16, Dim % 128],
>;

/// A block of entries as it lands: each cluster's own where its rows read one pool, else each row's.
struct LandedBlock {
    once: OnceRows,
    rows: EntryRows,
    mask: MaskTile,
}

impl LandedBlock {
    fn new() -> Self {
        Self {
            once: alloc(),
            rows: alloc(),
            mask: alloc(),
        }
    }

    fn hold(&self, device: &mut Device, shared: bool) -> (EntryTile, MaskRegister) {
        let entries = if shared {
            Self::from_once(device, &self.once)
        } else {
            by_halves(device, &self.rows)
        };
        (entries, hold_mask(device, &self.mask))
    }
}

/// Where a wave lands before its turn: its queries, the angles that turn its outputs, the last rows
/// of its sliding window with their mask, and the first block past them.
struct Landing {
    queries: HeadBursts,
    turn: (TurnTile, TurnTile),
    window: EntryRows,
    mask: MaskTile,
    block: LandedBlock,
}

/// What the attention of a layer reads beside its queries and the rows that they attend.
struct Attending<'a, P: Phase<{ FLASH }>> {
    /// The cached rows of the layer, and of the two layers of its fine pool.
    lane: HbmTensor<f8e4m3, Chips, m![{ Symbol<LaneRows<{ FLASH }, P>> }, Dim]>,
    pair: HbmTensor<f8e4m3, Chips, m![{ Symbol<PairRows<{ FLASH }, P>> }, Dim]>,
    plan: &'a Plan<{ FLASH }, P>,
    sink: HeadDm,
    /// Whether the cached rows of the layer take scale 16 instead of 8.
    halved: bool,
    bits: WaveBits,
    reach: Reach,
}

impl<'a, P: Phase<{ FLASH }>> Attending<'a, P> {
    fn load(
        device: &mut Device,
        attn: &Attention<{ FLASH }, { Quantization::FP8_BLOCK }, (Every, Dram)>,
        (layer, fine): (usize, usize),
        pool: &Pool<{ FLASH }, P>,
        plan: &'a Plan<{ FLASH }, P>,
    ) -> Self {
        let sink = contramap::<
            DmTensor<f32, Chips, WaveCluster, AttendSum, m![Hds]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &layer_of(&attn.attn_sink, layer));
        let sink = map(
            device,
            Map::<HeadDm, Packets<m![Hds / 8], m![Hds % 8], Turned<m![Hds], m![1 # 8]>>>::on(|x| x),
            sink.view(),
        );
        Self {
            lane: layer_of(&pool.lanes, layer),
            pair: layer_of(&pool.pairs, fine),
            plan,
            sink,
            halved: layer_of(&attn.kv_scale_is16, layer).extent::<m![Lane]>() != 0,
            bits: WaveBits::of(plan),
            reach: Reach::of(plan),
        }
    }

    /// Lands wave `at`, all but its first block. The gather comes last: a transfer waits for the one
    /// before it, so what follows runs beside the gather as long as it moves nothing itself.
    fn land<B: AxisName>(
        &self,
        device: &mut Device,
        queries: &HbmTensor<f8e4m3, Chips, m![{ OwnRows<P> }, Hds, Dim]>,
        back: &Rotation<Rows<{ FLASH }, P>, Dim>,
        at: usize,
        into: &mut Landing,
    ) {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (wave(queries, at), into.queries.view_mut()),
        );
        land_turn(device, &back.cos, at, &mut into.turn.0);
        land_turn(device, &back.sin, at, &mut into.turn.1);
        self.mask::<B>(device, (at, 0), &mut into.mask);
        let offsets = wave_of::<Rows<{ FLASH }, P>, _, m![BlockEntries]>(&self.plan.window, at);
        flat_map::<EntryRows, Keyed<m![{ Symbol<LaneRows<{ FLASH }, P>> }], m![Dim]>, _>(
            device,
            (&self.lane, &offsets, into.window.view_mut()),
        );
    }

    /// What the scores of block `block` of wave `at` take, of the `B` that it attends.
    fn mask<B: AxisName>(&self, device: &mut Device, at: (usize, usize), into: &mut MaskTile) {
        type Of<P> = Rows<{ FLASH }, P>;
        let mask = if const { B::SIZE == NearBlocks::SIZE } {
            block_of::<Of<P>, ReachBlocks, _, m![WaveRows, BlockEntries]>(
                &self.plan.coarse_mask,
                at,
            )
        } else {
            block_of::<Of<P>, AttendBlocks, _, m![WaveRows, BlockEntries]>(&self.plan.fine_mask, at)
        };
        contramap::<_, { Transport::Tdma }, (), _>(device, (mask.view(), into.view_mut()));
    }

    /// Lands block `block` of the `B` blocks of wave `at`, past the window: of the coarse entries, or
    /// of the fine ones that its rows chose.
    fn land_block<B: AxisName>(
        &self,
        device: &mut Device,
        chosen: &Attended<i32, Rows<{ FLASH }, P>>,
        (at, block): (usize, usize),
        into: &mut LandedBlock,
    ) {
        type Of<P> = Rows<{ FLASH }, P>;
        type Lanes<P> = m![{ Symbol<LaneRows<{ FLASH }, P>> }];
        self.mask::<B>(device, (at, block), &mut into.mask);
        if const { B::SIZE != NearBlocks::SIZE } {
            let offsets =
                block_of::<Of<P>, AttendBlocks, _, m![WaveRows, BlockEntries]>(chosen, (at, block));
            flat_map::<EntryRows, Keyed<m![{ Symbol<PairRows<{ FLASH }, P>> }], m![Dim]>, _>(
                device,
                (&self.pair, &offsets, into.rows.view_mut()),
            );
        } else if self.bits.shares(at) {
            let offsets = block_of::<Of<P>, CoarseBlocks, _, m![Halves, BlockEntries]>(
                &self.plan.coarse_shared,
                (at, block - 1),
            );
            flat_map::<OnceRows, Keyed<Lanes<P>, m![Dim]>, _>(
                device,
                (&self.lane, &offsets, into.once.view_mut()),
            );
        } else {
            let offsets = block_of::<Of<P>, CoarseBlocks, _, m![WaveRows, BlockEntries]>(
                &self.plan.coarse,
                (at, block - 1),
            );
            flat_map::<EntryRows, Keyed<Lanes<P>, m![Dim]>, _>(
                device,
                (&self.lane, &offsets, into.rows.view_mut()),
            );
        }
    }

    /// Attends over what `see` shows the queries of a wave, and turns the outputs by `turn`.
    fn attend<B: AxisName>(
        &self,
        device: &mut Device,
        queries: &QueryTile,
        (cos, sin): &(TurnRegister, TurnRegister),
        see: impl FnOnce(&mut Device, &mut Seen<'_, B>),
    ) -> AttendDm<f8e4m3, m![Hds, Dim % 128]> {
        let mut seen = Seen::<B> {
            queries,
            values: alloc::<ValueTile<B>>(),
            scores: alloc::<ScoreTile<B>>(),
        };
        see(device, &mut seen);
        let (values, scores) = (seen.values, seen.scores);
        // The engine takes its factors as constants, so each scale has a pass of its own.
        let (probs, inverse) = if self.halved {
            let scale = const { Shares::over(0.5) };
            softmax(device, &scores, &self.sink, scale)
        } else {
            let scale = const { Shares::over(1.0) };
            softmax(device, &scores, &self.sink, scale)
        };
        let mut out = alloc::<AttendDm<f8e4m3, m![Hds / 32, Hds % 32, TurnHalves, Dim % 64]>>();

        #[unroll]
        for half in 0..2 {
            // SAFETY: `probs` holds both halves of the heads; broadcast across each row's four slices.
            let probs = view::tile::<
                m![Hds / 32],
                1,
                m![
                    Hds / 32 = 1 # 2,
                    Hds % 32 / 8,
                    Hds % 8,
                    B,
                    BlockEntries % 32
                ],
                _,
            >(
                view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        WaveCluster,
                        ScoreSlice,
                        m![Hds / 32, Hds % 32 / 8, Hds % 8, B, BlockEntries % 32],
                    >,
                    _,
                >(probs.view()),
                half,
            );
            let shares = contramap::<
                ShareRegister<B>,
                { Transport::Switch(Tu::Sub) },
                Packets<
                    m![Hds % 8, Hds % 32 / 8, B, BlockEntries / 32],
                    m![BlockEntries % 32],
                    m![BlockEntries % 32],
                    m![Hds % 8, Hds % 32 / 8, B],
                    m![BlockEntries % 32],
                >,
                _,
            >(
                device,
                (
                    probs,
                    SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: 1,
                    },
                ),
            );
            // SAFETY: every slice of a row holds its inverse sum.
            let inverse = contramap::<
                InverseRegister,
                { Transport::Direct(Tu::Sub) },
                Packets<m![Hds % 32 / 8], m![Hds % 8]>,
                _,
            >(
                device,
                view::tile::<m![Hds / 32], 1, m![Hds / 32 = 1 # 2, Hds % 32], _>(
                    view::relabel::<
                        DmTensorView<_, Chips, WaveCluster, AttendSlice, m![Hds / 32, Hds % 32]>,
                        _,
                    >(inverse.view()),
                    half,
                ),
            );
            let low = weigh::<f8e4m3, B>(device, &values, (&shares, &inverse), FP8_MAX, 0);
            contramap::<
                AttendDm<f8e4m3, m![Hds % 32, Dim % 64]>,
                { Transport::Direct(Tu::Main) },
                Packets<m![Hds % 32, Dim % 64 / 32], m![Dim % 32]>,
                _,
            >(
                device,
                (
                    low.view(),
                    view::tile::<
                        m![TurnHalves],
                        1,
                        m![Hds / 32 = 1 #{!} 2, Hds % 32, TurnHalves = 1 #{!} 2, Dim % 64],
                        _,
                    >(
                        view::tile::<
                            m![Hds / 32],
                            1,
                            m![Hds / 32 = 1 #{!} 2, Hds % 32, TurnHalves, Dim % 64],
                            _,
                        >(out.view_mut(), half),
                        0,
                    ),
                ),
            );
            let high = weigh::<bf16, B>(device, &values, (&shares, &inverse), BF16_MAX, 1);
            let high: AttendDm<bf16, m![Hds % 32, TurnTerms, Planes]> = view::relabel(high);
            let into = view::relabel::<
                DmTensorViewMut<
                    _,
                    Chips,
                    WaveCluster,
                    AttendSlice,
                    m![Hds / 32 = 1 #{!} 2, Hds % 32, TurnHalves = 1 #{!} 2, Outputs, Planes],
                >,
                _,
            >(view::tile::<
                m![TurnHalves],
                1,
                m![Hds / 32 = 1 #{!} 2, Hds % 32, TurnHalves = 1 #{!} 2, Dim % 64],
                _,
            >(
                view::tile::<
                    m![Hds / 32],
                    1,
                    m![Hds / 32 = 1 #{!} 2, Hds % 32, TurnHalves, Dim % 64],
                    _,
                >(out.view_mut(), half),
                1,
            ));
            zip_with(
                device,
                ZipWith::<
                    AttendDm<f8e4m3, m![Hds % 32, Outputs, Planes]>,
                    Unzip<TurnTerms, m![Hds % 32, Outputs], m![Planes / 16], 16>,
                >::eights(|x| {
                    x.fp(|x| x.mul(cos, ()).mul1((), sin).zip_add())
                        .max(-FP8_MAX)
                        .min(FP8_MAX)
                }),
                (high.view(), into),
            );
        }
        view::relabel(out)
    }
}

/// The queries of a wave, and what they have seen of the `B` blocks that they attend.
struct Seen<'a, B: AxisName> {
    queries: &'a QueryTile,
    values: ValueTile<B>,
    scores: ScoreTile<B>,
}

impl<B: AxisName> Seen<'_, B> {
    /// Leaves every block unseen: its entries take no share, whatever they are.
    fn clear(&mut self, device: &mut Device) {
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            (Fill::<0>, self.values.view_mut()),
        );
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            (Fill::<{ LOWEST_SCORE.to_bits() }>, self.scores.view_mut()),
        );
    }

    /// Scores `entries` as block `at`, with what `mask` adds.
    fn see(&mut self, device: &mut Device, entries: &EntryTile, mask: &MaskRegister, at: usize) {
        Self::turn_values(device, entries, &mut self.values, at);
        let keys =
            contramap::<KeyRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, entries.view());
        score(
            device,
            (self.queries, &keys),
            mask,
            SCORE_SCALE,
            &mut self.scores,
            at,
        );
    }
}

/// Half of a chip's rows. The rows of one half travel between the chips while those of the other
/// compute, so what holds both keeps the halves apart at compile time.
#[derive(Clone, Copy)]
struct Part {
    at: usize,
    /// Its live rows.
    rows: usize,
}

impl Part {
    const COUNT: usize = 2;

    fn of<P: Phase<{ FLASH }>>(rows: usize, at: usize) -> Self {
        let most = const { P::ROWS / Self::COUNT };
        let rows = if at == 0 {
            rows.min(most)
        } else {
            rows.max(most) - most
        };
        Self { at, rows }
    }

    fn waves(self) -> usize {
        self.rows.div_ceil(WaveRows::SIZE)
    }

    /// Runs of `N` rows of a chip that come before those of the part.
    fn past<P: Phase<{ FLASH }>, const N: usize>(self) -> usize {
        self.at * const { P::ROWS / Self::COUNT / N }
    }
}

/// The chips that hold the same rows after a swap: one of each switch.
type Swappers = m![2, { InHalf }];
/// Rows that a chip and the one that it swaps with have.
type Swapped<D, R, W> = HbmTensor<D, Swappers, m![{ Half }, { R }, { W }]>;

/// The weights of a [`Site`].
struct SiteWeights {
    weight: WaveDm<bf16, m![Mixes, Str, Hid % 128]>,
    scale: SiteDm<m![Mixes]>,
    base: SiteDm<m![Mixes]>,
    gain: WaveDm<bf16, m![Hid % 128]>,
}

impl SiteWeights {
    fn new() -> Self {
        Self {
            weight: alloc(),
            scale: alloc(),
            base: alloc(),
            gain: alloc(),
        }
    }

    fn load(&mut self, device: &mut Device, site: &Site<{ FLASH }, (Every, Dram)>, layer: usize) {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (layer_of(&site.weight, layer).view(), self.weight.view_mut()),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (layer_of(&site.scale, layer).view(), self.scale.view_mut()),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (layer_of(&site.base, layer).view(), self.base.view_mut()),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (layer_of(&site.norm, layer).view(), self.gain.view_mut()),
        );
    }
}

/// Where `wq_b` lies, the rows of a wave as they land there, then in its registers.
type QCl = m![QOut / 16384];
type QSl = m![QOut % 16384 / 512, Low / 128];
type QSum = m![QOut % 16384 / 512, WaveRows % 64 / 8];
type QWt = DmTensor<f8e4m3, Chips, QCl, QSl, m![QOut % 512 / 128, QOut % 128, Low % 128]>;
type QSc = DmTensor<f32, Chips, QCl, QSl, m![QOut % 512 / 128, 1 # 8]>;
type QScVrf = VrfTensor<f32, Chips, QCl, QSl, m![QOut % 512 / 128, 1 # 8]>;
type QAct =
    DmTensor<f8e4m3, Chips, QCl, m![QOut % 16384 / 512, { PairedSlice<Low> }], PairedRows<Low>>;
type QTrf = TrfTensor<
    f8e4m3,
    Chips,
    QCl,
    QSl,
    m![WaveRows % 8],
    m![Low % 128 / 64, WaveRows / 8, Low % 64],
>;

/// The weight of `wq_b`: its codes and their scales.
struct QueryWeight {
    codes: QWt,
    scales: QScVrf,
}

impl QueryWeight {
    fn load(
        device: &mut Device,
        attn: &Attention<{ FLASH }, { Quantization::FP8_BLOCK }, (Every, Dram)>,
        layer: usize,
    ) -> Self {
        let wq_b = &attn.wq_b;
        let codes =
            contramap::<QWt, { Transport::Tdma }, (), _>(device, &layer_of(&wq_b.codes, layer));
        let scales =
            contramap::<QSc, { Transport::Tdma }, (), _>(device, &layer_of(&wq_b.scales, layer));
        let scales = contramap::<
            QScVrf,
            { Transport::Direct(Tu::Sub) },
            Packets<m![QOut % 512 / 128], m![1 # 8]>,
            _,
        >(device, scales.view());
        Self { codes, scales }
    }
}

/// The weights of an attention up to its queries.
struct Opening {
    wq_a: Projection<Hid, Low>,
    wkv: Projection<Hid, Dim>,
    wq_b: QueryWeight,
}

impl Opening {
    fn load(
        device: &mut Device,
        attn: &Attention<{ FLASH }, { Quantization::FP8_BLOCK }, (Every, Dram)>,
        layer: usize,
    ) -> Self {
        Self {
            wq_a: Projection::load(
                device,
                &layer_of(&attn.wq_a.codes, layer),
                &layer_of(&attn.wq_a.scales, layer),
            ),
            wkv: Projection::load(
                device,
                &layer_of(&attn.wkv.codes, layer),
                &layer_of(&attn.wkv.scales, layer),
            ),
            wq_b: QueryWeight::load(device, attn, layer),
        }
    }
}

/// Half the heads on each cluster, a head on eight slices, then eight rows of it on each.
type FormCluster = m![IdxOut / 4096];
type FormSlice = m![IdxOut % 4096 / 128, Low / 128];
type FormRow = m![IdxOut % 4096 / 128, WaveRows % 64 / 8];

/// What forms the index queries of a layer with a fine pool: the weight of each head, the
/// projection, and the Hadamard matrix that a query is spread over.
struct Forming {
    heads: PanelWeight<Hds>,
    codes: DmTensor<f8e4m3, Chips, FormCluster, FormSlice, m![IdxOut % 128, Low % 128]>,
    scales: VrfTensor<f32, Chips, FormCluster, FormSlice, m![1 # 8]>,
    mix: DmTensor<bf16, Chips, FormCluster, FormRow, m![Seq % 2, Seq / 2, Idx]>,
}

impl Forming {
    fn load<P: Phase<{ FLASH }>>(device: &mut Device, model: &Model<P>, fine: usize) -> Self {
        let weights = &model.layers.fine;
        let heads = load_panel(device, &layer_of(&weights.wp, fine));
        let codes = contramap::<
            DmTensor<f8e4m3, Chips, FormCluster, FormSlice, m![IdxOut % 128, Low % 128]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &layer_of(&weights.wq_b.codes, fine));
        let scales = contramap::<
            DmTensor<f32, Chips, FormCluster, FormSlice, m![1 # 8]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &layer_of(&weights.wq_b.scales, fine));
        let scales = contramap::<
            VrfTensor<f32, Chips, FormCluster, FormSlice, m![1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![1], m![1 # 8]>,
            _,
        >(device, scales.view());
        // SAFETY: only the names of the rows change. Keys are read with their rows in turn, so the
        // query, whose first half the contraction writes from the even names, has to be as well.
        let hadamard: HbmTensor<bf16, Chips, m![Seq % 2, Seq / 2, Idx]> = unsafe {
            (model.selection.hadamard)
                .view()
                .reshape::<Chips, m![Seq % 2, Seq / 2, Idx]>()
                .alias()
        };
        Self {
            heads,
            codes,
            scales,
            mix: spread_mix(device, &hadamard),
        }
    }
}

impl Part {
    /// Wave `at` of `part` of `rows`, to write while the other part is read.
    fn part_wave_mut<P: Phase<{ FLASH }>, D: MaterializableScalar, E: Cells>(
        self,
        rows: &mut HbmTensor<D, Chips, m![{ OwnRows<P> }, { E }]>,
        at: usize,
    ) -> HbmTensorViewMut<
        '_,
        D,
        Chips,
        m![
            RowHalves = 1 #{!} 2,
            { PartRows<P> } / 128 = 1 #{!} ({ PartRows<P> } / 128),
            WaveRows,
            { E }
        ],
    > {
        // SAFETY: waves are contiguous.
        view::tile::<m![{ PartRows<P> } / 128], 1, _, _>(
            view::tile::<
                m![RowHalves],
                1,
                m![RowHalves = 1 #{!} 2, { PartRows<P> } / 128, WaveRows, { E }],
                _,
            >(
                view::relabel::<
                    HbmTensorViewMut<
                        _,
                        Chips,
                        m![RowHalves, { PartRows<P> } / 128, WaveRows, { E }],
                    >,
                    _,
                >(rows.view_mut()),
                self.at,
            ),
            at,
        )
    }
}

impl SiteWeights {
    /// One over the root mean square of each row over every stream.
    fn stream_rms(device: &mut Device, streams: &HeldWave<'_>) -> SumDm<m![WaveRows % 8, 1 # 8]> {
        let parts = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                WaveDm<f32, m![WaveRows % 8, 1 # 8]>,
                Along<
                    JoinedPart,
                    Packets<m![WaveRows % 8, JoinedPart / 8], m![JoinedPart % 8]>,
                    m![WaveRows % 8],
                >,
            >::on(
                |x| {
                    x.fours()
                        .square()
                        .mul1(const { 1.0 / (Str::SIZE * Hid::SIZE) as f32 })
                },
                |sum| sum.pad(),
            ),
            view::relabel::<
                DmTensorView<
                    _,
                    Chips,
                    WaveCluster,
                    WaveSlice,
                    m![RowWaves = 1 # 4, WaveRows % 8, JoinedPart],
                >,
                _,
            >(streams.clone()),
        );
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                SumDm<m![WaveRows % 8, 1 # 8]>,
                Slices<Packets<m![WaveRows % 8], m![1 # 8]>>,
            >::after(|x| x.first().add(RMS_EPSILON).rsqrt().pad()),
            parts.view(),
        )
    }

    /// The weights of a site for each row, before its scale and base.
    fn site_logits(device: &mut Device, streams: &HeldWave<'_>, weight: &SiteWeight) -> LogitTile {
        let inverse = SiteWeights::stream_rms(device, streams);
        let inverse = contramap::<
            VrfTensor<f32, Chips, WaveCluster, WaveSum, m![WaveRows % 8, 1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![WaveRows % 8], m![1 # 8]>,
            _,
        >(device, inverse.view());
        contract(
            device,
            Contract::<
                LogitTile,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![WaveRows % 8, Str, Hid % 128 / 16], m![Hid % 16]>,
                    Packets<m![WaveRows % 8, Str, Hid % 128 / 16, Mixes / 8], m![Hid % 16]>,
                    Packets<m![WaveRows % 8, Mixes / 8], m![1]>,
                    Packets<m![WaveRows % 8, Mixes / 8], m![Mixes % 8]>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.reduce_slices::<{ ReduceOp::Sum }, _, m![WaveRows % 8, Mixes / 8]>()
                    .plain()
                    .fp(|x| x.mul(&inverse))
            }),
            (streams.clone(), weight, ()),
        )
    }
}

impl SiteWeights {
    /// The streams, and the branch after them, mixed back into the streams of each row.
    fn spread(
        device: &mut Device,
        terms: &TermsTile,
        weights: &SpreadTile,
        (held, slot): (&mut HeldStreams, usize),
    ) {
        let mut turned = alloc::<WaveDm<bf16, m![WaveRows % 8, Str, SiteTerms # 16]>>();
        #[unroll]
        for half in 0..2 {
            let from = view::tile::<
                m![SiteTerms / 4],
                1,
                m![WaveRows % 8, SiteTerms / 4 = 1 # 2, SiteTerms % 4, Str],
                _,
            >(weights.view(), half);
            // SAFETY: the padding follows the terms.
            let into = view::tile::<
                m![SiteTerms / 4],
                1,
                m![
                    WaveRows % 8,
                    Str,
                    SiteTerms / 4 = 1 #{!} 4,
                    SiteTerms % 4
                ],
                _,
            >(
                view::relabel::<
                    DmTensorViewMut<
                        _,
                        Chips,
                        WaveCluster,
                        WaveSlice,
                        m![
                            WaveRows % 8,
                            Str,
                            SiteTerms / 4 #{!} 4,
                            SiteTerms % 4
                        ],
                    >,
                    _,
                >(turned.view_mut()),
                half,
            );
            map(
                device,
                Map::<
                    WaveDm<bf16, m![WaveRows % 8, Str, SiteTerms % 4]>,
                    Packets<
                        m![WaveRows % 8, SiteTerms % 4],
                        m![Str # 8],
                        Turned<m![WaveRows % 8, Str], m![SiteTerms % 4]>,
                    >,
                    { Tu::Sub },
                >::on(|x| x),
                (from, into),
            );
        }
        // SAFETY: the streams, then the branch, are the leading terms.
        let weights = contramap::<
            TrfTensor<
                bf16,
                Chips,
                WaveCluster,
                WaveSlice,
                m![Str],
                m![WaveRows % 8, SiteInputs # 16],
            >,
            { Transport::Direct(Tu::Sub) },
            Packets<m![Str, WaveRows % 8], m![SiteInputs # 16]>,
            _,
        >(
            device,
            view::relabel::<
                DmTensorView<
                    _,
                    Chips,
                    WaveCluster,
                    WaveSlice,
                    m![WaveRows % 8, Str, SiteInputs # 16],
                >,
                _,
            >(turned.view()),
        );
        contract(
            device,
            Contract::<
                StreamTile,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![WaveRows % 8, Hid % 128 / 32, SiteInputs, Hid % 32 / 16],
                        m![Hid % 16],
                    >,
                    Packets<m![WaveRows % 8, Hid % 128 / 32, SiteInputs], m![Hid % 32]>,
                    Packets<m![WaveRows % 8, Hid % 128 / 32], m![Hid % 32]>,
                    Packets<m![WaveRows % 8, Hid % 128 / 32, Str, Hid % 32 / 8], m![Hid % 8]>,
                >,
            >::new(LaneMode::Sequential),
            (
                terms.view(),
                &weights,
                view::tile::<
                    m![RowWaves],
                    1,
                    m![
                        RowWaves = 1 #{!} 4,
                        WaveRows % 8,
                        Str,
                        Hid % 128
                    ],
                    _,
                >(held.view_mut(), slot),
            ),
        );
    }
}

impl SiteWeights {
    /// The weights of each row's streams into the branch, then those of the branch and of the streams
    /// back, the latter scaled until every source and every stream sums to one.
    fn balance(
        device: &mut Device,
        logits: &SiteDm<m![Mixes]>,
    ) -> (SiteDm<m![Str # 8]>, SiteDm<m![SiteTerms, Str]>) {
        let groups = view::relabel::<
            DmTensorView<_, Chips, m![TileRows / 256], m![TileRows % 256], m![SiteGroups, Str]>,
            _,
        >(logits.view());
        let gather = map(
            device,
            Map::<SiteDm<m![Str # 8]>, Packets<m![1], m![Str # 8]>>::on(|x| {
                x.first().sigmoid().add(RMS_EPSILON).pad()
            }),
            view::tile::<m![SiteGroups], 1, m![SiteGroups = 1 # 6, Str], _>(groups.clone(), 0),
        );
        let mut spread = alloc::<SiteDm<m![SiteTerms, Str]>>();
        map(
            device,
            Map::<SiteDm<m![Str]>, Packets<m![1], m![Str # 8], m![Str]>>::on(|x| {
                x.first().sigmoid().mul1(2.0).pad()
            }),
            (
                view::tile::<m![SiteGroups], 1, m![SiteGroups = 1 # 6, Str], _>(groups.clone(), 1),
                view::tile::<m![SiteTerms], 1, m![SiteTerms = 1 #{!} 8, Str], _>(
                    spread.view_mut(),
                    Str::SIZE,
                ),
            ),
        );
        let streams = view::tile::<m![SiteGroups], 4, m![SiteGroups = 4 # 6, Str], _>(groups, 2);
        let streams = contramap::<
            SiteDm<m![SiteGroups = 4, Str]>,
            { Transport::Direct(Tu::Main) },
            Packets<m![SiteGroups = 4], m![Str # 8], m![Str]>,
            _,
        >(device, streams);
        let streams: SiteDm<m![Sources, Str]> = view::relabel(streams);
        let top: SourceScale = reduce(
            device,
            Reduce::<{ ReduceOp::Max }, SourceScale, OverStreams>::on(
                |x| x.first(),
                |max| max.pad(),
            ),
            streams.view(),
        );
        let total: SourceScale = reduce(
            device,
            Reduce::<{ ReduceOp::Sum }, SourceScale, OverStreams>::on(
                |x| x.first().sub(&top).exp(),
                |sum| sum.pad(),
            ),
            streams.view(),
        );
        let shares = map(
            device,
            Map::<SiteDm<m![Sources, Str]>, Packets<m![Sources], m![Str # 8], m![Str]>>::on(|x| {
                x.first()
                    .sub(&top)
                    .exp()
                    .div(&total)
                    .pad()
                    .plus(RMS_EPSILON)
            }),
            streams.view(),
        );
        const SHARE: f32 = RMS_EPSILON / Sources::SIZE as f32;
        let mut stream: StreamScale = reduce(
            device,
            Reduce::<{ ReduceOp::Sum }, StreamScale, OverSources>::on(
                |x| x.first().add(SHARE),
                |sum| sum.rdiv(1.0f32).pad(),
            ),
            shares.view(),
        );
        let mut source: SourceScale = reduce(
            device,
            Reduce::<{ ReduceOp::Sum }, SourceScale, OverStreams>::on(
                |x| x.first().mul1(&stream).add(SHARE),
                |sum| sum.rdiv(1.0f32).pad(),
            ),
            shares.view(),
        );
        let next_stream = |device: &mut Device, stream: &StreamScale, source: &SourceScale| {
            reduce(
                device,
                Reduce::<{ ReduceOp::Sum }, StreamScale, OverSources>::on(
                    |x| x.first().mul(source).mul1(stream).add(SHARE),
                    |sum| sum.rdiv(stream).pad(),
                ),
                shares.view(),
            )
        };
        #[unroll]
        for _ in 2..BALANCE_ROUNDS {
            stream = next_stream(device, &stream, &source);
            source = reduce(
                device,
                Reduce::<{ ReduceOp::Sum }, SourceScale, OverStreams>::on(
                    |x| x.first().mul(&source).mul1(&stream).add(SHARE),
                    |sum| sum.rdiv(&source).pad(),
                ),
                shares.view(),
            );
        }
        let stream = next_stream(device, &stream, &source);
        let into = view::relabel::<
            DmTensorViewMut<
                _,
                Chips,
                m![TileRows / 256],
                m![TileRows % 256],
                m![Sources #{!} 8, Str],
            >,
            _,
        >(spread.view_mut());
        map(
            device,
            Map::<SiteDm<m![Sources, Str]>, Packets<m![Sources], m![Str # 8], m![Str]>>::on(|x| {
                x.first().mul(&source).mul1(&stream).pad()
            }),
            (shares.view(), into),
        );
        (gather, spread)
    }
}

impl<P: Phase<{ FLASH }>> Model<P> {
    /// Copies the embedding of each of the first `live` tokens into every stream of its row.
    fn embed<R: AxisName>(
        device: &mut Device,
        table: &HbmTensor<bf16, Chips, m![{ Symbol<Vocabulary<{ FLASH }>> }, Hid]>,
        tokens: &Ids<R>,
        live: usize,
        streams: &mut HbmTensor<bf16, Chips, m![R, Str, Hid]>,
    ) {
        type Tile =
            DmTensor<bf16, Chips, m![EmbedRows / 32], m![EmbedRows % 32, Hid / 512], m![Hid % 512]>;
        let offsets = row_offsets(
            device,
            tokens,
            const { (Hid::SIZE * size_of::<bf16>()) as i32 },
        );
        for tile in 0..live.div_ceil(EmbedRows::SIZE) {
            // SAFETY: tiles are contiguous.
            let at = view::tile::<m![R / 64], 1, m![R / 64 = 1 # (R / 64), EmbedRows], _>(
                view::relabel::<HbmTensorView<_, Chips, m![R / 64, EmbedRows]>, _>(offsets.view()),
                tile,
            );
            let rows = flat_map::<Tile, Keyed<Symbol<Vocabulary<{ FLASH }>>, m![Hid]>, _>(
                device,
                (table.view(), at),
            );
            #[unroll]
            for stream in 0..Str::SIZE {
                // SAFETY: tiles are contiguous.
                let into = view::tile::<
                    m![Str],
                    1,
                    m![
                        R / 64 = 1 #{!} (R / 64),
                        EmbedRows,
                        Str = 1 #{!} 4,
                        Hid
                    ],
                    _,
                >(
                    view::tile::<m![R / 64], 1, m![R / 64 = 1 #{!} (R / 64), EmbedRows, Str, Hid], _>(
                        view::relabel::<
                            HbmTensorViewMut<_, Chips, m![R / 64, EmbedRows, Str, Hid]>,
                            _,
                        >(streams.view_mut()),
                        tile,
                    ),
                    stream,
                );
                contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), into));
            }
        }
    }
}

impl<I: AxisName, O: AxisName> Projection<I, O> {
    /// Projects two waves of FP8 rows, one on each cluster. The sums take the weight's block scales,
    /// then `scale`, the inverse of the rows' own.
    fn project<Out: Float>(
        device: &mut Device,
        weight: &ProjectWeight<I, O>,
        scales: &ProjectScaleRegister<I, O>,
        rows: &ProjectRows<I, O>,
        scale: f32,
    ) -> Projected<Out, I, O> {
        contract(
            device,
            Contract::<
                Projected<Out, I, O>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![{ HeldOutputs<I, O> }, I % 128 / 32], m![I % 32]>,
                    Packets<m![{ HeldOutputs<I, O> }, I % 128 / 64, WaveRows / 8], m![I % 64]>,
                    Packets<m![{ HeldOutputs<I, O> }, WaveRows / 8], m![1]>,
                    Packets<
                        m![{ HeldOutputs<I, O> }, WaveRows / 8],
                        m![WaveRows % 8],
                        Turned<
                            m![{ HeldOutputs<I, O> } / ({ Out::Word }), WaveRows % 8],
                            m![{ HeldOutputs<I, O> } % ({ Out::Word })],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain()
                    .fp(|x| x.mul(scales).mul1(scale))
                    .reduce_slices::<{ ReduceOp::Sum }, _, HeldOutputs<I, O>>()
            }),
            (weight.view(), rows, ()),
        )
    }
}

impl<B: AxisName> Seen<'_, B> {
    /// Turns block `at` of the entries so that a packet holds one feature of eight of them.
    fn turn_values(device: &mut Device, entries: &EntryTile, values: &mut ValueTile<B>, at: usize) {
        type Reads = m![
            Dim % 128 / 64,
            Dim % 32 / 8,
            BlockEntries / 8,
            BlockEntries % 8,
            Dim % 64 / 32
        ];
        let into = view::tile::<
            m![B],
            1,
            m![
                Dim % 128 / 64,
                Dim % 64 / 32,
                Dim % 32 / 8,
                B = 1 #{!} B,
                BlockEntries / 8,
                Dim % 8,
                BlockEntries % 8
            ],
            _,
        >(values.view_mut(), at);
        contramap::<
            AttendDm<f8e4m3, m![Dim % 128, BlockEntries]>,
            { Transport::Te(Tu::Main) },
            Packets<
                Reads,
                m![Dim % 8 # 32],
                Turned<
                    m![
                        Dim % 128 / 64,
                        Dim % 32 / 8,
                        BlockEntries / 8,
                        Dim % 64 / 32,
                        Dim % 8
                    ],
                    m![BlockEntries % 8],
                >,
                Reads,
                m![Dim % 8],
            >,
            _,
        >(device, (entries.view(), into));
    }
}

impl<P: Phase<{ FLASH }>> CoarseSteps<{ FLASH }, P> {
    /// Joins a wave of rows, each a gate and a value, to the running softmax of its entry.
    fn join_entry(
        device: &mut Device,
        (gates, values): (&RowPart<f32>, &RowPart<f32>),
        last: &AccumTile,
    ) -> AccumTile {
        let mut next = alloc::<AccumTile>();
        let top = hold_part(device, field(last, 0));
        map(
            device,
            Map::<RowPart<f32>, RowPackets>::on(|x| x.max(&top)),
            (gates.view(), field_mut(&mut next, 0)),
        );
        let top = hold_part(device, field(&next, 0));
        let decay = share_of(device, field(last, 0), &top);
        let decay = hold_part(device, decay.view());
        let share = share_of(device, gates.view(), &top);
        let share = hold_part(device, share.view());
        let weighed = map(
            device,
            Map::<RowPart<f32>, RowPackets>::on(|x| x.fp(|x| x.mul(&share))),
            values.view(),
        );
        let weighed = hold_part(device, weighed.view());
        map(
            device,
            Map::<RowPart<f32>, RowPackets>::on(|x| x.fp(|x| x.mul(&decay).add(&share))),
            (field(last, 1), field_mut(&mut next, 1)),
        );
        map(
            device,
            Map::<RowPart<f32>, RowPackets>::on(|x| x.fp(|x| x.mul(&decay).add(&weighed))),
            (field(last, 2), field_mut(&mut next, 2)),
        );
        next
    }

    /// The mean value of each entry that a running softmax closes.
    fn close_entry(device: &mut Device, accum: &AccumTile) -> RowPart<bf16> {
        let mass = hold_part(device, field(accum, 1));
        map(
            device,
            Map::<RowPart<bf16>, RowPackets>::on(|x| x.fp(|x| x.div(&mass))),
            field(accum, 2),
        )
    }
}

impl<R: AxisName> Rotation<R, Dim> {
    /// Turns the last 64 of each slice's features, in each of its `L`, and rounds all of them to FP8.
    fn rotate<L: Cells>(
        device: &mut Device,
        rows: &AttendDm<bf16, m![{ L }, Dim % 128]>,
        (first, second): (&TurnRegister, &TurnRegister),
    ) -> AttendDm<f8e4m3, m![{ L }, Dim % 128]> {
        let mut turned = alloc::<AttendDm<f8e4m3, m![{ L }, TurnHalves, Outputs, Planes]>>();
        // SAFETY: a slice's features are two halves of two terms of 32 planes.
        let kept = view::tile::<m![TurnHalves], 1, m![{ L }, TurnHalves = 1 # 2, Outputs, Planes], _>(
            view::relabel::<
                DmTensorView<
                    _,
                    Chips,
                    WaveCluster,
                    AttendSlice,
                    m![{ L }, TurnHalves, Outputs, Planes],
                >,
                _,
            >(rows.view()),
            0,
        );
        map(
            device,
            Map::<
                AttendDm<f8e4m3, m![{ L }, Outputs, Planes]>,
                Packets<m![{ L }, Outputs, Planes / 8], m![Planes % 8]>,
            >::on(|x| x.max(-FP8_MAX).min(FP8_MAX)),
            (
                kept,
                view::tile::<m![TurnHalves], 1, m![{ L }, TurnHalves = 1 #{!} 2, Outputs, Planes], _>(
                    turned.view_mut(),
                    0,
                ),
            ),
        );
        // SAFETY: as above, the axis of the terms named for what is read.
        let terms =
            view::tile::<m![TurnHalves], 1, m![{ L }, TurnHalves = 1 # 2, TurnTerms, Planes], _>(
                view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        WaveCluster,
                        AttendSlice,
                        m![{ L }, TurnHalves, TurnTerms, Planes],
                    >,
                    _,
                >(rows.view()),
                1,
            );
        zip_with(
            device,
            ZipWith::<
                AttendDm<f8e4m3, m![{ L }, Outputs, Planes]>,
                Unzip<TurnTerms, m![{ L }, Outputs], m![Planes / 16], 16>,
            >::eights(|x| {
                x.fp(|x| x.mul(first, ()).mul1((), second).zip_add())
                    .max(-FP8_MAX)
                    .min(FP8_MAX)
            }),
            (
                terms,
                view::tile::<m![TurnHalves], 1, m![{ L }, TurnHalves = 1 #{!} 2, Outputs, Planes], _>(
                    turned.view_mut(),
                    1,
                ),
            ),
        );
        view::relabel(turned)
    }
}

impl Part {
    /// Norms the bottleneck of every query into FP8 codes.
    fn norm_low<P: Phase<{ FLASH }>>(
        self,
        device: &mut Device,
        gain: &HbmTensor<bf16, Chips, m![Low]>,
        rows: &Table<bf16, Rows<{ FLASH }, P>, Low>,
        codes: &mut Table<f8e4m3, Rows<{ FLASH }, P>, Low>,
    ) {
        let gain =
            contramap::<LowDm<bf16, m![Low % 128]>, { Transport::Tdma }, (), _>(device, gain);
        let gain = contramap::<
            VrfTensor<f32, Chips, WaveCluster, LowSlice, m![Low % 128]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![Low % 128 / 8], m![Low % 8]>,
            _,
        >(device, gain.view());
        for at in 0..self.waves() {
            let at = self.past::<P, 128>() + at;
            let x = contramap::<LowDm<bf16, m![WaveRows % 8, Low % 128]>, { Transport::Tdma }, (), _>(
                device,
                wave(rows, at),
            );
            let inverse = row_rms::<Low, LowSlice, LowSum, m![WaveRows % 8]>(device, &x);
            let x = map(
                device,
                Map::<
                    LowDm<f8e4m3, m![WaveRows % 8, Low % 128]>,
                    Packets<m![WaveRows % 8, Low % 128 / 8], m![Low % 8]>,
                >::on(|x| {
                    x.fp(|x| x.mul(&inverse).mul1(&gain).mul_add(ACT_SCALE, 0.0f32))
                        .max(-FP8_MAX)
                        .min(FP8_MAX)
                }),
                x.view(),
            );
            let x = contramap::<
                DmTensor<f8e4m3, Chips, WaveCluster, m![1 # 4, { CodeSlice<Low> }], CodeRow<Low>>,
                { Transport::Switch(Tu::Sub) },
                (),
                _,
            >(device, &x);
            contramap::<_, { Transport::Tdma }, (), _>(device, (x.view(), wave_mut(codes, at)));
        }
    }
}

impl<R: AxisName> Rotation<R, Dim> {
    /// The cosines and sines of wave `at`.
    fn load_turn(&self, device: &mut Device, at: usize) -> (TurnRegister, TurnRegister) {
        let mut parts = (alloc::<TurnTile>(), alloc::<TurnTile>());
        land_turn(device, &self.cos, at, &mut parts.0);
        land_turn(device, &self.sin, at, &mut parts.1);
        hold_turn(device, &parts)
    }
}

impl<P: Phase<{ FLASH }>> Pool<{ FLASH }, P> {
    /// Norms and turns every row's key and value, and writes them where `into` names.
    fn append_rows(
        device: &mut Device,
        gain: &HbmTensor<bf16, Chips, m![Dim]>,
        turn: &Rotation<Rows<{ FLASH }, P>, Dim>,
        rows: &Table<bf16, Rows<{ FLASH }, P>, Dim>,
        into: &Ids<Rows<{ FLASH }, P>>,
        part: Part,
        (pool, layer): (&mut Pool<{ FLASH }, P>, usize),
    ) {
        let gain = contramap::<RowPart<bf16>, { Transport::Tdma }, (), _>(device, gain);
        let gain = hold_part(device, gain.view());
        for at in 0..part.waves() {
            let at = part.past::<P, 128>() + at;
            let x = contramap::<RowPart<bf16>, { Transport::Tdma }, (), _>(device, wave(rows, at));
            let x = turn_rows(device, x, &gain, turn, at);
            let at = wave_of::<Rows<{ FLASH }, P>, _, m![1]>(into, at);
            write_rows(device, &mut pool.lanes, layer, &at, &x);
        }
    }
}

impl Scoring {
    /// Scores each key of a chunk: the positive products of its heads, weighed and summed.
    fn score_keys(
        device: &mut Device,
        keys: &IndexKeys,
        queries: &IndexQueries,
        weights: &IndexWeights,
    ) -> IndexDm<bf16, m![PageEntries]> {
        // SAFETY: a byte holds two coordinates.
        let keys = unsafe { keys.view().reinterpret::<f4e2m1, m![PageEntries, Idx]>() };
        let products = contract(
            device,
            Contract::<
                IndexDm<f32, m![PageEntries, Hds]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<f8e4m3, Packets<m![PageEntries, Idx / 32], m![Idx % 32]>>,
                    Packets<m![PageEntries, Idx / 64, Hds / 32, Hds % 32 / 8], m![Idx % 64]>,
                    Packets<m![PageEntries, Hds / 32, Hds % 32 / 8], m![1]>,
                    Packets<m![PageEntries, Hds / 32, Hds % 32 / 8], m![Hds % 8]>,
                >,
            >::then(LaneMode::Interleaved, |x| x.plain()),
            (keys, queries, ()),
        );
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                IndexDm<bf16, m![PageEntries]>,
                Along<
                    Hds,
                    Packets<m![PageEntries, Hds / 8], m![Hds % 8]>,
                    m![PageEntries],
                    order::Dense,
                >,
            >::on(
                |x| {
                    x.fours()
                        .mul(tag::imm(UNLESS_FIRST, 0.0f32).rf(Guard::all().into(), weights))
                },
                |sum| sum.pad(),
            )
            .tagged([Cmp::Greater(0.0f32); 4]),
            products.view(),
        )
    }
}

impl<P: Phase<{ FLASH }>> Routes<{ FLASH }, P> {
    /// The experts of each row that score best with `bias`, the first of equal ones, and their weights.
    /// `reversed` counts the experts down.
    fn route_by_score(
        device: &mut Device,
        logits: &RouteDm<f32, m![Experts]>,
        bias: &RouteVrf<f32, m![Experts]>,
        reversed: &RouteDm<i32, m![Experts]>,
    ) -> (RoutePicks<i32>, RoutePicks<f32>) {
        let scores = expert_scores(device, logits);
        let biased = map(
            device,
            Map::<RouteDm<f32, m![Experts]>, EachExpert>::on(|x| x.fp(|x| x.add(bias))),
            scores.view(),
        );
        // Words in the order of the scores: a negative one has its magnitude flipped.
        let mut keys = map(
            device,
            Map::<RouteDm<i32, m![Experts]>, EachExpert>::tagged(
                [
                    Cmp::Less(0.0f32),
                    Cmp::Equal(0.0f32),
                    Cmp::False,
                    Cmp::False,
                ],
                |x| {
                    x.bits()
                        .xor(tag::imm(IF_FIRST, i32::MAX))
                        .and(tag::imm(IF_SECOND, 0))
                },
            ),
            biased.view(),
        );
        let scores = hold_experts(device, &scores);
        let places = hold_experts(device, reversed);
        let (mut ids, mut picked) = (alloc::<RoutePicks<i32>>(), alloc::<RoutePicks<f32>>());
        #[unroll]
        for at in 0..Picks::SIZE {
            let best: RouteWord<i32> = reduce(
                device,
                Reduce::<{ ReduceOp::Max }, RouteWord<i32>, OverExperts>::words(
                    |x| x.fours(),
                    |max| max.pad(),
                ),
                keys.view(),
            );
            let best = hold_word(device, &best);
            let below = map(
                device,
                Map::<RouteDm<i32, m![Experts]>, EachExpert>::words(|x| x.sub_sat(&best)),
                keys.view(),
            );
            let place: RouteWord<i32> = reduce(
                device,
                Reduce::<{ ReduceOp::Max }, RouteWord<i32>, OverExperts>::words(
                    |x| {
                        x.and(0)
                            .or(tag::imm(UNLESS_FIRST, i32::MIN).rf(IF_FIRST.into(), &places))
                            .fours()
                    },
                    |max| max.pad(),
                )
                .tagged(EQUALS_ZERO),
                below.view(),
            );
            map(
                device,
                Map::<RouteDm<i32, m![1 # 2]>, Packets<m![1], m![1 # 8], m![1 # 2]>>::words(|x| {
                    x.rsub(const { Experts::SIZE as i32 - 1 })
                }),
                (
                    place.view(),
                    view::tile::<m![Picks], 1, m![Picks = 1 #{!} 6, 1 # 2], _>(ids.view_mut(), at),
                ),
            );
            let place = hold_word(device, &place);
            let apart = map(
                device,
                Map::<RouteDm<i32, m![Experts]>, EachExpert>::words(|x| x.sub_sat(&place)),
                reversed.view(),
            );
            take_score(device, &apart, &scores, &mut picked, at);
            let held = hold_experts(device, &keys);
            keys = map(
                device,
                Map::<RouteDm<i32, m![Experts]>, EachExpert>::tagged(EQUALS_ZERO, |x| {
                    x.and(0)
                        .or(tag::imm(IF_FIRST, i32::MIN).rf(UNLESS_FIRST.into(), &held))
                }),
                apart.view(),
            );
        }
        let weights = route_weights(device, &picked);
        (ids, weights)
    }

    /// The weights of the experts `ids`, which the row's token names. `experts` counts them up.
    fn route_by_token(
        device: &mut Device,
        logits: &RouteDm<f32, m![Experts]>,
        ids: &RoutePicks<i32>,
        experts: &RouteDm<i32, m![Experts]>,
    ) -> RoutePicks<f32> {
        let scores = expert_scores(device, logits);
        let scores = hold_experts(device, &scores);
        let mut picked = alloc::<RoutePicks<f32>>();
        #[unroll]
        for at in 0..Picks::SIZE {
            let id = contramap::<
                RouteVrf<i32, m![1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                Packets<m![1], m![1 # 8], m![1 # 8], m![1], m![1 # 2]>,
                _,
            >(
                device,
                view::tile::<m![Picks], 1, m![Picks = 1 # 6, 1 # 2], _>(ids.view(), at),
            );
            let apart = map(
                device,
                Map::<RouteDm<i32, m![Experts]>, EachExpert>::words(|x| x.sub(&id)),
                experts.view(),
            );
            take_score(device, &apart, &scores, &mut picked, at);
        }
        route_weights(device, &picked)
    }
}

impl<P: Phase<{ FLASH }>> Routes<{ FLASH }, P> {
    /// Writes the keys of tile `at`: a pick's expert, then its row among those of all chips, counted
    /// from one, and the pick. A lane without a pick, or of a row past `live`, names no expert.
    fn write_keys<R: AxisName>(
        device: &mut Device,
        ids: &RoutePicks<i32>,
        (row_base, rows, lanes): (
            &HbmTensor<i32, Chips, m![1 # 8]>,
            &Ids<R>,
            &HbmTensor<i32, Chips, m![Experts]>,
        ),
        live: &Count,
        keys: &mut Table<i32, R, Lanes>,
        at: usize,
    ) {
        let ids = gather_picks(device, ids);
        // SAFETY: tiles are contiguous.
        let rows = contramap::<PackDm<i32, m![TileRows % 8]>, { Transport::Tdma }, (), _>(
            device,
            view::tile::<m![R / 512], 1, m![R / 512 = 1 # (R / 512), TileRows], _>(
                view::relabel::<HbmTensorView<_, Chips, m![R / 512, TileRows]>, _>(rows.view()),
                at,
            ),
        );
        let base =
            contramap::<PackDm<i32, m![1 # 8]>, { Transport::Tdma }, (), _>(device, row_base);
        let base = contramap::<PackVrf<m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            base.view(),
        );
        let live =
            contramap::<HbmTensor<i32, Chips, m![1 # 8]>, { Transport::Tdma }, (), _>(device, live);
        let live = contramap::<PackDm<i32, m![1 # 8]>, { Transport::Tdma }, (), _>(device, &live);
        let live = contramap::<PackVrf<m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            live.view(),
        );
        let places = map(
            device,
            Map::<PackDm<i32, m![TileRows % 8]>>::words(|x| x.add(&base).shl1(3).plus(8)),
            rows.view(),
        );
        let past = map(
            device,
            Map::<PackDm<i32, m![TileRows % 8]>>::words(|x| x.sub(&live)),
            rows.view(),
        );
        let past = map(
            device,
            Map::<PackDm<i32, m![TileRows % 8]>>::tagged(
                [Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False],
                |x| x.and(0).or(tag::imm(UNLESS_FIRST, NO_EXPERT)),
            ),
            past.view(),
        );
        let mut packed: PackDm<i32, m![TileRows % 8, 1 # 8]> = map(
            device,
            Map::<PackDm<i32, m![TileRows % 8, 1 # 8]>, PackRow>::words(|x| x.and(0).or(NO_EXPERT)),
            places.view(),
        );
        let held = |device: &mut Device, rows: &PackDm<i32, m![TileRows % 8]>| {
            contramap::<PackVrf<m![TileRows % 8, 1 # 8]>, { Transport::Direct(Tu::Sub) }, PackRow, _>(
                device,
                rows.view(),
            )
        };
        let (places, past) = (held(device, &places), held(device, &past));
        let into = view::relabel::<
            DmTensorViewMut<_, Chips, m![TileRows / 256], PackSlice, PackPicks<4>>,
            _,
        >(packed.view_mut());
        map(
            device,
            Map::<PackDm<i32, PackPicks<4>>, PackOrder>::words(|x| {
                x.shl(KEY_SHIFT).or(&places).add(&past)
            }),
            (ids.view(), into),
        );
        let lanes = contramap::<PackDm<i32, m![Lanes]>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<HbmTensorView<_, Chips, m![Lanes # Experts]>, _>(lanes.view()),
        );
        let lanes = contramap::<PackVrf<m![Lanes]>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            lanes.view(),
        );
        // SAFETY: a packet is the eight lanes of a row.
        let packed: PackDm<i32, m![TileRows % 8, Lanes]> = unsafe { packed.reshape() };
        let packed = map(
            device,
            Map::<PackDm<i32, m![TileRows % 8, Lanes]>>::words(|x| x.or(&lanes)),
            packed.view(),
        );
        contramap::<_, { Transport::Tdma }, (), _>(device, (packed.view(), tile_mut(keys, at)));
    }
}

impl Part {
    /// As [`swap_own`], of `part`, whose live rows go to their place in `both`.
    fn swap_part<D: MaterializableScalar, R: Cells, W: Cells, Both: Cells>(
        self,
        device: &mut Device,
        own: &HbmTensor<D, Chips, m![{ R }, { W }]>,
        both: &mut HbmTensor<D, Swappers, Both>,
    ) {
        let into = view::relabel::<
            HbmTensorViewMut<_, Swappers, m![{ Half }, RowHalves, { R }, { W }]>,
            _,
        >(both.view_mut());
        contramap::<
            HbmTensor<D, Swappers, m![{ Half }, RowHalves = 1 #{!} 2, { R }, { W }]>,
            { Transport::Pdma },
            (),
            _,
        >(
            device,
            (
                own.view(),
                Prefix::<R>::new(self.rows),
                view::tile::<m![RowHalves], 1, m![{ Half }, RowHalves = 1 #{!} 2, { R }, { W }], _>(
                    into, self.at,
                ),
            ),
        );
    }
}

impl<P: Phase<{ FLASH }>> DispatchTables<{ FLASH }, P, Dram> {
    /// Clears the weights of the experts that a chip does not hold. `shift` is the key of each of the
    /// `E` that it does.
    fn mask_weights<G: AxisName, E: AxisName>(
        device: &mut Device,
        keys: &Table<i32, G, Lanes>,
        shift: &HbmTensor<i32, Chips, m![E, Lanes]>,
        weights: &mut Table<f32, G, RouteLanes>,
    ) {
        type Halves<G> = m![G, RouteLanes / 8, Lanes];
        let first = contramap::<
            DmTensor<i32, Chips, MaskCluster<G>, MaskSlice<G>, m![Lanes]>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::tile::<m![E], 1, m![E = 1 # E, Lanes], _>(shift.view(), 0),
        );
        let first = contramap::<
            VrfTensor<i32, Chips, MaskCluster<G>, MaskSlice<G>, m![Lanes]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, first.view());
        let keys = contramap::<MaskDm<i32, G>, { Transport::Tdma }, (), _>(device, keys);
        let apart = map(
            device,
            Map::<MaskDm<i32, G>>::words(|x| x.sub(&first)),
            keys.view(),
        );
        // Both halves of the lanes move, so that a slice stores one run.
        let mut lanes =
            contramap::<MaskDm<f32, G, m![RouteLanes / 8, Lanes]>, { Transport::Tdma }, (), _>(
                device,
                view::relabel::<HbmTensorView<_, Chips, Halves<G>>, _>(weights.view()),
            );
        let held = contramap::<
            VrfTensor<f32, Chips, MaskCluster<G>, MaskSlice<G>, m![G % (G / 512), Lanes]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![G % (G / 512)], m![Lanes]>,
            _,
        >(
            device,
            view::tile::<m![RouteLanes / 8], 1, m![G % (G / 512), RouteLanes / 8 = 1 # 2, Lanes], _>(
                lanes.view(),
                0,
            ),
        );
        const OWN: Guard = Guard::set_clear(1, 0);
        map(
            device,
            Map::<MaskDm<f32, G>>::tagged(
                [
                    Cmp::Less(0),
                    Cmp::Less(const { (E::SIZE as i32) << KEY_SHIFT }),
                    Cmp::False,
                    Cmp::False,
                ],
                |x| x.floats().and(0.0f32).or(tag::reg(OWN, &held)),
            ),
            (
                apart.view(),
                view::tile::<
                    m![RouteLanes / 8],
                    1,
                    m![G % (G / 512), RouteLanes / 8 = 1 #{!} 2, Lanes],
                    _,
                >(lanes.view_mut(), 0),
            ),
        );
        let into = view::relabel::<HbmTensorViewMut<_, Chips, Halves<G>>, _>(weights.view_mut());
        contramap::<_, { Transport::Tdma }, (), _>(device, (lanes.view(), into));
    }

    /// The keys of each expert, less its first, in the order of the rows, then zeros; and how many.
    fn filter_keys(
        device: &mut Device,
        keys: &Table<i32, GlobalRows<{ FLASH }, P>, Lanes>,
        shift: &HbmTensor<i32, Chips, m![{ Local<P> }, Lanes]>,
    ) -> (ExpertDm<P, m![1 # 8]>, RowList<P>) {
        type Joined<P> = m![{ Symbol<Chunks<P>> }, 8, { Symbol<JoinSlices<P>> }];
        type Arrives<P> = m![
            { Symbol<ChunkRows<P>> } % ({ Symbol<LoadRows<P>> }),
            { Symbol<ChunkRows<P>> } / ({ Symbol<JoinRows<P>> }),
            { Symbol<ChunkRows<P>> } / ({ Symbol<LoadRows<P>> }) % ({ Symbol<JoinSlices<P>> })
        ];
        /// A key of the expert, which counts its row from one.
        const MINE: Guard = Guard::set_clear(1, 0);
        const LANES: i32 = Lanes::SIZE as i32;
        let shift = contramap::<ChunkDm<P, m![Lanes]>, { Transport::Tdma }, (), _>(device, shift);
        // SAFETY: an expert repeats its key over the lanes, and its slices are split in two.
        let shift = contramap::<
            VrfTensor<i32, Chips, m![2], Joined<P>, m![1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![1], m![1 # 8]>,
            _,
        >(
            device,
            // SAFETY: an expert repeats its key over the lanes, and its slices are split in two.
            unsafe { shift.view().reshape::<Chips, m![2], Joined<P>, m![1 # 8]>() },
        );
        // SAFETY: chunks are contiguous.
        let rows = contramap::<
            DmTensor<
                i32,
                Chips,
                m![2],
                m![
                    { Symbol<Chunks<P>> },
                    { Symbol<ChunkRows<P>> } / ({ Symbol<LoadRows<P>> })
                ],
                m![{ Symbol<ChunkRows<P>> } % ({ Symbol<LoadRows<P>> }), Lanes],
            >,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::relabel::<
                HbmTensorView<_, Chips, m![{ Symbol<Chunks<P>> }, { Symbol<ChunkRows<P>> }, Lanes]>,
                _,
            >(keys.view()),
        );
        let apart = map(
            device,
            Map::<
                DmTensor<i32, Chips, m![2], Joined<P>, m![{ Arrives<P> }, Lanes]>,
                Routed<
                    Arrives<P>,
                    Packets<
                        Arrives<P>,
                        m![Lanes],
                        m![Lanes],
                        m![{ Symbol<ChunkRows<P>> } % ({ Symbol<LoadRows<P>> })],
                        m![Lanes],
                    >,
                >,
            >::routed(|x| x.sub(&shift)),
            (
                rows.view(),
                SwitchConfig::Broadcast01 {
                    slice1: 8,
                    slice0: const { JoinSlices::<P>::SIZE },
                    time0: 1,
                },
                (),
            ),
        );
        let apart: ChunkDm<P, m![{ Symbol<ChunkKeys<P>> }]> = view::relabel(apart);
        let mut kept = contramap::<
            ChunkDm<P, m![{ Symbol<ChunkRows<P>> }]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, Fill::<0>);
        flat_map::<
            ChunkDm<P, m![{ Symbol<ChunkRows<P>> }]>,
            Passing<
                Packets<m![{ Symbol<ChunkKeys<P>> } / 8], m![{ Symbol<ChunkKeys<P>> } % 8]>,
                m![{ Symbol<ChunkRows<P>> } / 8],
                m![{ Symbol<ChunkRows<P>> } % 8],
            >,
            _,
        >(
            device,
            (
                apart.view(),
                (
                    [
                        Cmp::Less(LANES),
                        Cmp::Less(LANES + (1 << KEY_SHIFT)),
                        Cmp::False,
                        Cmp::False,
                    ],
                    MINE,
                ),
                kept.view_mut(),
            ),
        );
        let kept = contramap::<
            HbmTensor<
                i32,
                Chips,
                m![
                    { Local<P> } % 2,
                    { Local<P> } / 2,
                    { Symbol<Chunks<P>> },
                    { Symbol<ChunkRows<P>> }
                ],
            >,
            { Transport::Tdma },
            (),
            _,
        >(device, &kept);
        let kept = contramap::<
            ExpertDm<P, m![{ Symbol<Chunks<P>> }, { Symbol<ChunkRows<P>> }]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &kept);
        let kept: ExpertDm<P, m![{ Symbol<ChunkedRows<P>> }]> = view::relabel(kept);
        type InOrder<P> =
            Packets<m![{ Symbol<ChunkedRows<P>> } / 8], m![{ Symbol<ChunkedRows<P>> } % 8]>;
        let count = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                ExpertDm<P, m![1 # 8]>,
                Along<ChunkedRows<P>, InOrder<P>, m![1]>,
            >::words(
                |x| x.and(0).or(tag::imm(UNLESS_FIRST, 1)).fours(),
                |sum| sum.pad(),
            )
            .tagged(EQUALS_ZERO),
            kept.view(),
        );
        let mut list =
            contramap::<RowList<P>, { Transport::Direct(Tu::Sub) }, (), _>(device, Fill::<0>);
        flat_map::<
            RowList<P>,
            Passing<InOrder<P>, m![{ AllRows<P> } / 8], m![{ AllRows<P> } % 8]>,
            _,
        >(
            device,
            (kept.view(), (EQUALS_ZERO, UNLESS_FIRST), list.view_mut()),
        );
        (count, list)
    }

    /// Where each row of an expert's list reads its activation, and where it writes the expert's
    /// output, in bytes. Places past the list write the spare rows.
    fn list_offsets(
        device: &mut Device,
        list: &RowList<P>,
        spare_base: &HbmTensor<i32, Chips, m![{ Local<P> }, Lanes]>,
        spare_rows: &HbmTensor<i32, Chips, m![SpareRows]>,
    ) -> (RowList<P>, RowList<P>) {
        type BySpare<P> = m![{ AllRows<P> } / 64, SpareRows];
        // A listed key is eight times its row, counted from one, plus its pick.
        let read = map(
            device,
            Map::<RowList<P>>::words(|x| x.shr(3).sub(1).shl1(ROW_SHIFT).max(0)),
            list.view(),
        );
        // Eight times the row less twice the row leaves its first output.
        let twice = map(
            device,
            Map::<RowList<P>>::words(|x| x.shr(2).and(-2).add(const { Picks::SIZE as i32 })),
            list.view(),
        );
        let slots =
            zip_with(
                device,
                ZipWith::<
                    RowList<P>,
                    Interleave<m![{ AllRows<P> } / 128], m![{ AllRows<P> } / 8 % 16]>,
                >::words(|x| x.zip_sub()),
                (list.view(), twice.view()),
            );
        let base =
            contramap::<ExpertDm<P, m![Lanes]>, { Transport::Tdma }, (), _>(device, spare_base);
        // SAFETY: an expert repeats its base over the lanes.
        let base = contramap::<
            ExpertVrf<P, m![1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![1], m![1 # 8]>,
            _,
        >(
            device,
            view::relabel::<DmTensorView<_, Chips, ExpertCluster<P>, ExpertSlice<P>, m![1 # 8]>, _>(
                base.view(),
            ),
        );
        let rows =
            contramap::<ExpertDm<P, m![SpareRows]>, { Transport::Tdma }, (), _>(device, spare_rows);
        let rows = contramap::<ExpertVrf<P, m![SpareRows]>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            rows.view(),
        );
        // SAFETY: the spare rows repeat along the list.
        let slots = map(
            device,
            Map::<ExpertDm<P, BySpare<P>>>::tagged(
                [Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False],
                |x| {
                    x.and(tag::imm(IF_FIRST, 0))
                        .add(tag::reg(IF_FIRST, &base))
                        .plus(tag::reg(IF_FIRST, &rows))
                },
            ),
            view::relabel::<DmTensorView<_, Chips, ExpertCluster<P>, ExpertSlice<P>, BySpare<P>>, _>(
                slots.view(),
            ),
        );
        let slots: RowList<P> = view::relabel(slots);
        let write = map(
            device,
            Map::<RowList<P>>::words(|x| x.shl(ROW_SHIFT)),
            slots.view(),
        );
        (read, write)
    }
}

impl<P: Phase<{ FLASH }>> Placement<P> {
    fn place_blocks(
        device: &mut Device,
        count: &ExpertDm<P, m![1 # 8]>,
        experts: &HbmTensor<i32, Chips, m![Experts]>,
        blocks: &HbmTensor<i32, Chips, m![{ Local<P> }, { RowBlocks<P> }]>,
    ) -> Placement<P> {
        /// A block that is its expert's partial one, or past it.
        const PARTIAL: Guard = Guard::set_clear(1, 0);
        const PAST: Guard = Guard::both_clear(0, 1);
        let (shift, mask) = const { (P::GROUP_ROWS.ilog2() as i32, P::GROUP_ROWS as i32 - 1) };
        let spare = const { Places::<P>::SIZE as i32 };
        type BySlice<P> = m![{ Local<P> } % 2, { Local<P> } / 2, 1 # 8];
        let count = contramap::<HbmTensor<i32, Chips, BySlice<P>>, { Transport::Tdma }, (), _>(
            device, count,
        );
        let count = contramap::<LoneDm<BySlice<P>>, { Transport::Tdma }, (), _>(device, &count);
        let count = map(
            device,
            Map::<
                LoneDm<m![{ Local<P> } / 2, { Local<P> } % 2]>,
                Packets<
                    m![{ Local<P> } / 2, { Local<P> } % 2],
                    m![1 # 8],
                    Turned<m![{ Local<P> } / 2], m![{ Local<P> } % 2]>,
                >,
            >::words(|x| x),
            count.view(),
        );
        let count: LoneDm<Local<P>> = view::relabel(count);
        let numbers = contramap::<LoneDm<Local<P>>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<HbmTensorView<_, Chips, m![{ Local<P> } # Experts]>, _>(experts.view()),
        );
        let number = hold_lone(device, &numbers);
        let full = words!(device, LoneDm<Local<P>>, count, |x| x.shr1(shift));
        let used = words!(device, LoneDm<Local<P>>, count, |x| x.add(mask).shr1(shift));
        let by_full = words!(device, LoneDm<Local<P>>, count, |x| x.shl(8).or(&number));
        let by_rest = words!(device, LoneDm<Local<P>>, count, |x| {
            x.and(mask).shl(8).or(&number)
        });
        let ones = words!(device, LoneDm<Local<P>>, count, |x| x.and(0).or(1));
        let ahead = sum_ahead::<P>(device, &by_full, &full);
        let rank = sum_ahead::<P>(device, &by_rest, &ones);
        let total = fold_experts::<{ ReduceOp::Sum }, P>(device, &full);
        let live = fold_experts::<{ ReduceOp::Sum }, P>(device, &used);
        let most = fold_experts::<{ ReduceOp::Max }, P>(device, &used);
        let (total, rank) = (hold_lone(device, &total), hold_lone(device, &rank));
        let rest = map(
            device,
            Map::<LoneDm<Local<P>>>::tagged(
                [Cmp::Less(256), Cmp::False, Cmp::False, Cmp::False],
                |x| {
                    x.and(0)
                        .or(tag::imm(IF_FIRST, spare).rf(UNLESS_FIRST.into(), &rank))
                        .add(tag::reg(UNLESS_FIRST, &total))
                },
            ),
            by_rest.view(),
        );
        let ahead = hold_lone(device, &ahead);
        let first = words!(device, LoneDm<Local<P>>, full, |x| x.add(&ahead));
        let unused = words!(device, LoneDm<Local<P>>, numbers, |x| {
            x.and(const { P::JOINED as i32 - 1 }).add(spare)
        });
        let (full, first) = (hold_lone(device, &full), hold_lone(device, &first));
        let (rest, unused) = (hold_lone(device, &rest), hold_lone(device, &unused));
        let count = hold_lone(device, &count);

        let blocks = contramap::<BlockDm<P>, { Transport::Tdma }, (), _>(device, blocks);
        let past = words!(device, BlockDm<P>, blocks, |x| x.sub(&full));
        let ranked = map(
            device,
            Map::<BlockDm<P>>::tagged([Cmp::Less(0), Cmp::Equal(0), Cmp::False, Cmp::False], |x| {
                x.and(tag::imm(PAST, 0))
                    .or(tag::imm(PAST, spare))
                    .add(tag::reg(IF_FIRST, &first))
                    .plus(tag::reg(PARTIAL, &rest))
            }),
            past.view(),
        );
        let places = map(
            device,
            Map::<BlockDm<P>>::tagged(
                [Cmp::Less(spare), Cmp::False, Cmp::False, Cmp::False],
                |x| {
                    x.and(tag::imm(UNLESS_FIRST, 0))
                        .or(tag::reg(UNLESS_FIRST, &unused))
                },
            ),
            ranked.view(),
        );
        let rows = words!(device, BlockDm<P>, blocks, |x| {
            x.shl(shift)
                .rsub(&count)
                .max(0)
                .min(const { P::GROUP_ROWS as i32 })
        });
        let words = words!(device, BlockDm<P>, rows, |x| x.shl(8).or(&number));
        let most = contramap::<HbmTensor<i32, Chips, m![1 # 8]>, { Transport::Tdma }, (), _>(
            device, &most,
        );
        Placement {
            places,
            words,
            live,
            rounds: most,
        }
    }
}

impl<P: Phase<{ FLASH }>> DispatchTables<{ FLASH }, P, Dram> {
    /// Plans the experts that a chip holds in groups that run together, from the keys of all rows.
    /// Returns the number of the expert at each place.
    fn plan_groups(
        &self,
        device: &mut Device,
        routes: &mut Routes<{ FLASH }, P>,
        groups: &mut ExpertGroups<{ FLASH }, P>,
    ) -> PlaceDm<P> {
        type ByRound<P> = m![{ RowBlocks<P> }, { Local<P> }];
        type Words<P> =
            m![{ AllGroups<P> } # ({ WithSpare<P> }), { InGroup<P> }, SpareRows / 8, Lanes];
        let (count, list) = DispatchTables::<{ FLASH }, P, Dram>::filter_keys(
            device,
            &routes.global_keys,
            &self.expert_shift,
        );
        let (read, write) = DispatchTables::<{ FLASH }, P, Dram>::list_offsets(
            device,
            &list,
            &self.spare_base,
            &self.spare_rows,
        );
        let placed = Placement::<P>::place_blocks(device, &count, &self.experts, &self.blocks);

        let active = words!(device, LoneDm<m![1 # 8]>, placed.live, |x| {
            x.add(const { P::JOINED as i32 - 1 })
                .shr1(const { P::JOINED.ilog2() as i32 })
                .min(const { P::GROUPS as i32 })
        });
        // SAFETY: every lane holds the count.
        let active: LoneDm<m![{ InGroup<P> } # 8]> = unsafe { active.reshape() };
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (active.view(), groups.active.view_mut()),
        );

        let words = contramap::<
            HbmTensor<i32, Chips, m![{ Local<P> }, { RowBlocks<P> }]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &placed.words);
        let words =
            contramap::<ExpertDm<P, RowBlocks<P>>, { Transport::Tdma }, (), _>(device, &words);
        let words = words!(
            device,
            ExpertDm<P, m![{ RowBlocks<P> }, SpareRows / 8, 1 # 8]>,
            words,
            |x| x
        );
        // SAFETY: a place's words past the first are never read.
        let words: ExpertDm<P, m![{ RowBlocks<P> }, SpareRows]> = unsafe { words.reshape() };
        let places = map(
            device,
            Map::<
                LoneDm<ByRound<P>>,
                Packets<
                    ByRound<P>,
                    m![1 # 8],
                    Turned<m![{ RowBlocks<P> }, { Local<P> } / 2], m![{ Local<P> } % 2]>,
                >,
            >::words(|x| x),
            placed.places.view(),
        );
        let word_at = words!(device, LoneDm<ByRound<P>>, places, |x| x.shl(WORD_SHIFT));
        let word_at = contramap::<HbmTensor<i32, Chips, ByRound<P>>, { Transport::Tdma }, (), _>(
            device, &word_at,
        );
        let row_at = words!(device, LoneDm<ByRound<P>>, places, |x| {
            x.shl(const { (P::GROUP_ROWS * 4).ilog2() as i32 })
        });
        let row_at = contramap::<HbmTensor<i32, Chips, ByRound<P>>, { Transport::Tdma }, (), _>(
            device, &row_at,
        );

        let used = groups.active.extent::<AllGroups<P>>();
        if used > 0 {
            // The last group may have places without a block.
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<
                        WithSpare<P>,
                        1,
                        m![
                            { WithSpare<P> } = 1 # ({ WithSpare<P> }),
                            { InGroup<P> },
                            SpareRows
                        ],
                        _,
                    >(self.blank_words.view(), 0),
                    view::tile::<
                        WithSpare<P>,
                        1,
                        m![
                            { WithSpare<P> } = 1 #{!} ({ WithSpare<P> }),
                            { InGroup<P> },
                            SpareRows
                        ],
                        _,
                    >(routes.words.view_mut(), used - 1),
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<
                        AllGroups<P>,
                        1,
                        m![
                            { AllGroups<P> } = 1 # ({ AllGroups<P> }),
                            { InGroup<P> },
                            { BlockRows<P> }
                        ],
                        _,
                    >(self.blank_slots.view(), 0),
                    view::tile::<
                        WithSpare<P>,
                        1,
                        m![
                            { WithSpare<P> } = 1 #{!} ({ WithSpare<P> }),
                            { InGroup<P> },
                            { BlockRows<P> }
                        ],
                        _,
                    >(routes.scatter.view_mut(), used - 1),
                ),
            );
        }
        let (read, write) = (
            view::relabel::<
                DmTensor<
                    _,
                    Chips,
                    ExpertCluster<P>,
                    ExpertSlice<P>,
                    m![{ RowBlocks<P> }, { BlockRows<P> }],
                >,
                _,
            >(read),
            view::relabel::<
                DmTensor<
                    _,
                    Chips,
                    ExpertCluster<P>,
                    ExpertSlice<P>,
                    m![{ RowBlocks<P> }, { BlockRows<P> }],
                >,
                _,
            >(write),
        );
        for round in 0..placed.rounds.extent::<RowBlocks<P>>() {
            put_blocks::<P, _, m![SpareRows], _>(
                device,
                routes.words.view_mut(),
                &word_at,
                view::tile::<
                    RowBlocks<P>,
                    1,
                    m![
                        { RowBlocks<P> } = 1 # ({ RowBlocks<P> }),
                        SpareRows
                    ],
                    _,
                >(words.view(), round),
                round,
            );
            put_blocks::<P, _, BlockRows<P>, _>(
                device,
                groups.gather.view_mut(),
                &row_at,
                view::tile::<
                    RowBlocks<P>,
                    1,
                    m![
                        { RowBlocks<P> } = 1 # ({ RowBlocks<P> }),
                        { BlockRows<P> }
                    ],
                    _,
                >(read.view(), round),
                round,
            );
            put_blocks::<P, _, BlockRows<P>, _>(
                device,
                routes.scatter.view_mut(),
                &row_at,
                view::tile::<
                    RowBlocks<P>,
                    1,
                    m![
                        { RowBlocks<P> } = 1 # ({ RowBlocks<P> }),
                        { BlockRows<P> }
                    ],
                    _,
                >(write.view(), round),
                round,
            );
        }

        // SAFETY: the groups in use come before the spare one. A slice stores 64 offsets in one run.
        let slots = contramap::<
            DmTensor<
                i32,
                Chips,
                m![{ InGroup<P> } / ({ InGroup<P> } / 2)],
                m![[
                { InGroup<P> } % ({ InGroup<P> } / 2) / (64 / ({ StoreRows<P> })),
                { BlockRows<P> } / ({ StoreRows<P> })
            ] # 256],
                m![
                    { AllGroups<P> },
                    { InGroup<P> } % (64 / ({ StoreRows<P> })),
                    { BlockRows<P> } % ({ StoreRows<P> })
                ],
            >,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::relabel::<
                HbmTensorView<
                    _,
                    Chips,
                    m![
                        { AllGroups<P> } # ({ WithSpare<P> }),
                        { InGroup<P> },
                        { BlockRows<P> }
                    ],
                >,
                _,
            >(routes.scatter.view()),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (slots.view(), groups.scatter.view_mut()),
        );

        // SAFETY: as above; the first lane of a place holds its word.
        let words = contramap::<
            LoneDm<m![{ AllGroups<P> }, { InGroup<P> }, SpareRows / 8, Lanes]>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::relabel::<HbmTensorView<_, Chips, Words<P>>, _>(routes.words.view()),
        );
        let words: LoneDm<m![{ AllGroups<P> }, { InGroup<P> }, SpareRows / 8, 1 # 8]> =
            view::relabel(words);
        let words = map(
            device,
            Map::<
                PlaceDm<P>,
                Packets<
                    m![{ AllGroups<P> }, { InGroup<P> }],
                    m![1 # 8],
                    Turned<m![{ AllGroups<P> }, { InGroup<P> } / 2], m![{ InGroup<P> } % 2]>,
                >,
            >::words(|x| x),
            view::tile::<
                m![SpareRows / 8],
                1,
                m![
                    { AllGroups<P> },
                    { InGroup<P> },
                    SpareRows / 8 = 1 # 8,
                    1 # 8
                ],
                _,
            >(words.view(), 0),
        );
        let rows = words!(device, PlaceDm<P>, words, |x| x.shr(8));
        store_places::<P>(device, &rows, &mut groups.rows);
        // The first place of a group has its most rows.
        let tiles = words!(device, PlaceDm<P>, rows, |x| x.add(31).shr1(5).max(1));
        store_places::<P>(device, &tiles, &mut groups.tiles);
        let blocks = words!(device, PlaceDm<P>, rows, |x| x.add(63).shr1(6).max(1));
        store_places::<P>(device, &blocks, &mut groups.blocks);
        words!(device, PlaceDm<P>, words, |x| x.and(255))
    }
}

impl ExpertGroups<{ FLASH }, Decode> {
    /// The gate and up projections of the first `tiles` tiles of a group's rows, bounded. The codes of
    /// a record hold an eighth of their value, which the scale of the activations makes up for.
    fn project_up(
        device: &mut Device,
        weight: &EightDm<f8e4m3, UpSlice, UpWeight>,
        rows: &UpRows,
        scales: &EightVrf<UpSum, m![Gates, 1 # 8]>,
        (tiles, blocks): (usize, usize),
    ) -> UpSums {
        type Steps = m![
            { RowTiles },
            Gates,
            Features / 64,
            Features % 64 / 32,
            Features % 32
        ];
        let held = contramap::<
            EightTrf<UpSlice, m![{ EightRows } % 8], m![{ EightRows } / 8, Inputs]>,
            { Transport::Switch(Tu::Sub) },
            Routed<
                m![{ EightRows } % 8, { EightRows } / 64, { EightRows } / 8 % 8],
                Packets<
                    m![
                        { EightRows } % 8,
                        { EightRows } / 64,
                        { EightRows } / 8 % 8,
                        Inputs / 32
                    ],
                    m![Inputs % 32],
                    m![Inputs % 32],
                    m![{ EightRows } % 8, { EightRows } / 64, ExpertSlices % 8],
                    m![Inputs],
                >,
            >,
            _,
        >(
            device,
            (
                rows.view(),
                SwitchConfig::InterTranspose {
                    slice1: 8,
                    slice0: 1,
                    time0: 1,
                },
                Prefix::<m![{ EightRows } / 64]>::new(blocks),
            ),
        );
        let mut sums = alloc::<UpSums>();
        contract(
            device,
            Contract::<
                UpSums,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![{ Steps }, Inputs / 32], m![Inputs % 32]>,
                    Packets<m![{ Steps }, { EightRows } / 8 % 4], m![Inputs]>,
                    Packets<m![{ Steps }, { EightRows } / 8 % 4], m![1]>,
                    Packets<
                        m![{ Steps }, { EightRows } / 8 % 4],
                        m![{ EightRows } % 8],
                        Turned<
                            m![{ RowTiles }, Gates, Features % 32 / 2, { EightRows } % 8],
                            m![Features % 2],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.reduce_slices::<{ ReduceOp::Sum }, _, m![{ RowTiles }, Gates, Features % 32]>()
                    .plain()
                    .fp(|x| x.mul(scales))
                    .max(-SWIGLU_LIMIT)
                    .min(SWIGLU_LIMIT)
            }),
            (
                weight.view(),
                &held,
                (sums.view_mut(), Prefix::<RowTiles>::new(tiles)),
            ),
        );
        sums
    }

    /// The SiLU of the gate times the up projection.
    fn gate_up_rows(device: &mut Device, sums: &UpSums, tiles: usize) -> MidRows {
        type Part = m![{ RowTiles }, Gates = 1 # 2, { EightRows } % 8, Features % 32];
        type PartMut = m![{ RowTiles }, Gates = 1 #{!} 2, { EightRows } % 8, Features % 32];
        let (mut gated, mut out) = (alloc::<UpSums>(), alloc::<MidRows>());
        map(
            device,
            Map::<
                UpSums,
                Packets<m![{ RowTiles }, { EightRows } % 8, Features % 32 / 8], m![Features % 8]>,
            >::on(|x| x.fp(|x| x.stash().sigmoid().mul(Stash))),
            (
                view::tile::<m![Gates], 1, Part, _>(sums.view(), 0),
                (
                    view::tile::<m![Gates], 1, PartMut, _>(gated.view_mut(), 0),
                    Prefix::<RowTiles>::new(tiles),
                ),
            ),
        );
        zip_with(
        device,
        ZipWith::<MidRows, Interleave<RowTiles, m![{ EightRows } % 8, Features % 32 / 8]>>::eights(
            |x| {
                x.fp(|x| x.zip_mul().mul1(MID_SCALE))
                    .max(-FP8_MAX)
                    .min(FP8_MAX)
            },
        ),
        (
            view::tile::<m![Gates], 1, Part, _>(gated.view(), 0),
            view::tile::<m![Gates], 1, Part, _>(sums.view(), 1),
            (out.view_mut(), Prefix::<RowTiles>::new(tiles)),
        ),
    );
        out
    }

    /// The outputs of the first `tiles` tiles of a group's rows, for each expert.
    fn project_down(
        device: &mut Device,
        weight: &EightDm<f8e4m3, DownSlice, DownWeight>,
        rows: &MidRows,
        scale: &EightVrf<DownSum, m![1 # 8]>,
        tiles: usize,
    ) -> DownRows {
        type Steps = m![{ RowTiles }, Outs / 256, Outs % 256 / 2];
        let held = contramap::<
            EightTrf<
                DownSlice,
                m![{ EightRows } % 8],
                m![{ EightRows } / 8, Features % 64 / 32, Features % 32],
            >,
            { Transport::Switch(Tu::Sub) },
            Packets<
                m![
                    { EightRows } % 8,
                    { RowTiles },
                    { EightRows } / 8 % 4,
                    Features % 64 / 32
                ],
                m![Features % 32],
                m![Features % 32],
                m![{ EightRows } % 8, { RowTiles }],
                m![Features % 32],
            >,
            _,
        >(
            device,
            (
                rows.view(),
                SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 8,
                },
                Prefix::<RowTiles>::new(tiles),
            ),
        );
        let mut out = alloc::<DownRows>();
        contract(
            device,
            Contract::<
                DownRows,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![{ Steps }, Features % 64 / 32, Outs % 2], m![Features % 32]>,
                    Packets<
                        m![{ Steps }, Features % 64 / 32, { EightRows } / 8 % 4],
                        m![Outs % 2, Features % 32],
                    >,
                    Packets<m![{ Steps }, { EightRows } / 8 % 4], m![Outs % 2]>,
                    Packets<
                        m![{ Steps }, { EightRows } / 8 % 4, Outs % 2],
                        m![{ EightRows } % 8],
                        Turned<m![{ RowTiles }, Outs % 256 / 8, { EightRows } % 8], m![Outs % 8]>,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.reduce_slices::<{ ReduceOp::Sum }, _, m![{ RowTiles }, Outs % 256]>()
                    .plain()
                    .fp(|x| x.mul(scale).mul1(SLOT_SCALE))
                    .max(-FP8_MAX)
                    .min(FP8_MAX)
            }),
            (
                weight.view(),
                &held,
                (out.view_mut(), Prefix::<RowTiles>::new(tiles)),
            ),
        );
        out
    }
}

impl ExpertGroups<{ FLASH }, Decode> {
    /// Runs the groups of experts that four chips share, each expert over its rows, into the slots.
    fn run_eights(
        &self,
        device: &mut Device,
        gate_up: &HbmTensor<i8, Chips, m![{ Local<Decode> }, { GateUpRecord }]>,
        down: &HbmTensor<i8, Chips, m![{ Local<Decode> }, { DownRecord }]>,
        acts: &Table<f8e4m3, GlobalRows<{ FLASH }, Decode>, Hid>,
        slots: &mut Table<f8e4m3, Slots<{ FLASH }, Decode>, Hid>,
    ) {
        type Acts = m![{ AllRows<Decode> }, ExpertSlices, Inputs];
        type SlotTable = m![{ Symbol<Slots<{ FLASH }, Decode>> }, DownOutputs, Outs];
        type Stored = m![
            { EightRows } / 64,
            { EightRows } % 64 / 32,
            { EightRows } % 8,
            Outs % 256
        ];
        /// The bounded projections of a group, and the scale of its last one.
        type Opened = (UpSums, EightVrf<DownSum, m![1 # 8]>);
        // SAFETY: the slices of an expert hold its inputs in order.
        let acts: HbmTensor<f8e4m3, Chips, Acts> =
            unsafe { view::relabel::<HbmTensorView<_, Chips, Acts>, _>(acts.view()).alias() };
        let load_up = |device: &mut Device, records: &mut UpRecords, group: usize| {
            let at = group_of::<_, Eight>(&self.starts[0], group);
            flat_map::<UpRecords, Keyed<Local<Decode>, GateUpRecord>, _>(
                device,
                (gate_up.view(), &at, records.view_mut()),
            );
        };
        let load_rows = |device: &mut Device, rows: &mut UpRows, group: usize| {
            let at = group_of::<_, m![{ Eight }, { EightRows }]>(&self.gather, group);
            let lengths = group_of::<_, Eight>(&self.rows, group);
            flat_map::<UpRows, Keyed<AllRows<Decode>, m![ExpertSlices, Inputs]>, _>(
                device,
                (
                    acts.view(),
                    &at,
                    Lengths::<EightRows, _>::new(&lengths, 0),
                    rows.view_mut(),
                ),
            );
        };
        let load_down = |device: &mut Device, records: &mut DownRecords, group: usize| {
            type Slice = m![{ Eight } % 4, DownOutputs, DownInputs];
            type Record = m![DownKib # 32, Kib];
            let at = group_of::<_, Eight>(&self.starts[1], group);
            let into = view::relabel::<DmTensorViewMut<_, Chips, EightCluster, Slice, Record>, _>(
                records.view_mut(),
            );
            flat_map::<EightDm<i8, Slice, Record>, Keyed<Local<Decode>, DownRecord>, _>(
                device,
                (down.view(), &at, into),
            );
        };
        let extents = |group: usize| {
            (
                group_of::<_, Eight>(&self.tiles, group).extent::<RowTiles>(),
                group_of::<_, Eight>(&self.blocks, group).extent::<m![{ EightRows } / 64]>(),
            )
        };
        let used = self.active.extent::<AllGroups<Decode>>();
        if used == 0 {
            return;
        }
        // All registers fill before the projection: a later fill would wait for it, and hold up the
        // gathers that it hides.
        let open =
            |device: &mut Device, (records, rows): &(UpRecords, UpRows), extents| -> Opened {
                let weight = restore::<
                    UpSlice,
                    Inputs,
                    m![GateUpKib # 64, Kib],
                    m![Gates, Features, Inputs / 16],
                    UpWeight,
                >(device, records);
                let up = tensor_scales::<ScalePairs, UpSum, m![Gates, 1 # 8]>(
                    device,
                    records,
                    SCALE_PACKET / 2,
                );
                let down = tensor_scales::<ScalePackets, DownSum, m![1 # 8]>(
                    device,
                    records,
                    SCALE_PACKET + 2,
                );
                (Self::project_up(device, &weight, rows, &up, extents), down)
            };
        let close =
            |device: &mut Device, (sums, scale): &Opened, down: &DownRecords, tiles: usize| {
                let mid = Self::gate_up_rows(device, sums, tiles);
                let weight = restore::<
                    DownSlice,
                    Features,
                    m![DownKib # 32, Kib],
                    m![Outs / 2, Features % 64 / 32, Outs % 2, Features % 32 / 16],
                    DownWeight,
                >(device, down);
                Self::project_down(device, &weight, &mid, scale, tiles)
            };
        let mut store = |device: &mut Device, out: &DownRows, group: usize, blocks: usize| {
            let at = group_of::<
                _,
                m![{ EightRows } / ({ StoreRows<Decode> }), { Eight }, { EightRows } % ({ StoreRows<Decode> })],
            >(&self.scatter, group);
            for block in 0..blocks {
                // SAFETY: a block's offsets lie one after another; rows past a list name spare slots.
                let (table, at, rows) = unsafe {
                    (
                        view::relabel::<HbmTensorViewMut<_, Chips, SlotTable>, _>(slots.view_mut()),
                        view::tile::<
                            m![{ EightRows } / 64],
                            1,
                            m![
                                { EightRows } / 64 = 1 # 4,
                                { Eight },
                                { EightRows } % 64
                            ],
                            _,
                        >(
                            view::relabel::<
                                HbmTensorView<
                                    _,
                                    Chips,
                                    m![{ EightRows } / 64, { Eight }, { EightRows } % 64],
                                >,
                                _,
                            >(at.view()),
                            block,
                        )
                        .alias::<Chips, m![{ Eight }, { EightRows } % 64]>(),
                        view::tile::<
                            m![{ EightRows } / 64],
                            1,
                            m![
                                { EightRows } / 64 = 1 # 4,
                                { EightRows } % 64 / 32,
                                { EightRows } % 8,
                                Outs % 256
                            ],
                            _,
                        >(
                            view::relabel::<DmTensorView<_, Chips, EightCluster, DownSum, Stored>, _>(
                                out.view(),
                            ),
                            block,
                        ),
                    )
                };
                flat_map::<
                    HbmTensor<f8e4m3, Chips, SlotTable>,
                    Keyed<Symbol<Slots<{ FLASH }, Decode>>, m![DownOutputs, Outs]>,
                    _,
                >(device, (table, &at, rows));
            }
        };
        // Gathers hold up what comes after them, so each follows the projection that hides it. They
        // land where the last group's did, which that projection no longer reads.
        let (mut up, mut down) = (
            (alloc::<UpRecords>(), alloc::<UpRows>()),
            alloc::<DownRecords>(),
        );
        // The rows of the first group come last: they may still be on their way from other chips.
        load_up(device, &mut up.0, 0);
        load_down(device, &mut down, 0);
        load_rows(device, &mut up.1, 0);
        let mut opened = open(device, &up, extents(0));
        for group in 0..used - 1 {
            let (tiles, blocks) = extents(group);
            load_up(device, &mut up.0, group + 1);
            load_rows(device, &mut up.1, group + 1);
            let out = close(device, &opened, &down, tiles);
            // Late, since more counts ahead of the gathers would take the place of one that the
            // projection in flight still reads, and hold the gathers up.
            let next = extents(group + 1);
            load_down(device, &mut down, group + 1);
            opened = open(device, &up, next);
            store(device, &out, group, blocks);
        }
        let (tiles, blocks) = extents(used - 1);
        let out = close(device, &opened, &down, tiles);
        store(device, &out, used - 1, blocks);
    }
}

impl ExpertGroups<{ FLASH }, Prefill> {
    /// The codes of a record times their scales, as FP8.
    fn restore_half(device: &mut Device, records: &HalfRecords) -> HalfWeights {
        type Runs = m![Projections, CodeRuns];
        // SAFETY: a record is three parts of codes, then one scale for each 16 of them.
        let (scales, codes) = unsafe {
            (
                view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        FourCluster,
                        HalfSlice,
                        m![
                            RecordParts = 1 # 4,
                            Projections # 8,
                            CodeRuns
                        ],
                    >,
                    _,
                >(view::tile::<
                    m![ScaleParts],
                    3,
                    m![
                        RecordParts = 1 # 4,
                        ScaleParts = 3 # 8,
                        CodeRuns
                    ],
                    _,
                >(
                    view::tile::<
                        m![RecordParts],
                        1,
                        m![RecordParts = 1 # 4, ScaleParts, CodeRuns],
                        _,
                    >(
                        records
                            .view()
                            .reinterpret::<f8e4m3, m![RecordParts, ScaleParts, CodeRuns]>(),
                        3,
                    ),
                    0,
                )),
                view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        FourCluster,
                        HalfSlice,
                        m![Projections # 4, CodeRuns, RunCodes],
                    >,
                    _,
                >(view::tile::<
                    m![RecordParts],
                    3,
                    m![RecordParts = 3 # 4, CodeRuns, RunCodes],
                    _,
                >(
                    records
                        .view()
                        .reinterpret::<f4e2m1, m![RecordParts, CodeRuns, RunCodes]>(),
                    0,
                )),
            )
        };
        let scales = contramap::<
            FourTrf<HalfSlice, m![1], Runs>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![Projections, CodeRuns / 32], m![CodeRuns % 32]>,
            _,
        >(device, scales);
        contract(
            device,
            Contract::<
                HalfWeights,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<
                        f8e4m3,
                        Packets<Runs, m![RunCodes # 32], m![RunCodes], Runs, m![RunCodes]>,
                    >,
                    Packets<Runs, m![RunCodes # 32]>,
                    Packets<Runs, m![RunCodes]>,
                    Packets<m![{ Runs }, RunCodes / 8], m![RunCodes % 8]>,
                >,
            >::new(LaneMode::Sequential),
            (codes, &scales, ()),
        )
    }
}

impl ExpertGroups<{ FLASH }, Prefill> {
    /// The gate and up projections of the first `tiles` tiles of a group's rows, within the record's
    /// bounds.
    fn project_half(
        device: &mut Device,
        weights: &HalfWeights,
        rows: &HalfRows,
        records: &HalfRecords,
        tiles: usize,
    ) -> HalfSums {
        type Steps = m![
            { FourTiles },
            Gates,
            WideFeatures / 64,
            WideFeatures / 16 % 2,
            WideFeatures % 16
        ];
        let upper = record_scales::<m![Gates # 8]>(device, records, UPPER_PACKET);
        let lower = record_scales::<m![Gates # 8]>(device, records, LOWER_PACKET);
        let held = contramap::<
            FourTrf<HalfSlice, m![{ FourRows } % 8], m![{ FourRows } / 8, Inputs]>,
            { Transport::Switch(Tu::Sub) },
            Routed<
                m![{ FourRows } % 8, { FourTiles }, { FourRows } / 8 % 4],
                Packets<
                    m![
                        { FourRows } % 8,
                        { FourTiles },
                        { FourRows } / 8 % 4,
                        Inputs / 32
                    ],
                    m![Inputs % 32],
                    m![Inputs % 32],
                    m![{ FourRows } % 8, { FourTiles }, ExpertSlices % 4],
                    m![Inputs],
                >,
            >,
            _,
        >(
            device,
            (
                rows.view(),
                SwitchConfig::InterTranspose {
                    slice1: 4,
                    slice0: 1,
                    time0: 1,
                },
                Prefix::<FourTiles>::new(tiles),
            ),
        );
        let weights = view::relabel::<
            DmTensorView<
                _,
                Chips,
                FourCluster,
                HalfSlice,
                m![
                    Gates # 3,
                    WideFeatures / 64,
                    WideFeatures / 16 % 2,
                    WideFeatures % 16,
                    Inputs
                ],
            >,
            _,
        >(view::tile::<
            m![Projections],
            2,
            m![Projections = 2 # 3, CodeRuns, RunCodes],
            _,
        >(weights.view(), 0));
        let mut sums = alloc::<HalfSums>();
        contract(
            device,
            Contract::<
                HalfSums,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![{ Steps }, Inputs / 32], m![Inputs % 32]>,
                    Packets<m![{ Steps }, { FourRows } / 8 % 4], m![Inputs]>,
                    Packets<m![{ Steps }, { FourRows } / 8 % 4], m![1]>,
                    Packets<
                        m![{ Steps }, { FourRows } / 8 % 4],
                        m![{ FourRows } % 8],
                        Turned<
                            m![
                                { FourTiles },
                                Gates,
                                WideFeatures % 32 / 2,
                                { FourRows } % 8
                            ],
                            m![WideFeatures % 2],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.reduce_slices::<{ ReduceOp::Sum }, _, m![
                    { FourTiles },
                    Gates,
                    WideFeatures / 16 % 2,
                    WideFeatures % 16
                ]>()
                .plain()
                .max(&lower)
                .min(&upper)
            }),
            (
                weights,
                &held,
                (sums.view_mut(), Prefix::<FourTiles>::new(tiles)),
            ),
        );
        sums
    }

    /// The SiLU of the gate times the up projection, both before their tensor scales.
    fn gate_half(
        device: &mut Device,
        sums: &HalfSums,
        [gate, output]: &[HalfScales<m![1 # 8]>; 2],
        tiles: usize,
    ) -> HalfMids {
        type Part = m![{ FourTiles }, Gates = 1 # 2, { FourRows } % 8, WideFeatures % 32];
        type PartMut = m![{ FourTiles }, Gates = 1 #{!} 2, { FourRows } % 8, WideFeatures % 32];
        let (mut gated, mut out) = (alloc::<HalfSums>(), alloc::<HalfMids>());
        map(
            device,
            Map::<
                HalfSums,
                Packets<
                    m![{ FourTiles }, { FourRows } % 8, WideFeatures % 32 / 8],
                    m![WideFeatures % 8],
                >,
            >::on(|x| x.fp(|x| x.mul1(gate).stash().sigmoid().mul(Stash))),
            (
                view::tile::<m![Gates], 1, Part, _>(sums.view(), 0),
                (
                    view::tile::<m![Gates], 1, PartMut, _>(gated.view_mut(), 0),
                    Prefix::<FourTiles>::new(tiles),
                ),
            ),
        );
        zip_with(
        device,
        ZipWith::<
            HalfMids,
            Interleave<FourTiles, m![{ FourRows } % 8, WideFeatures % 32 / 8]>,
        >::eights(|x| {
            x.fp(|x| x.zip_mul()
                .mul1(output))
                .max(-FP8_MAX)
                .min(FP8_MAX)
        }),
        (
            view::tile::<m![Gates], 1, Part, _>(gated.view(), 0),
            view::tile::<m![Gates], 1, Part, _>(sums.view(), 1),
            (out.view_mut(), Prefix::<FourTiles>::new(tiles)),
        ),
    );
        out
    }
}

impl ExpertGroups<{ FLASH }, Prefill> {
    /// Runs the groups of experts that a pair shares, each expert over its rows, into the slots.
    fn run_fours(
        &self,
        device: &mut Device,
        records: &HbmTensor<i8, Chips, m![{ Local<Prefill> }, { HalfRecord }]>,
        acts: &Table<f8e4m3, GlobalRows<{ FLASH }, Prefill>, Hid>,
        slots: &mut Table<f8e4m3, Slots<{ FLASH }, Prefill>, Hid>,
    ) {
        type Acts = m![{ AllRows<Prefill> }, ExpertSlices, Inputs];
        type SlotTable = m![{ Symbol<Slots<{ FLASH }, Prefill>> }, DownOutputs, Outs];
        type Loaded = m![{ Four } % 2, Halves, ExpertSlices];
        /// The weights of a group, its bounded projections, and the scales of what gates them.
        type Opened = (HalfWeights, HalfSums, [HalfScales<m![1 # 8]>; 2]);
        /// Blocks of 64 rows in half a group.
        const HALF_BLOCKS: usize = RowQuads::SIZE;
        // SAFETY: the slices of an expert hold its inputs in order.
        let acts: HbmTensor<f8e4m3, Chips, Acts> =
            unsafe { view::relabel::<HbmTensorView<_, Chips, Acts>, _>(acts.view()).alias() };
        let load =
            |device: &mut Device, (record, rows): &mut (HalfRecords, HalfRows), group: usize| {
                type Record = m![HalfKib # 64, Kib];
                type RowSlice = m![{ Four } % 2, 2, ExpertSlices / 4, { FourRows } / 8 % 4];
                type Row = m![{ FourRows } % 8, { FourTiles }, ExpertSlices % 4, Inputs];
                let (record, rows) = (
                    view::relabel::<DmTensorViewMut<_, Chips, FourCluster, Loaded, Record>, _>(
                        record.view_mut(),
                    ),
                    view::relabel::<DmTensorViewMut<_, Chips, FourCluster, RowSlice, Row>, _>(
                        rows.view_mut(),
                    ),
                );
                let at = group_of::<_, Four>(&self.starts, group);
                flat_map::<FourDm<i8, Loaded, Record>, Keyed<Local<Prefill>, HalfRecord>, _>(
                    device,
                    (records.view(), &at, record),
                );
                let at = group_of::<_, m![{ Four }, { FourRows }]>(&self.gather, group);
                let lengths = group_of::<_, Four>(&self.rows, group);
                flat_map::<
                    FourDm<f8e4m3, RowSlice, Row>,
                    Keyed<AllRows<Prefill>, m![ExpertSlices, Inputs]>,
                    _,
                >(
                    device,
                    (
                        acts.view(),
                        &at,
                        Lengths::<FourRows, _>::new(&lengths, 0),
                        rows,
                    ),
                );
            };
        let used = self.active.extent::<AllGroups<Prefill>>();
        if used == 0 {
            return;
        }
        let extents = |group: usize| {
            (
                group_of::<_, Four>(&self.tiles, group).extent::<FourTiles>(),
                group_of::<_, Four>(&self.blocks, group).extent::<m![{ FourRows } / 64]>(),
            )
        };
        let open =
            |device: &mut Device, (record, rows): &(HalfRecords, HalfRows), tiles| -> Opened {
                let weights = Self::restore_half(device, record);
                let scales = [GATE_PACKET, OUTPUT_PACKET]
                    .map(|at| record_scales::<m![1 # 8]>(device, record, at));
                let sums = Self::project_half(device, &weights, rows, record, tiles);
                (weights, sums, scales)
            };
        let close = |device: &mut Device,
                     (weights, sums, scales): &Opened,
                     (tiles, blocks): (usize, usize)| {
            let mid = Self::gate_half(device, sums, scales, tiles);
            let mut out = alloc::<HalfOuts>();
            project_wide(device, weights, &mid, &mut out, 0, blocks.min(HALF_BLOCKS));
            if blocks > HALF_BLOCKS {
                project_wide(device, weights, &mid, &mut out, 1, blocks - HALF_BLOCKS);
            }
            out
        };
        let mut store = |device: &mut Device, out: &HalfOuts, group: usize, blocks: usize| {
            let at = group_of::<
                _,
                m![{ FourRows } / ({ StoreRows<Prefill> }), { Four }, { FourRows } % ({ StoreRows<Prefill> })],
            >(&self.scatter, group);
            for block in 0..blocks {
                // SAFETY: a block's offsets lie one after another; rows past a list name spare slots.
                let (table, at) = unsafe {
                    (
                        view::relabel::<HbmTensorViewMut<_, Chips, SlotTable>, _>(slots.view_mut()),
                        view::tile::<
                            m![{ FourRows } / 64],
                            1,
                            m![
                                { FourRows } / 64 = 1 # 8,
                                { FourRows } % 64 / 32,
                                { Four },
                                { FourRows } % 32
                            ],
                            _,
                        >(
                            view::relabel::<
                                HbmTensorView<
                                    _,
                                    Chips,
                                    m![
                                        { FourRows } / 64,
                                        { FourRows } % 64 / 32,
                                        { Four },
                                        { FourRows } % 32
                                    ],
                                >,
                                _,
                            >(at.view()),
                            block,
                        )
                        .alias::<Chips, m![
                            { FourRows } % 64 / 32,
                            { Four },
                            { FourRows } % 32
                        ]>(),
                    )
                };
                flat_map::<
                    HbmTensor<f8e4m3, Chips, SlotTable>,
                    Keyed<Symbol<Slots<{ FLASH }, Prefill>>, m![DownOutputs, Outs]>,
                    _,
                >(
                    device,
                    (
                        table,
                        &at,
                        view::tile::<
                            m![{ FourRows } / 64],
                            1,
                            m![
                                { FourRows } / 64 = 1 # 8,
                                { FourRows } % 8,
                                Outs % 256
                            ],
                            _,
                        >(out.view(), block),
                    ),
                );
            }
        };
        // As in `run_eights`.
        let mut loaded = (alloc::<HalfRecords>(), alloc::<HalfRows>());
        load(device, &mut loaded, 0);
        let mut opened = open(device, &loaded, extents(0).0);
        for group in 0..used - 1 {
            load(device, &mut loaded, group + 1);
            // A count may land where the projection in flight still reads one, and then waits for it. So
            // counts come after the gathers, which that projection hides.
            let (own, next) = (extents(group), extents(group + 1));
            let out = close(device, &opened, own);
            opened = open(device, &loaded, next.0);
            store(device, &out, group, own.1);
        }
        let own = extents(used - 1);
        let out = close(device, &opened, own);
        store(device, &out, used - 1, own.1);
    }
}

impl Part {
    /// Weighs the outputs of a chip's experts for each row of every chip and sums them.
    // APPROX: FP8 at one fixed scale, where the reference sums in FP32.
    fn combine_eights(
        self,
        device: &mut Device,
        slots: &Table<f8e4m3, Slots<{ FLASH }, Decode>, Hid>,
        weights: &Table<f32, GlobalRows<{ FLASH }, Decode>, RouteLanes>,
        sent: &mut HbmTensor<f8e4m3, Chips, PartRow<Peer8, Decode>>,
    ) {
        load_ahead(
            device,
            <Peer8 as M>::SIZE * self.rows.div_ceil(BlockWide::SIZE),
            |device, at| load_slots::<Decode>(device, slots, weights, (self, at)),
            |device, loaded, at| {
                let (peer, block) = (at % <Peer8 as M>::SIZE, at / <Peer8 as M>::SIZE);
                let sum = weigh_slots::<f8e4m3>(device, loaded, (1.0, FP8_MAX));
                let into = view::relabel::<
                    HbmTensorViewMut<
                        _,
                        Chips,
                        SideBlocks<Peer8, m![1], PartRows<Decode>, BlockCodes>,
                    >,
                    _,
                >(sent.view_mut());
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        sum.view(),
                        side_block!(into, [Peer8; 8, m![1], PartRows<Decode>, BlockCodes], (#{!}), peer, block),
                    ),
                );
            },
            |_| (),
        );
    }

    /// As [`combine_eights`], as INT8 codes with a scale for each 256 features.
    // APPROX: INT8 at a scale for 256 features, where the reference sums in FP32.
    fn combine_fours(
        self,
        device: &mut Device,
        slots: &Table<f8e4m3, Slots<{ FLASH }, Prefill>, Hid>,
        weights: &Table<f32, GlobalRows<{ FLASH }, Prefill>, RouteLanes>,
        (codes, scales): &mut (
            HbmTensor<i8, Chips, PartRow<Peer8, Prefill>>,
            HbmTensor<f32, Chips, PartScale<Peer8, Prefill>>,
        ),
    ) {
        load_ahead(
            device,
            <Peer8 as M>::SIZE * self.rows.div_ceil(BlockWide::SIZE),
            |device, at| load_slots::<Prefill>(device, slots, weights, (self, at)),
            |device, loaded, at| {
                let (peer, block) = (at % <Peer8 as M>::SIZE, at / <Peer8 as M>::SIZE);
                let sum =
                    weigh_slots::<bf16>(device, loaded, (const { 1.0 / SLOT_SCALE }, BF16_MAX));
                let (code, scale) = encode_sum(device, sum);
                let (codes, scales) = (
                    view::relabel::<
                        HbmTensorViewMut<
                            _,
                            Chips,
                            SideBlocks<Peer8, m![1], PartRows<Prefill>, BlockCodes>,
                        >,
                        _,
                    >(codes.view_mut()),
                    view::relabel::<
                        HbmTensorViewMut<
                            _,
                            Chips,
                            SideBlocks<Peer8, m![1], PartRows<Prefill>, BlockScale>,
                        >,
                        _,
                    >(scales.view_mut()),
                );
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        code.view(),
                        side_block!(codes, [Peer8; 8, m![1], PartRows<Prefill>, BlockCodes], (#{!}), peer, block),
                    ),
                );
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        scale.view(),
                        side_block!(scales, [Peer8; 8, m![1], PartRows<Prefill>, BlockScale], (#{!}), peer, block),
                    ),
                );
            },
            |_| (),
        );
    }
}

impl<P: Phased> Sums<P> {
    /// Sums what the chips of a switch made for each switch, and swaps the sums: a chip then has one of
    /// each switch for its rows. A part leaves before the next one is summed.
    // APPROX: INT8 at a scale for 256 features, where the reference sums in FP32.
    fn return_sums(
        device: &mut Device,
        received: &P::Partials<Peer8, Chips>,
        rows: usize,
    ) -> Sums<P> {
        let mut swapped = Sums::<P>::new();
        each_part::<P>(device, rows, |device, part| {
            let (mut codes, mut scales): PartSums<P> = (alloc(), alloc());
            load_ahead(
                device,
                Sides::SIZE * part.rows.div_ceil(BlockWide::SIZE),
                |device, at| {
                    P::load_near(device, received, part, (at % Sides::SIZE, at / Sides::SIZE))
                },
                |device, parts, at| {
                    let (side, block) = (at % Sides::SIZE, at / Sides::SIZE);
                    let sum = P::sum_near(device, parts);
                    let (code, scale) = encode_sum(device, sum);
                    let (codes, scales) = (
                        view::relabel::<
                            HbmTensorViewMut<
                                _,
                                Chips,
                                SideBlocks<Side, m![1], PartRows<P>, BlockCodes>,
                            >,
                            _,
                        >(codes.view_mut()),
                        view::relabel::<
                            HbmTensorViewMut<
                                _,
                                Chips,
                                SideBlocks<Side, m![1], PartRows<P>, BlockScale>,
                            >,
                            _,
                        >(scales.view_mut()),
                    );
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            code.view(),
                            side_block!(codes, [Side; 2, m![1], PartRows<P>, BlockCodes], (#{!}), side, block),
                        ),
                    );
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            scale.view(),
                            side_block!(scales, [Side; 2, m![1], PartRows<P>, BlockScale], (#{!}), side, block),
                        ),
                    );
                },
                |_| (),
            );
            swap_far::<_, PartRows<P>, Symbol<Hid>, _>(
                device,
                &codes,
                (part, part.rows),
                &mut swapped.codes,
            );
            swap_far::<_, PartEights<P>, EightScales, _>(
                device,
                &scales,
                (part, part.rows.div_ceil(8)),
                &mut swapped.scales,
            );
        });
        swapped
    }
}

impl<P: Phase<{ FLASH }>> Sums<P> {
    /// What [`add_sums`] adds for wave `at` of `part`.
    fn load_sums(
        device: &mut Device,
        sums: &PartSums<P>,
        shared: &Table<bf16, Rows<{ FLASH }, P>, Hid>,
        (part, at): (Part, usize),
    ) -> SumParts {
        type Waves<P, E> = m![{ Side }, { PartRows<P> } / 128, { E }];
        type One<P, E> = m![
            { Side },
            { PartRows<P> } / 128 = 1 # ({ PartRows<P> } / 128),
            { E }
        ];
        type Codes = m![WaveRows, Hid];
        type Scales = m![WaveRows / 8, Hid / 256, WaveRows % 8];
        let (codes, scales) = (
            view::relabel::<HbmTensorView<_, Chips, Waves<P, Codes>>, _>(sums.0.view()),
            view::relabel::<HbmTensorView<_, Chips, Waves<P, Scales>>, _>(sums.1.view()),
        );
        let codes = contramap::<SumCodes, { Transport::Tdma }, (), _>(
            device,
            view::tile::<m![{ PartRows<P> } / 128], 1, One<P, Codes>, _>(codes, at),
        );
        let scales = contramap::<SumScales, { Transport::Tdma }, (), _>(
            device,
            view::tile::<m![{ PartRows<P> } / 128], 1, One<P, Scales>, _>(scales, at),
        );
        let shared = contramap::<FeatureTile<bf16>, { Transport::Tdma }, (), _>(
            device,
            wave(shared, part.past::<P, 128>() + at),
        );
        (codes, scales, shared)
    }

    /// What the experts of both switches made of a wave, and the shared experts' output, summed.
    fn add_sums(device: &mut Device, (codes, scales, shared): &SumParts) -> FeatureTile<bf16> {
        // SAFETY: both slices of 256 features hold their scale.
        let scales = contramap::<
            WaveVrf<m![{ Side }, WaveRows % 8, 1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![{ Side }, WaveRows % 8], m![1 # 8]>,
            _,
        >(
            device,
            view::relabel::<
                DmTensorView<_, Chips, WaveCluster, WaveSlice, m![{ Side }, WaveRows % 8]>,
                _,
            >(scales.view()),
        );
        let shared = contramap::<
            WaveVrf<m![WaveRows % 8, Hid % 128]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![WaveRows % 8, Hid % 128 / 8], m![Hid % 8]>,
            _,
        >(device, shared.view());
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                FeatureTile<bf16>,
                Down<
                    Sides,
                    Packets<m![WaveRows % 8, Hid % 128 / 8, { Side }], m![Hid % 8]>,
                    m![WaveRows % 8, Hid % 128 / 8],
                    m![Hid % 8],
                >,
            >::words(
                |x| x.from_fixed(31).fours().mul(&scales),
                |sum| sum.eights().plus(&shared),
            ),
            codes.view(),
        )
    }
}

impl HeadGate {
    /// The weight of each stream of each row in the head's input.
    fn stream_gates(
        &self,
        device: &mut Device,
        streams: &JoinedTile,
    ) -> GateDm<m![WaveRows % 64, Str # 8]> {
        type EachRow = Packets<m![WaveRows % 64], m![1 # 8]>;
        let parts = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                JoinedDm<f32, m![WaveRows % 64, 1 # 8]>,
                Along<
                    Wid,
                    Packets<m![WaveRows % 64, Wid % 64 / 8], m![Wid % 8]>,
                    m![WaveRows % 64],
                >,
            >::on(
                |x| x.fours().square().mul1(const { 1.0 / Wid::SIZE as f32 }),
                |sum| sum.pad(),
            ),
            streams.view(),
        );
        let inverse = reduce(
            device,
            Reduce::<{ ReduceOp::Sum }, GateDm<m![WaveRows % 64, 1 # 8]>, Slices<EachRow>>::after(
                |x| x.first().add(RMS_EPSILON).rsqrt().pad(),
            ),
            parts.view(),
        );
        // SAFETY: every slice holds the sum over all of them.
        let inverse = contramap::<
            JoinedRegister<m![WaveRows % 64, 1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            EachRow,
            _,
        >(
            device,
            view::relabel::<
                DmTensorView<_, Chips, WaveCluster, m![Wid / 64], m![WaveRows % 64, 1 # 8]>,
                _,
            >(inverse.view()),
        );
        let parts = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                JoinedDm<f32, m![WaveRows % 64, Str, 1 # 8]>,
                Along<
                    Wid,
                    Packets<m![WaveRows % 64, Str, Wid % 64 / 8], m![Wid % 8]>,
                    m![WaveRows % 64, Str],
                >,
            >::on(
                |x| x.fours().mul(&inverse).mul1(&self.weight),
                |sum| sum.pad(),
            ),
            streams.view(),
        );
        let logits = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                GateDm<m![WaveRows % 64, Str]>,
                Slices<
                    Packets<
                        m![WaveRows % 64, Str],
                        m![1 # 8],
                        Turned<m![WaveRows % 64, Str / 2], m![Str % 2]>,
                    >,
                >,
            >::after(|x| x),
            parts.view(),
        );
        map(
            device,
            Map::<GateDm<m![WaveRows % 64, Str # 8]>, Packets<m![WaveRows % 64], m![Str # 8]>>::on(
                |x| {
                    x.first()
                        .mul(&self.scale)
                        .add(&self.base)
                        .sigmoid()
                        .pad()
                        .plus(RMS_EPSILON)
                },
            ),
            logits.view(),
        )
    }
}

impl<P: Phase<{ FLASH }>> Scorer<P> {
    /// The scores of a tile's tokens for the rows of a pass.
    fn score_tokens(
        device: &mut Device,
        weight: &TokenTile<P>,
        rows: &PassRegister<P>,
        scale: &LogitVrf<P, m![1 # 8]>,
    ) -> TokenScores<P> {
        contract(
            device,
            Contract::<
                TokenScores<P>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![BlockTokens, Hid % 64 / 32], m![Hid % 32]>,
                    Packets<m![BlockTokens, { InPart<P> } / 8], m![Hid % 64]>,
                    Packets<m![BlockTokens, { InPart<P> } / 8], m![1]>,
                    Packets<m![BlockTokens, { InPart<P> } / 8], PassLane<P>>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.reduce_slices::<{ ReduceOp::Sum }, _, m![BlockTokens]>()
                    .plain()
                    .fp(|x| x.mul(scale))
            }),
            (weight.view(), rows, ()),
        )
    }
}

impl<P: Phase<{ FLASH }>> Ranks<P> {
    /// The inverse of [`tokens_of`].
    fn ranks_of<C: M, S: M, E: M>(
        device: &mut Device,
        tokens: &DmTensor<i32, Chips, C, S, E>,
    ) -> DmTensor<f32, Chips, C, S, E> {
        map(
            device,
            Map::<DmTensor<f32, Chips, C, S, E>>::words(|x| {
                x.rsub(LAST_TOKEN).from_fixed(INTEGER_BITS)
            }),
            tokens.view(),
        )
    }
}

impl Head<{ FLASH }, Dram> {
    /// The best token of a chip's vocabulary for the rows of a pass, and its score.
    fn best_of_chip<P: Phase<{ FLASH }>>(
        &self,
        device: &mut Device,
        (scorer, ranks): (&Scorer<P>, &Ranks<P>),
        rows: &PassRegister<P>,
    ) -> [DmTensor<f32, Chips, PassCluster<P>, MergedSlice<P>, PassLane<P>>; 2] {
        let mut best: TileBest<P> = [alloc(), alloc()];
        let mut edge = alloc::<TokenTile<P>>();
        load_ahead(
            device,
            LAST_TILE,
            |device, at| {
                let mut weight = alloc::<TokenTile<P>>();
                load_tokens::<P>(device, self, at, &mut weight);
                weight
            },
            |device, weight, at| {
                let scores = scorer.score(device, weight, rows);
                take_best(device, &scores, ranks, &mut best, at);
            },
            |device| load_tokens::<P>(device, self, LAST_TILE, &mut edge),
        );
        let scores = scorer.score_last(device, &edge, rows);
        take_best(device, &scores, ranks, &mut best, LAST_TILE);
        let [scores, names] = best;
        let names = map(
            device,
            Map::<
                LogitDm<P, f32, m![HeadTiles, { PassLane<P> }]>,
                Packets<m![HeadTiles], PassLane<P>>,
            >::on(|x| x.fp(|x| x.add(&ranks.tiles))),
            names.view(),
        );
        let [scores, names] = first_best::<HeadTiles, _, _, _>(device, &scores, &names);
        let scores = join_blocks::<P>(device, &scores);
        let names = join_blocks::<P>(device, &names);
        first_best::<TokenBlocks, _, _, _>(device, &scores, &names)
    }
}

impl<P: Phase<{ FLASH }>> TailState<{ FLASH }, P> {
    /// The best token of the whole vocabulary for every row of a switch.
    fn merge_best(&mut self, device: &mut Device) {
        type MergeDm<P, D, E> = DmTensor<
            D,
            Chips,
            m![{ SwitchRows<P> } / ({ Symbol<MergePart<P>> })],
            m![{ SwitchRows<P> } % ({ Symbol<MergePart<P>> }) / 8 # 256],
            E,
        >;
        type RowLane<P> = m![{ SwitchRows<P> } % 8];
        type Each<P> = m![{ Peer4 }, { RowLane<P> }];
        let live = SwitchRows::<P>::SIZE;
        share_half::<_, HalfHeadRows<{ FLASH }, P>, _, _>(
            device,
            &self.local.scores,
            live,
            &mut self.gathered.scores,
        );
        share_half::<_, HalfHeadRows<{ FLASH }, P>, _, _>(
            device,
            &self.local.tokens,
            live,
            &mut self.gathered.tokens,
        );
        let scores = contramap::<MergeDm<P, f32, Each<P>>, { Transport::Tdma }, (), _>(
            device,
            &self.gathered.scores,
        );
        let tokens = contramap::<MergeDm<P, i32, Each<P>>, { Transport::Tdma }, (), _>(
            device,
            &self.gathered.tokens,
        );
        let ranks = Ranks::<P>::ranks_of(device, &tokens);
        let [scores, ranks] = first_best::<Owners<4>, _, _, RowLane<P>>(device, &scores, &ranks);
        let tokens = tokens_of(device, &ranks);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (scores.view(), self.global.scores.view_mut()),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (tokens.view(), self.global.tokens.view_mut()),
        );
        publish::<P>(device, &self.global.tokens, &mut self.published);
    }
}

impl Head<{ FLASH }, Dram> {
    /// Picks the best token of the rows that `rows` loads for each of `passes`.
    fn pick_best<P: Phase<{ FLASH }>>(
        &self,
        device: &mut Device,
        state: &mut TailState<{ FLASH }, P>,
        passes: usize,
        rows: impl Fn(&mut Device, &TailState<{ FLASH }, P>, usize) -> PassRegister<P>,
    ) {
        type InPass<P> = m![
            { SwitchRows<P> } / ({ PassRow<P> }) = 1 #{!} ({ SwitchRows<P> } / ({ PassRow<P> })),
            { PassRow<P> }
        ];
        let scorer = Scorer::load(device, self);
        let ranks = Ranks::load(device, self);
        for pass in 0..passes {
            let rows = rows(device, state, pass);
            let [scores, ranks] = self.best_of_chip(device, (&scorer, &ranks), &rows);
            let tokens = tokens_of(device, &ranks);
            macro_rules! store {
            ($values:ident, $into:expr) => {
                let into = view::tile::<m![{ SwitchRows<P> } / ({ PassRow<P> })], 1, InPass<P>, _>(view::relabel::<HbmTensorViewMut<_, Chips, m![{ SwitchRows<P> } / ({ PassRow<P> }), { PassRow<P> }]>, _>($into.view_mut()), pass);
                contramap::<_, { Transport::Tdma }, (), _>(device, ($values.view(), into));
            };
        }
            store!(scores, state.local.scores);
            store!(tokens, state.local.tokens);
        }
        state.merge_best(device);
    }

    /// The candidates of a chip's vocabulary for the rows of a pass, and their scores.
    fn offers_of_chip<P: Phase<{ FLASH }>>(
        &self,
        device: &mut Device,
        (scorer, numbers): (&Scorer<P>, &Numbers<P>),
        rows: &PassRegister<P>,
    ) -> (Offered<P, f32>, Offered<P, i32>) {
        let (mut tops, mut names) = (alloc::<Offered<P, f32>>(), alloc::<Offered<P, i32>>());
        let mut edge = alloc::<TokenTile<P>>();
        load_ahead(
            device,
            LAST_TILE,
            |device, at| {
                let mut weight = alloc::<TokenTile<P>>();
                load_tokens::<P>(device, self, at, &mut weight);
                weight
            },
            |device, weight, at| {
                let scores = scorer.score(device, weight, rows);
                numbers.best_two(device, scores, (&mut tops, &mut names), at);
            },
            |device| load_tokens::<P>(device, self, LAST_TILE, &mut edge),
        );
        let scores = scorer.score_last(device, &edge, rows);
        numbers.best_two(device, scores, (&mut tops, &mut names), LAST_TILE);
        let tokens = numbers.tokens(device, &names);
        (tops, tokens)
    }
}

impl Head<{ FLASH }, Dram> {
    /// Draws a token for each of the first `picked` rows, which `rows` loads for each pass. A chip
    /// draws those that it holds among the rows of its switch.
    fn draw_tokens<P: Phase<{ FLASH }>>(
        &self,
        device: &mut Device,
        (state, draw): (&mut TailState<{ FLASH }, P>, &mut Draw<'_, { FLASH }, P>),
        picked: usize,
        rows: impl Fn(&mut Device, &TailState<{ FLASH }, P>, usize) -> PassRegister<P>,
    ) {
        type Passes<P> = m![{ SwitchRows<P> } / ({ PassRow<P> })];
        type Row<P> = m![
            { PassRow<P> } / 8,
            TokenBlocks,
            HeadTiles,
            OfferRanks,
            TokenGroups,
            { PassLane<P> }
        ];
        let workspace = &mut *draw.workspace;
        let scorer = Scorer::load(device, self);
        let numbers = Numbers::load(device, self);
        for pass in 0..picked.div_ceil(PassRow::<P>::SIZE) {
            let rows = rows(device, state, pass);
            let (scores, tokens) = self.offers_of_chip(device, (&scorer, &numbers), &rows);
            macro_rules! store {
            ($values:ident, $into:expr) => {
                let into = view::tile::<Passes<P>, 1, m![{ Passes<P> } = 1 #{!} ({ Passes<P> }), { Row<P> }], _>(view::relabel::<HbmTensorViewMut<_, Chips, m![{ Passes<P> }, { Row<P> }]>, _>($into.view_mut()), pass);
                contramap::<_, { Transport::Tdma }, (), _>(device, ($values.view(), into));
            };
        }
            store!(scores, workspace.offered_scores);
            store!(tokens, workspace.offered_tokens);
        }
        state.draw_offered(device, draw, picked);
    }
}

impl<P: Phase<{ FLASH }>> TailState<{ FLASH }, P> {
    /// Draws the tokens of a chip's rows out of what every chip of its switch offers for them.
    fn draw_offered(
        &mut self,
        device: &mut Device,
        draw: &mut Draw<'_, { FLASH }, P>,
        picked: usize,
    ) {
        let workspace = &mut *draw.workspace;
        // The first chip of a switch holds the first rows, so none has more.
        let most = picked.min(HeadRows::<{ FLASH }, P>::SIZE);
        exchange_offers::<P, _>(
            device,
            &workspace.offered_scores,
            most.div_ceil(Lanes::SIZE),
            &mut workspace.received_scores,
        );
        exchange_offers::<P, _>(
            device,
            &workspace.offered_tokens,
            most.div_ceil(Lanes::SIZE),
            &mut workspace.received_tokens,
        );
        let drawing = Drawing::<P>::load(device, draw.tables);
        for at in 0..most.div_ceil(DrawRow::<P>::SIZE) {
            type Waves<P> = m![{ Symbol<HeadRows<{ FLASH }, P>> } / ({ DrawRow<P> })];
            let scores = offers_of::<P, f32>(device, &workspace.received_scores, at);
            let tokens = offers_of::<P, i32>(device, &workspace.received_tokens, at);
            let rows = RowDraws::load(device, draw.params, at);
            let drawn = drawing.draw(device, (&scores, &tokens), &rows);
            // SAFETY: every slice of a row holds its token, of which the first writes it.
            let drawn = unsafe {
                drawn
                    .view()
                    .reshape::<Chips, DrawCluster<P>, DrawSum<P>, DrawLane<P>>()
            }
            .slice_tile::<m![16], 1, m![{ DrawGroup<P> }, 1 # 16]>(0);
            // SAFETY: waves are contiguous.
            let into = view::tile::<
                Waves<P>,
                1,
                m![{ Waves<P> } = 1 #{!} ({ Waves<P> }), { DrawRow<P> }],
                _,
            >(
                view::relabel::<HbmTensorViewMut<_, Chips, m![{ Waves<P> }, { DrawRow<P> }]>, _>(
                    workspace.own.view_mut(),
                ),
                at,
            );
            contramap::<_, { Transport::Tdma }, (), _>(device, (drawn, into));
        }
        share_half::<_, HeadRows<{ FLASH }, P>, _, _>(
            device,
            &workspace.own,
            HeadRows::<{ FLASH }, P>::SIZE,
            &mut workspace.drawn,
        );
        publish::<P>(device, &workspace.drawn, &mut self.published);
    }
}

impl<P: Phase<{ FLASH }>> Fed<'_, { FLASH }, P> {
    /// Overwrites fed rows' tokens with the tokens picked in the previous step.
    fn resolve_tokens(self, device: &mut Device) {
        if self.feed.enabled.extent::<m![Lane]>() == 0 {
            return;
        }
        type FeedCl = m![1 # 2];
        type FeedSl<P> = m![{ OwnRows<P> } / 8 # 256];
        type FeedDm<P, E> = DmTensor<i32, Chips, FeedCl, FeedSl<P>, E>;
        // SAFETY: picked tokens are contiguous in groups of eight.
        let picked: HbmTensor<i32, Chips, m![{ SwitchRows<P> } / 8, Lanes]> = unsafe {
            view::relabel::<HbmTensorView<_, Chips, m![{ SwitchRows<P> } / 8, Lanes]>, _>(
                self.picked.view(),
            )
            .alias()
        };
        let gathered = flat_map::<
            FeedDm<P, m![{ OwnRows<P> } % 8, Lanes]>,
            Keyed<m![{ SwitchRows<P> } / 8], m![Lanes]>,
            _,
        >(device, (&picked, &self.feed.offsets));
        let mask = contramap::<FeedDm<P, m![{ OwnRows<P> } % 8, Lanes]>, { Transport::Tdma }, (), _>(
            device,
            &self.feed.mask,
        );
        let mask = contramap::<
            VrfTensor<i32, Chips, FeedCl, FeedSl<P>, m![{ OwnRows<P> } % 8, Lanes]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, mask.view());
        let chosen = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                FeedDm<P, m![{ OwnRows<P> } % 8]>,
                Along<
                    Lanes,
                    Packets<m![{ OwnRows<P> } % 8], m![Lanes]>,
                    m![{ OwnRows<P> } % 8],
                    order::Dense,
                >,
            >::words(|x| x.and(&mask).fours(), |s| s.pad()),
            gathered.view(),
        );
        let host = contramap::<FeedDm<P, m![{ OwnRows<P> } % 8]>, { Transport::Tdma }, (), _>(
            device,
            &*self.tokens,
        );
        let host = contramap::<
            VrfTensor<i32, Chips, FeedCl, FeedSl<P>, m![{ OwnRows<P> } % 8]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, host.view());
        let resolved = map(
            device,
            Map::<FeedDm<P, m![{ OwnRows<P> } % 8]>>::words(|x| x.or(&host)),
            chosen.view(),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (resolved.view(), self.tokens.view_mut()),
        );
    }
}

impl QueryWeight {
    /// Projects `q_lora_fp8` onto the attention heads, applies per-head RMSNorm and R-RoPE on the last
    /// 64 features, and stores FP8 queries.
    fn project_queries<P: Phase<{ FLASH }>>(
        &self,
        device: &mut Device,
        turn: &Rotation<Rows<{ FLASH }, P>, Dim>,
        rows: &Table<f8e4m3, Rows<{ FLASH }, P>, Low>,
        part: Part,
        into: &mut HbmTensor<f8e4m3, Chips, m![{ OwnRows<P> }, Hds, Dim]>,
    ) {
        type QHeadDm<D, E> = DmTensor<D, Chips, QCl, QSum, E>;
        type QHeadVrf<E> = VrfTensor<f32, Chips, QCl, QSum, E>;
        type Rope = QHeadDm<f32, m![WaveRows / 64, WaveRows % 8, Outputs, Planes]>;
        let first = part.past::<P, 128>();
        let load_rope = |device: &mut Device,
                         tbl: &HbmTensor<f32, Chips, m![{ OwnRows<P> }, Dim / 2]>,
                         at: usize| {
            // SAFETY: slice 3 holds the rotary coefficients for the last 64 features.
            let view = view::tile::<
                m![Dim / 128],
                1,
                m![
                    { OwnRows<P> } / 128 = 1 # ({ OwnRows<P> } / 128),
                    WaveRows / 64,
                    WaveRows % 64,
                    Dim / 128 = 1 # 4,
                    Outputs,
                    Planes
                ],
                _,
            >(
                view::tile::<
                    m![{ OwnRows<P> } / 128],
                    1,
                    m![
                        { OwnRows<P> } / 128 = 1 # ({ OwnRows<P> } / 128),
                        WaveRows / 64,
                        WaveRows % 64,
                        Dim / 128,
                        Outputs,
                        Planes
                    ],
                    _,
                >(
                    view::relabel::<
                        HbmTensorView<
                            _,
                            Chips,
                            m![
                                { OwnRows<P> } / 128,
                                WaveRows / 64,
                                WaveRows % 64,
                                Dim / 128,
                                Outputs,
                                Planes
                            ],
                        >,
                        _,
                    >(tbl.view()),
                    at,
                ),
                3,
            );
            contramap::<Rope, { Transport::Tdma }, (), _>(device, view)
        };
        let load = |device: &mut Device, at: usize| {
            let at = first + at;
            (
                contramap::<QAct, { Transport::Tdma }, (), _>(device, wave(rows, at)),
                load_rope(device, &turn.cos, at),
                load_rope(device, &turn.sin, at),
            )
        };
        let project = |device: &mut Device,
                       (rows, cos, sin): &mut (QAct, Rope, Rope),
                       at: usize| {
            let at = first + at;
            let trf = contramap::<QTrf, { Transport::Switch(Tu::Sub) }, Unpaired<Low>, _>(
                device,
                (rows.view(), SWAP_PAIR),
            );
            let heads = contract(
                device,
                Contract::<
                    QHeadDm<bf16, m![WaveRows / 64, WaveRows % 8, QOut % 512]>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<m![QOut % 512 / 128, QOut % 128, Low % 128 / 32], m![Low % 32]>,
                        Packets<
                            m![QOut % 512 / 128, QOut % 128, Low % 128 / 64, WaveRows / 8],
                            m![Low % 64],
                        >,
                        Packets<m![QOut % 512 / 128, QOut % 128, WaveRows / 8], m![1]>,
                        Packets<
                            m![QOut % 512 / 128, QOut % 128, WaveRows / 8],
                            m![WaveRows % 8],
                            Turned<m![QOut % 512 / 4, WaveRows / 64, WaveRows % 8], m![QOut % 4]>,
                        >,
                    >,
                >::then(LaneMode::Interleaved, |x| {
                    x.plain()
                        .fp(|x| x.mul(&self.scales).mul1(const { 1.0 / ACT_SCALE }))
                        .reduce_slices::<{ ReduceOp::Sum }, _, m![QOut % 512, WaveRows / 64]>()
                }),
                (self.codes.view(), &trf, ()),
            );
            // SAFETY: `QOut % 512` is one head's `Dim = 512` features.
            let heads_d: QHeadDm<bf16, m![WaveRows / 64, WaveRows % 8, Dim]> = view::relabel(heads);
            let mean = reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    QHeadDm<f32, m![WaveRows / 64, WaveRows % 8, 1 # 8]>,
                    Along<
                        Dim,
                        Packets<
                            m![WaveRows / 64, WaveRows % 8, Dim / 8],
                            m![Dim % 8],
                            m![Dim % 8],
                            m![WaveRows / 64, WaveRows % 8, Dim / 16],
                            m![Dim % 16],
                        >,
                        m![WaveRows / 64, WaveRows % 8],
                    >,
                >::on(
                    |x| x.fours().square().mul1(const { 1.0 / Dim::SIZE as f32 }),
                    |s| s.pad(),
                ),
                heads_d.view(),
            );
            let inv = map(
                device,
                Map::<
                    QHeadVrf<m![WaveRows / 64, WaveRows % 8, 1 # 8]>,
                    Packets<m![WaveRows / 64, WaveRows % 8], m![1 # 8]>,
                    { Tu::Sub },
                >::on(|x| x.first().add(RMS_EPSILON).sqrt().rdiv(ACT_SCALE).pad()),
                mean.view(),
            );
            let mut out = map(
                device,
                Map::<
                    QHeadDm<f8e4m3, m![WaveRows / 64, WaveRows % 8, Dim]>,
                    Packets<
                        m![WaveRows / 64, WaveRows % 8, Dim / 8],
                        m![Dim % 8],
                        m![Dim % 8],
                        m![WaveRows / 64, WaveRows % 8, Dim / 16],
                        m![Dim % 16],
                    >,
                >::on(|x| x.fp(|x| x.mul(&inv)).max(-FP8_MAX).min(FP8_MAX)),
                heads_d.view(),
            );
            let mut rot_tail =
                alloc::<QHeadDm<bf16, m![WaveRows / 64, WaveRows % 8, Outputs, Planes]>>();
            #[unroll]
            for half in 0..2 {
                let cos = contramap::<
                    QHeadVrf<m![WaveRows % 8, Outputs, Planes]>,
                    { Transport::Direct(Tu::Sub) },
                    Packets<m![WaveRows % 8, Outputs, Planes / 8], m![Planes % 8]>,
                    _,
                >(
                    device,
                    view::tile::<
                        m![WaveRows / 64],
                        1,
                        m![
                            WaveRows / 64 = 1 # 2,
                            WaveRows % 8,
                            Outputs,
                            Planes
                        ],
                        _,
                    >(cos.view(), half),
                );
                let sin = contramap::<
                    QHeadVrf<m![WaveRows % 8, Outputs, Planes]>,
                    { Transport::Direct(Tu::Sub) },
                    Packets<m![WaveRows % 8, Outputs, Planes / 8], m![Planes % 8]>,
                    _,
                >(
                    device,
                    view::tile::<
                        m![WaveRows / 64],
                        1,
                        m![
                            WaveRows / 64 = 1 # 2,
                            WaveRows % 8,
                            Outputs,
                            Planes
                        ],
                        _,
                    >(sin.view(), half),
                );
                // SAFETY: the last 64 features are two terms of 32 planes.
                let tail_in = view::tile::<
                    m![TurnHalves],
                    1,
                    m![
                        WaveRows / 64 = 1 # 2,
                        WaveRows % 8,
                        Dim / 128 = 1 # 4,
                        TurnHalves = 1 # 2,
                        TurnTerms,
                        Planes
                    ],
                    _,
                >(
                    view::tile::<
                        m![Dim / 128],
                        1,
                        m![
                            WaveRows / 64 = 1 # 2,
                            WaveRows % 8,
                            Dim / 128 = 1 # 4,
                            TurnHalves,
                            TurnTerms,
                            Planes
                        ],
                        _,
                    >(
                        view::tile::<
                            m![WaveRows / 64],
                            1,
                            m![
                                WaveRows / 64 = 1 # 2,
                                WaveRows % 8,
                                Dim / 128,
                                TurnHalves,
                                TurnTerms,
                                Planes
                            ],
                            _,
                        >(
                            view::relabel::<
                                DmTensorView<
                                    _,
                                    Chips,
                                    QCl,
                                    QSum,
                                    m![
                                        WaveRows / 64,
                                        WaveRows % 8,
                                        Dim / 128,
                                        TurnHalves,
                                        TurnTerms,
                                        Planes
                                    ],
                                >,
                                _,
                            >(heads_d.view()),
                            half,
                        ),
                        3,
                    ),
                    1,
                );
                zip_with(
                    device,
                    ZipWith::<
                        QHeadDm<bf16, m![WaveRows % 8, Outputs, Planes]>,
                        Unzip<TurnTerms, m![WaveRows % 8, Outputs], m![Planes / 16], 16>,
                    >::eights(|x| {
                        x.fp(|x| x.mul(&cos, ()).mul1((), &sin).zip_add())
                    }),
                    (
                        tail_in,
                        view::tile::<
                            m![WaveRows / 64],
                            1,
                            m![
                                WaveRows / 64 = 1 #{!} 2,
                                WaveRows % 8,
                                Outputs,
                                Planes
                            ],
                            _,
                        >(rot_tail.view_mut(), half),
                    ),
                );
            }
            // SAFETY: overwrites the rotated tail `[448..512]` of each head with its normed FP8 codes.
            let tail_out = view::tile::<
                m![TurnHalves],
                1,
                m![
                    WaveRows / 64,
                    WaveRows % 8,
                    Dim / 128 = 1 #{!} 4,
                    TurnHalves = 1 #{!} 2,
                    Outputs,
                    Planes
                ],
                _,
            >(
                view::tile::<
                    m![Dim / 128],
                    1,
                    m![
                        WaveRows / 64,
                        WaveRows % 8,
                        Dim / 128 = 1 #{!} 4,
                        TurnHalves,
                        Outputs,
                        Planes
                    ],
                    _,
                >(
                    view::relabel::<
                        DmTensorViewMut<
                            _,
                            Chips,
                            QCl,
                            QSum,
                            m![
                                WaveRows / 64,
                                WaveRows % 8,
                                Dim / 128,
                                TurnHalves,
                                Outputs,
                                Planes
                            ],
                        >,
                        _,
                    >(out.view_mut()),
                    3,
                ),
                1,
            );
            map(
                device,
                Map::<
                    QHeadDm<f8e4m3, m![WaveRows / 64, WaveRows % 8, Outputs, Planes]>,
                    Packets<
                        m![WaveRows / 64, WaveRows % 8, Outputs, Planes / 8],
                        m![Planes % 8],
                        m![Planes % 8],
                        m![WaveRows / 64, WaveRows % 8, Outputs, Planes / 16],
                        m![Planes % 16],
                    >,
                >::on(|x| x.fp(|x| x.mul(&inv)).max(-FP8_MAX).min(FP8_MAX)),
                (rot_tail.view(), tail_out),
            );
            // SAFETY: `QOut` is `Hds * Dim`.
            let out: QHeadDm<f8e4m3, m![WaveRows / 64, WaveRows % 8, QOut % 512]> =
                view::relabel(out);
            let dst = view::tile::<
                m![{ OwnRows<P> } / 128],
                1,
                m![
                    { OwnRows<P> } / 128 = 1 #{!} ({ OwnRows<P> } / 128),
                    WaveRows,
                    QOut
                ],
                _,
            >(
                view::relabel::<
                    HbmTensorViewMut<_, Chips, m![{ OwnRows<P> } / 128, WaveRows, QOut]>,
                    _,
                >(into.view_mut()),
                at,
            );
            contramap::<_, { Transport::Tdma }, (), _>(device, (out.view(), dst));
        };
        load_ahead(device, part.waves(), load, project, |_| ());
    }
}

impl Part {
    /// Projects attended head groups through `wo_a` (`GroupBlocks`) into FP8 `o_lora_fp8`.
    fn project_grouped<P: Phase<{ FLASH }>>(
        self,
        device: &mut Device,
        weight: &GroupWeight,
        rows: &HbmTensor<f8e4m3, Chips, m![{ OwnRows<P> }, OGrp, GWidth]>,
        into: &mut Table<f8e4m3, Rows<{ FLASH }, P>, OOut>,
        last: impl FnOnce(&mut Device),
    ) {
        type GSum = m![OGrp / 2, OLow / 512, WaveRows / 8, OLow % 512 / 256];
        type GScVrf = VrfTensor<f32, Chips, GroupCluster, GroupSlice, m![OLow % 512 / 128, 1 # 8]>;
        type GAct = DmTensor<
            f8e4m3,
            Chips,
            GroupCluster,
            m![OGrp / 2, OLow / 512, { PairedSlice<GWidth> }],
            PairedRows<GWidth>,
        >;
        type GTrf = TrfTensor<
            f8e4m3,
            Chips,
            GroupCluster,
            GroupSlice,
            m![WaveRows % 8],
            m![GWidth % 128 / 64, WaveRows / 8, GWidth % 64],
        >;
        type GOut = DmTensor<f8e4m3, Chips, GroupCluster, GSum, m![WaveRows % 8, OLow % 256]>;
        let first = self.past::<P, 128>();
        let sc = contramap::<
            GScVrf,
            { Transport::Direct(Tu::Sub) },
            Packets<m![OLow % 512 / 128], m![1 # 8]>,
            _,
        >(device, weight.1.view());
        let project = |device: &mut Device, rows: &mut GAct, at: usize| {
            let trf = contramap::<GTrf, { Transport::Switch(Tu::Sub) }, Unpaired<GWidth>, _>(
                device,
                (rows.view(), SWAP_PAIR),
            );
            let y = contract(
                device,
                Contract::<
                    GOut,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<
                            m![OLow % 512 / 128, OLow % 128, GWidth % 128 / 32],
                            m![GWidth % 32],
                        >,
                        Packets<
                            m![
                                OLow % 512 / 128,
                                OLow % 128,
                                GWidth % 128 / 64,
                                WaveRows / 8
                            ],
                            m![GWidth % 64],
                        >,
                        Packets<m![OLow % 512 / 128, OLow % 128, WaveRows / 8], m![1]>,
                        Packets<
                            m![OLow % 512 / 128, OLow % 128, WaveRows / 8],
                            m![WaveRows % 8],
                            Turned<m![OLow % 256 / 8, WaveRows % 8], m![OLow % 8]>,
                        >,
                    >,
                >::then(LaneMode::Interleaved, |x| {
                    x.plain()
                        .fp(|x| x.mul(&sc))
                        .reduce_slices::<{ ReduceOp::Sum }, _, m![OLow % 256]>()
                }),
                (weight.0.view(), &trf, ()),
            );
            // SAFETY: `OOut` is `OGrp * OLow`.
            let dst = view::tile::<
                m![{ OwnRows<P> } / 128],
                1,
                m![
                    { OwnRows<P> } / 128 = 1 #{!} ({ OwnRows<P> } / 128),
                    WaveRows,
                    OGrp,
                    OLow
                ],
                _,
            >(
                view::relabel::<
                    HbmTensorViewMut<_, Chips, m![{ OwnRows<P> } / 128, WaveRows, OGrp, OLow]>,
                    _,
                >(into.view_mut()),
                first + at,
            );
            contramap::<_, { Transport::Tdma }, (), _>(device, (y.view(), dst));
        };
        load_ahead(
            device,
            self.waves(),
            |device, at| {
                contramap::<GAct, { Transport::Tdma }, (), _>(device, wave(rows, first + at))
            },
            project,
            last,
        );
    }

    /// Projects `o_lora_fp8` through `wo_b` (8192 -> 4096, split across clusters) into `attn_out_bf16`.
    fn project_out_b<P: Phase<{ FLASH }>>(
        self,
        device: &mut Device,
        weight: &OutWeight,
        rows: &Table<f8e4m3, Rows<{ FLASH }, P>, OOut>,
        into: &mut Table<bf16, Rows<{ FLASH }, P>, Hid>,
        last: impl FnOnce(&mut Device),
    ) {
        type BSum = m![Hid % 2048 / 512, WaveRows / 8, Hid % 512 / 128];
        type BScVrf = VrfTensor<f32, Chips, OutCluster, OutSlice, m![Hid % 512 / 128, 1 # 8]>;
        type BAct = DmTensor<
            f8e4m3,
            Chips,
            OutCluster,
            m![Hid % 2048 / 512, { PairedSlice<OOut> }],
            PairedRows<OOut>,
        >;
        type BTrf = TrfTensor<
            f8e4m3,
            Chips,
            OutCluster,
            OutSlice,
            m![WaveRows % 8],
            m![OOut % 128 / 64, WaveRows / 8, OOut % 64],
        >;
        type BOut = DmTensor<bf16, Chips, OutCluster, BSum, m![WaveRows % 8, Hid % 128]>;
        let first = self.past::<P, 128>();
        let sc = contramap::<
            BScVrf,
            { Transport::Direct(Tu::Sub) },
            Packets<m![Hid % 512 / 128], m![1 # 8]>,
            _,
        >(device, weight.1.view());
        let project = |device: &mut Device, rows: &mut BAct, at: usize| {
            let trf = contramap::<BTrf, { Transport::Switch(Tu::Sub) }, Unpaired<OOut>, _>(
                device,
                (rows.view(), SWAP_PAIR),
            );
            let y = contract(
                device,
                Contract::<
                    BOut,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<m![Hid % 512, OOut % 128 / 32], m![OOut % 32]>,
                        Packets<m![Hid % 512, OOut % 128 / 64, WaveRows / 8], m![OOut % 64]>,
                        Packets<m![Hid % 512, WaveRows / 8], m![1]>,
                        Packets<
                            m![Hid % 512, WaveRows / 8],
                            m![WaveRows % 8],
                            Turned<m![Hid % 128 / 4, WaveRows % 8], m![Hid % 4]>,
                        >,
                    >,
                >::then(LaneMode::Interleaved, |x| {
                    x.plain()
                        .fp(|x| x.mul(&sc).mul1(const { 1.0 / ACT_SCALE }))
                        .reduce_slices::<{ ReduceOp::Sum }, _, m![Hid % 128]>()
                }),
                (weight.0.view(), &trf, ()),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (y.view(), wave_mut(into, first + at)),
            );
        };
        load_ahead(
            device,
            self.waves(),
            |device, at| {
                contramap::<BAct, { Transport::Tdma }, (), _>(device, wave(rows, first + at))
            },
            project,
            last,
        );
    }
}

impl SharedExperts<{ FLASH }, { Quantization::FP8_BLOCK }, (Every, Dram)> {
    /// Projects and gates the features of the shared experts of `layer`.
    fn open_shared<R: AxisName>(
        &self,
        device: &mut Device,
        layer: usize,
        rows: &Table<f8e4m3, R, Hid>,
        waves: usize,
        mid: &mut Table<f8e4m3, R, Mid>,
    ) {
        let pairs = waves.div_ceil(2);
        if pairs == 0 {
            return;
        }
        let w1 = Projection::<Hid, Mid>::load(
            device,
            &layer_of(&self.w1.codes, layer),
            &layer_of(&self.w1.scales, layer),
        );
        let w3 = Projection::<Hid, Mid>::load(
            device,
            &layer_of(&self.w3.codes, layer),
            &layer_of(&self.w3.scales, layer),
        );
        let gate = |device: &mut Device, rows: &mut ProjectPair<Hid, Mid>, at: usize| {
            let rows = hold_pair(device, rows);
            let g = w1.run::<f32>(device, &rows, const { 1.0 / ACT_SCALE });
            let u = w3.run::<f32>(device, &rows, const { 1.0 / ACT_SCALE });
            let sg = map(
                device,
                Map::<
                    Projected<f32, Hid, Mid>,
                    Packets<m![WaveRows % 8, { HeldOutputs<Hid, Mid> } / 8], m![Mid % 8]>,
                >::tagged(
                    [
                        Cmp::Greater(SWIGLU_LIMIT),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ],
                    |x| {
                        x.fp(|x| {
                            x.mul(tag::two_imm((IF_FIRST, 0.0f32), (Guard::all(), 1.0f32)))
                                .add(tag::two_imm(
                                    (IF_FIRST, SWIGLU_LIMIT),
                                    (Guard::all(), 0.0f32),
                                ))
                                .stash()
                                .sigmoid()
                                .mul1(Stash)
                        })
                    },
                ),
                g.view(),
            );
            let ud = map(
                device,
                Map::<
                    Projected<f32, Hid, Mid>,
                    Packets<m![WaveRows % 8, { HeldOutputs<Hid, Mid> } / 8], m![Mid % 8]>,
                >::on(|x| x.max(-SWIGLU_LIMIT).min(SWIGLU_LIMIT)),
                u.view(),
            );
            let q = zip_with(
                device,
                ZipWith::<
                    Projected<f8e4m3, Hid, Mid>,
                    Interleave<m![WaveRows % 8], m![{ HeldOutputs<Hid, Mid> } / 8]>,
                >::eights(|p| {
                    p.fp(|x| x.zip_mul().mul1(MID_SCALE))
                        .max(-FP8_MAX)
                        .min(FP8_MAX)
                }),
                (sg.view(), ud.view()),
            );
            contramap::<_, { Transport::Tdma }, (), _>(device, (q.view(), wave_pair_mut(mid, at)));
        };
        load_ahead(
            device,
            pairs,
            |device, at| load_pair::<Hid, Mid, R>(device, rows, at),
            gate,
            |_| (),
        );
    }

    /// Projects the features of the shared experts of `layer` back.
    fn close_shared<R: AxisName>(
        &self,
        device: &mut Device,
        layer: usize,
        mid: &Table<f8e4m3, R, Mid>,
        waves: usize,
        into: &mut Table<bf16, R, Hid>,
    ) {
        let pairs = waves.div_ceil(2);
        if pairs == 0 {
            return;
        }
        let w2 = Projection::<Mid, Hid>::load(
            device,
            &layer_of(&self.w2.codes, layer),
            &layer_of(&self.w2.scales, layer),
        );
        load_ahead(
            device,
            pairs,
            |device, at| load_pair::<Mid, Hid, R>(device, mid, at),
            |device, rows, at| {
                let rows = hold_pair(device, rows);
                let y = w2.run::<bf16>(device, &rows, const { 1.0 / MID_SCALE });
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (y.view(), wave_pair_mut(into, at)),
                );
            },
            |_| (),
        );
    }
}

impl LandedBlock {
    /// As [`by_halves`], of a block that each cluster read once.
    fn from_once(device: &mut Device, once: &OnceRows) -> EntryTile {
        let once = view::relabel::<
            DmTensorView<
                _,
                Chips,
                WaveCluster,
                m![1 # 4, BlockEntries % 16, Dim / 128],
                m![BlockEntries / 16, Dim % 128 / 64, Dim % 64],
            >,
            _,
        >(once.view());
        contramap::<
            EntryTile,
            { Transport::Switch(Tu::Sub) },
            Packets<
                m![
                    Dim % 128 / 64,
                    BlockEntries / 16,
                    Dim % 64 / 32,
                    BlockEntries % 16
                ],
                m![Dim % 32],
                m![Dim % 32],
                m![Dim % 128 / 64, BlockEntries / 16, Dim % 64 / 32],
                m![Dim % 32],
            >,
            _,
        >(
            device,
            (once, SwitchConfig::CustomBroadcast { ring_size: 256 }),
        )
    }
}

impl<P: Phase<{ FLASH }>> Attending<'_, P> {
    /// Attends the waves of `part` over `B` blocks, as [`attend_wave`] does each, and runs `last` in the
    /// last of them.
    fn attend_layer<B: AxisName>(
        &self,
        device: &mut Device,
        back: &Rotation<Rows<{ FLASH }, P>, Dim>,
        (queries, chosen): (
            &HbmTensor<f8e4m3, Chips, m![{ OwnRows<P> }, Hds, Dim]>,
            &Attended<i32, Rows<{ FLASH }, P>>,
        ),
        part: Part,
        into: &mut HbmTensor<f8e4m3, Chips, m![{ OwnRows<P> }, OGrp, GWidth]>,
        last: impl FnOnce(&mut Device),
    ) {
        let mut store = |device: &mut Device,
                         out: &AttendDm<f8e4m3, m![Hds, Dim % 128]>,
                         at: usize| {
            // SAFETY: `Hds * Dim == OGrp * GWidth`.
            let into = view::tile::<
                m![{ OwnRows<P> } / 128],
                1,
                m![
                    { OwnRows<P> } / 128 = 1 #{!} ({ OwnRows<P> } / 128),
                    WaveRows,
                    Hds,
                    Dim
                ],
                _,
            >(
                view::relabel::<
                    HbmTensorViewMut<_, Chips, m![{ OwnRows<P> } / 128, WaveRows, Hds, Dim]>,
                    _,
                >(into.view_mut()),
                at,
            );
            let out = contramap::<HeadBursts, { Transport::Switch(Tu::Sub) }, (), _>(device, out);
            contramap::<_, { Transport::Tdma }, (), _>(device, (out.view(), into));
        };
        let mut landing = Landing {
            queries: alloc(),
            turn: (alloc(), alloc()),
            window: alloc(),
            mask: alloc(),
            block: LandedBlock::new(),
        };
        let land_block = |device: &mut Device, landing: &mut Landing, at: usize| {
            if const { B::SIZE > 1 } {
                self.land_block::<B>(device, chosen, (at, 1), &mut landing.block);
            }
        };
        let (first, end) = (part.past::<P, 128>(), part.waves() - 1);
        self.land::<B>(device, queries, back, first, &mut landing);
        land_block(device, &mut landing, first);
        for at in 0..end {
            let at = first + at;
            let ahead = |device: &mut Device, landing: &mut Landing| {
                self.land::<B>(device, queries, back, at + 1, landing);
            };
            let then =
                |device: &mut Device, landing: &mut Landing| land_block(device, landing, at + 1);
            let out = attend_wave::<P, B>(device, self, chosen, at, &mut landing, ahead, then);
            store(device, &out, at);
        }
        let at = first + end;
        let ahead = |device: &mut Device, _: &mut Landing| last(device);
        let out = attend_wave::<P, B>(device, self, chosen, at, &mut landing, ahead, |_, _| ());
        store(device, &out, at);
    }
}

impl CoarseSpans {
    /// Pools runs of tokens that join one entry into a gate and a value each, which take the place of
    /// a row's.
    fn pool_spans<P: Phase<{ FLASH }>>(
        &self,
        device: &mut Device,
        bias: &HbmTensor<f32, Chips, m![CoarsePositions, Dim]>,
        pooled: &mut Gated<CoarseRows<{ FLASH }, P>, Dim>,
    ) {
        type Table<P> = Symbol<CoarseRows<{ FLASH }, P>>;
        type PairOf<E> = HbmTensor<i32, Chips, m![Lane, { E }]>;
        /// The offsets of pair `at` of the self.
        fn pair_of<All: Cells, E: Cells>(
            table: &HbmTensor<i32, Chips, All>,
            at: usize,
        ) -> PairOf<E> {
            // SAFETY: self are contiguous, and nothing writes them while they are read.
            unsafe {
                view::tile::<m![Spans / 2], 1, m![Spans / 2 = 1 # 256, Lane, { E }], _>(
                    view::relabel::<HbmTensorView<_, Chips, m![Spans / 2, Lane, { E }]>, _>(
                        table.view(),
                    ),
                    at,
                )
                .alias()
            }
        }
        let hold = |device: &mut Device, tokens: &SpanTile| {
            contramap::<
                SpanRegister<SpanSlice, m![BlockEntries % 4, Dim % 64]>,
                { Transport::Direct(Tu::Sub) },
                EachToken,
                _,
            >(device, tokens.view())
        };
        let hold_total = |device: &mut Device, total: &SpanTotal| {
            contramap::<
                SpanRegister<SpanSum, m![Dim % 64]>,
                { Transport::Direct(Tu::Sub) },
                SpanPackets,
                _,
            >(device, total.view())
        };
        // An odd span shares its pair with one of no tokens, which writes the rows past the launch's.
        for at in 0..self.live.extent::<m![Spans]>().div_ceil(2) {
            let rows = pair_of::<_, m![BlockEntries]>(&self.rows, at);
            let gates =
                flat_map::<SpanTile, Keyed<Table<P>, m![Dim]>, _>(device, (&pooled.gates, &rows));
            let values =
                flat_map::<SpanTile, Keyed<Table<P>, m![Dim]>, _>(device, (&pooled.values, &rows));
            let bias = flat_map::<SpanTile, Keyed<m![CoarsePositions], m![Dim]>, _>(
                device,
                (bias, &pair_of::<_, m![BlockEntries]>(&self.bias, at)),
            );
            let bias = hold(device, &bias);
            let gates = map(
                device,
                Map::<SpanTile, EachToken>::on(|x| x.fp(|x| x.add(&bias))),
                gates.view(),
            );
            let top = over_span::<{ ReduceOp::Max }>(device, &gates);
            // SAFETY: every slice of a span's features holds their highest gate.
            let highest = contramap::<
                SpanRegister<SpanSlice, m![Dim % 64]>,
                { Transport::Direct(Tu::Sub) },
                SpanPackets,
                _,
            >(
                device,
                view::relabel::<DmTensorView<_, Chips, PairCluster, SpanSlice, m![Dim % 64]>, _>(
                    top.view(),
                ),
            );
            let shares = map(
                device,
                Map::<SpanTile, EachToken>::tagged([Cmp::Equal(f32::NEG_INFINITY); 4], |x| {
                    x.fp(|x| x.sub(tag::reg(UNLESS_FIRST, &highest)).exp())
                }),
                gates.view(),
            );
            let mass = over_span::<{ ReduceOp::Sum }>(device, &shares);
            let shares = hold(device, &shares);
            let weighed = map(
                device,
                Map::<SpanTile, EachToken>::on(|x| x.fp(|x| x.mul(&shares))),
                values.view(),
            );
            let sum = over_span::<{ ReduceOp::Sum }>(device, &weighed);
            let top = hold_total(device, &top);
            let gates = map(
                device,
                Map::<SpanTotal, SpanPackets>::on(|x| x.fp(|x| x.ln().add(&top))),
                mass.view(),
            );
            let mass = hold_total(device, &mass);
            let values = map(
                device,
                Map::<SpanTotal, SpanPackets>::on(|x| x.fp(|x| x.div(&mass))),
                sum.view(),
            );
            let into = pair_of::<_, m![1]>(&self.write, at);
            flat_map::<HbmTensor<f32, Chips, m![{ Table<P> }, Dim]>, Keyed<Table<P>, m![Dim]>, _>(
                device,
                (pooled.gates.view_mut(), &into, gates.view()),
            );
            flat_map::<HbmTensor<f32, Chips, m![{ Table<P> }, Dim]>, Keyed<Table<P>, m![Dim]>, _>(
                device,
                (pooled.values.view_mut(), &into, values.view()),
            );
        }
    }
}

impl<P: Phase<{ FLASH }>> Launch<'_, { FLASH }, P> {
    /// Joins the launch's rows that close a coarse entry of `layer` to its running sums, and publishes
    /// the entries. [`join_open`] joins the other rows.
    fn pool_coarse(
        &mut self,
        device: &mut Device,
        model: &Model<P>,
        (layer, coarse): (usize, usize),
        waves: usize,
    ) {
        let weights = &model.layers.coarse;
        let (plan, state) = (self.plan, &mut *self.state);
        let (steps, pooled) = (&plan.coarse_steps, &mut state.pooling.coarse);
        let act = &state.attn_act_bf16;
        let gate = load_panel(device, &layer_of(&weights.wgate, coarse));
        let value = load_panel(device, &layer_of(&weights.wkv, coarse));
        load_ahead(
            device,
            waves,
            |device, at| {
                contramap::<PanelAct<Dim>, { Transport::Tdma }, (), _>(device, wave(act, at))
            },
            |device, rows, at| {
                let rows = hold_panel::<Dim>(device, rows.view());
                let gates = run_panel(device, &gate, &rows, 1.0);
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (gates.view(), wave_mut(&mut pooled.gates, at)),
                );
                let values = run_panel(device, &value, &rows, 1.0);
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (values.view(), wave_mut(&mut pooled.values, at)),
                );
            },
            |_| (),
        );
        drop((gate, value));
        let bias = layer_of(&weights.ape, coarse);
        plan.coarse_spans.pool_spans::<P>(device, &bias, pooled);

        let gain = contramap::<RowPart<bf16>, { Transport::Tdma }, (), _>(
            device,
            &layer_of(&weights.norm, coarse),
        );
        let gain = hold_part(device, gain.view());
        let closing = steps.closing.extent::<OwnRows<P>>();
        for at in 0..closing.div_ceil(WaveRows::SIZE) {
            let next = join_steps(device, &bias, self, layer, at);
            let entries = CoarseSteps::<{ FLASH }, P>::close_entry(device, &next);
            let entries = turn_rows(device, entries, &gain, &steps.turn, at);
            let into = wave_of::<Rows<{ FLASH }, P>, _, m![1]>(&steps.entry_write, at);
            write_rows(device, &mut self.pool.lanes, layer, &into, &entries);
        }
    }

    /// Joins the rows that leave their coarse entry of `layer` open to its running sums.
    fn join_open(
        &mut self,
        device: &mut Device,
        model: &Model<P>,
        (layer, coarse): (usize, usize),
    ) {
        let bias = layer_of(&model.layers.coarse.ape, coarse);
        let steps = &self.plan.coarse_steps;
        let waves_of = |count: &Count| count.extent::<OwnRows<P>>().div_ceil(WaveRows::SIZE);
        // The rows that close an entry lead.
        let (closing, live) = (waves_of(&steps.closing), waves_of(&steps.live));
        for at in 0..live - closing {
            join_steps(device, &bias, self, layer, closing + at);
        }
    }
}

impl<P: Phase<{ FLASH }>> FineCloses<{ FLASH }, P> {
    /// Rounds coordinates to E2M1, two a byte: their magnitudes to 0, 0.5, 1, 1.5, 2, 3, 4 or 6.
    fn encode_e2m1(
        device: &mut Device,
        keys: &KeyDm<f32, m![NibblePair, KeyBytes]>,
    ) -> KeyDm<i8, m![KeyBytes]> {
        let mut codes = alloc::<KeyDm<i8, m![NibblePair, KeyBytes]>>();
        // A byte takes the lower code without a sign and the upper one with its own.
        round_keys_e2m1::<8>(device, keys, &mut codes, 0);
        round_keys_e2m1::<-8>(device, keys, &mut codes, 1);
        zip_with(
            device,
            ZipWith::<KeyDm<i8, m![KeyBytes]>, Unzip<NibblePair, m![1], m![KeyBytes / 8]>>::words(
                |x| x.shl1((), 4).zip_add(),
            ),
            codes.view(),
        )
    }
}

impl<P: Phase<{ FLASH }>> FineCloses<{ FLASH }, P> {
    /// The stored codes of index keys: turned, then spread over the Hadamard matrix.
    fn encode_keys(
        device: &mut Device,
        rows: &KeyDm<bf16, m![Idx]>,
        turn: [&KeyTurn; 2],
        mix: &MixRegister<WaveCluster, KeySlice>,
    ) -> KeyDm<i8, m![KeyBytes]> {
        let (kept, terms) = (
            view::tile::<m![TurnHalves], 1, m![1, TurnHalves = 1 # 2, Outputs, Planes], _>(
                view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        WaveCluster,
                        KeySlice,
                        m![1, TurnHalves, Outputs, Planes],
                    >,
                    _,
                >(rows.view()),
                0,
            ),
            view::tile::<m![TurnHalves], 1, m![1, TurnHalves = 1 # 2, TurnTerms, Planes], _>(
                view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        WaveCluster,
                        KeySlice,
                        m![1, TurnHalves, TurnTerms, Planes],
                    >,
                    _,
                >(rows.view()),
                1,
            ),
        );
        let rows = turn_index::<_, _, m![1], _, _>(device, kept, terms, turn);
        let mixed = contract(
            device,
            Contract::<
                KeyDm<f32, m![1, Seq % 2, Seq / 2]>,
                { Transport::Direct(Tu::Main) },
                MixOrder<m![1]>,
            >::then(LaneMode::Interleaved, |x| {
                x.plain().max(-KEY_CLIP).min(KEY_CLIP)
            }),
            (rows.view(), mix, ()),
        );
        FineCloses::<{ FLASH }, P>::encode_e2m1(device, &view::relabel(mixed))
    }
}

impl<P: Phase<{ FLASH }>> Pool<{ FLASH }, P> {
    /// Loads the keys of a chunk of the pages that the rows of a wave read.
    fn load_keys(
        &self,
        device: &mut Device,
        fine: usize,
        pages: &IndexPages<Rows<{ FLASH }, P>>,
        shared: bool,
        (wave, chunk): (usize, usize),
    ) -> IndexKeys {
        type Keyed64<P> = m![{ Symbol<PairKeys<{ FLASH }, P>> } / 32];
        type Page<P> = m![{ Symbol<PairKeys<{ FLASH }, P>> } % 32, Idx / 2];
        let keys = layer_of(&self.pair_keys, fine);
        if shared {
            let at = view::tile::<
                m![IndexChunks],
                1,
                m![
                    { OwnRows<P> } / 128 = 1 # ({ OwnRows<P> } / 128),
                    IndexChunks = 1 # IndexChunks,
                    Halves,
                    Quads,
                    KeyPages
                ],
                _,
            >(
                view::tile::<
                    m![{ OwnRows<P> } / 128],
                    1,
                    m![
                        { OwnRows<P> } / 128 = 1 # ({ OwnRows<P> } / 128),
                        IndexChunks,
                        Halves,
                        Quads,
                        KeyPages
                    ],
                    _,
                >(pages.keys_shared.view(), wave),
                chunk,
            );
            let once = flat_map::<
                DmTensor<
                    i8,
                    Chips,
                    m![Halves],
                    m![1 # 4, { Symbol<PairKeys<{ FLASH }, P>> } % 16, Quads],
                    m![KeyPages, { Symbol<PairKeys<{ FLASH }, P>> } % 32 / 16, Idx / 2],
                >,
                Keyed<Keyed64<P>, Page<P>>,
                _,
            >(device, (keys.view(), at));
            let once = view::relabel::<
                DmTensorView<
                    _,
                    Chips,
                    WaveCluster,
                    m![1 # 4, PageEntries % 16, Quads],
                    m![PageEntries / 16, Idx / 2],
                >,
                _,
            >(once.view());
            contramap::<
                IndexKeys,
                { Transport::Switch(Tu::Sub) },
                Packets<
                    m![PageEntries / 16, Idx / 2 / 32, PageEntries % 16],
                    m![Idx / 2 % 32],
                    m![Idx / 2 % 32],
                    m![PageEntries / 16, Idx / 2 / 32],
                    m![Idx / 2 % 32],
                >,
                _,
            >(
                device,
                (once, SwitchConfig::CustomBroadcast { ring_size: 256 }),
            )
        } else {
            // SAFETY: waves are contiguous.
            let at = view::tile::<
                m![IndexChunks],
                1,
                m![
                    { OwnRows<P> } / 128 = 1 # ({ OwnRows<P> } / 128),
                    IndexChunks = 1 # IndexChunks,
                    WaveRows,
                    Quads,
                    KeyPages
                ],
                _,
            >(
                view::tile::<
                    m![{ OwnRows<P> } / 128],
                    1,
                    m![
                        { OwnRows<P> } / 128 = 1 # ({ OwnRows<P> } / 128),
                        IndexChunks,
                        WaveRows,
                        Quads,
                        KeyPages
                    ],
                    _,
                >(
                    view::relabel::<
                        HbmTensorView<
                            _,
                            Chips,
                            m![{ OwnRows<P> } / 128, IndexChunks, WaveRows, Quads, KeyPages],
                        >,
                        _,
                    >(pages.keys.view()),
                    wave,
                ),
                chunk,
            );
            let keys = flat_map::<
                IndexDm<i8, m![KeyPages, { Page<P> }]>,
                Keyed<Keyed64<P>, Page<P>>,
                _,
            >(device, (keys.view(), at));
            view::relabel(keys)
        }
    }
}

/// What scoring a wave starts with: its queries, the weight of each head and its first keys.
struct Scoring {
    queries: IndexDm<f8e4m3, m![Hds, Idx]>,
    weights: IndexDm<f32, m![Hds]>,
    keys: IndexKeys,
}

impl<P: Phase<{ FLASH }>> Launch<'_, { FLASH }, P> {
    /// Scores the keys of every chunk that the waves of `part` read.
    fn score_waves(&self, device: &mut Device, fine: usize, part: Part, scores: &mut ChunkScores) {
        let (plan, pooling) = (self.plan, &self.state.pooling);
        let bits = WaveBits::of(plan);
        let most = plan.counts.index_chunks.extent::<m![IndexChunks]>();
        let load = |device: &mut Device, at: usize, chunk: usize| {
            self.pool
                .load_keys(device, fine, &plan.index, bits.shares(at), (at, chunk))
        };
        let first = part.past::<P, 128>();
        let end = first + part.waves();
        let open = |device: &mut Device, at: usize| Scoring {
            queries: contramap::<_, { Transport::Tdma }, (), _>(
                device,
                wave(&pooling.index_query_fp8, at),
            ),
            weights: contramap::<_, { Transport::Tdma }, (), _>(
                device,
                wave(&pooling.index_weight, at),
            ),
            keys: load(device, at, 0),
        };
        let mut scoring = open(device, first);
        for at in 0..part.waves() {
            let at = first + at;
            let slot = at % PackWaves::SIZE;
            let queries = contramap::<IndexQueries, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                scoring.queries.view(),
            );
            let weights = contramap::<
                IndexWeights,
                { Transport::Direct(Tu::Sub) },
                Packets<m![Hds / 8], m![Hds % 8]>,
                _,
            >(device, scoring.weights.view());
            let mut score = |device: &mut Device, keys: &IndexKeys, chunk: usize| {
                let row = Scoring::score_keys(device, keys, &queries, &weights);
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        row.view(),
                        view::tile::<
                            m![PackWaves],
                            1,
                            m![
                                IndexChunks = 1 #{!} IndexChunks,
                                PackWaves = 1 #{!} 4,
                                WaveRows,
                                Quads,
                                PageEntries
                            ],
                            _,
                        >(
                            view::tile::<
                                m![IndexChunks],
                                1,
                                m![
                                    IndexChunks = 1 #{!} IndexChunks,
                                    PackWaves,
                                    WaveRows,
                                    Quads,
                                    PageEntries
                                ],
                                _,
                            >(scores.view_mut(), chunk),
                            slot,
                        ),
                    ),
                );
            };
            // The next wave lands under the last chunk, whose scores leave the DMA engine idle.
            let advance = |device: &mut Device, scoring: &mut Scoring| {
                if at + 1 < end {
                    *scoring = open(device, at + 1);
                }
            };
            let chunks = bits.chunks(at, most);
            if chunks == 1 {
                score(device, &scoring.keys, 0);
                advance(device, &mut scoring);
            } else {
                let second = load(device, at, 1);
                score(device, &scoring.keys, 0);
                load_rest(
                    device,
                    second,
                    chunks - 1,
                    |device, past| load(device, at, past + 1),
                    |device, keys, past| score(device, keys, past + 1),
                    |device| advance(device, &mut scoring),
                );
            }
        }
    }
}

impl<P: Phase<{ FLASH }>> Launch<'_, { FLASH }, P> {
    /// Chooses the entries of the fine pool that each row of `part` attends: those of the best scores
    /// among all that it may.
    fn choose_entries(&mut self, device: &mut Device, model: &Model<P>, fine: usize, part: Part) {
        type Packs<P> = m![{ OwnRows<P> } / 512];
        let plan = self.plan;
        let picker = Picker::load(device, &model.selection);
        let mut scores = alloc::<ChunkScores>();
        let bits = WaveBits::of(plan);
        let most = plan.counts.index_chunks.extent::<m![IndexChunks]>();
        // A pack chooses for all its rows at once. What it leaves for those of the other part means
        // nothing: that part chooses again before it attends.
        const { assert!(P::ROWS / Part::COUNT <= PackWaves::SIZE * WaveRows::SIZE) };
        let pack = part.past::<P, 128>() / PackWaves::SIZE;
        self.score_waves(device, fine, part, &mut scores);
        let read = |device: &mut Device, chunk: usize| -> ScoredChunk {
            let loaded =
                contramap::<PickDm<bf16, m![Quads, PageEntries]>, { Transport::Tdma }, (), _>(
                    device,
                    view::tile::<
                        m![IndexChunks],
                        1,
                        m![
                            IndexChunks = 1 # IndexChunks,
                            PackWaves,
                            WaveRows,
                            Quads,
                            PageEntries
                        ],
                        _,
                    >(scores.view(), chunk),
                );
            let loaded = view::relabel(loaded);
            (loaded, plan.index.load_pages(device, pack, chunk))
        };
        let pooled = &mut self.state.pooling.chosen;
        let store = |device: &mut Device, best: &Chosen| {
            let chosen = map(
                device,
                Map::<Chosen>::tagged(EQUALS_ZERO, |x| x.or(tag::reg(IF_FIRST, &picker.blank))),
                best.view(),
            );
            let (chosen, into) = (
                view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        WaveCluster,
                        PickSlice,
                        m![AttendBlocks = 4, BlockEntries],
                    >,
                    _,
                >(chosen.view()),
                view::tile::<
                    m![AttendBlocks],
                    4,
                    m![
                        { Packs<P> } = 1 #{!} ({ OwnRows<P> } / 512),
                        PackWaves,
                        AttendBlocks = 4 #{!} 5,
                        WaveRows,
                        BlockEntries
                    ],
                    _,
                >(
                    view::tile::<
                        Packs<P>,
                        1,
                        m![
                            { Packs<P> } = 1 #{!} ({ OwnRows<P> } / 512),
                            PackWaves,
                            AttendBlocks,
                            WaveRows,
                            BlockEntries
                        ],
                        _,
                    >(
                        view::relabel::<
                            HbmTensorViewMut<
                                _,
                                Chips,
                                m![{ Packs<P> }, PackWaves, AttendBlocks, WaveRows, BlockEntries],
                            >,
                            _,
                        >(pooled.view_mut()),
                        pack,
                    ),
                    1,
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(device, (chosen, into));
        };
        picker.choose(device, bits.chunks_of(pack, most), read, store);
    }
}

impl<P: Phase<{ FLASH }>> IndexPages<Rows<{ FLASH }, P>> {
    /// The pages behind chunk `chunk` of the keys that the rows of a pack score.
    fn load_pages(
        &self,
        device: &mut Device,
        pack: usize,
        chunk: usize,
    ) -> PickDm<i32, m![Quads, KeyPages]> {
        type Pages = PickDm<i32, m![Quads, KeyPages]>;
        if chunk < NEAR_CHUNKS {
            let table = view::relabel::<
                HbmTensorView<
                    _,
                    Chips,
                    m![
                        { OwnRows<P> } / 512,
                        PackWaves,
                        WaveRows,
                        Quads,
                        CandidatePages / 8,
                        KeyPages
                    ],
                >,
                _,
            >(self.entries.view());
            contramap::<Pages, { Transport::Tdma }, (), _>(
                device,
                view::tile::<
                    m![CandidatePages / 8],
                    1,
                    m![
                        { OwnRows<P> } / 512 = 1 # ({ OwnRows<P> } / 512),
                        PackWaves,
                        WaveRows,
                        Quads,
                        CandidatePages / 8 = 1 # 3,
                        KeyPages
                    ],
                    _,
                >(
                    view::tile::<
                        m![{ OwnRows<P> } / 512],
                        1,
                        m![
                            { OwnRows<P> } / 512 = 1 # ({ OwnRows<P> } / 512),
                            PackWaves,
                            WaveRows,
                            Quads,
                            CandidatePages / 8,
                            KeyPages
                        ],
                        _,
                    >(table, pack),
                    chunk,
                ),
            )
        } else {
            let table = view::relabel::<
                HbmTensorView<
                    _,
                    Chips,
                    m![
                        { OwnRows<P> } / 512,
                        PackWaves,
                        IndexChunks,
                        WaveRows,
                        Quads,
                        KeyPages
                    ],
                >,
                _,
            >(self.entry_chunks.view());
            contramap::<Pages, { Transport::Tdma }, (), _>(
                device,
                view::tile::<
                    m![IndexChunks],
                    1,
                    m![
                        { OwnRows<P> } / 512 = 1 # ({ OwnRows<P> } / 512),
                        PackWaves,
                        IndexChunks = 1 # IndexChunks,
                        WaveRows,
                        Quads,
                        KeyPages
                    ],
                    _,
                >(
                    view::tile::<
                        m![{ OwnRows<P> } / 512],
                        1,
                        m![
                            { OwnRows<P> } / 512 = 1 # ({ OwnRows<P> } / 512),
                            PackWaves,
                            IndexChunks,
                            WaveRows,
                            Quads,
                            KeyPages
                        ],
                        _,
                    >(table, pack),
                    chunk,
                ),
            )
        }
    }
}
impl<P: Phase<{ FLASH }>> Routes<{ FLASH }, P> {
    /// Writes the weights of tile `at`, each in the lane of its pick.
    fn write_weights<R: AxisName>(
        device: &mut Device,
        weights: &RoutePicks<f32>,
        table: &mut Table<f32, R, RouteLanes>,
        at: usize,
    ) {
        let picks = gather_picks(device, weights);
        let packed = map(
            device,
            Map::<PackDm<f32, PackPicks<8>>, PackOrder>::on(|x| x),
            picks.view(),
        );
        // SAFETY: no pick names the lanes past the last.
        let packed: PackDm<f32, m![TileRows % 8, RouteLanes]> = unsafe { packed.reshape() };
        contramap::<_, { Transport::Tdma }, (), _>(device, (packed.view(), tile_mut(table, at)));
    }

    /// The experts that the token of each row of tile `at` names, and their weights.
    fn route_tokens(
        device: &mut Device,
        table: &HbmTensor<i32, Chips, m![{ Symbol<Vocabulary<{ FLASH }>> }, Picks, Lane]>,
        experts: &HbmTensor<i32, Chips, m![Experts]>,
        offsets: &Ids<Rows<{ FLASH }, P>>,
        logits: &RouteDm<f32, m![Experts]>,
        at: usize,
    ) -> (RoutePicks<i32>, RoutePicks<f32>) {
        // SAFETY: tiles are contiguous, and nothing writes the offsets while they are read.
        let offsets: HbmTensor<i32, Chips, m![TileRows]> = unsafe {
            view::tile::<
                m![{ OwnRows<P> } / 512],
                1,
                m![
                    { OwnRows<P> } / 512 = 1 # ({ OwnRows<P> } / 512),
                    TileRows
                ],
                _,
            >(
                view::relabel::<HbmTensorView<_, Chips, m![{ OwnRows<P> } / 512, TileRows]>, _>(
                    offsets.view(),
                ),
                at,
            )
            .alias()
        };
        let ids = flat_map::<
            RouteDm<i32, m![Picks, Lane]>,
            Keyed<Symbol<Vocabulary<{ FLASH }>>, m![Picks, Lane]>,
            _,
        >(device, (table, &offsets));
        let ids: RoutePicks<i32> = view::relabel(ids);
        let experts =
            contramap::<RouteDm<i32, m![Experts]>, { Transport::Tdma }, (), _>(device, experts);
        let weights = Routes::<{ FLASH }, P>::route_by_token(device, logits, &ids, &experts);
        (ids, weights)
    }
}

impl<P: Phase<{ FLASH }>> DispatchTables<{ FLASH }, P, Dram> {
    /// Routes every row, and swaps the keys and the weights of the routes.
    fn swap_routes(
        &self,
        device: &mut Device,
        launch: &mut Launch<'_, { FLASH }, P>,
        rows: usize,
        route: impl Fn(
            &mut Device,
            &RouteDm<f32, m![Experts]>,
            usize,
        ) -> (RoutePicks<i32>, RoutePicks<f32>),
    ) -> (
        Swapped<i32, OwnRows<P>, Symbol<Lanes>>,
        Swapped<f32, OwnRows<P>, Symbol<RouteLanes>>,
    ) {
        let state = &mut *launch.state;
        // Rows past the live ones take keys too, which name no expert.
        for tile in 0..const { P::ROWS / TileRows::SIZE } {
            let logits = contramap::<RouteDm<f32, m![Experts]>, { Transport::Tdma }, (), _>(
                device,
                tile_view(&state.gate_logits, tile),
            );
            let (ids, weights) = route(device, &logits, tile);
            Routes::<{ FLASH }, P>::write_keys(
                device,
                &ids,
                (&self.row_base, &self.rows, &self.experts),
                &launch.plan.counts.rows,
                &mut state.routes.keys,
                tile,
            );
            Routes::<{ FLASH }, P>::write_weights(
                device,
                &weights,
                &mut state.routes.weights,
                tile,
            );
        }
        (
            swap_own(device, &state.routes.keys, P::ROWS),
            swap_own(device, &state.routes.weights, rows),
        )
    }
}

fn hold_mask(device: &mut Device, mask: &MaskTile) -> MaskRegister {
    contramap::<
        MaskRegister,
        { Transport::Direct(Tu::Sub) },
        Packets<m![BlockEntries % 32 / 8], m![BlockEntries % 8]>,
        _,
    >(device, mask.view())
}

/// Wave `at` of `rows`.
fn wave<R: AxisName, D: MaterializableScalar, E: Cells>(
    rows: &HbmTensor<D, Chips, m![R, { E }]>,
    at: usize,
) -> HbmTensorView<'_, D, Chips, m![R / 128 = 1 # (R / 128), WaveRows, { E }]> {
    // SAFETY: waves are contiguous.
    view::tile::<m![R / 128], 1, _, _>(
        view::relabel::<HbmTensorView<_, Chips, m![R / 128, WaveRows, { E }]>, _>(rows.view()),
        at,
    )
}

/// As [`wave`], to write.
fn wave_mut<R: AxisName, D: MaterializableScalar, E: Cells>(
    rows: &mut HbmTensor<D, Chips, m![R, { E }]>,
    at: usize,
) -> HbmTensorViewMut<'_, D, Chips, m![R / 128 = 1 #{!} (R / 128), WaveRows, { E }]> {
    // SAFETY: waves are contiguous.
    view::tile::<m![R / 128], 1, _, _>(
        view::relabel::<HbmTensorViewMut<_, Chips, m![R / 128, WaveRows, { E }]>, _>(
            rows.view_mut(),
        ),
        at,
    )
}

/// The streams of each row summed by its weights.
fn collapse<E: M>(
    device: &mut Device,
    streams: DmTensorView<'_, bf16, Chips, WaveCluster, WaveSlice, E>,
    gather: &GatherTile,
) -> FeatureTile<f32> {
    // SAFETY: the terms past the streams are padding.
    let gather = contramap::<
        WaveVrf<m![WaveRows % 8, Str, 1 # 8]>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![WaveRows % 8, Str], m![1 # 8]>,
        _,
    >(
        device,
        view::relabel::<DmTensorView<_, Chips, WaveCluster, WaveSlice, m![WaveRows % 8, Str # 8]>, _>(
            gather.view(),
        ),
    );
    reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            FeatureTile<f32>,
            Down<
                Str,
                Packets<m![WaveRows % 8, Hid % 128 / 16, Str, Hid % 16 / 8], m![Hid % 8]>,
                m![WaveRows % 8, Hid % 128 / 16, Hid % 16 / 8],
                m![Hid % 8],
            >,
        >::on(|x| x.fours().mul(&gather), |sum| sum.eights()),
        streams,
    )
}

/// One over the root mean square of each row's features, in every slice that holds a part of them.
fn feature_rms(
    device: &mut Device,
    rows: &FeatureTile<f32>,
) -> WaveDm<f32, m![WaveRows % 8, 1 # 8]> {
    let parts = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            WaveDm<f32, m![WaveRows % 8, 1 # 8]>,
            Along<Hid, Packets<m![WaveRows % 8, Hid % 128 / 8], m![Hid % 8]>, m![WaveRows % 8]>,
        >::on(
            |x| x.fours().square().mul1(const { 1.0 / Hid::SIZE as f32 }),
            |sum| sum.pad(),
        ),
        rows.view(),
    );
    let sum = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            SumDm<m![WaveRows % 8, 1 # 8]>,
            Slices<Packets<m![WaveRows % 8], m![1 # 8]>>,
        >::after(|x| x.first().add(RMS_EPSILON).rsqrt().pad()),
        parts.view(),
    );
    view::relabel(sum)
}

/// The branch's input: the collapsed rows over their root mean square, times the norm's gain.
fn branch_input(
    device: &mut Device,
    rows: &FeatureTile<f32>,
    inverse: &WaveVrf<m![WaveRows % 8, 1 # 8]>,
    gain: &WaveVrf<m![Hid % 128]>,
) -> FeatureTile<bf16> {
    map(
        device,
        Map::<FeatureTile<bf16>, Packets<m![WaveRows % 8, Hid % 128 / 8], m![Hid % 8]>>::on(|x| {
            x.fp(|x| x.mul(inverse).mul1(gain))
        }),
        rows.view(),
    )
}

/// Pair `at` of the waves of `rows`, on every slice group that projects it.
fn load_pair<I: AxisName, O: AxisName, R: AxisName>(
    device: &mut Device,
    rows: &Table<f8e4m3, R, I>,
    at: usize,
) -> ProjectPair<I, O> {
    contramap::<ProjectPair<I, O>, { Transport::Tdma }, (), _>(
        device,
        view::tile::<m![R / 256], 1, m![R / 256 = 1 # (R / 256), Lane, WaveRows, I], _>(
            view::relabel::<HbmTensorView<_, Chips, m![R / 256, Lane, WaveRows, I]>, _>(
                rows.view(),
            ),
            at,
        ),
    )
}

fn hold_pair<I: AxisName, O: AxisName>(
    device: &mut Device,
    rows: &ProjectPair<I, O>,
) -> ProjectRows<I, O> {
    contramap::<ProjectRows<I, O>, { Transport::Switch(Tu::Sub) }, Unpaired<I>, _>(
        device,
        (rows.view(), SWAP_PAIR),
    )
}

/// Scores block `at` of the entries that each row attends, and adds what `mask` gives each.
fn score<B: AxisName>(
    device: &mut Device,
    (queries, keys): (&QueryTile, &KeyRegister),
    mask: &VrfTensor<f32, Chips, WaveCluster, ScoreSlice, m![BlockEntries % 32]>,
    scale: f32,
    scores: &mut ScoreTile<B>,
    at: usize,
) {
    contract(
        device,
        Contract::<
            ScoreDm<f32, m![Hds, BlockEntries % 32]>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Packets<m![Hds, Dim % 128 / 32], m![Dim % 32]>,
                Packets<m![Hds, Dim % 128 / 64, BlockEntries / 8], m![Dim % 64]>,
                Packets<m![Hds, BlockEntries / 8], m![1]>,
                Packets<m![Hds, BlockEntries / 8], m![BlockEntries % 8]>,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.reduce_slices::<{ ReduceOp::Sum }, _, m![Hds, BlockEntries % 32 / 8]>()
                .plain()
                .fp(|x| x.mul(scale).add(mask))
        }),
        (
            queries.view(),
            keys,
            view::tile::<m![B], 1, m![Hds, B = 1 #{!} B, BlockEntries % 32], _>(
                scores.view_mut(),
                at,
            ),
        ),
    );
}

/// The softmax of each head's scores beside `sink`, the score of attending nothing: every entry's
/// share, not yet divided, and what the weighed sums take in place of the division.
fn softmax<B: AxisName>(
    device: &mut Device,
    scores: &ScoreTile<B>,
    sink: &HeadDm,
    scale: Shares,
) -> (
    ShareTile<B>,
    DmTensor<f32, Chips, WaveCluster, AttendSum, m![Hds]>,
) {
    type Entries<B> = Symbol<SliceEntries<B>>;
    type Heads8 = Packets<m![Hds], m![1 # 8]>;
    let flat = view::relabel::<
        DmTensorView<_, Chips, WaveCluster, ScoreSlice, m![Hds, { Entries<B> }]>,
        _,
    >(scores.view());
    // SAFETY: every slice of a row holds its sink.
    let held = contramap::<HeadVrf<ScoreSlice>, { Transport::Direct(Tu::Sub) }, Heads8, _>(
        device,
        view::relabel::<DmTensorView<_, Chips, WaveCluster, ScoreSlice, m![Hds, 1 # 8]>, _>(
            sink.view(),
        ),
    );
    let top: HeadDm = reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            HeadDm,
            Along<
                SliceEntries<B>,
                Packets<m![Hds, { Entries<B> } / 8], m![{ Entries<B> } % 8]>,
                m![Hds],
                m![1 # 8],
                true,
            >,
        >::on(|x| x.fours().mul(scale.score), |max| max.pad().max(&held)),
        flat.clone(),
    );
    // SAFETY: every slice of a row holds its maximum.
    let top = contramap::<HeadVrf<ScoreSlice>, { Transport::Direct(Tu::Sub) }, Heads8, _>(
        device,
        view::relabel::<DmTensorView<_, Chips, WaveCluster, ScoreSlice, m![Hds, 1 # 8]>, _>(
            top.view(),
        ),
    );
    let shares = map(
        device,
        Map::<
            ScoreDm<f8e4m3, m![Hds, { Entries<B> }]>,
            Packets<m![Hds, { Entries<B> } / 8], m![{ Entries<B> } % 8]>,
        >::on(|x| {
            x.fp(|x| x.mul(scale.score).sub(&top).exp().mul1(scale.share))
                .max(0.0f32)
                .min(FP8_MAX)
        }),
        flat,
    );
    // SAFETY: every slice of a row holds its maximum.
    let top: HeadVrf<AttendSum> = unsafe { top.reshape() };
    let sink = map(
        device,
        Map::<HeadDm, Heads8>::on(|x| x.first().sub(&top).exp().mul(scale.share).pad()),
        sink.view(),
    );
    let sink = contramap::<HeadVrf<AttendSum>, { Transport::Direct(Tu::Sub) }, Heads8, _>(
        device,
        sink.view(),
    );
    let part = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            ScoreDm<f32, m![Hds, 1 # 8]>,
            Along<
                SliceEntries<B>,
                Packets<
                    m![Hds, { Entries<B> } / 8],
                    m![{ Entries<B> } % 8],
                    m![{ Entries<B> } % 8],
                    m![Hds, { Entries<B> } / 32],
                    m![{ Entries<B> } % 32],
                >,
                m![Hds],
            >,
        >::on(|x| x.fours(), |sum| sum.pad()),
        shares.view(),
    );
    let inverse = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            DmTensor<f32, Chips, WaveCluster, AttendSum, m![Hds]>,
            Slices<Packets<m![Hds], m![1 # 8], Turned<m![Hds / 2], m![Hds % 2]>>>,
        >::after(|sum| sum.first().add(&sink).rdiv(scale.output).pad()),
        part.view(),
    );
    (view::relabel(shares), inverse)
}

/// What each of half the heads takes of the entries, over the half `part` of a slice's features.
fn weigh<D: Float, B: AxisName>(
    device: &mut Device,
    values: &ValueTile<B>,
    (shares, inverse): (&ShareRegister<B>, &InverseRegister),
    limit: f32,
    part: usize,
) -> AttendDm<D, m![Hds % 32, Dim % 64]> {
    type Features = m![Dim % 64 / 32, Dim % 32 / 8];
    let half = view::tile::<
        m![Dim % 128 / 64],
        1,
        m![
            Dim % 128 / 64 = 1 # 2,
            Dim % 64 / 32,
            Dim % 32 / 8,
            B,
            BlockEntries / 8,
            Dim % 8,
            BlockEntries % 8
        ],
        _,
    >(values.view(), part);
    contract(
        device,
        Contract::<
            AttendDm<D, m![Hds % 32, Dim % 64]>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Packets<
                    m![{ Features }, B, BlockEntries / 8, Dim % 8 / 4],
                    m![Dim % 4, BlockEntries % 8],
                >,
                Packets<
                    m![{ Features }, B, BlockEntries / 8, Hds % 32 / 8],
                    m![Dim % 8, BlockEntries % 8],
                >,
                Packets<m![{ Features }, Hds % 32 / 8], m![Dim % 8]>,
                Packets<
                    m![{ Features }, Hds % 32 / 8, Dim % 8],
                    m![Hds % 8],
                    Turned<
                        m![{ Features }, Hds % 32 / 8, Dim % 8 / ({ D::Word }), Hds % 8],
                        m![Dim % ({ D::Word })],
                    >,
                >,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.plain().fp(|x| x.mul(inverse)).max(-limit).min(limit)
        }),
        (half, shares, ()),
    )
}

/// Field `at` of a running softmax.
fn field(
    accum: &AccumTile,
    at: usize,
) -> DmTensorView<'_, f32, Chips, WaveCluster, AttendSlice, m![AccumFields = 1 # 3, Dim % 128]> {
    view::tile::<m![AccumFields], 1, _, _>(accum.view(), at)
}

/// As [`field`], to write.
fn field_mut(
    accum: &mut AccumTile,
    at: usize,
) -> DmTensorViewMut<'_, f32, Chips, WaveCluster, AttendSlice, m![AccumFields = 1 #{!} 3, Dim % 128]>
{
    view::tile::<m![AccumFields], 1, _, _>(accum.view_mut(), at)
}

/// A row's part in registers.
fn hold_part<D: Readable, E: M>(
    device: &mut Device,
    part: DmTensorView<'_, D, Chips, WaveCluster, AttendSlice, E>,
) -> RowPartRegister {
    contramap::<RowPartRegister, { Transport::Direct(Tu::Sub) }, RowPackets, _>(device, part)
}

/// `exp(gate - top)`, zero for the lowest gate even where it is the top.
fn share_of<E: M>(
    device: &mut Device,
    gates: DmTensorView<'_, f32, Chips, WaveCluster, AttendSlice, E>,
    top: &RowPartRegister,
) -> RowPart<f32> {
    map(
        device,
        Map::<RowPart<f32>, RowPackets>::tagged([Cmp::Equal(f32::NEG_INFINITY); 4], |x| {
            x.fp(|x| x.sub(tag::reg(UNLESS_FIRST, top)).exp())
        }),
        gates,
    )
}

/// What `table`, which has `E` for each part, has for `part`.
fn part_of<D: MaterializableScalar, Chip: M, All: Cells, E: Cells>(
    table: &HbmTensor<D, Chip, All>,
    part: Part,
) -> HbmTensor<D, Chip, E> {
    // SAFETY: the parts follow one another, and nothing writes one while it is read.
    unsafe {
        view::tile::<m![RowHalves], 1, m![RowHalves = 1 # 2, { E }], _>(
            table.view().reshape::<Chip, m![RowHalves, { E }]>(),
            part.at,
        )
        .alias()
    }
}

/// Runs `work` on each part of a chip's `rows` live rows.
fn each_part<P: Phase<{ FLASH }>>(
    device: &mut Device,
    rows: usize,
    mut work: impl FnMut(&mut Device, Part),
) {
    #[unroll]
    for at in 0..Part::COUNT {
        let part = Part::of::<P>(rows, at);
        if part.rows > 0 {
            work(device, part);
        }
    }
}

/// Runs `work` on items `0..count`, each loaded while the one before it computes, and `last` while
/// the last one does. Two places take turns, so no load waits for the item that it replaces.
fn load_ahead<T>(
    device: &mut Device,
    count: usize,
    load: impl Fn(&mut Device, usize) -> T,
    work: impl FnMut(&mut Device, &mut T, usize),
    last: impl FnOnce(&mut Device),
) {
    if count == 0 {
        return;
    }
    let first = load(device, 0);
    load_rest(device, first, count, load, work, last);
}

/// As [`load_ahead`], of at least one item, the first of which `even` holds.
fn load_rest<T>(
    device: &mut Device,
    mut even: T,
    count: usize,
    load: impl Fn(&mut Device, usize) -> T,
    mut work: impl FnMut(&mut Device, &mut T, usize),
    last: impl FnOnce(&mut Device),
) {
    for pair in 0..(count - 1) / 2 {
        let at = 2 * pair;
        let mut odd = load(device, at + 1);
        work(device, &mut even, at);
        even = load(device, at + 2);
        work(device, &mut odd, at + 1);
    }
    if count.is_multiple_of(2) {
        let mut odd = load(device, count - 1);
        work(device, &mut even, count - 2);
        last(device);
        work(device, &mut odd, count - 1);
    } else {
        last(device);
        work(device, &mut even, count - 1);
    }
}

/// Two waves of `rows`, one for each cluster, to write.
fn wave_pair_mut<R: AxisName, D: MaterializableScalar, E: Cells>(
    rows: &mut HbmTensor<D, Chips, m![R, { E }]>,
    at: usize,
) -> HbmTensorViewMut<'_, D, Chips, m![R / 256 = 1 #{!} (R / 256), Lane, WaveRows, { E }]> {
    // SAFETY: waves are contiguous.
    view::tile::<m![R / 256], 1, _, _>(
        view::relabel::<HbmTensorViewMut<_, Chips, m![R / 256, Lane, WaveRows, { E }]>, _>(
            rows.view_mut(),
        ),
        at,
    )
}

/// What wave `at` of `R` rows has in a table: `E` for each row.
fn wave_of<R: AxisName, All: Cells, E: Cells>(
    table: &HbmTensor<i32, Chips, All>,
    at: usize,
) -> HbmTensor<i32, Chips, m![WaveRows, { E }]> {
    const { assert!(All::SIZE == R::SIZE * E::SIZE) };
    // SAFETY: waves are contiguous, and nothing writes them while they are read.
    unsafe {
        view::tile::<m![R / 128], 1, m![R / 128 = 1 # (R / 128), WaveRows, { E }], _>(
            view::relabel::<HbmTensorView<_, Chips, m![R / 128, WaveRows, { E }]>, _>(table.view()),
            at,
        )
        .alias::<Chips, m![WaveRows, { E }]>()
    }
}

/// One over the root mean square of the `W` features of each of `Rows`, whose slices `To` does not
/// tell apart.
fn row_rms<W: AxisName, S: Cells, To: Cells, Rows: Cells>(
    device: &mut Device,
    rows: &DmTensor<bf16, Chips, WaveCluster, S, m![{ Rows }, W % 128]>,
) -> VrfTensor<f32, Chips, WaveCluster, S, m![{ Rows }, 1 # 8]> {
    let parts = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            DmTensor<f32, Chips, WaveCluster, S, m![{ Rows }, 1 # 8]>,
            Along<W, Packets<m![{ Rows }, W % 128 / 8], m![W % 8]>, Rows>,
        >::on(
            |x| x.fours().square().mul1(const { 1.0 / W::SIZE as f32 }),
            |sum| sum.pad(),
        ),
        rows.view(),
    );
    let sum = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            DmTensor<f32, Chips, WaveCluster, To, m![{ Rows }, 1 # 8]>,
            Slices<Packets<Rows, m![1 # 8]>>,
        >::after(|x| x.first().add(RMS_EPSILON).rsqrt().pad()),
        parts.view(),
    );
    // SAFETY: every slice of a row holds its sum.
    contramap::<
        VrfTensor<f32, Chips, WaveCluster, S, m![{ Rows }, 1 # 8]>,
        { Transport::Direct(Tu::Sub) },
        Packets<Rows, m![1 # 8]>,
        _,
    >(
        device,
        view::relabel::<DmTensorView<_, Chips, WaveCluster, S, m![{ Rows }, 1 # 8]>, _>(sum.view()),
    )
}

/// The part of the angles `table` for wave `at`.
fn land_turn<R: AxisName>(
    device: &mut Device,
    table: &HbmTensor<f32, Chips, m![R, Dim / 2]>,
    at: usize,
    into: &mut TurnTile,
) {
    let view = view::relabel::<
        HbmTensorView<_, Chips, m![R / 128, WaveRows, Dim / 128, Outputs, Planes]>,
        _,
    >(table.view());
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            view::tile::<
                m![R / 128],
                1,
                m![
                    R / 128 = 1 # (R / 128),
                    WaveRows,
                    Dim / 128,
                    Outputs,
                    Planes
                ],
                _,
            >(view, at),
            into.view_mut(),
        ),
    );
}

fn hold_turn(
    device: &mut Device,
    (cos, sin): &(TurnTile, TurnTile),
) -> (TurnRegister, TurnRegister) {
    let mut hold = |part: &TurnTile| {
        contramap::<
            TurnRegister,
            { Transport::Direct(Tu::Sub) },
            Packets<m![Outputs, Planes / 8], m![Planes % 8]>,
            _,
        >(device, part.view())
    };
    (hold(cos), hold(sin))
}

fn hold_experts<D: Registered>(
    device: &mut Device,
    values: &RouteDm<D, m![Experts]>,
) -> RouteVrf<D, m![Experts]> {
    contramap::<RouteVrf<D, m![Experts]>, { Transport::Direct(Tu::Sub) }, EachExpert, _>(
        device,
        values.view(),
    )
}

fn hold_word(device: &mut Device, word: &RouteWord<i32>) -> RouteVrf<i32, m![1 # 8]> {
    contramap::<
        RouteVrf<i32, m![1 # 8]>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![1], m![1 # 8]>,
        _,
    >(device, word.view())
}

/// The score of every expert: the root of the softplus of its logit.
fn expert_scores(
    device: &mut Device,
    logits: &RouteDm<f32, m![Experts]>,
) -> RouteDm<f32, m![Experts]> {
    let held = hold_experts(device, logits);
    // Past 20 a softplus is its argument, and its exponential overflows later.
    let low = map(
        device,
        Map::<RouteDm<f32, m![Experts]>, EachExpert>::on(|x| x.min(20.0f32)),
        logits.view(),
    );
    let grown = map(
        device,
        Map::<RouteDm<f32, m![Experts]>, EachExpert>::on(|x| x.fp(|x| x.exp().add(1.0f32))),
        low.view(),
    );
    let softplus = map(
        device,
        Map::<RouteDm<f32, m![Experts]>, EachExpert>::on(|x| x.fp(|x| x.ln()).max(&held)),
        grown.view(),
    );
    map(
        device,
        Map::<RouteDm<f32, m![Experts]>, EachExpert>::on(|x| x.fp(|x| x.sqrt())),
        softplus.view(),
    )
}

/// Writes the score of the expert where `apart` is zero as pick `at`.
fn take_score(
    device: &mut Device,
    apart: &RouteDm<i32, m![Experts]>,
    scores: &RouteVrf<f32, m![Experts]>,
    picks: &mut RoutePicks<f32>,
    at: usize,
) {
    reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            RouteDm<f32, m![Picks = 1 #{!} 6, 1 # 2]>,
            OverExperts<m![1 # 2]>,
        >::words(
            |x| {
                x.floats()
                    .and(0.0f32)
                    .or(tag::reg(IF_FIRST, scores))
                    .fours()
            },
            |sum| sum.pad(),
        )
        .tagged(EQUALS_ZERO),
        (
            apart.view(),
            view::tile::<m![Picks], 1, m![Picks = 1 #{!} 6, 1 # 2], _>(picks.view_mut(), at),
        ),
    );
}

/// The scores of a row's experts over their sum, times [`ROUTE_SCALE`].
fn route_weights(device: &mut Device, scores: &RoutePicks<f32>) -> RoutePicks<f32> {
    let total = reduce(
        device,
        Reduce::<{ ReduceOp::Sum }, RouteWord<f32>, Along<Picks, EachPick, m![1]>>::on(
            |x| x.first(),
            |sum| sum.pad().plus(ROUTE_FLOOR),
        ),
        scores.view(),
    );
    let total = contramap::<
        RouteVrf<f32, m![1 # 8]>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![1], m![1 # 8]>,
        _,
    >(device, total.view());
    map(
        device,
        Map::<RoutePicks<f32>, EachPick>::on(|x| x.first().mul(ROUTE_SCALE).div(&total).pad()),
        scores.view(),
    )
}

/// Tile `at` of `rows`, to write.
fn tile_mut<R: AxisName, D: MaterializableScalar, E: Cells>(
    rows: &mut HbmTensor<D, Chips, m![R, { E }]>,
    at: usize,
) -> HbmTensorViewMut<'_, D, Chips, m![R / 512 = 1 #{!} (R / 512), TileRows, { E }]> {
    // SAFETY: tiles are contiguous.
    view::tile::<m![R / 512], 1, _, _>(
        view::relabel::<HbmTensorViewMut<_, Chips, m![R / 512, TileRows, { E }]>, _>(
            rows.view_mut(),
        ),
        at,
    )
}

/// The picks of eight rows beside each other.
fn gather_picks<D: MaterializableScalar>(
    device: &mut Device,
    picks: &RoutePicks<D>,
) -> PackDm<D, m![Picks, TileRows % 8, 1 # 2]> {
    let rows = view::relabel::<
        DmTensorView<
            _,
            Chips,
            m![TileRows / 256],
            m![TileRows % 256 / 8, TileRows % 8],
            m![Picks, 1 # 2],
        >,
        _,
    >(picks.view());
    contramap::<
        PackDm<D, m![Picks, TileRows % 8, 1 # 2]>,
        { Transport::Switch(Tu::Sub) },
        Packets<m![Picks, TileRows % 8], m![1 # 8], m![1 # 2], m![Picks], m![1 # 2]>,
        _,
    >(
        device,
        (
            rows,
            SwitchConfig::Broadcast1 {
                slice1: 8,
                slice0: 1,
            },
        ),
    )
}

/// Swaps the first `live` rows of a chip with those of one chip of the other switch: the rows of a
/// chip cross between the switches once, on their way to every chip.
fn swap_own<D: MaterializableScalar, R: M, W: M>(
    device: &mut Device,
    own: &HbmTensor<D, Chips, m![{ R }, { W }]>,
    live: usize,
) -> Swapped<D, R, W> {
    let mut both = alloc::<Swapped<D, R, W>>();
    contramap::<Swapped<D, R, W>, { Transport::Pdma }, (), _>(
        device,
        (own.view(), Prefix::<R>::new(live), both.view_mut()),
    );
    both
}

/// The chips of a switch share the rows that each holds since a swap, which puts the first `live`
/// of every chip on all of them.
fn share_rows<D: MaterializableScalar, R: Cells, G: AxisName, W: AxisName>(
    device: &mut Device,
    both: &Swapped<D, R, Symbol<W>>,
    live: usize,
    all: &mut Table<D, G, W>,
) {
    const { assert!(G::SIZE == <Chips as M>::SIZE * R::SIZE) };
    // A transfer that ends at a runtime count takes one run of rows from each chip.
    #[unroll]
    for half in 0..<Half as M>::SIZE {
        let (both, into) = (
            view::relabel::<HbmTensorView<_, m![{ Side }, { InHalf }], m![{ Half }, { R }, W]>, _>(
                both.view(),
            ),
            // SAFETY: the two chips of a swap hold the same rows, and those of a chip follow those of
            // the one before.
            unsafe {
                all.view_mut()
                    .reshape::<m![{ Side }, 4], m![{ Half }, { InHalf }, { R }, W]>()
            },
        );
        contramap::<
            HbmTensor<D, m![{ Side }, 4], m![{ Half } = 1 #{!} 2, { InHalf }, { R }, W]>,
            { Transport::Pdma },
            (),
            _,
        >(
            device,
            (
                view::tile::<Half, 1, m![{ Half } = 1 # 2, { R }, W], _>(both, half),
                Prefix::<R>::new(live),
                view::tile::<Half, 1, m![{ Half } = 1 #{!} 2, { InHalf }, { R }, W], _>(into, half),
            ),
        );
    }
}

fn hold_lone<E: M>(device: &mut Device, values: &LoneDm<E>) -> LoneVrf<E> {
    contramap::<LoneVrf<E>, { Transport::Direct(Tu::Sub) }, (), _>(device, values.view())
}

/// For each expert, the sum of `weights` over the experts whose key is larger.
fn sum_ahead<P: Phase<{ FLASH }>>(
    device: &mut Device,
    keys: &LoneDm<Local<P>>,
    weights: &LoneDm<Local<P>>,
) -> LoneDm<Local<P>> {
    type EightDm<P, E> = DmTensor<i32, Chips, m![1 # 2], m![{ Local<P> } / 8 # 256], E>;
    type Every<P> = Symbol<Rivals<P>>;
    type Stored<P> = HbmTensor<i32, Chips, Local<P>>;
    let every = |device: &mut Device, stored: &Stored<P>| {
        // SAFETY: the rivals are the experts in order.
        let rivals = contramap::<EightDm<P, Every<P>>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<HbmTensorView<_, Chips, Every<P>>, _>(stored.view()),
        );
        contramap::<
            VrfTensor<i32, Chips, m![1 # 2], m![{ Local<P> } / 8 # 256], Every<P>>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, rivals.view())
    };
    let keys = contramap::<Stored<P>, { Transport::Tdma }, (), _>(device, keys);
    let weights = contramap::<Stored<P>, { Transport::Tdma }, (), _>(device, weights);
    let own =
        contramap::<EightDm<P, m![{ Local<P> } % 8]>, { Transport::Tdma }, (), _>(device, &keys);
    let rivals = every(device, &keys);
    let apart = map(
        device,
        Map::<EightDm<P, m![{ Every<P> }, { Local<P> } % 8]>>::words(|x| x.sub_sat(&rivals)),
        own.view(),
    );
    let weights = every(device, &weights);
    let sums = reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            EightDm<P, m![{ Local<P> } % 8]>,
            Down<Rivals<P>, Packets<Every<P>, m![{ Local<P> } % 8]>, m![1], m![{ Local<P> } % 8]>,
        >::words(
            |x| x.and(0).or(tag::reg(IF_FIRST, &weights)).fours(),
            |sum| sum.eights(),
        )
        .tagged([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]),
        apart.view(),
    );
    let sums = contramap::<Stored<P>, { Transport::Tdma }, (), _>(device, &sums);
    contramap::<LoneDm<Local<P>>, { Transport::Tdma }, (), _>(device, &sums)
}

fn fold_experts<const BY: ReduceOp, P: Phase<{ FLASH }>>(
    device: &mut Device,
    values: &LoneDm<Local<P>>,
) -> LoneDm<m![1 # 8]> {
    reduce(
        device,
        Reduce::<
            BY,
            LoneDm<m![1 # 8]>,
            Along<LocalExperts<{ FLASH }, P>, EachLocal<P>, m![1]>,
        >::words(|x| x.fours(), |all| all.pad()),
        values.view(),
    )
}

/// Writes the blocks `round` of all experts to their places.
fn put_blocks<P: Phase<{ FLASH }>, Table: Cells, W: Cells, E: M>(
    device: &mut Device,
    table: HbmTensorViewMut<'_, i32, Chips, Table>,
    offsets: &HbmTensor<i32, Chips, m![{ RowBlocks<P> }, { Local<P> }]>,
    blocks: DmTensorView<'_, i32, Chips, ExpertCluster<P>, ExpertSlice<P>, E>,
    round: usize,
) {
    // SAFETY: a place is one row of the table, and a round's offsets lie one after another.
    let (table, offsets) = unsafe {
        (
            view::relabel::<HbmTensorViewMut<_, Chips, m![{ EveryPlace<P> }, { W }]>, _>(table),
            view::tile::<
                RowBlocks<P>,
                1,
                m![
                    { RowBlocks<P> } = 1 # ({ RowBlocks<P> }),
                    { Local<P> }
                ],
                _,
            >(offsets.view(), round)
            .alias::<Chips, Local<P>>(),
        )
    };
    flat_map::<HbmTensor<i32, Chips, m![{ EveryPlace<P> }, { W }]>, Keyed<EveryPlace<P>, W>, _>(
        device,
        (table, &offsets, blocks),
    );
}

/// Stores a value for each place of each group.
fn store_places<P: Phase<{ FLASH }>>(
    device: &mut Device,
    values: &PlaceDm<P>,
    table: &mut GroupTable<{ FLASH }, P>,
) {
    contramap::<_, { Transport::Tdma }, (), _>(device, (values.view(), table.view_mut()));
}

/// Stores where the record of each place's expert starts, in records of `bytes`.
fn store_starts<P: Phase<{ FLASH }>>(
    device: &mut Device,
    experts: &PlaceDm<P>,
    bytes: i32,
    starts: &mut GroupTable<{ FLASH }, P>,
) {
    let at = words!(device, PlaceDm<P>, experts, |x| x.mul(bytes));
    store_places::<P>(device, &at, starts);
}

/// NVFP4 codes times the scale of each 16, as FP8. `B` is the codes of a slice by 16, and its scales
/// follow the codes at the middle of the record's padded length.
fn restore<S: M, K: AxisName, Record: M, B: M + 'static, W: M + 'static>(
    device: &mut Device,
    records: &EightDm<i8, S, Record>,
) -> EightDm<f8e4m3, S, W> {
    const {
        assert!(W::SIZE == 16 * B::SIZE && Record::SIZE == W::SIZE);
    }
    // SAFETY: the second half of a record starts with one scale for each 16 codes.
    let scales = contramap::<EightTrf<S, m![1], B>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        view::tile::<m![ScaleParts], 1, m![CodeHalves = 1 # 2, ScaleParts = 1 # 8, { B }], _>(
            view::tile::<m![CodeHalves], 1, m![CodeHalves = 1 # 2, ScaleParts, { B }], _>(
                unsafe {
                    records
                        .view()
                        .reinterpret::<f8e4m3, m![CodeHalves, ScaleParts, { B }]>()
                },
                1,
            ),
            0,
        ),
    );
    // SAFETY: the first half of a record is its codes, two a byte.
    let codes = view::tile::<m![CodeHalves], 1, m![CodeHalves = 1 # 2, { W }], _>(
        unsafe {
            records
                .view()
                .reinterpret::<f4e2m1, m![CodeHalves, { W }]>()
        },
        0,
    );
    contract(
        device,
        Contract::<
            EightDm<f8e4m3, S, W>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Looked<f8e4m3, Packets<B, m![K % 16 # 32], m![K % 16], B, m![K % 16]>>,
                Packets<B, m![K % 16 # 32]>,
                Packets<B, m![K % 16]>,
                Packets<m![{ B }, K % 16 / 8], m![K % 8]>,
            >,
        >::new(LaneMode::Sequential),
        (codes, &scales, ()),
    )
}

/// The tensor scales `at` of a record, `E` of them a place, for the slices `S` that take them.
fn tensor_scales<At: AxisName, S: Cells, E: Cells>(
    device: &mut Device,
    records: &UpRecords,
    at: usize,
) -> EightVrf<S, E> {
    // SAFETY: every slice of an expert has its scales, a packet each.
    let places = unsafe {
        view::relabel::<DmTensorView<_, Chips, EightCluster, S, m![At, { E }]>, _>(
            records.view().reinterpret::<f32, m![At, { E }]>(),
        )
    };
    contramap::<EightVrf<S, E>, { Transport::Direct(Tu::Sub) }, Packets<m![{ E } / 8], m![1 # 8]>, _>(
        device,
        view::tile::<m![At], 1, m![At = 1 # At, { E }], _>(places, at),
    )
}

/// The values of group `at`, of a table with or without the spare group.
fn group_of<G: AxisName, E: M + 'static>(
    table: &HbmTensor<i32, Chips, m![G, { E }]>,
    at: usize,
) -> HbmTensor<i32, Chips, E> {
    // SAFETY: a group's values lie one after another, and nothing writes them while they are read.
    unsafe { view::tile::<m![G], 1, m![G = 1 # G, { E }], _>(table.view(), at).alias::<Chips, E>() }
}

/// Packet `at` of a record, in the registers of the slices that sum its products.
fn record_scales<E: Cells>(device: &mut Device, records: &HalfRecords, at: usize) -> HalfScales<E> {
    // SAFETY: every slice of an expert has the packet.
    let packets = unsafe {
        view::relabel::<DmTensorView<_, Chips, FourCluster, HalfSum, m![ScalePackets, { E }]>, _>(
            records.view().reinterpret::<f32, m![ScalePackets, { E }]>(),
        )
    };
    contramap::<HalfScales<E>, { Transport::Direct(Tu::Sub) }, Packets<m![1], E>, _>(
        device,
        view::tile::<m![ScalePackets], 1, m![ScalePackets = 1 # 2048, { E }], _>(packets, at),
    )
}

/// The outputs of the first `blocks` blocks of 64 rows of half `half` of a group's rows.
fn project_wide(
    device: &mut Device,
    weights: &HalfWeights,
    rows: &HalfMids,
    out: &mut HalfOuts,
    half: usize,
    blocks: usize,
) {
    type Steps = m![RowQuads, Outs / 256, Outs % 256 / 2, { FourRows } % 64 / 32];
    let (rows, into) = (
        view::tile::<
            m![RowHalves],
            1,
            m![
                RowHalves = 1 # 2,
                RowQuads,
                { FourRows } % 64 / 32,
                { FourRows } % 8,
                WideFeatures % 32
            ],
            _,
        >(
            view::relabel::<
                DmTensorView<
                    _,
                    Chips,
                    FourCluster,
                    HalfSum,
                    m![
                        RowHalves,
                        RowQuads,
                        { FourRows } % 64 / 32,
                        { FourRows } % 8,
                        WideFeatures % 32
                    ],
                >,
                _,
            >(rows.view()),
            half,
        ),
        view::tile::<
            m![RowHalves],
            1,
            m![
                RowHalves = 1 #{!} 2,
                RowQuads,
                { FourRows } % 8,
                Outs % 256
            ],
            _,
        >(
            view::relabel::<
                DmTensorViewMut<
                    _,
                    Chips,
                    FourCluster,
                    WideSum,
                    m![RowHalves, RowQuads, { FourRows } % 8, Outs % 256],
                >,
                _,
            >(out.view_mut()),
            half,
        ),
    );
    let held = contramap::<
        FourTrf<
            WideSlice,
            m![{ FourRows } % 8],
            m![
                RowQuads,
                { FourRows } % 64 / 32,
                WideFeatures / 32 % 2,
                { FourRows } / 8 % 4,
                WideFeatures % 32
            ],
        >,
        { Transport::Switch(Tu::Sub) },
        Packets<
            m![
                { FourRows } % 8,
                RowQuads,
                { FourRows } % 64 / 32,
                WideFeatures / 32 % 2,
                { FourRows } / 8 % 4
            ],
            m![WideFeatures % 32],
            m![WideFeatures % 32],
            m![{ FourRows } % 8, RowQuads, { FourRows } % 64 / 32],
            m![WideFeatures % 32],
        >,
        _,
    >(
        device,
        (
            rows,
            SwitchConfig::Broadcast1 {
                slice1: 8,
                slice0: 16,
            },
            Prefix::<m![RowQuads]>::new(blocks),
        ),
    );
    // SAFETY: the down codes come last, those of two outputs beside each other.
    let weights = unsafe {
        view::tile::<m![Projections], 1, m![Projections = 1 # 3, CodeRuns, RunCodes], _>(
            weights.view(),
            2,
        )
        .reshape::<Chips, FourCluster, WideSlice, m![
            Projections = 1 # 3,
            Outs / 2,
            Outs % 2,
            WideFeatures / 32 % 2,
            WideFeatures % 32
        ]>()
    };
    contract(
        device,
        Contract::<
            FourDm<f8e4m3, WideSum, m![RowQuads, { FourRows } % 8, Outs % 256]>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Packets<m![{ Steps }, WideFeatures / 32 % 2, Outs % 2], m![WideFeatures % 32]>,
                Packets<
                    m![{ Steps }, WideFeatures / 32 % 2, { FourRows } / 8 % 4],
                    m![Outs % 2, WideFeatures % 32],
                >,
                Packets<m![{ Steps }, { FourRows } / 8 % 4], m![Outs % 2]>,
                Packets<
                    m![{ Steps }, { FourRows } / 8 % 4, Outs % 2],
                    m![{ FourRows } % 8],
                    Turned<m![RowQuads, Outs % 256 / 8, { FourRows } % 8], m![Outs % 8]>,
                >,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.reduce_slices::<{ ReduceOp::Sum }, _, m![RowQuads, Outs % 256]>()
                .plain()
                .fp(|x| x.mul(const { DOWN_SCALE * SLOT_SCALE }))
                .max(-FP8_MAX)
                .min(FP8_MAX)
        }),
        (weights, &held, (into, Prefix::<m![RowQuads]>::new(blocks))),
    );
}

/// What a chip's experts made of item `at` of the blocks of a part of every chip's rows, and their
/// weights. Items take the chips in turn.
fn load_slots<P: Phase<{ FLASH }>>(
    device: &mut Device,
    slots: &Table<f8e4m3, Slots<{ FLASH }, P>, Hid>,
    weights: &Table<f32, GlobalRows<{ FLASH }, P>, RouteLanes>,
    (part, at): (Part, usize),
) -> (SlotBlock, SlotWeights) {
    let (peer, block) = (
        at % <Peer8 as M>::SIZE,
        part.past::<P, 256>() + at / <Peer8 as M>::SIZE,
    );
    type Values = m![BlockWide, Picks, Hid];
    type Weights = m![BlockWide, RouteLanes];
    type Slotted<P> = m![{ AllRows<P> } # ({ Symbol<SlotRows<P>> }), Picks, Hid];
    // SAFETY: the slots of the rows come before the spare ones, a row's one after another, and the
    // rows of a chip follow those of the one before.
    let (slots, weights) = unsafe {
        (
            view::relabel::<HbmTensorView<_, Chips, Slotted<P>>, _>(slots.view())
                .alias::<Chips, m![{ AllRows<P> }, Picks, Hid]>(),
            view::relabel::<
                HbmTensorView<_, Chips, SideBlocks<Peer8, m![1], OwnRows<P>, Weights>>,
                _,
            >(weights.view()),
        )
    };
    let slots = view::relabel::<
        HbmTensorView<_, Chips, SideBlocks<Peer8, m![1], OwnRows<P>, Values>>,
        _,
    >(slots.view());
    let values = contramap::<SlotBlock, { Transport::Tdma }, (), _>(
        device,
        side_block!(slots, [Peer8; 8, m![1], OwnRows<P>, Values], (#), peer, block),
    );
    let weights = contramap::<SlotWeights, { Transport::Tdma }, (), _>(
        device,
        side_block!(weights, [Peer8; 8, m![1], OwnRows<P>, Weights], (#), peer, block),
    );
    (values, weights)
}

/// Weighs the outputs of a block, sums those of a row, and scales the sum by `gain` within `most`.
fn weigh_slots<Out: Float>(
    device: &mut Device,
    (values, weights): &(SlotBlock, SlotWeights),
    (gain, most): (f32, f32),
) -> BlockSum<Out> {
    // SAFETY: the picks take the leading lanes.
    let weights = contramap::<
        WideVrf<m![BlockWide % 4, Picks, 1 # 8]>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![BlockWide % 4, Picks], m![1 # 8]>,
        _,
    >(
        device,
        view::relabel::<
            DmTensorView<_, Chips, WideCluster, WideCombine, m![BlockWide % 4, Picks # 16]>,
            _,
        >(weights.view()),
    );
    reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            BlockSum<Out>,
            Down<
                Picks,
                Packets<
                    m![BlockWide % 4, Hid % 512 / 32, Picks, Hid % 32 / 8],
                    m![Hid % 8],
                    m![Hid % 8],
                    m![BlockWide % 4, Hid % 512 / 32, Picks],
                    m![Hid % 32],
                >,
                m![BlockWide % 4, Hid % 512 / 32, Hid % 32 / 8],
                m![Hid % 8],
            >,
        >::on(
            |x| x.fours().mul(&weights).mul1(gain),
            |sum| sum.eights().max(-most).min(most),
        ),
        values.view(),
    )
}

/// The codes of a sum, and the scale of each 256 features of a row.
fn encode_sum(device: &mut Device, sum: BlockSum<bf16>) -> (BlockSum<i8>, ScaleRuns) {
    let sum: WideDm<bf16, m![{ Scaled256 }, ScaleBlock]> = view::relabel(sum);
    let scales = reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            WideScales,
            Along<
                ScaleBlock,
                Packets<
                    m![Hid % 512 / 256, BlockWide % 4, ScaleBlock / 8],
                    m![ScaleBlock % 8],
                    m![ScaleBlock % 8],
                    m![Hid % 512 / 256, BlockWide % 4, ScaleBlock / 16],
                    m![ScaleBlock % 16],
                >,
                m![Hid % 512 / 256, BlockWide % 4],
                Turned<m![Hid % 512 / 256, BlockWide % 4 / 2], m![BlockWide % 2]>,
            >,
        >::on(
            |x| x.abs().fours().mul(const { 1.0 / 127.0 }),
            |max| max.pad().max(SCALE_FLOOR),
        ),
        sum.view(),
    );
    let inverse = map(
        device,
        Map::<WideVrf<m![{ Scaled256 }, 1 # 8]>, Packets<Scaled256, m![1 # 8]>, { Tu::Sub }>::on(
            |x| x.first().rdiv(1.0f32).pad(),
        ),
        scales.view(),
    );
    let codes = map(
        device,
        Map::<WideDm<i8, m![{ Scaled256 }, ScaleBlock]>, ByScale>::on(|x| {
            x.fp(|x| x.mul(&inverse)).to_fixed(31).max(-127).min(127)
        }),
        sum.view(),
    );
    let scales = contramap::<
        ScaleRuns,
        { Transport::Switch(Tu::Sub) },
        Packets<
            m![Hid % 512 / 256, BlockWide % 8 / 4, Hid / 512],
            m![BlockWide % 4 # 8],
            m![BlockWide % 4],
            m![Hid % 512 / 256],
            m![BlockWide % 4],
        >,
        _,
    >(
        device,
        (
            scales.view(),
            SwitchConfig::Broadcast1 {
                slice1: 16,
                slice0: 1,
            },
        ),
    );
    (view::relabel(codes), scales)
}

/// Every chip of a switch gives each other what it holds for that chip and for the one of the other
/// switch that will swap with it: the first `live` rows of `part`.
fn share_near<D: MaterializableScalar, Row: Cells, W: Cells, Sent: Cells, Received: Cells>(
    device: &mut Device,
    sent: &HbmTensor<D, Chips, Sent>,
    (part, live): (Part, usize),
    received: &mut HbmTensor<D, Peer8, Received>,
) {
    // A transfer that ends at a runtime count takes one run of rows from each chip.
    #[unroll]
    for side in 0..Sides::SIZE {
        let (sent, into) = (
            // SAFETY: chips `0..4` and `4..8` are the peers of each switch, in order.
            unsafe {
                sent.view()
                    .reshape::<m![{ Half }, { InHalf }], m![{ Side }, { Peer4 }, { Row }, { W }]>()
            },
            // SAFETY: as above.
            unsafe {
                received.view_mut().reshape::<m![{ Half }, { Peer4 }], m![RowHalves, { Side }, { InHalf }, { Row }, { W }]>()
            },
        );
        contramap::<
            HbmTensor<
                D,
                m![{ Half }, { Peer4 }],
                m![
                    RowHalves = 1 #{!} 2,
                    { Side } = 1 #{!} 2,
                    { InHalf },
                    { Row },
                    { W }
                ],
            >,
            { Transport::Pdma },
            (),
            _,
        >(
            device,
            (
                view::tile::<Side, 1, m![{ Side } = 1 # 2, { Peer4 }, { Row }, { W }], _>(
                    sent, side,
                ),
                Prefix::<Row>::new(live),
                view::tile::<
                    Side,
                    1,
                    m![
                        RowHalves = 1 #{!} 2,
                        { Side } = 1 #{!} 2,
                        { InHalf },
                        { Row },
                        { W }
                    ],
                    _,
                >(
                    view::tile::<
                        m![RowHalves],
                        1,
                        m![
                            RowHalves = 1 #{!} 2,
                            { Side },
                            { InHalf },
                            { Row },
                            { W }
                        ],
                        _,
                    >(into, part.at),
                    side,
                ),
            ),
        );
    }
}

/// Swaps the first `live` rows of `part` that a chip holds for the chip of the other switch.
fn swap_far<D: MaterializableScalar, Row: Cells, W: Cells, Swapped: Cells>(
    device: &mut Device,
    own: &HbmTensor<D, Chips, m![{ Side }, { Row }, { W }]>,
    (part, live): (Part, usize),
    swapped: &mut HbmTensor<D, Chips, Swapped>,
) {
    let (own, into) = (
        view::relabel::<HbmTensorView<_, m![{ Half }, { InHalf }], m![{ Side }, { Row }, { W }]>, _>(
            own.view(),
        ),
        // SAFETY: a chip is one of the peers, and names the switches in order.
        unsafe {
            swapped
                .view_mut()
                .reshape::<m![{ Side }, { InHalf }], m![RowHalves, { Half }, { Row }, { W }]>()
        },
    );
    contramap::<
        HbmTensor<D, m![{ Side }, { InHalf }], m![RowHalves = 1 #{!} 2, { Half }, { Row }, { W }]>,
        { Transport::Pdma },
        (),
        _,
    >(
        device,
        (
            own,
            Prefix::<Row>::new(live),
            view::tile::<m![RowHalves], 1, m![RowHalves = 1 #{!} 2, { Half }, { Row }, { W }], _>(
                into, part.at,
            ),
        ),
    );
}

/// FP8 codes of rows of activations.
fn act_codes(device: &mut Device, rows: &FeatureTile<bf16>) -> FeatureTile<f8e4m3> {
    map(
        device,
        Map::<FeatureTile<f8e4m3>, Packets<m![WaveRows % 8, Hid % 128 / 8], m![Hid % 8]>>::on(
            |x| x.fp(|x| x.mul(ACT_SCALE)).max(-FP8_MAX).min(FP8_MAX),
        ),
        rows.view(),
    )
}

/// Weighs the streams of the first `waves` of a chip's picked rows into the head's inputs.
fn collapse_picked<P: Phase<{ FLASH }>>(
    device: &mut Device,
    head: &Head<{ FLASH }, Dram>,
    state: &mut TailState<{ FLASH }, P>,
    waves: usize,
    joined: impl Fn(&mut Device, usize) -> JoinedTile,
    apart: impl Fn(&mut Device, usize) -> StreamTile,
) {
    let gate = HeadGate::load(device, head);
    for at in 0..waves {
        let streams = joined(device, at);
        let gates = gate.stream_gates(device, &streams);
        // SAFETY: the padding follows the streams.
        let gates: GateDm<m![WaveRows % 64, Lanes]> = unsafe { gates.reshape() };
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (gates.view(), wave_mut(&mut state.gates, at)),
        );
    }
    drop(gate);
    let gain =
        contramap::<WaveDm<bf16, m![Hid % 128]>, { Transport::Tdma }, (), _>(device, &head.norm);
    let gain = contramap::<
        WaveVrf<m![Hid % 128]>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![Hid % 128 / 8], m![Hid % 8]>,
        _,
    >(device, gain.view());
    for at in 0..waves {
        let streams = apart(device, at);
        let gates = contramap::<WaveDm<f32, m![WaveRows % 8, Lanes]>, { Transport::Tdma }, (), _>(
            device,
            wave(&state.gates, at),
        );
        let gates: GatherTile = view::relabel(gates);
        let rows = collapse(device, streams.view(), &gates);
        let inverse = feature_rms(device, &rows);
        let inverse = contramap::<
            WaveVrf<m![WaveRows % 8, 1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![WaveRows % 8], m![1 # 8]>,
            _,
        >(device, inverse.view());
        let rows = branch_input(device, &rows, &inverse, &gain);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (rows.view(), wave_mut(&mut state.rows_bf16, at)),
        );
        let codes = act_codes(device, &rows);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (codes.view(), wave_mut(&mut state.rows_fp8, at)),
        );
    }
}

/// Every chip gives the others of its switch the first `live` rows of its own.
fn share_half<D: MaterializableScalar, R: AxisName, Own: Cells, All: Cells>(
    device: &mut Device,
    own: &HbmTensor<D, Chips, Own>,
    live: usize,
    all: &mut HbmTensor<D, Chips, All>,
) {
    const { assert!(All::SIZE == <InHalf as M>::SIZE * Own::SIZE) };
    // SAFETY: the rows of a chip follow those of the one before.
    let into = unsafe {
        all.view_mut()
            .reshape::<AllInHalf, m![{ InHalf }, { Own }]>()
    };
    contramap::<HbmTensor<D, AllInHalf, m![{ InHalf }, { Own }]>, { Transport::Pdma }, (), _>(
        device,
        (own.view(), Prefix::<m![R]>::new(live), into),
    );
}

/// Writes the best score of tile `at` for each row, and the rank of its first token.
fn take_best<P: Phase<{ FLASH }>>(
    device: &mut Device,
    scores: &TokenScores<P>,
    ranks: &Ranks<P>,
    best: &mut TileBest<P>,
    at: usize,
) {
    type AtTile<P> = m![HeadTiles = 1 #{!} 16, { PassLane<P> }];
    let [tops, names] = best;
    reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            LogitDm<P, f32, AtTile<P>>,
            Down<BlockTokens, Packets<m![BlockTokens], PassLane<P>>, m![1], PassLane<P>>,
        >::on(|x| x.fours(), |top| top.eights()),
        (
            scores.view(),
            view::tile::<m![HeadTiles], 1, AtTile<P>, _>(tops.view_mut(), at),
        ),
    );
    // SAFETY: the bits of FP32 are an I32.
    let top = contramap::<
        VrfTensor<i32, Chips, PassCluster<P>, LogitSlice<P>, PassLane<P>>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![1], PassLane<P>>,
        _,
    >(
        device,
        view::tile::<m![HeadTiles], 1, m![HeadTiles = 1 # 16, { PassLane<P> }], _>(
            unsafe {
                tops.view()
                    .reinterpret::<i32, m![HeadTiles, { PassLane<P> }]>()
            },
            at,
        ),
    );
    let quarters = reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            LogitDm<P, f32, m![Fourths, { PassLane<P> }]>,
            Down<
                FourthTokens,
                Packets<m![Fourths, FourthTokens], PassLane<P>>,
                m![Fourths],
                PassLane<P>,
            >,
        >::on(
            |x| below_top!(x, &top).fours().add(&ranks.tokens),
            |rank| rank.eights(),
        ),
        view::relabel::<
            DmTensorView<
                _,
                Chips,
                PassCluster<P>,
                LogitSlice<P>,
                m![Fourths, FourthTokens, { PassLane<P> }],
            >,
            _,
        >(scores.view()),
    );
    reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            LogitDm<P, f32, AtTile<P>>,
            Down<Fourths, Packets<m![Fourths], PassLane<P>>, m![1], PassLane<P>>,
        >::on(|x| x.fours().add(&ranks.fourths), |rank| rank.eights()),
        (
            quarters.view(),
            view::tile::<m![HeadTiles], 1, AtTile<P>, _>(names.view_mut(), at),
        ),
    );
}

/// The best of `A` in every lane, and the highest rank of those that score as well.
fn first_best<A: AxisName, C: M, S: M, L: M>(
    device: &mut Device,
    scores: &DmTensor<f32, Chips, C, S, m![A, { L }]>,
    ranks: &DmTensor<f32, Chips, C, S, m![A, { L }]>,
) -> [DmTensor<f32, Chips, C, S, L>; 2] {
    type Over<A, L> = Down<A, Packets<m![A], L>, m![1], L>;
    let top = reduce(
        device,
        Reduce::<{ ReduceOp::Max }, DmTensor<f32, Chips, C, S, L>, Over<A, L>>::on(
            |x| x.fours(),
            |top| top.eights(),
        ),
        scores.view(),
    );
    // SAFETY: the bits of FP32 are an I32.
    let bits = contramap::<
        VrfTensor<i32, Chips, C, S, L>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![1], L>,
        _,
    >(device, unsafe { top.view().reinterpret::<i32, L>() });
    let held = contramap::<
        VrfTensor<f32, Chips, C, S, m![A, { L }]>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![A], L>,
        _,
    >(device, ranks.view());
    let rank = reduce(
        device,
        Reduce::<{ ReduceOp::Max }, DmTensor<f32, Chips, C, S, L>, Over<A, L>>::on(
            |x| below_top!(x, &bits).fours().add(&held),
            |rank| rank.eights(),
        ),
        scores.view(),
    );
    [top, rank]
}

/// The codes and the scales of a dense weight of `layer`, into the places that a projection reads.
fn load_dense<const N: usize, C: M, S: M, W: M + 'static, F: M + 'static, E: M, G: M>(
    device: &mut Device,
    (codes, scales): (
        &HbmTensor<f8e4m3, Chips, m![{ Symbol<Depth<N>> }, { W }]>,
        &HbmTensor<f32, Chips, m![{ Symbol<Depth<N>> }, { F }]>,
    ),
    layer: usize,
    into: &mut (
        DmTensor<f8e4m3, Chips, C, S, E>,
        DmTensor<f32, Chips, C, S, G>,
    ),
) {
    contramap::<DmTensor<f8e4m3, Chips, C, S, E>, { Transport::Tdma }, (), _>(
        device,
        (layer_of(codes, layer).view(), into.0.view_mut()),
    );
    contramap::<DmTensor<f32, Chips, C, S, G>, { Transport::Tdma }, (), _>(
        device,
        (layer_of(scales, layer).view(), into.1.view_mut()),
    );
}

fn load_tokens<P: Phase<{ FLASH }>>(
    device: &mut Device,
    head: &Head<{ FLASH }, Dram>,
    at: usize,
    into: &mut TokenTile<P>,
) {
    let tiles = view::relabel::<
        HbmTensorView<_, Chips, m![HeadTiles, TokenBlocks, Hid / 64, BlockTokens, Hid % 64]>,
        _,
    >(head.weight.view());
    contramap::<TokenTile<P>, { Transport::Tdma }, (), _>(
        device,
        (
            view::tile::<
                m![HeadTiles],
                1,
                m![
                    HeadTiles = 1 # 16,
                    TokenBlocks,
                    Hid / 64,
                    BlockTokens,
                    Hid % 64
                ],
                _,
            >(tiles, at),
            into.view_mut(),
        ),
    );
}

/// The tokens that ranks name.
fn tokens_of<C: M, S: M, L: M>(
    device: &mut Device,
    ranks: &DmTensor<f32, Chips, C, S, L>,
) -> DmTensor<i32, Chips, C, S, L> {
    map(
        device,
        Map::<DmTensor<i32, Chips, C, S, L>, Packets<m![1], L>>::on(|x| {
            x.fp(|x| x.rsub(const { LAST_TOKEN as f32 }))
                .to_fixed(INTEGER_BITS)
        }),
        ranks.view(),
    )
}

/// The values of a row's four blocks beside each other.
fn join_blocks<P: Phase<{ FLASH }>>(
    device: &mut Device,
    values: &LogitDm<P, f32, PassLane<P>>,
) -> DmTensor<f32, Chips, PassCluster<P>, MergedSlice<P>, m![TokenBlocks, { PassLane<P> }]> {
    contramap::<
        DmTensor<f32, Chips, PassCluster<P>, MergedSlice<P>, m![TokenBlocks, { PassLane<P> }]>,
        { Transport::Switch(Tu::Sub) },
        Packets<m![TokenBlocks], PassLane<P>, PassLane<P>, m![1], PassLane<P>>,
        _,
    >(
        device,
        (
            values.view(),
            SwitchConfig::Broadcast1 {
                slice1: 4,
                slice0: 64,
            },
        ),
    )
}

/// Gives every chip the tokens that each holds of its switch.
fn publish<P: Phase<{ FLASH }>>(
    device: &mut Device,
    tokens: &Ids<HalfHeadRows<{ FLASH }, P>>,
    published: &mut Table<i32, PublishedLanes<{ FLASH }, P>, Lanes>,
) {
    // SAFETY: the picked tokens are contiguous in groups of eight.
    let picked: Table<i32, PickedLanes<{ FLASH }, P>, Lanes> = unsafe {
        view::relabel::<HbmTensorView<_, Chips, m![{ Symbol<PickedLanes<{ FLASH }, P>> }, Lanes]>, _>(tokens.view())
            .alias()
    };
    let live = PickedLanes::<{ FLASH }, P>::SIZE;
    let both = swap_own(device, &picked, live);
    share_rows(device, &both, live, published);
}

/// A value of each row in registers.
fn hold_each<P: Phase<{ FLASH }>, D: Registered, E: M>(
    device: &mut Device,
    values: DmTensorView<'_, D, Chips, DrawCluster<P>, DrawSlice<P>, E>,
) -> DrawVrf<P, D, DrawLane<P>> {
    contramap::<
        DrawVrf<P, D, DrawLane<P>>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![1], DrawLane<P>>,
        _,
    >(device, values)
}

/// The bits of a value of each row.
fn bits_of<P: Phase<{ FLASH }>>(
    values: &Each<P, f32>,
) -> DmTensorView<'_, i32, Chips, DrawCluster<P>, DrawSlice<P>, DrawLane<P>> {
    // SAFETY: the bits of FP32 are an I32.
    unsafe { values.view().reinterpret::<i32, DrawLane<P>>() }
}

/// `yes` in the rows whose word is positive, and `no` in the others.
fn where_positive<P: Phase<{ FLASH }>>(
    device: &mut Device,
    words: DmTensorView<'_, i32, Chips, DrawCluster<P>, DrawSlice<P>, DrawLane<P>>,
    (yes, no): (&Each<P, i32>, &Each<P, i32>),
) -> Each<P, i32> {
    let (yes, no) = (hold_each(device, yes.view()), hold_each(device, no.view()));
    map(
        device,
        Map::<Each<P, i32>>::tagged([Cmp::Greater(0), Cmp::False, Cmp::False, Cmp::False], |x| {
            x.and(0)
                .or(tag::reg(IF_FIRST, &yes))
                .plus(tag::imm(IF_FIRST, 0).rf(UNLESS_FIRST.into(), &no))
        }),
        words,
    )
}

/// Every chip gives each other of its switch the candidates of its vocabulary for that one's rows,
/// the first `live` groups of eight.
fn exchange_offers<P: Phase<{ FLASH }>, D: MaterializableScalar>(
    device: &mut Device,
    offered: &Offers<{ FLASH }, P, Chips, Peer4, D>,
    live: usize,
    received: &mut Offers<{ FLASH }, P, m![{ Half }, { Peer4 }], InHalf, D>,
) {
    type Rows8<P> = Symbol<OfferRows<P>>;
    let (offered, received) = (
        view::relabel::<HbmTensorView<_, Chips, m![{ Peer4 }, { Rows8<P> }, Candidates, Lanes]>, _>(
            offered.view(),
        ),
        view::relabel::<
            HbmTensorViewMut<
                _,
                m![{ Half }, { Peer4 }],
                m![{ InHalf }, { Rows8<P> }, Candidates, Lanes],
            >,
            _,
        >(received.view_mut()),
    );
    contramap::<
        HbmTensor<D, m![{ Half }, { Peer4 }], m![{ InHalf }, { Rows8<P> }, Candidates, Lanes]>,
        { Transport::Pdma },
        (),
        _,
    >(device, (offered, Prefix::<Rows8<P>>::new(live), received));
}

/// Wave `at` of a chip's rows of the candidates that it received.
fn offers_of<P: Phase<{ FLASH }>, D: MaterializableScalar>(
    device: &mut Device,
    received: &Offers<{ FLASH }, P, m![{ Half }, { Peer4 }], InHalf, D>,
    at: usize,
) -> EachOffer<P, D> {
    type Waves<P> = m![{ Symbol<HeadRows<{ FLASH }, P>> } / ({ DrawRow<P> })];
    // SAFETY: a chip is one of a switch, and holds the rows of each other one after another.
    let rows = unsafe {
        received.view().reshape::<Chips, m![
            { Peer4 },
            { Waves<P> },
            { DrawRow<P> } / 8,
            TokenBlocks,
            QuarterOffers,
            { DrawRow<P> } % 8
        ]>()
    };
    contramap::<EachOffer<P, D>, { Transport::Tdma }, (), _>(
        device,
        view::tile::<
            Waves<P>,
            1,
            m![
                { Peer4 },
                { Waves<P> } = 1 # ({ Waves<P> }),
                { DrawRow<P> } / 8,
                TokenBlocks,
                QuarterOffers,
                { DrawRow<P> } % 8
            ],
            _,
        >(rows, at),
    )
}

/// Picks a token for each of the first `picked` rows of a switch, which `rows` loads for each pass.
fn pick_tokens<P: Phase<{ FLASH }>>(
    device: &mut Device,
    head: &Head<{ FLASH }, Dram>,
    (state, draw): (&mut TailState<{ FLASH }, P>, &mut Draw<'_, { FLASH }, P>),
    picked: usize,
    rows: impl Fn(&mut Device, &TailState<{ FLASH }, P>, usize) -> PassRegister<P>,
) {
    if draw.enabled.extent::<m![Lane]>() == 0 {
        head.pick_best(device, state, picked.div_ceil(PassRow::<P>::SIZE), rows);
    } else {
        head.draw_tokens(device, (state, draw), picked, rows);
    }
}

/// The streams of each row as one axis.
fn join_streams<P: Phase<{ FLASH }>>(
    streams: &StreamRows<{ FLASH }, P>,
) -> HbmTensor<bf16, Chips, m![{ OwnRows<P> }, Wid]> {
    // SAFETY: the streams of a row follow one another, and the head only reads them.
    unsafe {
        view::relabel::<HbmTensorView<_, Chips, m![{ OwnRows<P> }, Wid]>, _>(streams.view()).alias()
    }
}

/// The rows of a pass, eight a lane group, in every slice that scores tokens against them.
fn hold_pass<P: Phase<{ FLASH }>>(device: &mut Device, rows: &PassTile<P>) -> PassRegister<P> {
    contramap::<PassRegister<P>, { Transport::Direct(Tu::Sub) }, (), _>(device, rows.view())
}

fn layer_of<const N: usize, D: MaterializableScalar, E: M + 'static>(
    stacked: &HbmTensor<D, Chips, m![{ Symbol<Depth<N>> }, { E }]>,
    at: usize,
) -> HbmTensor<D, Chips, E> {
    // SAFETY: one layer is contiguous and never written while read.
    unsafe {
        view::tile::<
            m![{ Symbol<Depth<N>> }],
            1,
            m![
                { Symbol<Depth<N>> } = 1 # ({ Symbol<Depth<N>> }),
                { E }
            ],
            _,
        >(stacked.view(), at)
        .alias()
    }
}

/// Tile `at` of `TileRows` rows of `rows`, to read.
fn tile_view<R: AxisName, D: MaterializableScalar, E: Cells>(
    rows: &HbmTensor<D, Chips, m![R, { E }]>,
    at: usize,
) -> HbmTensorView<'_, D, Chips, m![R / 512 = 1 # (R / 512), TileRows, { E }]> {
    // SAFETY: tiles are contiguous.
    view::tile::<m![R / 512], 1, _, _>(
        view::relabel::<HbmTensorView<_, Chips, m![R / 512, TileRows, { E }]>, _>(rows.view()),
        at,
    )
}

/// Forms the input of a branch out of the streams of `part`, which `mix` puts in place a wave at
/// once from what `load` gives for each wave of the part, and keeps the weights that will spread
/// the branch over them.
fn run_site<P: Phase<{ FLASH }>, T>(
    device: &mut Device,
    site: &SiteWeights,
    part: Part,
    load: impl Fn(&mut Device, usize) -> T,
    mut mix: impl FnMut(&mut Device, &mut T, &mut HeldStreams, (usize, usize)),
    weights: &mut SiteMix<{ FLASH }, P>,
    (act_bf16, act_fp8): (
        &mut Table<bf16, Rows<{ FLASH }, P>, Hid>,
        &mut Table<f8e4m3, Rows<{ FLASH }, P>, Hid>,
    ),
) {
    // A part lies in one tile. Where it is shorter, the other rows of the tile balance for nothing.
    const { assert!(P::ROWS / Part::COUNT <= TileRows::SIZE) };
    let weight =
        contramap::<SiteWeight, { Transport::Direct(Tu::Sub) }, (), _>(device, site.weight.view());
    let hold = |device: &mut Device, table: &SiteDm<m![Mixes]>| {
        contramap::<
            SiteVrf<m![Mixes]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![Mixes / 8], m![Mixes % 8]>,
            _,
        >(device, table.view())
    };
    let (scale, base) = (hold(device, &site.scale), hold(device, &site.base));
    let gain = contramap::<
        WaveVrf<m![Hid % 128]>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![Hid % 128 / 8], m![Hid % 8]>,
        _,
    >(device, site.gain.view());
    let (tile, first) = (part.past::<P, 512>(), part.past::<P, 128>());
    let slots = first % RowWaves::SIZE;
    let mut held = alloc::<HeldStreams>();
    load_ahead(
        device,
        part.waves(),
        &load,
        |device, loaded, at| {
            let (slot, at) = (slots + at, first + at);
            mix(device, loaded, &mut held, (slot, at));
            let logits = SiteWeights::site_logits(device, &held_wave(&held, slot), &weight);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (logits.view(), wave_mut(&mut weights.logits, at)),
            );
        },
        |_| (),
    );
    let raw = contramap::<SiteDm<m![Mixes]>, { Transport::Tdma }, (), _>(
        device,
        tile_view(&weights.logits, tile),
    );
    let aff = map(
        device,
        Map::<SiteDm<m![Mixes]>, Packets<m![Mixes / 8], m![Mixes % 8]>>::on(|x| {
            x.fp(|x| x.mul(&scale).add(&base))
        }),
        raw.view(),
    );
    let (gather, spread_w) = SiteWeights::balance(device, &aff);
    // SAFETY: `Str # 8` and `SiteTerms` occupy the same eight lanes.
    let gather: SiteDm<m![SiteTerms]> = unsafe { gather.reshape() };
    let gather = join_eights(device, &gather);
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (gather.view(), tile_mut(&mut weights.gather, tile)),
    );
    let spread_w = join_eights(device, &spread_w);
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (spread_w.view(), tile_mut(&mut weights.spread, tile)),
    );
    let gather = &weights.gather;
    load_ahead(
        device,
        part.waves(),
        |device, at| {
            contramap::<GatherTile, { Transport::Tdma }, (), _>(device, wave(gather, first + at))
        },
        |device, g, at| {
            let slot = slots + at;
            let collapsed = collapse(device, held_wave(&held, slot), g);
            let inv = feature_rms(device, &collapsed);
            let inv = contramap::<
                WaveVrf<m![WaveRows % 8, 1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                Packets<m![WaveRows % 8], m![1 # 8]>,
                _,
            >(device, inv.view());
            let bf = branch_input(device, &collapsed, &inv, &gain);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (bf.view(), wave_mut(act_bf16, first + at)),
            );
            let codes = act_codes(device, &bf);
            let codes = contramap::<
                DmTensor<f8e4m3, Chips, WaveCluster, CodeSlice<Hid>, CodeRow<Hid>>,
                { Transport::Switch(Tu::Sub) },
                (),
                _,
            >(device, &codes);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (codes.view(), part.part_wave_mut::<P, _, _>(act_fp8, at)),
            );
        },
        |_| (),
    );
}

/// The values of eight rows of a tile beside each other, to be stored in one run.
fn join_eights<E: M>(
    device: &mut Device,
    rows: &SiteDm<E>,
) -> PackDm<f32, m![TileRows % 8, { E }]> {
    contramap::<
        PackDm<f32, m![TileRows % 8, { E }]>,
        { Transport::Switch(Tu::Sub) },
        Packets<
            m![{ E } / 8, TileRows % 8],
            m![{ E } % 8],
            m![{ E } % 8],
            m![{ E } / 8],
            m![{ E } % 8],
        >,
        _,
    >(
        device,
        (
            rows.view(),
            SwitchConfig::Broadcast1 {
                slice1: 8,
                slice0: 1,
            },
        ),
    )
}

/// What a wave's mix reads beside its branch: its streams, and the weights that spread both.
fn load_mix<P: Phase<{ FLASH }>>(
    device: &mut Device,
    streams: &StreamRows<{ FLASH }, P>,
    mix: &SiteMix<{ FLASH }, P>,
    at: usize,
) -> (TermsTile, SpreadTile) {
    let mut terms = alloc::<TermsTile>();
    let lead = view::relabel::<
        DmTensorViewMut<
            _,
            Chips,
            WaveCluster,
            WaveSlice,
            m![WaveRows % 8, Str #{!} SiteInputs, Hid % 128],
        >,
        _,
    >(view::tile::<
        m![SiteInputs],
        4,
        m![WaveRows % 8, SiteInputs = 4 #{!} 5, Hid % 128],
        _,
    >(terms.view_mut(), 0));
    contramap::<_, { Transport::Tdma }, (), _>(device, (wave(streams, at), lead));
    let weights =
        contramap::<SpreadTile, { Transport::Tdma }, (), _>(device, wave(&mix.spread, at));
    (terms, weights)
}

/// Mixes a wave's streams and its branch into wave `slot` of a tile, and stores it as wave `at`.
fn mix_wave<P: Phase<{ FLASH }>>(
    device: &mut Device,
    (terms, weights): &mut (TermsTile, SpreadTile),
    branch: &FeatureTile<bf16>,
    held: &mut HeldStreams,
    (slot, at): (usize, usize),
    into: &mut StreamRows<{ FLASH }, P>,
) {
    contramap::<
        FeatureTile<bf16>,
        { Transport::Direct(Tu::Main) },
        Packets<m![WaveRows % 8, Hid % 128 / 16], m![Hid % 16]>,
        _,
    >(
        device,
        (
            branch.view(),
            view::tile::<m![SiteInputs], 1, m![WaveRows % 8, SiteInputs = 1 #{!} 5, Hid % 128], _>(
                terms.view_mut(),
                Str::SIZE,
            ),
        ),
    );
    SiteWeights::spread(device, terms, weights, (held, slot));
    contramap::<_, { Transport::Tdma }, (), _>(device, (held_wave(held, slot), wave_mut(into, at)));
}

/// The streams of wave `slot` of a tile.
fn held_wave(held: &HeldStreams, slot: usize) -> HeldWave<'_> {
    view::tile::<m![RowWaves], 1, _, _>(held.view(), slot)
}

/// A wave of BF16 rows in the registers of the slices that project it.
fn hold_panel<O: AxisName>(
    device: &mut Device,
    rows: DmTensorView<'_, bf16, Chips, WaveCluster, PanelLand<O>, PanelRows>,
) -> PanelTrf<O> {
    contramap::<
        PanelTrf<O>,
        { Transport::Switch(Tu::Sub) },
        Routed<
            m![WaveRows % 8, WaveRows % 64 / 8],
            Packets<
                m![WaveRows % 8, WaveRows % 64 / 8, Hid % 32 / 16],
                m![Hid % 16],
                m![Hid % 16],
                m![WaveRows % 8, Hid % 256 / 32],
                m![Hid % 32],
            >,
        >,
        _,
    >(
        device,
        (
            rows,
            SwitchConfig::InterTranspose {
                slice1: 8,
                slice0: 1,
                time0: 1,
            },
        ),
    )
}

/// Projects a wave of BF16 rows, scaled by `scale`.
fn run_panel<O: AxisName>(
    device: &mut Device,
    weight: &PanelWeight<O>,
    rows: &PanelTrf<O>,
    scale: f32,
) -> PanelOutDm<O> {
    contract(
        device,
        Contract::<
            PanelOutDm<O>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Packets<m![O % ({ Symbol<PanelOut<O>> }), Hid % 32 / 16], m![Hid % 16]>,
                Packets<m![O % ({ Symbol<PanelOut<O>> }), WaveRows % 64 / 8], m![Hid % 32]>,
                Packets<m![O % ({ Symbol<PanelOut<O>> }), WaveRows % 64 / 8], m![1]>,
                Packets<
                    m![O % ({ Symbol<PanelOut<O>> }), WaveRows % 64 / 8],
                    m![WaveRows % 8],
                    Turned<m![O % 64 / 2, WaveRows % 8], m![O % 2]>,
                >,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.reduce_slices::<{ ReduceOp::Sum }, _, m![O % 64]>()
                .plain()
                .fp(|x| x.mul(scale))
        }),
        (weight.view(), rows, ()),
    )
}

/// Projects BF16 rows through a `Panels<Hid, O>` weight over `waves` waves from `first` on.
fn project_panels<R: AxisName, DstR: AxisName, O: AxisName>(
    device: &mut Device,
    weight: &PanelWeight<O>,
    act: &Table<bf16, R, Hid>,
    (first, waves): (usize, usize),
    scale: f32,
    into: &mut Table<f32, DstR, O>,
) {
    load_ahead(
        device,
        waves,
        |device, at| {
            contramap::<PanelAct<O>, { Transport::Tdma }, (), _>(device, wave(act, first + at))
        },
        |device, rows, at| {
            let rows = hold_panel::<O>(device, rows.view());
            let y = run_panel(device, weight, &rows, scale);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (y.view(), wave_mut(into, first + at)),
            );
        },
        |_| (),
    );
}

/// A `Panels<Hid, O>` weight on the slices that project it.
fn load_panel<O: AxisName>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chips, Panels<Hid, O>>,
) -> PanelWeight<O> {
    contramap::<PanelWeight<O>, { Transport::Tdma }, (), _>(device, weight)
}

/// The entries of a block, each half of a slice's features together.
fn by_halves(device: &mut Device, rows: &EntryRows) -> EntryTile {
    contramap::<
        EntryTile,
        { Transport::Switch(Tu::Sub) },
        Packets<
            m![BlockEntries % 64, Dim % 128 / 32, BlockEntries / 64],
            m![Dim % 32],
            m![Dim % 32],
            m![BlockEntries % 64, Dim % 128 / 32, Dim % 256 / 128],
            m![Dim % 32],
        >,
        _,
    >(device, (rows.view(), SWAP_PAIR))
}

/// What `table` has for block `block` of the `B` blocks of wave `at`.
fn block_of<R: AxisName, B: AxisName, D: MaterializableScalar, E: Cells>(
    table: &HbmTensor<D, Chips, impl Cells>,
    (at, block): (usize, usize),
) -> HbmTensor<D, Chips, E> {
    // SAFETY: the blocks of a wave are contiguous, and nothing writes them while they are read.
    unsafe {
        view::tile::<m![B], 1, m![R / 128 = 1 # (R / 128), B = 1 # B, { E }], _>(
            view::tile::<m![R / 128], 1, m![R / 128 = 1 # (R / 128), B, { E }], _>(
                view::relabel::<HbmTensorView<_, Chips, m![R / 128, B, { E }]>, _>(table.view()),
                at,
            ),
            block,
        )
        .alias::<Chips, E>()
    }
}

/// Attends wave `at` over `B` blocks: the window alone, or with the coarse entries of the layer, or
/// with the fine ones that its rows chose. Each block lands while the one before it is scored. What
/// comes next takes the wave's own places: `ahead` lands the most of it while the last block is
/// scored, and `then` its first block while the outputs are weighed.
fn attend_wave<P: Phase<{ FLASH }>, B: AxisName>(
    device: &mut Device,
    attending: &Attending<'_, P>,
    chosen: &Attended<i32, Rows<{ FLASH }, P>>,
    at: usize,
    landing: &mut Landing,
    ahead: impl FnOnce(&mut Device, &mut Landing),
    then: impl FnOnce(&mut Device, &mut Landing),
) -> AttendDm<f8e4m3, m![Hds, Dim % 128]> {
    let queries =
        &contramap::<QueryTile, { Transport::Switch(Tu::Sub) }, (), _>(device, &landing.queries);
    let turn = &hold_turn(device, &landing.turn);
    let mask = hold_mask(device, &landing.mask);
    let window = by_halves(device, &landing.window);
    let land = |device: &mut Device, block: usize| {
        let mut landed = LandedBlock::new();
        attending.land_block::<B>(device, chosen, (at, block), &mut landed);
        landed
    };
    if const { B::SIZE == NearBlocks::SIZE } {
        let (shared, far) = (attending.bits.shares(at), attending.reach.past_first(at));
        if far == 0 {
            attending.attend::<NearBlocks>(device, queries, turn, |device, seen| {
                seen.see(device, &window, &mask, 0);
                ahead(device, landing);
                let (entries, mask) = landing.block.hold(device, shared);
                seen.see(device, &entries, &mask, 1);
                then(device, landing);
            })
        } else {
            attending.attend::<ReachBlocks>(device, queries, turn, |device, seen| {
                seen.clear(device);
                seen.see(device, &window, &mask, 0);
                let (entries, mask) = landing.block.hold(device, shared);
                seen.see(device, &entries, &mask, 1);
                load_ahead(
                    device,
                    far,
                    |device, past| land(device, past + 2),
                    |device, block, past| {
                        let (entries, mask) = block.hold(device, shared);
                        seen.see(device, &entries, &mask, past + 2);
                    },
                    |device| ahead(device, landing),
                );
                then(device, landing);
            })
        }
    } else if const { B::SIZE == 1 } {
        attending.attend::<B>(device, queries, turn, |device, seen| {
            ahead(device, landing);
            seen.see(device, &window, &mask, 0);
        })
    } else {
        attending.attend::<B>(device, queries, turn, |device, seen| {
            let mut block = land(device, 2);
            seen.see(device, &window, &mask, 0);
            let (entries, mask) = landing.block.hold(device, false);
            seen.see(device, &entries, &mask, 1);
            #[unroll]
            for next in 3..B::SIZE {
                let landed = land(device, next);
                let (entries, mask) = block.hold(device, false);
                seen.see(device, &entries, &mask, next - 1);
                block = landed;
            }
            ahead(device, landing);
            let (entries, mask) = block.hold(device, false);
            seen.see(device, &entries, &mask, B::SIZE - 1);
            then(device, landing);
        })
    }
}

/// Turns the rows of wave `at`, once normed, into FP8 codes.
fn turn_rows<R: AxisName>(
    device: &mut Device,
    rows: RowPart<bf16>,
    gain: &RowPartRegister,
    turn: &Rotation<R, Dim>,
    at: usize,
) -> AttendDm<f8e4m3, m![1, Dim % 128]> {
    let rows: AttendDm<bf16, m![1, Dim % 128]> = view::relabel(rows);
    let inverse = row_rms::<Dim, AttendSlice, AttendSum, m![1]>(device, &rows);
    let rows = map(
        device,
        Map::<RowPart<bf16>, RowPackets>::on(|x| x.fp(|x| x.mul(&inverse).mul1(gain))),
        rows.view(),
    );
    let turn = turn.load_turn(device, at);
    Rotation::<R, Dim>::rotate::<m![1]>(device, &view::relabel(rows), (&turn.0, &turn.1))
}

/// Writes a wave of cached rows where `into` names, in `layer` of a table of them.
fn write_rows<L: AxisName, Slots: AxisName>(
    device: &mut Device,
    table: &mut HbmTensor<f8e4m3, Chips, m![L, Slots, Dim]>,
    layer: usize,
    into: &HbmTensor<i32, Chips, m![WaveRows, 1]>,
    rows: &AttendDm<f8e4m3, m![1, Dim % 128]>,
) {
    let rows = contramap::<
        DmTensor<f8e4m3, Chips, WaveCluster, m![WaveRows % 64, Dim / 256, 1 # 2], m![1, Dim % 256]>,
        { Transport::Switch(Tu::Sub) },
        Packets<
            m![Dim % 128 / 32, Dim % 256 / 128],
            m![Dim % 32],
            m![Dim % 32],
            m![Dim % 128 / 32],
            m![Dim % 32],
        >,
        _,
    >(
        device,
        (
            rows.view(),
            SwitchConfig::Broadcast1 {
                slice1: 2,
                slice0: 1,
            },
        ),
    );
    flat_map::<
        HbmTensor<f8e4m3, Chips, m![L = 1 #{!} L, Slots, Dim]>,
        Keyed<m![L = 1 #{!} L, Slots], m![Dim]>,
        _,
    >(
        device,
        (
            view::tile::<m![L], 1, m![L = 1 #{!} L, Slots, Dim], _>(table.view_mut(), layer),
            into,
            rows.view(),
        ),
    );
}

/// The values of each span combined over its tokens.
fn over_span<const BY: ReduceOp>(device: &mut Device, tokens: &SpanTile) -> SpanTotal {
    reduce(
        device,
        Reduce::<
            BY,
            SpanTotal,
            Down<
                BlockEntries,
                Packets<m![Dim % 64 / 8, BlockEntries % 4], m![Dim % 8]>,
                m![Dim % 64 / 8],
                m![Dim % 8],
                true,
            >,
        >::on(|x| x.fours(), |x| x.eights()),
        tokens.view(),
    )
}

/// Joins wave `at` of the steps of a coarse layer to the running sums that they name.
fn join_steps<P: Phase<{ FLASH }>>(
    device: &mut Device,
    bias: &HbmTensor<f32, Chips, m![CoarsePositions, Dim]>,
    launch: &mut Launch<'_, { FLASH }, P>,
    layer: usize,
    at: usize,
) -> AccumTile {
    type Table<P> = CoarseRows<{ FLASH }, P>;
    type Accums<P> = Symbol<LaneAccums<{ FLASH }, P>>;
    let (steps, pool) = (&launch.plan.coarse_steps, &mut *launch.pool);
    let pooled = &launch.state.pooling.coarse;
    let of = |table: &Ids<Rows<{ FLASH }, P>>| wave_of::<Rows<{ FLASH }, P>, _, m![1]>(table, at);
    let rows = of(&steps.rows);
    let gates = gather_rows::<Table<P>>(device, &pooled.gates, &rows);
    let values = gather_rows::<Table<P>>(device, &pooled.values, &rows);
    let bias = gather_rows::<CoarsePositions>(device, bias, &of(&steps.bias));
    let bias = hold_part(device, bias.view());
    let gates = map(
        device,
        Map::<RowPart<f32>, RowPackets>::on(|x| x.fp(|x| x.add(&bias))),
        gates.view(),
    );
    let last = flat_map::<
        AccumTile,
        Keyed<m![Every = 1 # Every, { Accums<P> }], m![AccumFields, Dim]>,
        _,
    >(
        device,
        (
            view::tile::<
                m![Every],
                1,
                m![
                    Every = 1 # Every,
                    { Accums<P> },
                    AccumFields,
                    Dim
                ],
                _,
            >(pool.accums.view(), layer),
            of(&steps.accum_read).view(),
        ),
    );
    let next = CoarseSteps::<{ FLASH }, P>::join_entry(device, (&gates, &values), &last);
    flat_map::<
        HbmTensor<f32, Chips, m![Every = 1 #{!} Every, { Accums<P> }, AccumFields, Dim]>,
        Keyed<m![Every = 1 #{!} Every, { Accums<P> }], m![AccumFields, Dim]>,
        _,
    >(
        device,
        (
            view::tile::<
                m![Every],
                1,
                m![
                    Every = 1 #{!} Every,
                    { Accums<P> },
                    AccumFields,
                    Dim
                ],
                _,
            >(pool.accums.view_mut(), layer),
            &of(&steps.accum_write),
            next.view(),
        ),
    );
    next
}

/// Rows of a table that `at` names for a wave.
fn gather_rows<R: AxisName>(
    device: &mut Device,
    table: &HbmTensor<f32, Chips, m![R, Dim]>,
    at: &HbmTensor<i32, Chips, m![WaveRows, 1]>,
) -> RowPart<f32> {
    flat_map::<RowPart<f32>, Keyed<m![R], m![Dim]>, _>(device, (table, at))
}

/// The mean of each entry's values, weighed by a softmax of their gates.
fn pool_terms<S: M>(
    device: &mut Device,
    (gates, values): &(TermTile<S>, TermTile<S>),
) -> DmTensor<bf16, Chips, WaveCluster, S, m![SourceChunk]> {
    type Total<S> = DmTensor<f32, Chips, WaveCluster, S, m![SourceChunk]>;
    type OverTerms = Down<
        PoolTerms,
        Packets<m![SourceChunk / 8, PoolTerms], m![SourceChunk % 8]>,
        m![SourceChunk / 8],
        m![SourceChunk % 8],
    >;
    type EachTerm = Packets<m![PoolTerms, SourceChunk / 8], m![SourceChunk % 8]>;
    let hold = |device: &mut Device, total: &Total<S>| {
        contramap::<
            VrfTensor<f32, Chips, WaveCluster, S, m![SourceChunk]>,
            { Transport::Direct(Tu::Sub) },
            ChunkPackets,
            _,
        >(device, total.view())
    };
    let top = reduce(
        device,
        Reduce::<{ ReduceOp::Max }, Total<S>, OverTerms>::on(|x| x.fours(), |x| x.eights()),
        gates.view(),
    );
    let top = hold(device, &top);
    let shares = map(
        device,
        Map::<TermTile<S>, EachTerm>::tagged([Cmp::Equal(f32::NEG_INFINITY); 4], |x| {
            x.fp(|x| x.sub(tag::reg(UNLESS_FIRST, &top)).exp())
        }),
        gates.view(),
    );
    let mass = reduce(
        device,
        Reduce::<{ ReduceOp::Sum }, Total<S>, OverTerms>::on(|x| x.fours(), |x| x.eights()),
        shares.view(),
    );
    let mass = hold(device, &mass);
    let shares = contramap::<
        VrfTensor<f32, Chips, WaveCluster, S, m![PoolTerms, SourceChunk]>,
        { Transport::Direct(Tu::Sub) },
        EachTerm,
        _,
    >(device, shares.view());
    reduce(
        device,
        Reduce::<
            { ReduceOp::Sum },
            DmTensor<bf16, Chips, WaveCluster, S, m![SourceChunk]>,
            OverTerms,
        >::on(|x| x.fours().mul(&shares), |sum| sum.div(&mass).eights()),
        values.view(),
    )
}

/// Adds `bias` to the gates of the terms that `fresh` marks.
fn bias_terms<S: Cells>(
    device: &mut Device,
    gates: &TermTile<S>,
    bias: &TermTile<S>,
    fresh: &HbmTensor<f32, Chips, m![{ OwnRows<Prefill> }, PoolTerms, Lanes]>,
    at: usize,
) -> TermTile<S> {
    type Marks<S> = DmTensor<f32, Chips, WaveCluster, S, m![PoolTerms, Lanes]>;
    type EachTerm = Packets<m![PoolTerms, SourceChunk / 8], m![SourceChunk % 8]>;
    let fresh = contramap::<Marks<S>, { Transport::Tdma }, (), _>(device, wave(fresh, at));
    // SAFETY: every lane of a term holds its mark.
    let fresh = contramap::<
        VrfTensor<f32, Chips, WaveCluster, S, m![PoolTerms, 1 # 8]>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![PoolTerms], m![1 # 8]>,
        _,
    >(
        device,
        view::relabel::<DmTensorView<_, Chips, WaveCluster, S, m![PoolTerms, 1 # 8]>, _>(
            fresh.view(),
        ),
    );
    let gates = contramap::<
        VrfTensor<f32, Chips, WaveCluster, S, m![PoolTerms, SourceChunk]>,
        { Transport::Direct(Tu::Sub) },
        EachTerm,
        _,
    >(device, gates.view());
    map(
        device,
        Map::<TermTile<S>, EachTerm>::on(|x| x.fp(|x| x.mul(&fresh).add(&gates))),
        bias.view(),
    )
}

/// Keeps what the first `live` rows that `rows` loads leave for entries to come.
fn keep_sources<P: Phase<{ FLASH }>>(
    device: &mut Device,
    weights: &FineWeights,
    fine: usize,
    closes: &FineCloses<{ FLASH }, P>,
    live: usize,
    rows: impl Fn(&mut Device, usize) -> SourceRows,
    sources: &mut SourceTable<P>,
) {
    type Table<P> = m![
        FineDepth = 1 #{!} FineDepth,
        { Symbol<PairSources<{ FLASH }, P>> },
        Halves,
        Lane,
        SrcW
    ];
    let entry_bias = layer_of(&weights.entry.ape, fine);
    let key_bias = layer_of(&weights.key.ape, fine);
    for at in 0..live.div_ceil(WaveRows::SIZE) {
        let mut record = alloc::<SourceRecord>();
        let (entries, keys) = rows(device, at);
        macro_rules! put {
            ($width:ident, $rows:ident, $bias:expr, $offsets:expr) => {
                type Each = Packets<m![$width / 8], m![$width % 8]>;
                let [gates, values] = $rows;
                let bias = flat_map::<
                    SourceDm<m![$width]>,
                    Keyed<m![FinePositions], m![Halves, $width]>,
                    _,
                >(
                    device,
                    ($bias, &wave_of::<Rows<{ FLASH }, P>, _, m![1]>($offsets, at)),
                );
                let bias = contramap::<
                    VrfTensor<f32, Chips, WaveCluster, SourceSlice, m![$width]>,
                    { Transport::Direct(Tu::Sub) },
                    Each,
                    _,
                >(device, bias.view());
                // SAFETY: a record is the features of an entry, then those of its key.
                map(
                    device,
                    Map::<SourceDm<m![$width]>, Each>::on(|x| x.fp(|x| x.add(&bias))),
                    (gates.view(), record_part!(record.view_mut(), 0, $width, (#{!}))),
                );
                // SAFETY: as above.
                contramap::<SourceDm<m![$width]>, { Transport::Direct(Tu::Main) }, Each, _>(
                    device,
                    (values.view(), record_part!(record.view_mut(), 1, $width, (#{!}))),
                );
            };
        }
        {
            put!(Dim, entries, &entry_bias, &closes.entry_bias);
        }
        {
            put!(Idx, keys, &key_bias, &closes.key_bias);
        }
        let record: SourceDm<m![Lane, SrcW]> = view::relabel(record);
        flat_map::<
            HbmTensor<f32, Chips, Table<P>>,
            Keyed<
                m![FineDepth = 1 #{!} FineDepth, { Symbol<PairSources<{ FLASH }, P>> }],
                m![Halves, Lane, SrcW],
            >,
            _,
        >(
            device,
            (
                view::tile::<m![FineDepth], 1, Table<P>, _>(sources.view_mut(), fine),
                &wave_of::<Rows<{ FLASH }, P>, _, m![1]>(&closes.source_write, at),
                record.view(),
            ),
        );
    }
}

/// Publishes the entries that the launch closes, each out of the terms that `terms` loads.
fn close_entries<P: Phase<{ FLASH }>>(
    device: &mut Device,
    weights: &FineWeights,
    fine: usize,
    closes: &FineCloses<{ FLASH }, P>,
    terms: impl Fn(&mut Device, usize) -> (TermTile<AttendSlice>, TermTile<AttendSlice>),
    pairs: &mut HbmTensor<f8e4m3, Chips, m![FineDepth, { Symbol<PairRows<{ FLASH }, P>> }, Dim]>,
) {
    let gain = contramap::<RowPart<bf16>, { Transport::Tdma }, (), _>(
        device,
        &layer_of(&weights.entry.norm, fine),
    );
    let gain = hold_part(device, gain.view());
    for at in 0..closes.live.extent::<OwnRows<P>>().div_ceil(WaveRows::SIZE) {
        let terms = terms(device, at);
        let entries = pool_terms(device, &terms);
        let entries: RowPart<bf16> = view::relabel(entries);
        let entries = turn_rows(device, entries, &gain, &closes.entry_turn, at);
        let into = wave_of::<Rows<{ FLASH }, P>, _, m![1]>(&closes.entry_write, at);
        write_rows(device, pairs, fine, &into, &entries);
    }
}

/// The Hadamard matrix on every slice, its even rows first, as a contraction writes them.
fn spread_mix<C: M, S: M, E: M>(
    device: &mut Device,
    hadamard: &HbmTensor<bf16, Chips, E>,
) -> DmTensor<bf16, Chips, C, S, m![Seq % 2, Seq / 2, Idx]> {
    // HBM is read once for a cluster, and the switch spreads what every slice holds.
    let once = contramap::<
        DmTensor<bf16, Chips, C, m![Seq, Idx / 64], m![Idx % 64]>,
        { Transport::Tdma },
        (),
        _,
    >(device, hadamard);
    contramap::<
        DmTensor<bf16, Chips, C, S, m![Seq % 2, Seq / 2, Idx]>,
        { Transport::Switch(Tu::Sub) },
        Packets<
            m![Idx % 64 / 16, Seq, Idx / 64],
            m![Idx % 16],
            m![Idx % 16],
            m![Idx % 64 / 16],
            m![Idx % 16],
        >,
        _,
    >(
        device,
        (
            once.view(),
            SwitchConfig::CustomBroadcast { ring_size: 256 },
        ),
    )
}

/// What [`spread_mix`] gives, in the registers of the slices that hold it.
fn hold_mix<C: M, S: M>(
    device: &mut Device,
    rows: &DmTensor<bf16, Chips, C, S, m![Seq % 2, Seq / 2, Idx]>,
) -> MixRegister<C, S> {
    contramap::<MixRegister<C, S>, { Transport::Direct(Tu::Sub) }, (), _>(device, rows.view())
}

/// Index vectors `L` turned: `kept` are their first 64 features as they are, and `terms` the last.
fn turn_index<C: M, S: Cells, L: Cells, Kept: M, Terms: M>(
    device: &mut Device,
    kept: DmTensorView<'_, bf16, Chips, C, S, Kept>,
    terms: DmTensorView<'_, bf16, Chips, C, S, Terms>,
    turn: [&VrfTensor<f32, Chips, C, S, m![{ L }, Outputs, Planes]>; 2],
) -> DmTensor<bf16, Chips, C, S, m![{ L }, Idx]> {
    type Half<C, S, L> = DmTensor<bf16, Chips, C, S, m![{ L }, Outputs, Planes]>;
    let [first, second] = turn;
    let mut turned = alloc::<DmTensor<bf16, Chips, C, S, m![{ L }, TurnHalves, Outputs, Planes]>>();
    contramap::<
        Half<C, S, L>,
        { Transport::Direct(Tu::Main) },
        Packets<m![{ L }, Outputs, Planes / 16], m![Planes % 16]>,
        _,
    >(
        device,
        (
            kept,
            view::tile::<m![TurnHalves], 1, m![{ L }, TurnHalves = 1 #{!} 2, Outputs, Planes], _>(
                turned.view_mut(),
                0,
            ),
        ),
    );
    zip_with(
        device,
        ZipWith::<Half<C, S, L>, Unzip<TurnTerms, m![{ L }, Outputs], m![Planes / 16], 16>>::eights(
            |x| x.fp(|x| x.mul(first, ()).mul1((), second).zip_add()),
        ),
        (
            terms,
            view::tile::<m![TurnHalves], 1, m![{ L }, TurnHalves = 1 #{!} 2, Outputs, Planes], _>(
                turned.view_mut(),
                1,
            ),
        ),
    );
    view::relabel(turned)
}

/// Rounds the coordinates of nibble `at` to E2M1 codes, a negative one offset by `SIGN`.
fn round_keys_e2m1<const SIGN: i32>(
    device: &mut Device,
    keys: &KeyDm<f32, m![NibblePair, KeyBytes]>,
    codes: &mut KeyDm<i8, m![NibblePair, KeyBytes]>,
    at: usize,
) {
    /// Magnitudes below one: rounded to zero, to a half, or up to one.
    const HALF: Guard = Guard::set_clear(2, 1);
    const ONE: Guard = Guard::set_clear(3, 2);
    const BELOW_ONE: Guard = Guard::set(3);
    const FROM_ONE: Guard = Guard::clear(3);
    const NEGATIVE: Guard = Guard::set_clear(0, 1);
    /// The stored bits of the lower mantissa that a code drops.
    const DROPPED: i32 = 22;
    map(
        device,
        Map::<KeyDm<i8, m![KeyBytes]>, Packets<m![KeyBytes / 8], m![KeyBytes % 8]>>::tagged(
            [
                Cmp::Less(0.0f32),
                Cmp::LessUnsigned(0.25f32),
                Cmp::LessUnsigned(0.75f32),
                Cmp::LessUnsigned(1.0f32),
            ],
            |x| {
                x.bits()
                    .and(tag::two_imm((BELOW_ONE, 0), (FROM_ONE, i32::MAX)))
                    .add(
                        tag::imm(HALF, 1 << DROPPED)
                            .imm(ONE.into(), 2 << DROPPED)
                            .imm(FROM_ONE.into(), (1 << (DROPPED - 1)) - (252 << DROPPED)),
                    )
                    .shr1(DROPPED)
                    .plus(tag::imm(NEGATIVE, SIGN))
            },
        ),
        (
            view::tile::<m![NibblePair], 1, m![NibblePair = 1 # 2, KeyBytes], _>(keys.view(), at),
            view::tile::<m![NibblePair], 1, m![NibblePair = 1 #{!} 2, KeyBytes], _>(
                codes.view_mut(),
                at,
            ),
        ),
    );
}

/// Publishes the index keys of the entries that the launch closes.
fn close_keys<P: Phase<{ FLASH }>>(
    device: &mut Device,
    weights: &FineWeights,
    fine: usize,
    hadamard: &HbmTensor<bf16, Chips, m![Seq, Idx]>,
    closes: &FineCloses<{ FLASH }, P>,
    terms: impl Fn(&mut Device, usize) -> (TermTile<KeySlice>, TermTile<KeySlice>),
    keys: &mut HbmTensor<i8, Chips, m![FineDepth, { Symbol<PairKeys<{ FLASH }, P>> }, Idx / 2]>,
) {
    type Table<P> = m![FineDepth = 1 #{!} FineDepth, { Symbol<PairKeys<{ FLASH }, P>> }, KeyBytes];
    type EachFeature = Packets<m![Idx / 8], m![Idx % 8]>;
    let live = closes.live.extent::<OwnRows<P>>();
    if live == 0 {
        return;
    }
    let mix = spread_mix::<WaveCluster, KeySlice, _>(device, hadamard);
    let mix = hold_mix(device, &mix);
    let gain = contramap::<KeyDm<bf16, m![Idx]>, { Transport::Tdma }, (), _>(
        device,
        &layer_of(&weights.key.norm, fine),
    );
    let gain = contramap::<
        VrfTensor<f32, Chips, WaveCluster, KeySlice, m![Idx]>,
        { Transport::Direct(Tu::Sub) },
        EachFeature,
        _,
    >(device, gain.view());
    for at in 0..live.div_ceil(WaveRows::SIZE) {
        let terms = terms(device, at);
        let rows = pool_terms(device, &terms);
        let rows: KeyDm<bf16, m![Idx]> = view::relabel(rows);
        let mean = reduce(
            device,
            Reduce::<{ ReduceOp::Sum }, KeyDm<f32, m![1 # 8]>, Along<Idx, EachFeature, m![1]>>::on(
                |x| x.fours().square().mul1(const { 1.0 / Idx::SIZE as f32 }),
                |sum| sum.pad(),
            ),
            rows.view(),
        );
        let inverse = map(
            device,
            Map::<
                VrfTensor<f32, Chips, WaveCluster, KeySlice, m![1 # 8]>,
                Packets<m![1], m![1 # 8]>,
                { Tu::Sub },
            >::on(|x| x.first().add(RMS_EPSILON).rsqrt().pad()),
            mean.view(),
        );
        let rows = map(
            device,
            Map::<KeyDm<bf16, m![Idx]>, EachFeature>::on(|x| x.fp(|x| x.mul(&inverse).mul1(&gain))),
            rows.view(),
        );
        let turn = |device: &mut Device,
                    table: &HbmTensor<f32, Chips, m![{ OwnRows<P> }, Idx / 2]>|
         -> KeyTurn {
            // SAFETY: a row is the coefficients of either output in turn.
            let table: HbmTensor<f32, Chips, m![{ OwnRows<P> }, Outputs, Planes]> = unsafe {
                view::relabel::<HbmTensorView<_, Chips, m![{ OwnRows<P> }, Outputs, Planes]>, _>(
                    table.view(),
                )
                .alias()
            };
            let part = contramap::<KeyDm<f32, m![1, Outputs, Planes]>, { Transport::Tdma }, (), _>(
                device,
                wave(&table, at),
            );
            contramap::<
                KeyTurn,
                { Transport::Direct(Tu::Sub) },
                Packets<m![1, Outputs, Planes / 8], m![Planes % 8]>,
                _,
            >(device, part.view())
        };
        let cos = turn(device, &closes.key_turn.cos);
        let sin = turn(device, &closes.key_turn.sin);
        let codes = FineCloses::<{ FLASH }, P>::encode_keys(device, &rows, [&cos, &sin], &mix);
        let table = view::relabel::<HbmTensorViewMut<_, Chips, Table<P>>, _>(view::tile::<
            m![FineDepth],
            1,
            m![
                FineDepth = 1 #{!} FineDepth,
                { Symbol<PairKeys<{ FLASH }, P>> },
                Idx / 2
            ],
            _,
        >(
            keys.view_mut(),
            fine,
        ));
        flat_map::<
            HbmTensor<i8, Chips, Table<P>>,
            Keyed<
                m![FineDepth = 1 #{!} FineDepth, { Symbol<PairKeys<{ FLASH }, P>> }],
                m![KeyBytes],
            >,
            _,
        >(
            device,
            (
                table,
                &wave_of::<Rows<{ FLASH }, P>, _, m![1]>(&closes.key_write, at),
                codes.view(),
            ),
        );
    }
}

/// Projects the gates and values of every row's parts of the fine entries and of their keys, all four
/// from one load of the row.
fn project_fine<P: Phase<{ FLASH }>>(
    device: &mut Device,
    weights: &FineWeights,
    fine: usize,
    state: &mut State<{ FLASH }, P>,
    waves: usize,
) {
    let (act, pooling) = (&state.attn_act_bf16, &mut state.pooling);
    let entries = [&weights.entry.wgate, &weights.entry.wkv]
        .map(|weight| load_panel(device, &layer_of(weight, fine)));
    let keys = [&weights.key.wgate, &weights.key.wkv]
        .map(|weight| load_panel(device, &layer_of(weight, fine)));
    load_ahead(
        device,
        waves,
        |device, at| {
            contramap::<PanelAct<Entries>, { Transport::Tdma }, (), _>(device, wave(act, at))
        },
        |device, rows, at| {
            macro_rules! project {
                ($width:ty, $rows:expr, $weights:expr, $into:expr) => {
                    let rows = hold_panel::<$width>(device, $rows);
                    let [gate, value] = &$weights;
                    let gates = run_panel(device, gate, &rows, 1.0);
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (gates.view(), wave_mut(&mut $into.gates, at)),
                    );
                    let values = run_panel(device, value, &rows, 1.0);
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (values.view(), wave_mut(&mut $into.values, at)),
                    );
                };
            }
            {
                project!(Entries, rows.view(), entries, pooling.entry);
            }
            let rows = view::relabel::<
                DmTensorView<_, Chips, WaveCluster, PanelLand<Keys>, PanelRows>,
                _,
            >(rows.view());
            project!(Keys, rows, keys, pooling.key);
        },
        |_| (),
    );
}

/// A projection of the fine pool, a row's features for either entry apart.
fn halves_of<R: AxisName, W: AxisName, Half: AxisName>(
    table: &HbmTensor<f32, Chips, m![R, W]>,
) -> HbmTensor<f32, Chips, m![R, Halves, Half]> {
    const { assert!(W::SIZE == 2 * Half::SIZE) };
    // SAFETY: a row's halves follow one another, and nothing writes them while they are read.
    unsafe {
        view::relabel::<HbmTensorView<_, Chips, m![R, Halves, Half]>, _>(table.view()).alias()
    }
}

/// Weighs the heads of every row of `part` for the index, then projects its queries, turns them and
/// spreads them over the Hadamard matrix.
// APPROX: queries are FP8, where the reference rounds them to FP4 at a scale for 32 features.
fn form_queries<P: Phase<{ FLASH }>>(
    device: &mut Device,
    weights: &Forming,
    launch: &mut Launch<'_, { FLASH }, P>,
    part: Part,
) {
    type RowDm<D, E> = DmTensor<D, Chips, FormCluster, FormRow, E>;
    type Turn = VrfTensor<f32, Chips, FormCluster, FormRow, m![WaveRows % 8, Outputs, Planes]>;
    let state = &mut *launch.state;
    project_panels(
        device,
        &weights.heads,
        &state.attn_act_bf16,
        (part.past::<P, 128>(), part.waves()),
        const { INDEX_WEIGHT_SCALE / ACT_SCALE },
        &mut state.pooling.index_weight,
    );
    let (rope, rows) = (&launch.rope.index, &state.q_lora_fp8);
    let into = &mut state.pooling.index_query_fp8;
    let (codes, scales) = (&weights.codes, &weights.scales);
    let mix = hold_mix(device, &weights.mix);
    let first = part.past::<P, 128>();
    let end = first + part.waves();
    let load = |device: &mut Device, at: usize| {
        contramap::<
            DmTensor<
                f8e4m3,
                Chips,
                FormCluster,
                m![IdxOut % 4096 / 128, { PairedSlice<Low> }],
                PairedRows<Low>,
            >,
            { Transport::Tdma },
            (),
            _,
        >(device, wave(rows, at))
    };
    let mut act = load(device, first);
    for at in 0..part.waves() {
        let at = first + at;
        let x = contramap::<
            TrfTensor<
                f8e4m3,
                Chips,
                FormCluster,
                FormSlice,
                m![WaveRows % 8],
                m![Low % 128 / 64, WaveRows / 8, Low % 64],
            >,
            { Transport::Switch(Tu::Sub) },
            Unpaired<Low>,
            _,
        >(device, (act.view(), SWAP_PAIR));
        let heads = contract(
            device,
            Contract::<
                RowDm<bf16, m![WaveRows / 64, WaveRows % 8, IdxOut % 128]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![IdxOut % 128, Low % 128 / 32], m![Low % 32]>,
                    Packets<m![IdxOut % 128, Low % 128 / 64, WaveRows / 8], m![Low % 64]>,
                    Packets<m![IdxOut % 128, WaveRows / 8], m![1]>,
                    Packets<
                        m![IdxOut % 128, WaveRows / 8],
                        m![WaveRows % 8],
                        Turned<m![IdxOut % 128 / 4, WaveRows / 64, WaveRows % 8], m![IdxOut % 4]>,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain()
                    .fp(|x| x.mul(scales).mul1(const { 1.0 / ACT_SCALE }))
                    .reduce_slices::<{ ReduceOp::Sum }, _, m![IdxOut % 128, WaveRows / 64]>()
            }),
            (codes.view(), &x, ()),
        );
        let heads: RowDm<bf16, m![WaveRows / 64, WaveRows % 8, Idx]> = view::relabel(heads);
        let turn = |device: &mut Device,
                    table: &HbmTensor<f32, Chips, m![{ OwnRows<P> }, Idx / 2]>| {
            // SAFETY: a row is the coefficients of either output in turn.
            let table: HbmTensor<f32, Chips, m![{ OwnRows<P> }, Outputs, Planes]> = unsafe {
                view::relabel::<HbmTensorView<_, Chips, m![{ OwnRows<P> }, Outputs, Planes]>, _>(
                    table.view(),
                )
                .alias()
            };
            contramap::<
                RowDm<f32, m![WaveRows / 64, WaveRows % 8, Outputs, Planes]>,
                { Transport::Tdma },
                (),
                _,
            >(device, wave(&table, at))
        };
        let (cos, sin) = (turn(device, &rope.cos), turn(device, &rope.sin));
        // The registers hold this wave, so the next one lands in its place while it computes.
        if at + 1 < end {
            act = load(device, at + 1);
        }
        let mut out = alloc::<RowDm<f8e4m3, m![WaveRows / 64, WaveRows % 8, Seq % 2, Seq / 2]>>();
        #[unroll]
        for half in 0..2 {
            let hold = |device: &mut Device,
                        part: &RowDm<f32, m![WaveRows / 64, WaveRows % 8, Outputs, Planes]>|
             -> Turn {
                contramap::<
                    Turn,
                    { Transport::Direct(Tu::Sub) },
                    Packets<m![WaveRows % 8, Outputs, Planes / 8], m![Planes % 8]>,
                    _,
                >(
                    device,
                    view::tile::<
                        m![WaveRows / 64],
                        1,
                        m![
                            WaveRows / 64 = 1 # 2,
                            WaveRows % 8,
                            Outputs,
                            Planes
                        ],
                        _,
                    >(part.view(), half),
                )
            };
            let (cos, sin) = (hold(device, &cos), hold(device, &sin));
            macro_rules! half_of {
                ($outer:ident, $at:literal) => {
                    // SAFETY: a vector is two halves of two terms of 32 planes.
                    view::tile::<m![TurnHalves], 1, m![
                        WaveRows / 64 = 1 # 2,
                        WaveRows % 8,
                        TurnHalves = 1 # 2,
                        $outer,
                        Planes
                    ], _>(view::tile::<m![WaveRows / 64], 1, m![
                        WaveRows / 64 = 1 # 2,
                        WaveRows % 8,
                        TurnHalves,
                        $outer,
                        Planes
                    ], _>(view::relabel::<DmTensorView<_, Chips, FormCluster, FormRow, m![
                            WaveRows / 64,
                            WaveRows % 8,
                            TurnHalves,
                            $outer,
                            Planes
                        ]>, _>(heads.view()), half), $at)
                };
            }
            let turned = turn_index::<_, _, m![WaveRows % 8], _, _>(
                device,
                half_of!(Outputs, 0),
                half_of!(TurnTerms, 1),
                [&cos, &sin],
            );
            contract(
                device,
                Contract::<
                    RowDm<f8e4m3, m![WaveRows % 8, Seq % 2, Seq / 2]>,
                    { Transport::Direct(Tu::Main) },
                    MixOrder<m![WaveRows % 8]>,
                >::then(LaneMode::Interleaved, |x| {
                    x.plain()
                        .fp(|x| x.mul(ACT_SCALE))
                        .max(-FP8_MAX)
                        .min(FP8_MAX)
                }),
                (
                    turned.view(),
                    &mix,
                    view::tile::<
                        m![WaveRows / 64],
                        1,
                        m![
                            WaveRows / 64 = 1 #{!} 2,
                            WaveRows % 8,
                            Seq % 2,
                            Seq / 2
                        ],
                        _,
                    >(out.view_mut(), half),
                ),
            );
        }
        let (out, into) = (
            view::relabel::<
                DmTensor<
                    _,
                    Chips,
                    FormCluster,
                    FormRow,
                    m![WaveRows / 64, WaveRows % 8, IdxOut % 128],
                >,
                _,
            >(out),
            view::tile::<
                m![{ OwnRows<P> } / 128],
                1,
                m![
                    { OwnRows<P> } / 128 = 1 #{!} ({ OwnRows<P> } / 128),
                    WaveRows,
                    IdxOut
                ],
                _,
            >(
                view::relabel::<
                    HbmTensorViewMut<_, Chips, m![{ OwnRows<P> } / 128, WaveRows, IdxOut]>,
                    _,
                >(into.view_mut()),
                at,
            ),
        );
        let out = contramap::<
            DmTensor<
                f8e4m3,
                Chips,
                FormCluster,
                m![IdxOut % 4096 / 256, WaveRows / 64, WaveRows % 64 / 8],
                m![WaveRows % 8, IdxOut % 256],
            >,
            { Transport::Switch(Tu::Sub) },
            (),
            _,
        >(device, &out);
        contramap::<_, { Transport::Tdma }, (), _>(device, (out.view(), into));
    }
}

fn hold_top<E: M>(
    device: &mut Device,
    words: DmTensorView<'_, i32, Chips, WaveCluster, PickSlice, E>,
) -> PickRegister<m![Top]> {
    contramap::<PickRegister<m![Top]>, { Transport::Direct(Tu::Sub) }, EachTop, _>(device, words)
}

/// The rivals of every block as one axis.
fn rivals<const N: usize>(
    table: &RivalDm<N>,
) -> DmTensorView<'_, i32, Chips, WaveCluster, PickSlice, Symbol<RivalEntries<N>>> {
    view::relabel(table.view())
}

/// The bytes before each row that `ids` number, of rows of `bytes`.
fn row_offsets<R: AxisName>(device: &mut Device, ids: &Ids<R>, bytes: i32) -> Ids<R> {
    type Words<R> = DmTensor<i32, Chips, m![1 # 2], m![R / 64 # 256], m![R % 64]>;
    let ids = contramap::<Words<R>, { Transport::Tdma }, (), _>(device, ids);
    let offsets = words!(device, Words<R>, ids, |x| x.mul(bytes));
    contramap::<Ids<R>, { Transport::Tdma }, (), _>(device, &offsets)
}

/// Runs the experts that `route` picks in `layer` for the rows of every chip, which `crossing`
/// swaps, and gives what they made on its way back. `settle` is work of the attention before, which
/// nothing waits for.
///
/// What a chip computes alone fills the time that rows and sums travel: the routes and the shared
/// experts under the swap of the rows, the plan of the groups while a switch shares them.
#[allow(clippy::too_many_arguments)]
fn run_experts<P: Phased>(
    device: &mut Device,
    model: &Model<P>,
    launch: &mut Launch<'_, { FLASH }, P>,
    (layer, gate): (usize, PanelWeight<Experts>),
    crossing: Swapped<f8e4m3, OwnRows<P>, Symbol<Hid>>,
    rows: usize,
    route: impl Fn(&mut Device, &RouteDm<f32, m![Experts]>, usize) -> (RoutePicks<i32>, RoutePicks<f32>),
    settle: impl FnOnce(&mut Device, &mut Launch<'_, { FLASH }, P>),
) -> Sums<P> {
    let waves = rows.div_ceil(WaveRows::SIZE);
    let shared = &model.layers.every.shared_experts;
    project_panels(
        device,
        &gate,
        &launch.state.act_bf16,
        (0, waves),
        1.0,
        &mut launch.state.gate_logits,
    );
    drop(gate);
    let (keys, weights) = model.dispatch.swap_routes(device, launch, rows, route);
    shared.open_shared(
        device,
        layer,
        &launch.exchange.local_x8,
        waves,
        &mut launch.state.shared_mid_fp8,
    );
    share_rows(device, &keys, P::ROWS, &mut launch.state.routes.global_keys);
    share_rows(device, &weights, rows, &mut launch.exchange.weights);
    share_rows(device, &crossing, rows, &mut launch.exchange.global_x8);
    DispatchTables::<{ FLASH }, P, Dram>::mask_weights(
        device,
        &launch.state.routes.global_keys,
        &model.dispatch.expert_shift,
        &mut launch.exchange.weights,
    );
    let places = model.dispatch.plan_groups(
        device,
        &mut launch.state.routes,
        &mut launch.state.groups[0],
    );
    P::run_groups(device, model, launch, layer, rows, &places);
    shared.close_shared(
        device,
        layer,
        &launch.state.shared_mid_fp8,
        waves,
        &mut launch.state.shared_out_bf16,
    );
    let sums = Sums::<P>::return_sums(device, &launch.exchange.received, rows);
    settle(device, launch);
    sums
}

/// Mixes what the experts made of the rows of `part` into the streams, and forms the input of the
/// next attention.
fn enter_layer<P: Phase<{ FLASH }>>(
    device: &mut Device,
    state: &mut State<{ FLASH }, P>,
    site: &SiteWeights,
    sums: &Sums<P>,
    part: Part,
) {
    let (old, into) = (&state.streams_mid, &mut state.streams);
    let (shared, spread_by) = (&state.shared_out_bf16, &state.ffn_mix);
    let sums = sums.part(part);
    run_site(
        device,
        site,
        part,
        |device, at| {
            let terms = load_mix(device, old, spread_by, part.past::<P, 128>() + at);
            (
                terms,
                Sums::<P>::load_sums(device, &sums, shared, (part, at)),
            )
        },
        |device, (terms, parts), held, at| {
            let out = Sums::<P>::add_sums(device, parts);
            mix_wave(device, terms, &out, held, at, into);
        },
        &mut state.attn_mix,
        (&mut state.attn_act_bf16, &mut state.act_fp8),
    );
}

/// Caches the rows of `part` in `layer`, turned by `turn`, and projects their queries.
fn open_attention<P: Phase<{ FLASH }>>(
    device: &mut Device,
    attn: &Attention<{ FLASH }, { Quantization::FP8_BLOCK }, (Every, Dram)>,
    weights: &Opening,
    launch: &mut Launch<'_, { FLASH }, P>,
    layer: usize,
    turn: &Rotation<Rows<{ FLASH }, P>, Dim>,
    part: Part,
) {
    let state = &mut *launch.state;
    project_low(
        device,
        &weights.wq_a,
        &state.act_fp8,
        part,
        &mut state.q_lora_bf16,
    );
    project_low(
        device,
        &weights.wkv,
        &state.act_fp8,
        part,
        &mut state.kv_bf16,
    );
    part.norm_low(
        device,
        &layer_of(&attn.q_norm, layer),
        &state.q_lora_bf16,
        &mut state.q_lora_fp8,
    );
    Pool::append_rows(
        device,
        &layer_of(&attn.kv_norm, layer),
        turn,
        &state.kv_bf16,
        &launch.plan.window_write,
        part,
        (launch.pool, layer),
    );
    weights.wq_b.project_queries(
        device,
        turn,
        &state.q_lora_fp8,
        part,
        &mut state.queries_fp8,
    );
}

/// Attends the cached rows and mixes the output into `streams_mid`, from which it forms the
/// experts' input, a part of the rows at once. A part starts to swap while the next one attends.
/// `pool` publishes the entries of the pools, and `choose` picks those that a part attends.
/// Returns the weight that routes the layer's rows, and the rows on their way.
#[allow(clippy::too_many_arguments)]
fn close_attention<P: Phase<{ FLASH }>, B: AxisName>(
    device: &mut Device,
    model: &Model<P>,
    launch: &mut Launch<'_, { FLASH }, P>,
    (layer, fine): (usize, usize),
    rows: usize,
    back: &Rotation<Rows<{ FLASH }, P>, Dim>,
    pool: impl FnOnce(&mut Device, &mut Launch<'_, { FLASH }, P>),
    choose: impl Fn(&mut Device, &mut Launch<'_, { FLASH }, P>, Part),
) -> (
    PanelWeight<Experts>,
    Swapped<f8e4m3, OwnRows<P>, Symbol<Hid>>,
) {
    pool(device, launch);
    let every = &model.layers.every;
    let attn = &every.attn;
    let attending = Attending::load(device, attn, (layer, fine), launch.pool, launch.plan);
    let mut gate = alloc::<PanelWeight<Experts>>();
    let mut crossing = alloc::<Swapped<f8e4m3, OwnRows<P>, Symbol<Hid>>>();
    each_part::<P>(device, rows, |device, part| {
        choose(device, launch, part);
        let state = &mut *launch.state;
        let mut wo_a = (alloc::<GroupCodes>(), alloc::<GroupScales>());
        attending.attend_layer::<B>(
            device,
            back,
            (&state.queries_fp8, &state.pooling.chosen),
            part,
            &mut state.attended_fp8,
            |device| {
                load_dense(
                    device,
                    (&attn.wo_a.codes, &attn.wo_a.scales),
                    layer,
                    &mut wo_a,
                )
            },
        );
        let mut wo_b = (alloc::<OutCodes>(), alloc::<OutScales>());
        part.project_grouped(
            device,
            &wo_a,
            &state.attended_fp8,
            &mut state.o_lora_fp8,
            |device| {
                load_dense(
                    device,
                    (&attn.wo_b.codes, &attn.wo_b.scales),
                    layer,
                    &mut wo_b,
                )
            },
        );
        drop(wo_a);
        let mut site = SiteWeights::new();
        part.project_out_b(
            device,
            &wo_b,
            &state.o_lora_fp8,
            &mut state.attn_out_bf16,
            |device| {
                contramap::<PanelWeight<Experts>, { Transport::Tdma }, (), _>(
                    device,
                    (layer_of(&every.gate, layer).view(), gate.view_mut()),
                );
                site.load(device, &every.ffn_site, layer);
            },
        );
        drop(wo_b);
        let (old, into) = (&state.streams, &mut state.streams_mid);
        let (out, spread_by) = (&state.attn_out_bf16, &state.attn_mix);
        run_site(
            device,
            &site,
            part,
            |device, at| {
                let at = part.past::<P, 128>() + at;
                let terms = load_mix(device, old, spread_by, at);
                let out = contramap::<FeatureTile<bf16>, { Transport::Tdma }, (), _>(
                    device,
                    wave(out, at),
                );
                (terms, out)
            },
            |device, (terms, out), held, at| mix_wave(device, terms, out, held, at, into),
            &mut state.ffn_mix,
            (&mut state.act_bf16, &mut launch.exchange.local_x8),
        );
        part.swap_part::<_, PartRows<P>, Symbol<Hid>, _>(
            device,
            &part_of(&launch.exchange.local_x8, part),
            &mut crossing,
        );
    });
    (gate, crossing)
}

/// Projects the FP8 activations of `part` into a bottleneck of `O`.
fn project_low<P: Phase<{ FLASH }>, O: AxisName>(
    device: &mut Device,
    weight: &Projection<Hid, O>,
    rows: &Table<f8e4m3, Rows<{ FLASH }, P>, Hid>,
    part: Part,
    into: &mut Table<bf16, Rows<{ FLASH }, P>, O>,
) {
    let first = part.past::<P, 256>();
    load_ahead(
        device,
        part.waves().div_ceil(2),
        |device, at| load_pair::<Hid, O, _>(device, rows, first + at),
        |device, rows, at| {
            let rows = hold_pair(device, rows);
            let y = weight.run::<bf16>(device, &rows, const { 1.0 / ACT_SCALE });
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (y.view(), wave_pair_mut(into, first + at)),
            );
        },
        |_| (),
    );
}

/// Attends the window and the entries that the index chooses out of the pool `fine`.
fn attend_fine<P: Phased>(
    device: &mut Device,
    model: &Model<P>,
    launch: &mut Launch<'_, { FLASH }, P>,
    (layer, fine): (usize, usize),
    rows: usize,
) -> (
    PanelWeight<Experts>,
    Swapped<f8e4m3, OwnRows<P>, Symbol<Hid>>,
) {
    let waves = rows.div_ceil(WaveRows::SIZE);
    close_attention::<P, FineBlocks>(
        device,
        model,
        launch,
        (layer, fine),
        rows,
        &launch.rope.pooled_back,
        |device, launch| P::pool_fine(device, model, launch, fine, waves),
        |device, launch, part| launch.choose_entries(device, model, fine, part),
    )
}

/// Embeds the rows and runs the layers that look their experts up: two that attend the window
/// alone, then the first with a fine pool.
fn run_hash<P: Phased>(
    device: &mut Device,
    model: &Model<P>,
    launch: &mut Launch<'_, { FLASH }, P>,
    tokens: &Ids<Rows<{ FLASH }, P>>,
) {
    const { assert!(FLASH.hash_layers == Config::WINDOW_LAYERS + 1) };
    let rows = launch.plan.counts.rows.extent::<OwnRows<P>>();
    if rows == 0 {
        return;
    }
    Model::<P>::embed(
        device,
        &model.embed,
        tokens,
        rows,
        &mut launch.state.streams,
    );
    let every = &model.layers.every;
    let state = &mut *launch.state;
    let streams = &state.streams;
    let mut site = SiteWeights::new();
    site.load(device, &every.attn_site, 0);
    each_part::<P>(device, rows, |device, part| {
        run_site(
            device,
            &site,
            part,
            |_, _| (),
            |device, (), held, (slot, at)| {
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        wave(streams, at),
                        view::tile::<
                            m![RowWaves],
                            1,
                            m![
                                RowWaves = 1 #{!} 4,
                                WaveRows % 8,
                                Str,
                                Hid % 128
                            ],
                            _,
                        >(held.view_mut(), slot),
                    ),
                );
            },
            &mut state.attn_mix,
            (&mut state.attn_act_bf16, &mut state.act_fp8),
        );
    });
    let offsets = row_offsets(
        device,
        tokens,
        const { (Picks::SIZE * Lane::SIZE * size_of::<i32>()) as i32 },
    );
    let route = |layer: usize| {
        let table = layer_of(&model.layers.hash, layer);
        let (experts, offsets) = (&model.dispatch.experts, &offsets);
        move |device: &mut Device, logits: &RouteDm<f32, m![Experts]>, at: usize| {
            Routes::<{ FLASH }, P>::route_tokens(device, &table, experts, offsets, logits, at)
        }
    };
    let open = |device: &mut Device,
                launch: &mut Launch<'_, { FLASH }, P>,
                layer: usize,
                turn: &Rotation<Rows<{ FLASH }, P>, Dim>| {
        let weights = Opening::load(device, &every.attn, layer);
        each_part::<P>(device, rows, |device, part| {
            open_attention(device, &every.attn, &weights, launch, layer, turn, part);
        });
    };
    let enter = |device: &mut Device,
                 launch: &mut Launch<'_, { FLASH }, P>,
                 layer: usize,
                 sums: &Sums<P>| {
        let mut site = SiteWeights::new();
        site.load(device, &every.attn_site, layer);
        each_part::<P>(device, rows, |device, part| {
            enter_layer(device, launch.state, &site, sums, part);
        });
    };
    for layer in 0..Config::WINDOW_LAYERS {
        open(device, launch, layer, &launch.rope.window);
        let (gate, crossing) = close_attention::<P, SingleBlock>(
            device,
            model,
            launch,
            (layer, 0),
            rows,
            &launch.rope.window_back,
            |_, _| (),
            |_, _, _| (),
        );
        let sums = run_experts(
            device,
            model,
            launch,
            (layer, gate),
            crossing,
            rows,
            route(layer),
            |_, _| (),
        );
        enter(device, launch, layer + 1, &sums);
    }
    let layer = Config::WINDOW_LAYERS;
    open(device, launch, layer, &launch.rope.pooled);
    let forming = Forming::load(device, model, 0);
    each_part::<P>(device, rows, |device, part| {
        form_queries(device, &forming, launch, part);
    });
    drop(forming);
    let (gate, crossing) = attend_fine(device, model, launch, (layer, 0), rows);
    let sums = run_experts(
        device,
        model,
        launch,
        (layer, gate),
        crossing,
        rows,
        route(layer),
        |device, launch| P::keep_fine(device, model, launch, 0),
    );
    enter(device, launch, layer + 1, &sums);
}

/// Mixes in the `sums` of `layer` and opens the next one, with what `form` does beside its queries.
///
/// The weights land while the sums travel, and the first part runs while those of the second still
/// do. The last layer has a site too, which nothing reads.
#[allow(clippy::too_many_arguments)]
fn advance<P: Phased, W>(
    device: &mut Device,
    model: &Model<P>,
    launch: &mut Launch<'_, { FLASH }, P>,
    layer: usize,
    rows: usize,
    sums: Sums<P>,
    load: impl FnOnce(&mut Device) -> W,
    form: impl Fn(&mut Device, &mut Launch<'_, { FLASH }, P>, &W, Part),
) {
    let every = &model.layers.every;
    let next = (layer + 1).min(const { FLASH.layers - 1 });
    let mut site = SiteWeights::new();
    site.load(device, &every.attn_site, next);
    let weights = Opening::load(device, &every.attn, next);
    let forming = load(device);
    each_part::<P>(device, rows, |device, part| {
        enter_layer(device, launch.state, &site, &sums, part);
        if layer + 1 < FLASH.layers {
            let turn = &launch.rope.pooled;
            open_attention(device, &every.attn, &weights, launch, next, turn, part);
            form(device, launch, &forming, part);
        }
    });
}

/// Runs the layers that score their experts, in pairs: one with a coarse pool, then one with a
/// fine pool.
fn run_routed<P: Phased>(
    device: &mut Device,
    model: &Model<P>,
    launch: &mut Launch<'_, { FLASH }, P>,
) {
    const { assert!(FLASH.routed_layers() == 2 * FLASH.coarse_layers()) };
    let rows = launch.plan.counts.rows.extent::<OwnRows<P>>();
    if rows == 0 {
        return;
    }
    let route = |routed: usize| {
        let (bias, reversed) = (
            layer_of(&model.layers.bias, routed),
            &model.dispatch.reversed,
        );
        move |device: &mut Device, logits: &RouteDm<f32, m![Experts]>, _: usize| {
            let bias =
                contramap::<RouteDm<f32, m![Experts]>, { Transport::Tdma }, (), _>(device, &bias);
            let bias = hold_experts(device, &bias);
            let reversed = contramap::<RouteDm<i32, m![Experts]>, { Transport::Tdma }, (), _>(
                device, reversed,
            );
            Routes::<{ FLASH }, P>::route_by_score(device, logits, &bias, &reversed)
        }
    };
    let every = &model.layers.every;
    let turn = &launch.rope.pooled;
    let weights = Opening::load(device, &every.attn, FLASH.hash_layers);
    each_part::<P>(device, rows, |device, part| {
        open_attention(
            device,
            &every.attn,
            &weights,
            launch,
            FLASH.hash_layers,
            turn,
            part,
        );
    });
    drop(weights);
    for coarse in 0..FLASH.coarse_layers() {
        let layer = FLASH.hash_layers + 2 * coarse;
        let (gate, crossing) = close_attention::<P, NearBlocks>(
            device,
            model,
            launch,
            (layer, 0),
            rows,
            &launch.rope.pooled_back,
            |device, launch| {
                let waves = rows.div_ceil(WaveRows::SIZE);
                launch.pool_coarse(device, model, (layer, coarse), waves);
            },
            |_, _, _| (),
        );
        let sums = run_experts(
            device,
            model,
            launch,
            (layer, gate),
            crossing,
            rows,
            route(2 * coarse),
            |device, launch| launch.join_open(device, model, (layer, coarse)),
        );
        advance(
            device,
            model,
            launch,
            layer,
            rows,
            sums,
            |device| Forming::load(device, model, coarse + 1),
            |device, launch, forming, part| form_queries(device, forming, launch, part),
        );
        let (gate, crossing) = attend_fine(device, model, launch, (layer + 1, coarse + 1), rows);
        let sums = run_experts(
            device,
            model,
            launch,
            (layer + 1, gate),
            crossing,
            rows,
            route(2 * coarse + 1),
            |device, launch| P::keep_fine(device, model, launch, coarse + 1),
        );
        advance(
            device,
            model,
            launch,
            layer + 1,
            rows,
            sums,
            |_| (),
            |_, _, (), _| (),
        );
    }
}
