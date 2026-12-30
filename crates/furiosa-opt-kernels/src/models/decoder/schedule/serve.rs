//! Generic launch driver for decoders whose layer stack runs under [`Scheduled`](crate::Scheduled): embedded rows,
//! the layers, the final norm and the greedy head.

use crate::Module;
use crate::functional::attention::full::paged;
use crate::functional::attention::geometry;
use crate::functional::embedding::Embedding;
use crate::functional::normalization::{Blocked, Offset, Part, RmsNorm, norm_parts};
use crate::functional::rotary::group::{InputHalf, OutputHalf};
use crate::functional::rotary::{SplitHalf, group};
use crate::functional::{embedding, rotary};
use crate::models::decoder;
use crate::models::decoder::schedule::launch::Slots;
use crate::models::decoder::{Capacity, Config, Head, KvHeads, Reach, Sequences};
use crate::modules::attention::key_value;
use crate::modules::language;
use crate::modules::language::{Backbone, Normalized, Selected};
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use crate::tensor::memory::{Dram, Memory};
use crate::tensor::{Chip, Parameter};
use furiosa_opt_std::prelude::*;

/// A decoder's dimensions as a type, for a schedule's trait to name.
pub trait Axes: 'static {
    type Hidden: AxisName;
    type Intermediate: AxisName;
    type Vocabulary: AxisName;
    type Groups: AxisName;
    type QueryWidth: AxisName;
    type Windows: AxisName;
    type Waves: AxisName;
    type Slots: AxisName;
    type Rotations: AxisName;
}

/// The axes of dimensions `C`.
pub struct Of<const C: Config>;

impl<const C: Config> Axes for Of<C> {
    type Hidden = decoder::Hidden<C>;
    type Intermediate = decoder::Intermediate<C>;
    type Vocabulary = decoder::Vocabulary<C>;
    type Groups = decoder::Groups<C>;
    type QueryWidth = decoder::QueryWidth<C>;
    type Windows = decoder::Windows<C>;
    type Waves = decoder::Waves<C>;
    type Slots = Slots<C>;
    type Rotations = decoder::Rotations<C>;
}

type Hidden<S> = <S as Axes>::Hidden;
type Vocabulary<S> = <S as Axes>::Vocabulary;
type Groups<S> = <S as Axes>::Groups;
type Windows<S> = <S as Axes>::Windows;
type Waves<S> = <S as Axes>::Waves;

/// A launch's input, as [`decoder::Input`] names it by its dimensions.
pub(crate) type Input<'a, S> = language::Input<
    Capacity,
    decoder::Ids,
    &'a key_value::Operands<
        Capacity,
        Reach,
        Sequences,
        <S as Axes>::Slots,
        KvHeads,
        Groups<S>,
        Head,
        Waves<S>,
        Windows<S>,
    >,
>;

/// A launch's body's state, as [`decoder::Body`] names it by its dimensions.
pub(crate) type BodyState<'s, S, L> =
    &'s mut ((HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity>>, L), ());

/// The rotation of a launch's rows, as its base model holds it.
type Position<S> = SplitHalf<Head, group::TableIn<<S as Axes>::Rotations, rotary::Row<Head>>>;

pub(crate) const SCALE: usize = geometry::scale(Head::SIZE);

pub(crate) type Norm<W, const EPSILON: usize, X = Dram> =
    RmsNorm<W, EPSILON, Chip, Parameter<m![W], Chip, <X as Memory>::Tensor<bf16, Chip, m![W]>>>;

pub(crate) type HiddenHbm<S> =
    HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, { Symbol<Hidden<S>> }]>;
pub(crate) type RotHbm = HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, Head]>;
type LayerCache<'a> = paged::Cache<'a, KvHeads, Head, Reach, Capacity>;

type LayerWork<'a, S> =
    paged::Context<'a, Sequences, KvHeads, Groups<S>, Head, Waves<S>, Windows<S>, Capacity>;

/// What a layer-stack entrypoint reads of a launch's paged attention.
pub(crate) type Work<S> = paged::Work<Sequences, KvHeads, Groups<S>, Head, Waves<S>, Windows<S>>;

/// What a launch's layers read beside their weights and its hidden rows.
pub(crate) struct Launch<'a, S: Axes> {
    /// The live rows.
    pub(crate) rows: usize,
    /// The low and the high half of each row's rotation.
    pub(crate) rotation: (&'a RotHbm, &'a RotHbm),
    pub(crate) cache: LayerCache<'a>,
    pub(crate) work: &'a LayerWork<'a, S>,
}

axes![RowTile128 = 128];

type ActS<S> = m![RowTile128 / 8, { Symbol<Hidden<S>> } / ({ Symbol<Hidden<S>> } / 16)];
type ActInDm<S> = DmTensor<
    bf16,
    Chip,
    m![2],
    ActS<S>,
    m![RowTile128 % 8, { Symbol<Hidden<S>> } % ({ Symbol<Hidden<S>> } / 16)],
>;
type NormGainDm<S> =
    DmTensor<bf16, Chip, m![2], ActS<S>, m![{ Symbol<Hidden<S>> } % ({ Symbol<Hidden<S>> } / 16)]>;

/// A row tile as HBM stores [`Blocked`] rows: one feature part a slice, its rows in one run.
type PartsDm<S> = DmTensor<
    bf16,
    Chip,
    m![RowTile128 / 64],
    m![{ Part<Hidden<S>> } # 256],
    m![RowTile128 % 64, { Offset<Hidden<S>> }],
>;

/// A row tile as HBM stores rows: at least one burst of features a slice.
type RowsDm<S> = DmTensor<
    bf16,
    Chip,
    m![RowTile128 / 64],
    m![1 # 4, RowTile128 % 64 / 8, { Symbol<Hidden<S>> } / ({ Symbol<Hidden<S>> } / 8)],
    m![RowTile128 % 8, { Symbol<Hidden<S>> } % ({ Symbol<Hidden<S>> } / 8)],
>;

type Embed<S> = Embedding<
    Vocabulary<S>,
    Hidden<S>,
    Chip,
    Parameter<
        m![{ Symbol<Vocabulary<S>> }, { Symbol<Hidden<S>> }],
        Chip,
        HbmTensor<bf16, Chip, m![{ Symbol<Vocabulary<S>> }, { Symbol<Hidden<S>> }]>,
    >,
>;

pub(crate) type DecoderBody<S, Stack, const EPSILON: usize> =
    Normalized<Backbone<Embed<S>, Stack>, Norm<Hidden<S>, EPSILON>>;
/// Runs embedding, the layer stack, and the final norm over the base model, returning the
/// normalized rows and the selected row mask for the head.
#[inline]
pub(crate) fn run_body<'i, 'a, 's, 'b, S, Stack, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    (body, rotary): (&DecoderBody<S, Stack, EPSILON>, &Position<S>),
    (input, state): (
        &'i mut Input<'a, S>,
        BodyState<'s, S, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    ),
    run_stack: impl FnOnce(&mut Device, &Stack, HiddenHbm<S>, Launch<'_, S>) -> HiddenHbm<S>,
) -> (
    HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity>>,
    &'a Selected<Capacity>,
)
where
    S: Axes,
{
    let ((embedded, (blocks, _slots)), ()) = state;
    let live = Live::<(), Capacity>::read(&input.count);
    let (
        crate::modules::attention::Context {
            positions: group_rot,
            write: slots,
            read: work_ctx,
        },
        selected,
    ) = rotary.forward(&mut *device, (live, &mut input.cache));
    let (rot_low, rot_high) = split_rotary::<S>(&mut *device, &group_rot.frequency, live);
    let Normalized {
        body: Backbone {
            embedding,
            body: stack,
        },
        norm,
    } = body;
    embedding.forward(
        &mut *device,
        embedding::Launch {
            ids: &input.tokens,
            count: live,
            output: embedded,
        },
    );
    let hidden = blocked_to_rows::<S>(&mut *device, embedded, live);
    let stride = blocks.tokens.len() / DEPTH;
    let cache = paged::Cache {
        blocks: &mut **blocks,
        slots,
        rows: live,
        stride,
    };
    let launch = Launch {
        rows: live.rows(),
        rotation: (&rot_low, &rot_high),
        cache,
        work: &work_ctx,
    };
    let out = run_stack(&mut *device, stack, hidden, launch);
    let head = normalize_to_blocked::<S, EPSILON>(&mut *device, norm, &out, live);
    (head, selected)
}

#[inline]
fn split_rotary<S: Axes>(
    device: &mut Device,
    grouped: &rotary::group::Rotation<<S as Axes>::Slots, rotary::Row<Head>>,
    live: Live<(), Capacity>,
) -> (RotHbm, RotHbm) {
    type Half = rotary::Row<Head>;
    type Tile = crate::functional::linear::query::Tile;
    type StageDm =
        DmTensor<bf16, Chip, m![Tile / 64], m![Tile % 64, OutputHalf, Half / 32], m![Half % 32]>;
    type HalvesHbm<S> =
        HbmTensor<bf16, Chip, m![{ Symbol<<S as Axes>::Slots> }, Tile, OutputHalf, Half]>;
    let (mut low, mut high) = (HalvesHbm::<S>::new(), HalvesHbm::<S>::new());
    for slot in 0..live.count::<Tile>() {
        #[unroll]
        for half in 0..InputHalf::SIZE {
            let into = if half == 0 { &mut low } else { &mut high };
            let staged = contramap::<StageDm, { Transport::Tdma }, (), _>(device, grouped
                .view()
                .tile::<
                    m![{ Symbol<<S as Axes>::Slots> }],
                    1,
                    m![{ Symbol<<S as Axes>::Slots> } = 1 # ({ Symbol<<S as Axes>::Slots> }), Tile, OutputHalf, InputHalf, Half],
                >(slot)
                .tile::<
                    m![InputHalf],
                    1,
                    m![
                        { Symbol<<S as Axes>::Slots> } = 1 # ({ Symbol<<S as Axes>::Slots> }),
                        Tile,
                        OutputHalf,
                        InputHalf = 1 # InputHalf,
                        Half
                    ],
                >(half));
            contramap::<_, { Transport::Tdma }, (), _>(device, (staged.view(), into.view_mut().tile::<
                    m![{ Symbol<<S as Axes>::Slots> }],
                    1,
                    m![{ Symbol<<S as Axes>::Slots> } = 1 #{!} ({ Symbol<<S as Axes>::Slots> }), Tile, OutputHalf, Half],
                >(slot)));
        }
    }
    // SAFETY: `Slots * Tile == Capacity` and `OutputHalf * Half == Head` in contiguous row order.
    (unsafe { low.reshape() }, unsafe { high.reshape() })
}

#[inline]
fn blocked_to_rows<S: Axes>(
    device: &mut Device,
    blocked: &HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity>>,
    live: Live<(), Capacity>,
) -> HiddenHbm<S> {
    type RowTile = RowTile128;
    let mut rows: HiddenHbm<S> = HbmTensor::new();
    for tile in 0..live.count::<RowTile>() {
        let source = blocked
            .view()
            .tile::<m![{ Symbol<Capacity> } / RowTile], 1, m![
                { Part<Hidden<S>> },
                { Symbol<Capacity> } / RowTile = 1 # ({ Symbol<Capacity> } / RowTile),
                { Symbol<Capacity> } % RowTile,
                { Offset<Hidden<S>> }
            ]>(tile);
        // SAFETY: the source tile holds `RowTile` rows per feature part under the same outer stride.
        let source = unsafe {
            source.reshape::<Chip, m![
                { Part<Hidden<S>> },
                1 # ({ Symbol<Capacity> } / RowTile),
                RowTile,
                { Offset<Hidden<S>> }
            ]>()
        };
        let parts = contramap::<PartsDm<S>, { Transport::Tdma }, (), _>(device, source);
        // Through DM, so that neither side of HBM moves a part of a burst.
        let mut dm = RowsDm::<S>::new();
        contramap::<_, { Transport::Tdma }, (), _>(device, (parts.view(), dm.view_mut()));
        rows = contramap::<HiddenHbm<S>, { Transport::Tdma }, (), _>(device, (rows, tile, &dm));
    }
    rows
}

#[inline]
fn normalize_to_blocked<S: Axes, const EPSILON: usize>(
    device: &mut Device,
    norm: &Norm<Hidden<S>, EPSILON>,
    rows: &HiddenHbm<S>,
    live: Live<(), Capacity>,
) -> HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity>> {
    type RowTile = RowTile128;
    let gain = contramap::<NormGainDm<S>, { Transport::Tdma }, (), _>(device, &norm.weight.tensor);
    let mut out: HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity>> = HbmTensor::new();
    for tile in 0..live.count::<RowTile>() {
        let x = contramap::<ActInDm<S>, { Transport::Tdma }, (), _>(device, (rows, tile));
        let y = norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
        let mut parts = PartsDm::<S>::new();
        contramap::<_, { Transport::Tdma }, (), _>(device, (y.view(), parts.view_mut()));
        let dst = out
            .view_mut()
            .tile::<m![{ Symbol<Capacity> } / RowTile], 1, m![
                { Part<Hidden<S>> },
                { Symbol<Capacity> } / RowTile = 1 #{!} ({ Symbol<Capacity> } / RowTile),
                { Symbol<Capacity> } % RowTile,
                { Offset<Hidden<S>> }
            ]>(tile);
        // SAFETY: destination tile holds `RowTile` rows per feature chunk under the same outer stride.
        let dst = unsafe {
            dst.reshape::<Chip, m![
                { Part<Hidden<S>> },
                1 #{!} ({ Symbol<Capacity> } / RowTile),
                RowTile,
                { Offset<Hidden<S>> }
            ]>()
        };
        contramap::<_, { Transport::Tdma }, (), _>(device, (parts.view(), dst));
    }
    out
}
