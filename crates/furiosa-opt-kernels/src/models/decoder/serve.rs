//! Generic launch driver for decoders whose layer stack runs under [`Optimized`]: embedded rows,
//! the layers, the final norm and the greedy head.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::models::decoder::{
    self, Decode,
    catalog::{Geometry, Head, KvHeads},
};
use crate::modules::generic::Named;
use crate::modules::language::{Backbone, Normalized, Selected};
use crate::ops::functional::attention::{full::paged, geometry};
use crate::ops::functional::embedding::{self, Embedding};
use crate::ops::functional::normalization::{Blocked, Offset, Part, RmsNorm};
use crate::ops::functional::rotary::group::{InputHalf, OutputHalf};
use crate::ops::functional::rotary::{self, Rotation};
use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::Tdma;
use crate::tensor::{
    Weight,
    cache::Blocks,
    live::Live,
    memory::{Hbm, Memory},
    parallel::Chip,
    scalar::Value,
};
use crate::{Module, Optimized};

pub type Hidden<S> = <S as Geometry>::Hidden;
pub type Intermediate<S> = <S as Geometry>::Intermediate;
pub type Vocabulary<S> = <S as Geometry>::Vocabulary;
pub type Groups<S> = <S as Geometry>::Groups;
pub type QWidth<S> = <S as Geometry>::Queries;
pub type Capacity<S> = decoder::Capacity<S>;
pub type Reach<S> = <S as Decode>::Reach;
pub type Sequences<S> = <S as Decode>::Sequences;
pub type Slots<S> = <S as Decode>::Slots;
pub type Windows<S> = <S as Decode>::Windows;
pub type Waves<S> = decoder::Waves<S>;

pub const SCALE: usize = geometry::scale(Head::SIZE);

pub type Norm<W, const EPSILON: usize, X = Hbm> =
    RmsNorm<W, EPSILON, Chip, Weight<m![W], Chip, <X as Memory>::Tensor<bf16, Chip, m![W]>>>;

pub type HiddenHbm<S> = HbmTensor<bf16, Chip, m![{ Symbol<Capacity<S>> }, { Symbol<Hidden<S>> }]>;
pub type RotHbm<S> = HbmTensor<bf16, Chip, m![{ Symbol<Capacity<S>> }, Head]>;
pub type LayerCache<'a, S> = paged::Cache<'a, KvHeads, Head, Reach<S>, Capacity<S>>;

pub type LayerWork<'a, S> =
    paged::Context<'a, Sequences<S>, KvHeads, Groups<S>, Head, Waves<S>, Windows<S>, Capacity<S>>;

/// What a layer-stack entrypoint reads of a launch's paged attention.
pub type Work<S> = paged::Work<Sequences<S>, KvHeads, Groups<S>, Head, Waves<S>, Windows<S>>;

/// What a launch's layers read beside their weights and its hidden rows.
pub struct Launch<'a, S: Geometry + Decode + 'static> {
    /// The live rows.
    pub rows: usize,
    /// The low and the high half of each row's rotation.
    pub rotation: (&'a RotHbm<S>, &'a RotHbm<S>),
    pub cache: LayerCache<'a, S>,
    pub work: &'a LayerWork<'a, S>,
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

type Embed<S> = Named<
    "embed_tokens",
    Embedding<
        Vocabulary<S>,
        Hidden<S>,
        Chip,
        Weight<
            m![{ Symbol<Vocabulary<S>> }, { Symbol<Hidden<S>> }],
            Chip,
            HbmTensor<bf16, Chip, m![{ Symbol<Vocabulary<S>> }, { Symbol<Hidden<S>> }]>,
        >,
    >,
>;

pub(crate) type DecoderBody<S, Stack, const EPSILON: usize> = Normalized<
    Backbone<Embed<S>, crate::modules::generic::Layers<Stack>>,
    Norm<Hidden<S>, EPSILON>,
>;
/// A launch's rows out of the last layer and its norm, over the base model `Base`, and the ones of
/// them its head reads.
pub struct Decoded<
    'm,
    S: Geometry + Decode + 'static,
    Stack,
    Form,
    Run,
    const DEPTH: usize,
    const EPSILON: usize,
>(
    pub &'m decoder::Over<S, DecoderBody<S, Stack, EPSILON>, Form, Hbm>,
    PhantomData<fn() -> Run>,
);

impl<'m, S: Geometry + Decode + 'static, Stack, Form, Run, const DEPTH: usize, const EPSILON: usize>
    Decoded<'m, S, Stack, Form, Run, DEPTH, EPSILON>
{
    #[inline]
    pub const fn new(
        base: &'m decoder::Over<S, DecoderBody<S, Stack, EPSILON>, Form, Hbm>,
    ) -> Self {
        Self(base, PhantomData)
    }
}

impl<'i, 'a, 's, 'b, S, Stack, Form, Run, const DEPTH: usize, const EPSILON: usize>
    Module<(
        &'i mut decoder::Input<'a, S>,
        decoder::Body<'s, S, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Decoded<'_, S, Stack, Form, Run, DEPTH, EPSILON>
where
    S: Geometry + Decode + 'static,
    Run: Default,
    for<'l> Optimized<Run>: Module<(&'l Stack, HiddenHbm<S>, Launch<'l, S>), Output = HiddenHbm<S>>,
{
    type Output = (
        HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity<S>>>,
        &'a Selected<Capacity<S>>,
    );

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut decoder::Input<'a, S>,
            decoder::Body<'s, S, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) -> Self::Output {
        let ((embedded, (blocks, _slots)), ()) = state;
        let live = Live::<(), Capacity<S>>::read(&input.count);
        let (
            crate::modules::attention::Context {
                positions: group_rot,
                write: slots,
                read: work_ctx,
            },
            selected,
        ) = self
            .0
            .rotary_emb
            .forward(&mut *device, (live, &mut input.cache));
        let (rot_low, rot_high) = split_rotary::<S>(&mut *device, &group_rot.frequency, live);
        let Normalized {
            body: Backbone { embedding, body },
            norm,
        } = &self.0.body;
        embedding.0.forward(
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
        let out = Optimized(Run::default()).forward(&mut *device, (&body.layers, hidden, launch));
        let head = normalize_to_blocked::<S, EPSILON>(&mut *device, norm, &out, live);
        (head, selected)
    }
}

/// Runs a layer stack alone over the live `rows` of `input`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn run_layers<S, Stack, Run, const DEPTH: usize>(
    device: &mut Device,
    stack: &Stack,
    rows: &Value,
    input: &HiddenHbm<S>,
    rotation: &Rotation<Head, Chip, Capacity<S>>,
    blocks: &mut Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![{ Symbol<Reach<S>> }]>,
    work: &Work<S>,
) -> HiddenHbm<S>
where
    S: Geometry + Decode + 'static,
    Run: Default,
    for<'l> Optimized<Run>: Module<(&'l Stack, HiddenHbm<S>, Launch<'l, S>), Output = HiddenHbm<S>>,
{
    let live = Live::<(), Capacity<S>>::read(rows);
    let work = work.read::<Capacity<S>>();
    // The stack updates its rows in place, and a launch may not write its input.
    let hidden = Contramap::<HiddenHbm<S>, Tdma>::new().forward(device, input);
    let stride = blocks.tokens.len() / DEPTH;
    let launch = Launch {
        rows: live.rows(),
        rotation: (&rotation.low, &rotation.high),
        cache: paged::Cache {
            blocks,
            slots,
            rows: live,
            stride,
        },
        work: &work,
    };
    Optimized(Run::default()).forward(device, (stack, hidden, launch))
}
#[inline]
fn split_rotary<S: Geometry + Decode + 'static>(
    device: &mut Device,
    grouped: &rotary::group::Rotation<Slots<S>, rotary::Row<Head>>,
    live: Live<(), Capacity<S>>,
) -> (RotHbm<S>, RotHbm<S>) {
    type Half = rotary::Row<Head>;
    type Tile = crate::ops::functional::linear::query::Tile;
    type StageDm =
        DmTensor<bf16, Chip, m![Tile / 64], m![Tile % 64, OutputHalf, Half / 32], m![Half % 32]>;
    type HalvesHbm<S> = HbmTensor<bf16, Chip, m![{ Symbol<Slots<S>> }, Tile, OutputHalf, Half]>;
    let (mut low, mut high) = (HalvesHbm::<S>::new(), HalvesHbm::<S>::new());
    for slot in 0..live.count::<Tile>() {
        #[unroll]
        for half in 0..InputHalf::SIZE {
            let into = if half == 0 { &mut low } else { &mut high };
            let staged: StageDm = grouped
                .view()
                .tile::<
                    m![{ Symbol<Slots<S>> }],
                    1,
                    m![{ Symbol<Slots<S>> } = 1 # ({ Symbol<Slots<S>> }), Tile, OutputHalf, InputHalf, Half],
                >(slot)
                .tile::<
                    m![InputHalf],
                    1,
                    m![
                        { Symbol<Slots<S>> } = 1 # ({ Symbol<Slots<S>> }),
                        Tile,
                        OutputHalf,
                        InputHalf = 1 # InputHalf,
                        Half
                    ],
                >(half)
                .to_dm(&mut device.tdma);
            staged.view().to_hbm_view(
                &mut device.tdma,
                into.view_mut().tile::<
                    m![{ Symbol<Slots<S>> }],
                    1,
                    m![{ Symbol<Slots<S>> } = 1 #{!} ({ Symbol<Slots<S>> }), Tile, OutputHalf, Half],
                >(slot),
            );
        }
    }
    // SAFETY: `Slots * Tile == Capacity` and `OutputHalf * Half == Head` in contiguous row order.
    unsafe { (low.reshape(), high.reshape()) }
}

#[inline]
fn blocked_to_rows<S: Geometry + Decode + 'static>(
    device: &mut Device,
    blocked: &HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity<S>>>,
    live: Live<(), Capacity<S>>,
) -> HiddenHbm<S> {
    type RowTile = RowTile128;
    let mut rows: HiddenHbm<S> = HbmTensor::new();
    for tile in 0..live.count::<RowTile>() {
        let source = blocked
            .view()
            .tile::<m![{ Symbol<Capacity<S>> } / RowTile], 1, m![
                { Part<Hidden<S>> },
                { Symbol<Capacity<S>> } / RowTile = 1 # ({ Symbol<Capacity<S>> } / RowTile),
                { Symbol<Capacity<S>> } % RowTile,
                { Offset<Hidden<S>> }
            ]>(tile);
        // SAFETY: the source tile holds `RowTile` rows per feature part under the same outer stride.
        let source = unsafe {
            source.reshape::<Chip, m![
                { Part<Hidden<S>> },
                1 # ({ Symbol<Capacity<S>> } / RowTile),
                RowTile,
                { Offset<Hidden<S>> }
            ]>()
        };
        let parts: PartsDm<S> = source.to_dm(&mut device.tdma);
        // Through DM, so that neither side of HBM moves a part of a burst.
        let mut dm = RowsDm::<S>::new();
        parts.view().to_dm_view(&mut device.tdma, dm.view_mut());
        rows = Contramap::<HiddenHbm<S>, Tdma>::new().forward(device, (rows, tile, &dm));
    }
    rows
}

#[inline]
fn normalize_to_blocked<S: Geometry + Decode + 'static, const EPSILON: usize>(
    device: &mut Device,
    norm: &Norm<Hidden<S>, EPSILON>,
    rows: &HiddenHbm<S>,
    live: Live<(), Capacity<S>>,
) -> HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity<S>>> {
    type RowTile = RowTile128;
    let gain: NormGainDm<S> = norm.weight.tensor.to_dm(&mut device.tdma);
    let mut out: HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity<S>>> = HbmTensor::new();
    for tile in 0..live.count::<RowTile>() {
        let x = Contramap::<ActInDm<S>, Tdma>::new().forward(device, (rows, tile));
        let y = RmsNorm::<Hidden<S>, EPSILON, Chip, ()>::new(()).forward(device, (&x, &gain));
        let mut parts = PartsDm::<S>::new();
        y.view().to_dm_view(&mut device.tdma, parts.view_mut());
        let dst = out
            .view_mut()
            .tile::<m![{ Symbol<Capacity<S>> } / RowTile], 1, m![
                { Part<Hidden<S>> },
                { Symbol<Capacity<S>> } / RowTile = 1 #{!} ({ Symbol<Capacity<S>> } / RowTile),
                { Symbol<Capacity<S>> } % RowTile,
                { Offset<Hidden<S>> }
            ]>(tile);
        // SAFETY: destination tile holds `RowTile` rows per feature chunk under the same outer stride.
        let dst = unsafe {
            dst.reshape::<Chip, m![
                { Part<Hidden<S>> },
                1 #{!} ({ Symbol<Capacity<S>> } / RowTile),
                RowTile,
                { Offset<Hidden<S>> }
            ]>()
        };
        parts.view().to_hbm_view(&mut device.tdma, dst);
    }
    out
}
