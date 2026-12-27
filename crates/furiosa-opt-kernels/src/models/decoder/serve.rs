//! A launch of a decoder whose module gives [`Layers`](super::schedule::Layers): embedded rows, the
//! layers, the final norm and the greedy head; and the names both schedules give a model's sizes.

use super::{Base, ForCausalLM, Size, Stack, schedule::Layers};
use crate::Module;
use crate::models::decoder::Decode;
use crate::models::decoder::{
    self,
    catalog::{Geometry, Head, KvHeads},
};
use crate::modules::language::{Backbone, Normalized, Selected};
use crate::ops::functional::attention::full::paged;
use crate::ops::functional::attention::geometry;
use crate::ops::functional::embedding;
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
use furiosa_opt_std::prelude::*;

pub type Hidden = <Size as Geometry>::Hidden;
pub type Intermediate = <Size as Geometry>::Intermediate;
pub type Vocabulary = <Size as Geometry>::Vocabulary;
pub type Groups = <Size as Geometry>::Groups;
pub type QWidth = <Size as Geometry>::Queries;
pub type Capacity = decoder::Capacity<Size>;
pub type Reach = <Size as Decode>::Reach;
pub type Sequences = <Size as Decode>::Sequences;
pub type Slots = <Size as Decode>::Slots;
pub type Windows = <Size as Decode>::Windows;
pub type Waves = decoder::Waves<Size>;

pub const DEPTH: usize = <Size as Geometry>::LAYERS;
pub const EPSILON: usize = <Size as Geometry>::EPSILON;
pub const SCALE: usize = geometry::scale(Head::SIZE);

pub type Norm<W, X = Hbm> =
    RmsNorm<W, EPSILON, Chip, Weight<m![W], Chip, <X as Memory>::Tensor<bf16, Chip, m![W]>>>;

pub type HiddenHbm = HbmTensor<bf16, Chip, m![Capacity, Hidden]>;
pub type RotHbm = HbmTensor<bf16, Chip, m![Capacity, Head]>;
pub type LayerCache<'a> = paged::Cache<'a, KvHeads, Head, Reach, Capacity>;

pub type LayerWork<'a> =
    paged::Context<'a, Sequences, KvHeads, Groups, Head, Waves, Windows, Capacity>;

/// What [`layers`] reads of a launch's paged attention.
pub type Work = paged::Work<Sequences, KvHeads, Groups, Head, Waves, Windows>;

/// What a launch's layers read beside their weights and its hidden rows.
pub struct Launch<'a> {
    /// The live rows.
    pub rows: usize,
    /// The low and the high half of each row's rotation.
    pub rotation: (&'a RotHbm, &'a RotHbm),
    pub cache: LayerCache<'a>,
    pub work: &'a LayerWork<'a>,
}

axes![RowTile128 = 128];

type ActS = m![RowTile128 / 8, Hidden / (Hidden / 16)];
type ActInDm = DmTensor<bf16, Chip, m![2], ActS, m![RowTile128 % 8, Hidden % (Hidden / 16)]>;
type NormGainDm = DmTensor<bf16, Chip, m![2], ActS, m![Hidden % (Hidden / 16)]>;

/// A row tile as HBM stores [`Blocked`] rows: one feature part a slice, its rows in one run.
type PartsDm = DmTensor<
    bf16,
    Chip,
    m![RowTile128 / 64],
    m![{ Part<Hidden> } # 256],
    m![RowTile128 % 64, { Offset<Hidden> }],
>;

/// A row tile as HBM stores rows: at least one burst of features a slice.
type RowsDm = DmTensor<
    bf16,
    Chip,
    m![RowTile128 / 64],
    m![1 # 4, RowTile128 % 64 / 8, Hidden / (Hidden / 8)],
    m![RowTile128 % 8, Hidden % (Hidden / 8)],
>;

/// A launch's rows out of the last layer and its norm, over the base model `Base`, and the ones of
/// them its head reads.
pub struct Decoded<'m>(pub &'m Base);

impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, Size>,
        decoder::Body<'s, Size, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Decoded<'_>
{
    type Output = (
        HbmTensor<bf16, Chip, Blocked<Hidden, Capacity>>,
        &'a Selected<Capacity>,
    );

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut decoder::Input<'a, Size>,
            decoder::Body<'s, Size, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) -> Self::Output {
        let ((embedded, (blocks, _slots)), ()) = state;
        let live = Live::<(), Capacity>::read(&input.count);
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
        let (rot_low, rot_high) = split_rotary(&mut *device, &group_rot.frequency, live);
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
        let hidden = blocked_to_rows(&mut *device, embedded, live);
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
        let out = Layers.forward(&mut *device, (&body.layers, hidden, launch));
        let head = normalize_to_blocked(&mut *device, norm, &out, live);
        (head, selected)
    }
}

impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, Size>,
        decoder::State<'s, Size, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for ForCausalLM
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut decoder::Input<'a, Size>,
            decoder::State<'s, Size, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        let (body, tokens) = state;
        let (head, selected) = Decoded(&self.model.model).forward(device, (input, body));
        self.model.lm_head.read(device, &head, selected, tokens);
    }
}

/// The device entrypoint of the layer stack alone: the live `rows` of `input` through every layer.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn layers(
    device: &mut Device,
    stack: &Stack<DEPTH>,
    rows: &Value,
    input: &HiddenHbm,
    rotation: &Rotation<Head, Chip, Capacity>,
    blocks: &mut Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![Reach]>,
    work: &Work,
) -> HiddenHbm {
    let live = Live::<(), Capacity>::read(rows);
    let work = work.read::<Capacity>();
    // The stack updates its rows in place, and a launch may not write its input.
    let hidden = Contramap::<HiddenHbm, Tdma>::new().forward(device, input);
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
    Layers.forward(device, (stack, hidden, launch))
}

#[inline]
fn split_rotary(
    device: &mut Device,
    grouped: &rotary::group::Rotation<Slots, rotary::Row<Head>>,
    live: Live<(), Capacity>,
) -> (RotHbm, RotHbm) {
    type Half = rotary::Row<Head>;
    type Tile = crate::ops::functional::linear::query::Tile;
    type StageDm =
        DmTensor<bf16, Chip, m![Tile / 64], m![Tile % 64, OutputHalf, Half / 32], m![Half % 32]>;
    type HalvesHbm = HbmTensor<bf16, Chip, m![Slots, Tile, OutputHalf, Half]>;
    let (mut low, mut high) = (HalvesHbm::new(), HalvesHbm::new());
    for slot in 0..live.count::<Tile>() {
        #[unroll]
        for half in 0..InputHalf::SIZE {
            let into = if half == 0 { &mut low } else { &mut high };
            let staged: StageDm = grouped
                .view()
                .tile::<m![Slots], 1, m![Slots = 1 # Slots, Tile, OutputHalf, InputHalf, Half]>(
                    slot,
                )
                .tile::<m![InputHalf], 1, m![
                    Slots = 1 # Slots, Tile, OutputHalf, InputHalf = 1 # InputHalf, Half
                ]>(half)
                .to_dm(&mut device.tdma);
            staged.view().to_hbm_view(
                &mut device.tdma,
                into.view_mut()
                    .tile::<m![Slots], 1, m![Slots = 1 #{!} Slots, Tile, OutputHalf, Half]>(slot),
            );
        }
    }
    // SAFETY: `Slots * Tile == Capacity` and `OutputHalf * Half == Head` in contiguous row order.
    unsafe { (low.reshape(), high.reshape()) }
}

#[inline]
fn blocked_to_rows(
    device: &mut Device,
    blocked: &HbmTensor<bf16, Chip, Blocked<Hidden, Capacity>>,
    live: Live<(), Capacity>,
) -> HiddenHbm {
    type RowTile = RowTile128;
    let mut rows: HiddenHbm = HbmTensor::new();
    for tile in 0..live.count::<RowTile>() {
        let source = blocked.view().tile::<
            m![Capacity / RowTile],
            1,
            m![{ Part<Hidden> }, Capacity / RowTile = 1 # (Capacity / RowTile), Capacity % RowTile, { Offset<Hidden> }],
        >(tile);
        // SAFETY: the source tile holds `RowTile` rows per feature part under the same outer stride.
        let source = unsafe {
            source.reshape::<
                Chip,
                m![{ Part<Hidden> }, 1 # (Capacity / RowTile), RowTile, { Offset<Hidden> }],
            >()
        };
        let parts: PartsDm = source.to_dm(&mut device.tdma);
        // Through DM, so that neither side of HBM moves a part of a burst.
        let mut dm = RowsDm::new();
        parts.view().to_dm_view(&mut device.tdma, dm.view_mut());
        rows = Contramap::<HiddenHbm, Tdma>::new().forward(device, (rows, tile, &dm));
    }
    rows
}

#[inline]
fn normalize_to_blocked(
    device: &mut Device,
    norm: &Norm<Hidden>,
    rows: &HiddenHbm,
    live: Live<(), Capacity>,
) -> HbmTensor<bf16, Chip, Blocked<Hidden, Capacity>> {
    type RowTile = RowTile128;
    let gain: NormGainDm = norm.weight.tensor.to_dm(&mut device.tdma);
    let mut out: HbmTensor<bf16, Chip, Blocked<Hidden, Capacity>> = HbmTensor::new();
    for tile in 0..live.count::<RowTile>() {
        let x = Contramap::<ActInDm, Tdma>::new().forward(device, (rows, tile));
        let y = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&x, &gain));
        let mut parts = PartsDm::new();
        y.view().to_dm_view(&mut device.tdma, parts.view_mut());
        let dst = out.view_mut().tile::<
            m![Capacity / RowTile],
            1,
            m![{ Part<Hidden> }, Capacity / RowTile = 1 #{!} (Capacity / RowTile), Capacity % RowTile, { Offset<Hidden> }],
        >(tile);
        // SAFETY: destination tile holds `RowTile` rows per feature chunk under the same outer stride.
        let dst = unsafe {
            dst.reshape::<
                Chip,
                m![{ Part<Hidden> }, 1 #{!} (Capacity / RowTile), RowTile, { Offset<Hidden> }],
            >()
        };
        parts.view().to_hbm_view(&mut device.tdma, dst);
    }
    out
}
