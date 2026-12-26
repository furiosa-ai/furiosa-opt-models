//! A launch of a decoder whose module gives the stack's `run`: embedded rows, the layers, the
//! final norm and the greedy head.

use furiosa_opt_std::prelude::*;

use super::{
    Capacity, DEPTH, EPSILON, ForCausalLM, Hidden, Norm, Size, Slots, run,
    schedule::{HiddenHbm, RotHbm},
};
use crate::Module;
use crate::models::decoder::{attention::Head, launch};
use crate::modules::language::{Backbone, Normalized};
use crate::ops::{
    attention::full::paged,
    embedding,
    method::Tdma,
    normalization::{Blocked, Offset, Part, RmsNorm},
    rotary::{
        self,
        group::{InputHalf, OutputHalf},
    },
    transfer::Transfer,
};
use crate::tensor::{live::Live, parallel::Chip};

axes![RowTile128 = 128];

type ActS = m![RowTile128 / 8, Hidden / (Hidden / 16)];
type ActInDm = DmTensor<bf16, Chip, m![2], ActS, m![RowTile128 % 8, Hidden % (Hidden / 16)]>;
type NormGainDm = DmTensor<bf16, Chip, m![2], ActS, m![Hidden % (Hidden / 16)]>;

#[inline]
fn split_rotary(
    device: &mut Device,
    grouped: &rotary::group::Rotation<Slots, rotary::Row<Head>>,
    live: Live<(), Capacity>,
) -> (RotHbm, RotHbm) {
    type Half = rotary::Row<Head>;
    type Tile = crate::ops::linear::query::Tile;
    type StageDm =
        DmTensor<bf16, Chip, m![Tile / 64], m![Tile % 64, OutputHalf, Half / 32], m![Half % 32]>;
    let mut low: HbmTensor<bf16, Chip, m![Slots, Tile, OutputHalf, Half]> = HbmTensor::new();
    let mut high: HbmTensor<bf16, Chip, m![Slots, Tile, OutputHalf, Half]> = HbmTensor::new();
    for slot in 0..live.count::<Tile>() {
        let lo_dm: StageDm = grouped
            .view()
            .tile::<m![Slots], 1, m![Slots = 1 # Slots, Tile, OutputHalf, InputHalf, Half]>(slot)
            .tile::<m![InputHalf], 1, m![
                Slots = 1 # Slots, Tile, OutputHalf, InputHalf = 1 # InputHalf, Half
            ]>(0)
            .to_dm(&mut device.tdma);
        lo_dm.view().to_hbm_view(
            &mut device.tdma,
            low.view_mut()
                .tile::<m![Slots], 1, m![Slots = 1 #{!} Slots, Tile, OutputHalf, Half]>(slot),
        );
        let hi_dm: StageDm = grouped
            .view()
            .tile::<m![Slots], 1, m![Slots = 1 # Slots, Tile, OutputHalf, InputHalf, Half]>(slot)
            .tile::<m![InputHalf], 1, m![
                Slots = 1 # Slots, Tile, OutputHalf, InputHalf = 1 # InputHalf, Half
            ]>(1)
            .to_dm(&mut device.tdma);
        hi_dm.view().to_hbm_view(
            &mut device.tdma,
            high.view_mut()
                .tile::<m![Slots], 1, m![Slots = 1 #{!} Slots, Tile, OutputHalf, Half]>(slot),
        );
    }
    // SAFETY: `Slots * Tile == Capacity` and `OutputHalf * Half == Head` in contiguous row order.
    unsafe { (low.reshape(), high.reshape()) }
}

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
        rows = Transfer::<HiddenHbm, Tdma>::new().forward(device, (rows, tile, &dm));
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
        let x = Transfer::<ActInDm, Tdma>::new().forward(device, (rows, tile));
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

impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut launch::Input<'a, Size>,
        launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
    )> for ForCausalLM
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut launch::Input<'a, Size>,
            launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
        ),
    ) {
        let (((embedded, (blocks, _slots)), ()), tokens) = state;
        let live = Live::<(), Capacity>::read(&input.count);
        let (
            crate::modules::attention::Context {
                positions: group_rot,
                write: slots,
                read: work_ctx,
            },
            selected,
        ) = self
            .model
            .model
            .rotary_emb
            .forward(&mut *device, (live, &mut input.cache));
        let (rot_low, rot_high) = split_rotary(&mut *device, &group_rot.frequency, live);
        let Normalized {
            body: Backbone { embedding, body },
            norm,
        } = &self.model.model.body;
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
        let out = run(
            &mut *device,
            live.rows(),
            &body.layers,
            hidden,
            &rot_low,
            &rot_high,
            cache,
            &work_ctx,
        );
        let head = normalize_to_blocked(&mut *device, norm, &out, live);
        self.model.lm_head.read(device, &head, selected, tokens);
    }
}
