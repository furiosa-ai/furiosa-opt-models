//! A launch of the model: embedded rows, the layer stack, the final norm and the greedy head.

use furiosa_opt_std::prelude::*;

use super::{
    Capacity, DEPTH, EPSILON, ForCausalLM, Hidden, Norm, Size, Slots,
    schedule::{self, ActInDm, HiddenHbm, NormGainDm, RotHbm, RowTile128},
};
use crate::Module;
use crate::models::decoder::{attention::Head, launch};
use crate::modules::language::{Backbone, Normalized};
use crate::ops::{
    attention::full::paged,
    embedding,
    normalization::{Blocked, Offset, Part, RmsNorm},
    rotary::{
        self,
        group::{InputHalf, OutputHalf},
    },
};
use crate::tensor::{live::Live, parallel::Chip};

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

fn blocked_to_rows(
    device: &mut Device,
    blocked: &HbmTensor<bf16, Chip, Blocked<Hidden, Capacity>>,
    live: Live<(), Capacity>,
) -> HiddenHbm {
    type RowTile = RowTile128;
    type StageDm = DmTensor<
        bf16,
        Chip,
        m![Capacity % RowTile / 64],
        Part<Hidden>,
        m![Capacity % RowTile % 64, { Offset<Hidden> }],
    >;
    let mut rows: HiddenHbm = HbmTensor::new();
    for tile in 0..live.count::<RowTile>() {
        let dm: StageDm = blocked
            .view()
            .tile::<
                m![Capacity / RowTile],
                1,
                m![{ Part<Hidden> }, Capacity / RowTile = 1 # (Capacity / RowTile), Capacity % RowTile, { Offset<Hidden> }],
            >(tile)
            .to_dm(&mut device.tdma);
        dm.view().to_hbm_view(
            &mut device.tdma,
            rows.view_mut().tile::<
                m![Capacity / RowTile],
                1,
                m![Capacity / RowTile = 1 #{!} (Capacity / RowTile), Capacity % RowTile, Hidden],
            >(tile),
        );
    }
    rows
}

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
        let x: ActInDm = crate::ops::transfer::Transfer::<ActInDm, crate::ops::method::Tdma>::new()
            .forward(device, (rows, tile));
        let y = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&x, &gain));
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
        y.view().to_hbm_view(&mut device.tdma, dst);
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
        let out = schedule::run::<DEPTH>(
            &mut *device,
            live.rows(),
            &body.layers,
            hidden,
            &rot_low,
            &rot_high,
            cache,
            &work_ctx,
            schedule::Plan::SELECTED,
        );
        let head = normalize_to_blocked(&mut *device, norm, &out, live);
        self.model.lm_head.read(device, &head, selected, tokens);
    }
}
