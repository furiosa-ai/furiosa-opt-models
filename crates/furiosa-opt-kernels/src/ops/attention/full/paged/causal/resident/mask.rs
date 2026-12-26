//! Which keys a query sees, as tags the vector engine reads.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;

/// Copies positions moved by `BY`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ShiftPositions<const BY: i32>;

impl<Chips: M, C: M, S: M, E: M, const BY: i32>
    Module<(
        &DmTensor<i32, Chips, C, S, E>,
        &mut DmTensor<i32, Chips, C, S, E>,
    )> for ShiftPositions<BY>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (positions, moved): (
            &DmTensor<i32, Chips, C, S, E>,
            &mut DmTensor<i32, Chips, C, S, E>,
        ),
    ) -> Self::Output {
        let lanes = device
            .main
            .begin(positions.view())
            .fetch::<m![{ E } / 8], m![{ E } % 8]>()
            .collect::<m![{ E } / 8], m![{ E } % 8]>();
        if const { BY == 0 } {
            lanes
                .commit_trim::<m![{ E } % 8]>()
                .commit_view(moved.view_mut());
        } else {
            lanes
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, BY)
                .vector_final()
                .commit_trim::<m![{ E } % 8]>()
                .commit_view(moved.view_mut());
        }
    }
}

/// Holds a slice's key positions as a vector operand.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct PositionOperand;

impl<Chips: M + 'static, KvHeads: AxisName> Module<&KeyPos<Chips, KvHeads>> for PositionOperand {
    type Output = VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Keys % { SLICE_KEYS }]>;

    fn forward(&self, device: &mut Device, keys: &KeyPos<Chips, KvHeads>) -> Self::Output {
        device
            .sub
            .begin(keys.view())
            .fetch::<m![Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .collect::<m![Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .to_vrf()
    }
}

/// Holds each row's position as the bound of its visible keys.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct BoundRows;

impl<Chips: M + 'static, KvHeads: AxisName> Module<&RowPos<Chips, KvHeads>> for BoundRows {
    type Output =
        VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Queries % { TILE_ROWS }, 1 # 8]>;

    fn forward(&self, device: &mut Device, rows: &RowPos<Chips, KvHeads>) -> Self::Output {
        device
            .sub
            .begin(rows.view())
            .fetch::<m![Queries % { TILE_ROWS }], m![1 # 8]>()
            .collect::<m![Queries % { TILE_ROWS }], m![1 # 8]>()
            .to_vrf()
    }
}

/// Repeats a slice's key positions over its rows, given a zeroed grid.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct KeyGrid;

impl<Chips: M + 'static, KvHeads: AxisName>
    Module<(
        &ExcessI32<Chips, KvHeads>,
        &VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Keys % { SLICE_KEYS }]>,
    )> for KeyGrid
{
    type Output = ExcessI32<Chips, KvHeads>;

    fn forward(
        &self,
        device: &mut Device,
        (zeros, keys): (
            &ExcessI32<Chips, KvHeads>,
            &VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Keys % { SLICE_KEYS }]>,
        ),
    ) -> Self::Output {
        device
            .main
            .begin(zeros.view())
            .fetch::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .collect::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, keys)
            .vector_final()
            .commit_trim::<m![Keys % 8]>()
            .commit()
    }
}

/// How far each key is past each row's bound.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct PastBound;

impl<Chips: M + 'static, KvHeads: AxisName>
    Module<(
        &ExcessI32<Chips, KvHeads>,
        &VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Queries % { TILE_ROWS }, 1 # 8]>,
    )> for PastBound
{
    type Output = ExcessI32<Chips, KvHeads>;

    fn forward(
        &self,
        device: &mut Device,
        (grid, rows): (
            &ExcessI32<Chips, KvHeads>,
            &VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Queries % { TILE_ROWS }, 1 # 8]>,
        ),
    ) -> Self::Output {
        device
            .main
            .begin(grid.view())
            .fetch::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .collect::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, rows)
            .vector_final()
            .commit_trim::<m![Keys % 8]>()
            .commit()
    }
}

/// Tags the keys past each row's bound.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct HiddenTags;

impl<Chips: M + 'static, KvHeads: AxisName> Module<&ExcessI32<Chips, KvHeads>> for HiddenTags {
    type Output = Tags<Chips, KvHeads>;

    fn forward(&self, device: &mut Device, excess: &ExcessI32<Chips, KvHeads>) -> Self::Output {
        device
            .main
            .begin(excess.view())
            .fetch::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .collect::<m![Queries % { TILE_ROWS }, Keys % { SLICE_KEYS } / 8], m![Keys % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Greater(0i32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_log(&mut device.sub)
    }
}
