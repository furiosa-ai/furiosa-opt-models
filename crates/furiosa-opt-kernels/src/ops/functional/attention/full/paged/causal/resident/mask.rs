//! Which keys a query sees, as tags the vector engine reads.

use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{Contramap, Map, ZipWith};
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
        if const { BY == 0 } {
            Contramap::<DmTensor<_, _, _, _, E>, Direct<Main>>::new()
                .forward(device, (positions.view(), moved.view_mut()));
        } else {
            ZipWith::<DmTensor<i32, _, _, _, E>>::on(Main, |x, ()| x.add(BY))
                .forward(device, (positions.view(), (), moved.view_mut()));
        }
    }
}

/// Holds a slice's key positions as a vector operand.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct PositionOperand;

impl<Chips: M + 'static, KvHeads: AxisName> Module<&KeyPos<Chips, KvHeads>> for PositionOperand {
    type Output = VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Keys % { SLICE_KEYS }]>;

    fn forward(&self, device: &mut Device, keys: &KeyPos<Chips, KvHeads>) -> Self::Output {
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, keys.view())
    }
}

/// Holds each row's position as the bound of its visible keys.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct BoundRows;

impl<Chips: M + 'static, KvHeads: AxisName> Module<&RowPos<Chips, KvHeads>> for BoundRows {
    type Output =
        VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Queries % { TILE_ROWS }, 1 # 8]>;

    fn forward(&self, device: &mut Device, rows: &RowPos<Chips, KvHeads>) -> Self::Output {
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, rows.view())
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
        ZipWith::<Self::Output>::on(Main, |x, keys| x.add(keys))
            .forward(device, (zeros.view(), keys))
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
        ZipWith::<Self::Output>::on(Main, |x, rows| x.sub_sat(rows))
            .forward(device, (grid.view(), rows))
    }
}

/// Tags the keys past each row's bound.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct HiddenTags;

impl<Chips: M + 'static, KvHeads: AxisName> Module<&ExcessI32<Chips, KvHeads>> for HiddenTags {
    type Output = Tags<Chips, KvHeads>;

    fn forward(&self, device: &mut Device, excess: &ExcessI32<Chips, KvHeads>) -> Self::Output {
        Map::<Self::Output>::tags([Cmp::Greater(0i32), Cmp::False, Cmp::False, Cmp::False])
            .forward(device, excess.view())
    }
}
