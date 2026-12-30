//! Which keys a query sees, as tags the vector engine reads.

use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use furiosa_opt_std::prelude::*;

use super::*;

/// Copies positions moved by `BY`.
pub fn shift_positions<const BY: i32, Chips: M, C: M, S: M, E: M>(
    device: &mut Device,
    positions: &DmTensor<i32, Chips, C, S, E>,
    moved: &mut DmTensor<i32, Chips, C, S, E>,
) {
    if const { BY == 0 } {
        contramap::<DmTensor<_, _, _, _, E>, { Transport::Direct(Tu::Main) }, (), _>(
            device,
            (positions.view(), moved.view_mut()),
        );
    } else {
        zip_with(
            device,
            ZipWith::<DmTensor<i32, _, _, _, E>>::words(|x, ()| x.add(BY)),
            (positions.view(), (), moved.view_mut()),
        );
    }
}

/// Holds a slice's key positions as a vector operand.
pub fn position_operand<Chips: M + 'static, KvHeads: AxisName>(
    device: &mut Device,
    keys: &KeyPos<Chips, KvHeads>,
) -> VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Keys % { SLICE_KEYS }]> {
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        keys.view(),
    )
}

/// Holds each row's position as the bound of its visible keys.
pub fn bound_rows<Chips: M + 'static, KvHeads: AxisName>(
    device: &mut Device,
    rows: &RowPos<Chips, KvHeads>,
) -> VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Queries % { TILE_ROWS }, 1 # 8]> {
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        rows.view(),
    )
}

/// Repeats a slice's key positions over its rows, given a zeroed grid.
pub fn key_grid<Chips: M + 'static, KvHeads: AxisName>(
    device: &mut Device,
    zeros: &ExcessI32<Chips, KvHeads>,
    keys: &VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Keys % { SLICE_KEYS }]>,
) -> ExcessI32<Chips, KvHeads> {
    zip_with(
        device,
        ZipWith::<ExcessI32<Chips, KvHeads>>::words(|x, keys| x.add(keys)),
        (zeros.view(), keys),
    )
}

/// How far each key is past each row's bound.
pub fn past_bound<Chips: M + 'static, KvHeads: AxisName>(
    device: &mut Device,
    grid: &ExcessI32<Chips, KvHeads>,
    rows: &VrfTensor<i32, Chips, Cluster<KvHeads>, Slices, m![Queries % { TILE_ROWS }, 1 # 8]>,
) -> ExcessI32<Chips, KvHeads> {
    zip_with(
        device,
        ZipWith::<ExcessI32<Chips, KvHeads>>::words(|x, rows| x.sub_sat(rows)),
        (grid.view(), rows),
    )
}

/// Tags the keys past each row's bound.
pub fn hidden_tags<Chips: M + 'static, KvHeads: AxisName>(
    device: &mut Device,
    excess: &ExcessI32<Chips, KvHeads>,
) -> Tags<Chips, KvHeads> {
    map(
        device,
        Map::<Tags<Chips, KvHeads>>::tags([Cmp::Greater(0i32), Cmp::False, Cmp::False, Cmp::False]),
        excess.view(),
    )
}
