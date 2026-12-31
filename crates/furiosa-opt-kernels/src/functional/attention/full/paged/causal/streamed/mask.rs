//! Which keys a query sees, as tags the vector engine reads.

use crate::primitives::contramap::Fill;
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};

use furiosa_opt_std::prelude::*;

use super::*;
use crate::primitives::order::Packets;

/// Gives every slice the key positions of a span.
pub fn spread_positions<Chips: M + 'static, KvHeads: AxisName>(
    device: &mut Device,
    spaced: &Spaced<Chips, KvHeads>,
    positions: &mut Positions<Chips, KvHeads>,
) {
    contramap::<
        DmTensor<_, _, _, Slices<KvHeads>, m![1]>,
        { Transport::Switch(Tu::Main) },
        Packets<
            m![{ K<KvHeads> } / 4],
            m![{ K<KvHeads> } % 4 # 8],
            m![{ K<KvHeads> } % 4],
            m![1],
            m![{ K<KvHeads> } % 4],
        >,
        _,
    >(
        &mut *device,
        (
            spaced.view(),
            SwitchConfig::Broadcast01 {
                slice1: HeadSlices::<KvHeads>::SIZE,
                slice0: 1,
                time0: 1,
            },
            positions.view_mut(),
        ),
    );
}

/// Writes the plane under which every key of a span is visible.
pub fn limit_none<Chips: M + 'static, KvHeads: AxisName>(
    device: &mut Device,
    positions: &Positions<Chips, KvHeads>,
    excess: &mut Excess<Chips, KvHeads>,
) {
    type Of<KvHeads> = m![{ L } = 1 #{!} ({ L }), { Q<KvHeads> } % 4, { K<KvHeads> }];
    let width = Keys::<KvHeads>::SIZE as i32;
    zip_with(
        device,
        ZipWith::<DmTensor<i32, _, _, _, m![{ Q<KvHeads> } % 4, { K<KvHeads> }]>>::words(
            |x, width| x.sub_sat(width),
        ),
        (
            positions.view(),
            width - 1,
            excess.view_mut().tile::<m![{ L }], 1, Of<KvHeads>>(NONE),
        ),
    );
}

/// Holds each row's position moved by `BY` as the bound of its visible keys.
pub fn bound_rows<const BY: i32, Chips: M + 'static, KvHeads: AxisName>(
    device: &mut Device,
    placed: &Placed<Chips, KvHeads>,
) -> Bound<Chips, KvHeads> {
    map(
        device,
        Map::<VrfTensor<i32, _, _, _, _>, Packets<m![{ Q<KvHeads> } % 4], m![1 # 8]>>::words(|x| {
            x.add(BY)
        }),
        placed.view(),
    )
}

/// Writes plane `.3`: how far each key of a span is past each row's bound.
pub fn limit_at<Chips: M + 'static, KvHeads: AxisName>(
    device: &mut Device,
    positions: &Positions<Chips, KvHeads>,
    rows: &Bound<Chips, KvHeads>,
    excess: &mut Excess<Chips, KvHeads>,
    plane: usize,
) {
    type Of<KvHeads> = m![{ L } = 1 #{!} ({ L }), { Q<KvHeads> } % 4, { K<KvHeads> }];

    zip_with(
        device,
        ZipWith::<DmTensor<i32, _, _, _, m![{ Q<KvHeads> } % 4, { K<KvHeads> }]>>::words(
            |x, rows| x.sub_sat(rows),
        ),
        (
            positions.view(),
            rows,
            excess.view_mut().tile::<m![{ L }], 1, Of<KvHeads>>(plane),
        ),
    );
}

/// Tags the keys past the bounds of plane `.1`.
pub fn hide_beyond<Groups: AxisName, Chips: M + 'static, KvHeads: AxisName>(
    device: &mut Device,
    excess: &Excess<Chips, KvHeads>,
    limit: usize,
) -> Hidden<Chips, KvHeads, Groups> {
    map(
        device,
        Map::<VrfTensor<i4, _, _, _, _>>::tags([
            Cmp::Greater(0i32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]),
        excess
            .view()
            .tile::<m![{ L }], 1, m![{ L } = 1 # ({ L }), { Q<KvHeads> } % 4, { K<KvHeads> }]>(
                limit,
            ),
    )
}

/// Holds how far each key is past the last live one, given positions `BY` ahead.
pub fn dead_distance<const BY: i32, Chips: M + 'static, KvHeads: AxisName>(
    device: &mut Device,
    shifted: &Spaced<Chips, KvHeads>,
) -> VrfTensor<i32, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4, 1 # 8]> {
    map(
        device,
        Map::<VrfTensor<i32, _, _, _, _>, Packets<m![{ K<KvHeads> } % 4], m![1 # 8]>>::words(|x| {
            x.sub_sat(BY)
        }),
        shifted.view(),
    )
}

/// Repeats each key's distance over its value channels.
pub fn dead_grid<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    device: &mut Device,
    distance: &VrfTensor<
        i32,
        Chips,
        Cluster<KvHeads>,
        Spread<KvHeads>,
        m![{ K<KvHeads> } % 4, 1 # 8],
    >,
    grid: &mut Channelled<Chips, KvHeads, Head>,
) {
    let mut zeros = Channelled::<Chips, KvHeads, Head>::new();
    contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        (Fill::<0>, zeros.view_mut()),
    );
    zip_with(
        device,
        ZipWith::<DmTensor<i32, _, _, _, m![{ K<KvHeads> } % 4, Head]>>::words(|x, distance| {
            x.add_sat(distance)
        }),
        (zeros.view(), distance, grid.view_mut()),
    );
}

/// Tags the value channels of keys past the last live one.
pub fn dead_tags<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    device: &mut Device,
    expanded: &Channelled<Chips, KvHeads, Head>,
) -> Dead<Chips, KvHeads, Head> {
    map(
        device,
        Map::<VrfTensor<i4, _, _, _, _>>::tags([
            Cmp::Greater(0i32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]),
        expanded.view(),
    )
}
