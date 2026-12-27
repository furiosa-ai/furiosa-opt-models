//! Which keys a query sees, as tags the vector engine reads.

use crate::ops::primitives::method::Main;
use crate::ops::primitives::{Map, ZipWith};
use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;

/// Gives every slice the key positions of a span.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SpreadPositions;

impl<Chips: M + 'static, KvHeads: AxisName>
    Module<(&Spaced<Chips, KvHeads>, &mut Positions<Chips, KvHeads>)> for SpreadPositions
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (spaced, positions): (&Spaced<Chips, KvHeads>, &mut Positions<Chips, KvHeads>),
    ) -> Self::Output {
        device
            .main
            .begin(spaced.view())
            .fetch::<m![1], m![{ K<KvHeads> } % 4]>()
            .switch::<Slices<KvHeads>, m![{ K<KvHeads> } / 4]>(SwitchConfig::Broadcast01 {
                slice1: HeadSlices::<KvHeads>::SIZE,
                slice0: 1,
                time0: 1,
            })
            .collect::<m![{ K<KvHeads> } / 4], m![{ K<KvHeads> } % 4 # 8]>()
            .commit_trim::<m![{ K<KvHeads> } % 4]>()
            .commit_view(positions.view_mut());
    }
}
/// Writes the plane under which every key of a span is visible.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LimitNone;

impl<Chips: M + 'static, KvHeads: AxisName>
    Module<(&Positions<Chips, KvHeads>, &mut Excess<Chips, KvHeads>)> for LimitNone
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (positions, excess): (&Positions<Chips, KvHeads>, &mut Excess<Chips, KvHeads>),
    ) -> Self::Output {
        type Of<KvHeads> = m![{ L } = 1 #{!} ({ L }), { Q<KvHeads> } % 4, { K<KvHeads> }];
        let width = Keys::<KvHeads>::SIZE as i32;
        ZipWith::<DmTensor<i32, _, _, _, m![{ Q<KvHeads> } % 4, { K<KvHeads> }]>>::on(
            Main,
            |x, width| x.sub_sat(width),
        )
        .forward(
            device,
            (
                positions.view(),
                width - 1,
                excess.view_mut().tile::<m![{ L }], 1, Of<KvHeads>>(NONE),
            ),
        );
    }
}
/// Holds each row's position moved by `BY` as the bound of its visible keys.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct BoundRows<const BY: i32>;

impl<Chips: M + 'static, KvHeads: AxisName, const BY: i32> Module<&Placed<Chips, KvHeads>>
    for BoundRows<BY>
{
    type Output = Bound<Chips, KvHeads>;

    fn forward(&self, device: &mut Device, placed: &Placed<Chips, KvHeads>) -> Self::Output {
        device
            .main
            .begin(placed.view())
            .fetch::<m![{ Q<KvHeads> } % 4], m![1 # 8]>()
            .collect::<m![{ Q<KvHeads> } % 4], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, BY)
            .vector_final()
            .to_vrf(&mut device.sub)
    }
}

/// Writes plane `.3`: how far each key of a span is past each row's bound.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LimitAt;

impl<Chips: M + 'static, KvHeads: AxisName>
    Module<(
        &Positions<Chips, KvHeads>,
        &Bound<Chips, KvHeads>,
        &mut Excess<Chips, KvHeads>,
        usize,
    )> for LimitAt
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (positions, rows, excess, plane): (
            &Positions<Chips, KvHeads>,
            &Bound<Chips, KvHeads>,
            &mut Excess<Chips, KvHeads>,
            usize,
        ),
    ) -> Self::Output {
        type Of<KvHeads> = m![{ L } = 1 #{!} ({ L }), { Q<KvHeads> } % 4, { K<KvHeads> }];

        ZipWith::<DmTensor<i32, _, _, _, m![{ Q<KvHeads> } % 4, { K<KvHeads> }]>>::on(
            Main,
            |x, rows| x.sub_sat(rows),
        )
        .forward(
            device,
            (
                positions.view(),
                rows,
                excess.view_mut().tile::<m![{ L }], 1, Of<KvHeads>>(plane),
            ),
        );
    }
}

/// Tags the keys past the bounds of plane `.1`.
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct HideBeyond<Groups>(PhantomData<fn() -> Groups>);

impl<Groups> HideBeyond<Groups> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<Groups> Default for HideBeyond<Groups> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>
    Module<(&Excess<Chips, KvHeads>, usize)> for HideBeyond<Groups>
{
    type Output = Hidden<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (excess, limit): (&Excess<Chips, KvHeads>, usize),
    ) -> Self::Output {
        Map::<VrfTensor<i4, _, _, _, _>>::tags([
            Cmp::Greater(0i32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ])
        .forward(
            device,
            excess
                .view()
                .tile::<m![{ L }], 1, m![{ L } = 1 # ({ L }), { Q<KvHeads> } % 4, { K<KvHeads> }]>(
                    limit,
                ),
        )
    }
}
/// Holds how far each key is past the last live one, given positions `BY` ahead.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DeadDistance<const BY: i32>;

impl<Chips: M + 'static, KvHeads: AxisName, const BY: i32> Module<&Spaced<Chips, KvHeads>>
    for DeadDistance<BY>
{
    type Output =
        VrfTensor<i32, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4, 1 # 8]>;

    fn forward(&self, device: &mut Device, shifted: &Spaced<Chips, KvHeads>) -> Self::Output {
        device
            .main
            .begin(shifted.view())
            .fetch::<m![{ K<KvHeads> } % 4], m![1 # 8]>()
            .collect::<m![{ K<KvHeads> } % 4], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, BY)
            .vector_final()
            .to_vrf(&mut device.sub)
    }
}

/// Repeats each key's distance over its value channels.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DeadGrid;

impl<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>
    Module<(
        &VrfTensor<i32, Chips, Cluster<KvHeads>, Spread<KvHeads>, m![{ K<KvHeads> } % 4, 1 # 8]>,
        &mut Channelled<Chips, KvHeads, Head>,
    )> for DeadGrid
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (distance, grid): (
            &VrfTensor<
                i32,
                Chips,
                Cluster<KvHeads>,
                Spread<KvHeads>,
                m![{ K<KvHeads> } % 4, 1 # 8],
            >,
            &mut Channelled<Chips, KvHeads, Head>,
        ),
    ) -> Self::Output {
        let mut zeros = Channelled::<Chips, KvHeads, Head>::new();
        zeros.view_mut().memset(0, &mut device.sub);
        ZipWith::<DmTensor<i32, _, _, _, m![{ K<KvHeads> } % 4, Head]>>::on(Main, |x, distance| {
            x.add_sat(distance)
        })
        .forward(device, (zeros.view(), distance, grid.view_mut()));
    }
}

/// Tags the value channels of keys past the last live one.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DeadTags;

impl<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>
    Module<&Channelled<Chips, KvHeads, Head>> for DeadTags
{
    type Output = Dead<Chips, KvHeads, Head>;

    fn forward(
        &self,
        device: &mut Device,
        expanded: &Channelled<Chips, KvHeads, Head>,
    ) -> Self::Output {
        Map::<VrfTensor<i4, _, _, _, _>>::tags([
            Cmp::Greater(0i32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ])
        .forward(device, expanded.view())
    }
}
