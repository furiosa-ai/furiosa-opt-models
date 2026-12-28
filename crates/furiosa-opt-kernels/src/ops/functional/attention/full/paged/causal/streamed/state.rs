//! A block's running peak and unnormalized products across spans.

use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{Contramap, ZipWith};
use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;

/// Holds the running peaks of block `.1` as a vector operand.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct HeldPeak;

impl<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName>
    Module<(&Peaks<Chips, QAxis, KvHeads, Groups>, usize)> for HeldPeak
{
    type Output = Top<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (peaks, block): (&Peaks<Chips, QAxis, KvHeads, Groups>, usize),
    ) -> Self::Output {
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(
            device,
            peaks
                .view()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockPeak<QAxis, KvHeads, Groups>>(block),
        )
    }
}

/// Keeps a block's peaks as its running ones.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct KeepPeak;

impl<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName>
    Module<(
        &Peak<Chips, KvHeads, Groups>,
        &mut Peaks<Chips, QAxis, KvHeads, Groups>,
        usize,
    )> for KeepPeak
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (peak, peaks, block): (
            &Peak<Chips, KvHeads, Groups>,
            &mut Peaks<Chips, QAxis, KvHeads, Groups>,
            usize,
        ),
    ) -> Self::Output {
        Contramap::<
            DmTensor<_, _, _, _, m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, 1 # 2]>,
            Direct<Main>,
        >::new()
        .forward(
            device,
            (
                peak.view(),
                peaks
                    .view_mut()
                    .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockPeakSlot<QAxis, KvHeads, Groups>>(
                        block,
                    ),
            ),
        );
    }
}
/// Raises a block's peaks to at least the running ones.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RaisePeak;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>
    Module<(&Peak<Chips, KvHeads, Groups>, &Top<Chips, KvHeads, Groups>)> for RaisePeak
{
    type Output = Peak<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (peak, held): (&Peak<Chips, KvHeads, Groups>, &Top<Chips, KvHeads, Groups>),
    ) -> Self::Output {
        ZipWith::<Self::Output>::eights(Main, |x, held| x.plain().max(held))
            .forward(device, (peak.view(), held))
    }
}

/// Factor `exp(running - raised)` of what block `.1` summed so far.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DecayPeak;

impl<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName>
    Module<(
        &Peaks<Chips, QAxis, KvHeads, Groups>,
        usize,
        &Top<Chips, KvHeads, Groups>,
    )> for DecayPeak
{
    type Output = Peak<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (peaks, block, top): (
            &Peaks<Chips, QAxis, KvHeads, Groups>,
            usize,
            &Top<Chips, KvHeads, Groups>,
        ),
    ) -> Self::Output {
        ZipWith::<Self::Output>::on(Main, |x, top| x.sub(top).exp()).forward(
            device,
            (
                peaks
                    .view()
                    .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockPeak<QAxis, KvHeads, Groups>>(block),
                top,
            ),
        )
    }
}

/// Holds a factor a row as a vector operand.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ShareOperand;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName> Module<&Peak<Chips, KvHeads, Groups>>
    for ShareOperand
{
    type Output = Share<Chips, KvHeads, Groups>;

    fn forward(&self, device: &mut Device, kept: &Peak<Chips, KvHeads, Groups>) -> Self::Output {
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, kept.view())
    }
}

/// Running products of block `.1`, times a factor a row.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DecayProduct;

impl<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &Products<Chips, QAxis, KvHeads, Groups, Head>,
        usize,
        &Share<Chips, KvHeads, Groups>,
    )> for DecayProduct
{
    type Output = Product<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (products, block, share): (
            &Products<Chips, QAxis, KvHeads, Groups, Head>,
            usize,
            &Share<Chips, KvHeads, Groups>,
        ),
    ) -> Self::Output {
        ZipWith::<Self::Output>::on(Main, |x, share| x.mul(share))
        .forward(
            device,
            (
                products
                    .view()
                    .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockProduct<QAxis, KvHeads, Groups, Head>>(block),
                share,
            ),
        )
    }
}
