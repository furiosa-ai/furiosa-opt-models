//! A first peak of each query over a few keys of every slice.

use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub};
use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;
use crate::ops::primitives::fold::dot::products::{Products, Through};
use crate::ops::primitives::{Along, Fold, Main, Monoid, Packets};

/// Fills the operand registers with the first sixteen keys a slice holds of head `.1`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RegisterSample;

impl<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>
    Module<(&Key<Chips, KvHeads, Head>, usize)> for RegisterSample
{
    type Output = SampleRegister<Chips, KvHeads, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (keys, head): (&Key<Chips, KvHeads, Head>, usize),
    ) -> Self::Output {
        Contramap::<TrfTensor<_, _, _, _, _, _>, Direct<Sub>>::new().forward(
            device,
            keys.view()
                .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Keys % { SLICE_KEYS }, Head]>(
                    head,
                )
                .tile::<m![Keys % { SLICE_KEYS } / 16], 1, m![
                    KvHeads % 2 = 1 # 2,
                    Keys % { SLICE_KEYS } / 16 = 1 # { SLICE_KEYS / 16 },
                    Keys % 16,
                    Head
                ]>(0),
        )
    }
}

/// Scaled product of every query of a block with the sampled keys.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SampleScore;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        f32,
        (
            &Query<Chips, KvHeads, Groups, Head>,
            &SampleRegister<Chips, KvHeads, Head>,
        ),
    )> for SampleScore
{
    type Output = Sample<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (scale, (query, sample)): (
            f32,
            (
                &Query<Chips, KvHeads, Groups, Head>,
                &SampleRegister<Chips, KvHeads, Head>,
            ),
        ),
    ) -> Self::Output {
        type Stream<Groups, Head> = m![{ RowPair }, { RowGroup }, Groups, Head / 16];
        type Steps<Groups, Head> = m![{ Stream<Groups, Head> }, Keys % 16 / 8];
        type Sums<Groups> = m![{ RowPair }, { RowGroup }, Groups, Keys % 16 / 8];
        Fold::<
            { Monoid::Sum },
            Sample<Chips, KvHeads, Groups>,
            Products<
                Packets<m![{ RowPair }, Head / 16], m![Queries % 2, Head % 16]>,
                Packets<m![{ Stream<Groups, Head> }, Queries % 2], m![Head % 16]>,
                Packets<Steps<Groups, Head>, m![Queries % 2, Head % 16]>,
                Packets<Sums<Groups>, m![Queries % 2]>,
                Packets<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>,
            >,
        >::mapped(
            Through::<Stream<Groups, Head>>::new(SwitchConfig::Broadcast01 {
                slice1: Keys::SIZE / SLICE_KEYS,
                slice0: 1,
                time0: 8,
            }),
            LaneMode::Interleaved,
            |x| x.narrow().mul(scale).widen(),
        )
        .forward(device, (query.view(), sample, ()))
    }
}

/// Largest score of each query over a slice's sampled keys.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SamplePeak;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>
    Module<&Sample<Chips, KvHeads, Groups>> for SamplePeak
{
    type Output = Peak<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        sampled: &Sample<Chips, KvHeads, Groups>,
    ) -> Self::Output {
        type Order<Groups> =
            Packets<m![Groups, Queries % { TILE_ROWS }, Keys % 16 / 8], m![Keys % 8]>;
        type Rows<Groups> = m![Groups, Queries % { TILE_ROWS }];
        Fold::<
            { Monoid::Max },
            Peak<Chips, KvHeads, Groups>,
            Along<Keys, Order<Groups>, Rows<Groups>, m![1 # 2]>,
        >::on(Main, |x| x.narrow(), |x| x.pad())
        .forward(device, sampled.view())
    }
}
