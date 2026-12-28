//! Query-key scores and their peaks.

use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{Along, Contramap};
use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;
use crate::ops::primitives::Fold;
use crate::ops::primitives::Monoid;
use crate::ops::primitives::Packets;
use crate::ops::primitives::fold::dot::products::{Plain, Products, Through};

/// Fills the operand registers with query block `.1`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RegisterQueries;

impl<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(&Queried<Chips, QAxis, KvHeads, Groups, Head>, usize)> for RegisterQueries
{
    type Output = QueryRegister<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (queries, block): (&Queried<Chips, QAxis, KvHeads, Groups, Head>, usize),
    ) -> Self::Output {
        Contramap::<TrfTensor<_, _, _, _, _, _>, Direct<Sub>>::new().forward(
            device,
            queries
                .view()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockRows<QAxis, KvHeads, Groups, Head>>(
                    block,
                ),
        )
    }
}

/// Multiplies every key of a span by the resident queries.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Score;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &Key<Chips, KvHeads, Head>,
        &QueryRegister<Chips, KvHeads, Groups, Head>,
    )> for Score
{
    type Output = Scores<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (key, queries): (
            &Key<Chips, KvHeads, Head>,
            &QueryRegister<Chips, KvHeads, Groups, Head>,
        ),
    ) -> Self::Output {
        Fold::<
            { Monoid::Sum },
            DmTensor<f32, _, _, _, _>,
            Products<
                Packets<m![Head / 8], m![{ K<KvHeads> } % 4, Head % 8]>,
                Packets<
                    m![{ K<KvHeads> } / 4, Head / 8, { K<KvHeads> } % 4 / 2],
                    m![{ K<KvHeads> } % 2, Head % 8],
                >,
                Packets<
                    m![{ K<KvHeads> } / 4, Head / 8, { Q<KvHeads> } % 4 / 2],
                    m![{ K<KvHeads> } % 4, Head % 8],
                >,
                Packets<m![{ K<KvHeads> } / 4, { Q<KvHeads> } % 4 / 2], m![{ K<KvHeads> } % 4]>,
                Packets<
                    m![{ K<KvHeads> } / 4, { Q<KvHeads> } % 4 / 2, { Q<KvHeads> } % 2, Groups],
                    m![{ K<KvHeads> } % 4 # 8],
                    m![{ K<KvHeads> } % 4],
                >,
            >,
        >::products(
            Through::<m![{ K<KvHeads> } / 4, Head / 8]>::new(SwitchConfig::Broadcast01 {
                slice1: Keys::<KvHeads>::SIZE / 4,
                slice0: 1,
                time0: Head::SIZE / 8,
            }),
            LaneMode::Sequential,
            Plain,
        )
        .forward(&mut *device, (key.view(), queries, ()))
    }
}

/// Largest scaled score of each query over the keys it sees.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Peaks;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>
    Module<(
        f32,
        (
            &Scores<Chips, KvHeads, Groups>,
            &Hidden<Chips, KvHeads, Groups>,
        ),
    )> for Peaks
{
    type Output = Peak<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (scale, (scores, hidden)): (
            f32,
            (
                &Scores<Chips, KvHeads, Groups>,
                &Hidden<Chips, KvHeads, Groups>,
            ),
        ),
    ) -> Self::Output {
        type Rows<KvHeads, Groups> = m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2];
        Fold::<
            { Monoid::Max },
            DmTensor<f32, _, _, _, _>,
            Along<
                Keys<KvHeads>,
                Packets<m![{ Rows<KvHeads, Groups> }, { K<KvHeads> } / 8], m![{ K<KvHeads> } % 8]>,
                Rows<KvHeads, Groups>,
                m![1 # 2],
            >,
        >::on(
            Main,
            |x| {
                x.select(HIDDEN, const { f32::from_bits(LOWEST) })
                    .narrow()
                    .mul(scale)
            },
            |peak| peak.pad(),
        )
        .forward(device, ((scores.view(), hidden), ()))
    }
}
