//! Query-key scores and their peaks.

use crate::primitives::contract::Nest;
use crate::primitives::hardware::ve::{Packets, Routed};
use crate::primitives::reduce::Along;
use crate::primitives::{Contract, Monoid, Reduce, Transport, contract, contramap, reduce};
use furiosa_opt_std::prelude::*;

use super::*;

/// Fills the operand registers with query block `.1`.
pub fn register_queries<
    Chips: M + 'static,
    QAxis: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    device: &mut Device,
    queries: &Queried<Chips, QAxis, KvHeads, Groups, Head>,
    block: usize,
) -> QueryRegister<Chips, KvHeads, Groups, Head> {
    contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        queries
            .view()
            .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockRows<QAxis, KvHeads, Groups, Head>>(block),
    )
}

/// Multiplies every key of a span by the resident queries.
pub fn score<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    key: &Key<Chips, KvHeads, Head>,
    queries: &QueryRegister<Chips, KvHeads, Groups, Head>,
) -> Scores<Chips, KvHeads, Groups> {
    contract(
        &mut *device,
        Contract::<
            DmTensor<f32, _, _, _, _>,
            { Transport::Switch(Tu::Main) },
            Nest<
                Routed<
                    m![{ K<KvHeads> } / 4, Head / 8],
                    Packets<
                        m![{ K<KvHeads> } / 4, Head / 8, { K<KvHeads> } % 4 / 2],
                        m![{ K<KvHeads> } % 2, Head % 8],
                        m![{ K<KvHeads> } % 2, Head % 8],
                        m![Head / 8],
                        m![{ K<KvHeads> } % 4, Head % 8],
                    >,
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
        >::new(LaneMode::Sequential),
        (
            (
                key.view(),
                SwitchConfig::Broadcast01 {
                    slice1: Keys::<KvHeads>::SIZE / 4,
                    slice0: 1,
                    time0: Head::SIZE / 8,
                },
            ),
            queries,
            (),
        ),
    )
}

/// Largest scaled score of each query over the keys it sees.
pub fn visible_peaks<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    scale: f32,
    (scores, hidden): (
        &Scores<Chips, KvHeads, Groups>,
        &Hidden<Chips, KvHeads, Groups>,
    ),
) -> Peak<Chips, KvHeads, Groups> {
    type Rows<KvHeads, Groups> = m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2];
    reduce(
        device,
        Reduce::<
            { Monoid::Max },
            DmTensor<f32, _, _, _, _>,
            Along<
                Keys<KvHeads>,
                Packets<m![{ Rows<KvHeads, Groups> }, { K<KvHeads> } / 8], m![{ K<KvHeads> } % 8]>,
                Rows<KvHeads, Groups>,
                m![1 # 2],
            >,
        >::untagged(
            |x| {
                x.tagged(hidden)
                    .select(HIDDEN, const { f32::from_bits(LOWEST) })
                    .narrow()
                    .mul(scale)
            },
            |peak| peak.pad(),
        ),
        scores.view(),
    )
}
