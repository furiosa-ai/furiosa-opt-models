//! A first peak of each query over a few keys of every slice.

use crate::primitives::contract::Nest;
use crate::primitives::hardware::ve::{Packets, Routed};
use crate::primitives::reduce::Along;
use crate::primitives::{Contract, Monoid, Reduce, Transport, contract, contramap, reduce};
use furiosa_opt_std::prelude::*;

use super::*;

/// Fills the operand registers with the first sixteen keys a slice holds of head `.1`.
pub fn register_sample<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    device: &mut Device,
    keys: &Key<Chips, KvHeads, Head>,
    head: usize,
) -> SampleRegister<Chips, KvHeads, Head> {
    contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        keys.view()
            .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Keys % { SLICE_KEYS }, Head]>(head)
            .tile::<m![Keys % { SLICE_KEYS } / 16], 1, m![
                KvHeads % 2 = 1 # 2,
                Keys % { SLICE_KEYS } / 16 = 1 # { SLICE_KEYS / 16 },
                Keys % 16,
                Head
            ]>(0),
    )
}

/// Scaled product of every query of a block with the sampled keys.
pub fn sample_score<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    scale: f32,
    (query, sample): (
        &Query<Chips, KvHeads, Groups, Head>,
        &SampleRegister<Chips, KvHeads, Head>,
    ),
) -> Sample<Chips, KvHeads, Groups> {
    type Stream<Groups, Head> = m![{ RowPair }, { RowGroup }, Groups, Head / 16];
    type Steps<Groups, Head> = m![{ Stream<Groups, Head> }, Keys % 16 / 8];
    type Sums<Groups> = m![{ RowPair }, { RowGroup }, Groups, Keys % 16 / 8];
    contract(
        device,
        Contract::<
            Sample<Chips, KvHeads, Groups>,
            { Transport::Switch(Tu::Main) },
            Nest<
                Routed<
                    Stream<Groups, Head>,
                    Packets<
                        m![{ Stream<Groups, Head> }, Queries % 2],
                        m![Head % 16],
                        m![Head % 16],
                        m![{ RowPair }, Head / 16],
                        m![Queries % 2, Head % 16],
                    >,
                >,
                Packets<Steps<Groups, Head>, m![Queries % 2, Head % 16]>,
                Packets<Sums<Groups>, m![Queries % 2]>,
                Packets<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.plain().narrow().mul(scale).widen()
        }),
        (
            (
                query.view(),
                SwitchConfig::Broadcast01 {
                    slice1: Keys::SIZE / SLICE_KEYS,
                    slice0: 1,
                    time0: 8,
                },
            ),
            sample,
            (),
        ),
    )
}

/// Largest score of each query over a slice's sampled keys.
pub fn sample_peak<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    sampled: &Sample<Chips, KvHeads, Groups>,
) -> Peak<Chips, KvHeads, Groups> {
    type Order<Groups> = Packets<m![Groups, Queries % { TILE_ROWS }, Keys % 16 / 8], m![Keys % 8]>;
    type Rows<Groups> = m![Groups, Queries % { TILE_ROWS }];
    reduce(
        device,
        Reduce::<
            { Monoid::Max },
            Peak<Chips, KvHeads, Groups>,
            Along<Keys, Order<Groups>, Rows<Groups>, m![1 # 2]>,
        >::on(|x| x.narrow(), |x| x.pad()),
        sampled.view(),
    )
}
