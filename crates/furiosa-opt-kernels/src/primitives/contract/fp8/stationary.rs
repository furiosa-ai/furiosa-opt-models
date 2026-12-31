//! Rows that stay in registers while the weights pass the switch: a ring's slices hold a part of
//! the inputs each, and the sums stay unscaled.

use furiosa_opt_std::prelude::*;

use super::FP8_BYTES;
use crate::primitives::Command;
use crate::primitives::contract::Contract;
use crate::primitives::hardware::engine::{TRF, Transport};

impl<Chips, RowCluster, Cluster, RowGroup, Group, RowSlices, Ring, Lane, RowGroups, Low, Out>
    Command<(
        &TrfTensor<
            f8e4m3,
            Chips,
            RowCluster,
            Pair<RowGroup, RowSlices>,
            Lane,
            Pair<RowGroups, m![{ Low } / 32, { Ring }, { Low } % 32]>,
        >,
        &DmTensor<f8e4m3, Chips, Cluster, Pair<Group, Ring>, Pair<Out, Low>>,
    )>
    for Contract<
        DmTensor<f32, Chips, Cluster, Pair<Group, RowSlices>, Pair<Out, Pair<RowGroups, Lane>>>,
        { Transport::Switch(Tu::Main) },
    >
where
    Chips: M,
    RowCluster: M,
    Cluster: M,
    RowGroup: M + 'static,
    Group: M + 'static,
    RowSlices: M + 'static,
    Ring: M + 'static,
    Lane: M + 'static,
    RowGroups: M + 'static,
    Low: M + 'static,
    Out: M + 'static,
{
    type Output =
        DmTensor<f32, Chips, Cluster, Pair<Group, RowSlices>, Pair<Out, Pair<RowGroups, Lane>>>;

    fn execute(
        self,
        device: &mut Device,
        (rows, codes): (
            &TrfTensor<
                f8e4m3,
                Chips,
                RowCluster,
                Pair<RowGroup, RowSlices>,
                Lane,
                Pair<RowGroups, m![{ Low } / 32, { Ring }, { Low } % 32]>,
            >,
            &DmTensor<f8e4m3, Chips, Cluster, Pair<Group, Ring>, Pair<Out, Low>>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Lane::SIZE == 8 && RowGroups::SIZE == 2,
                "a flit of weights meets two groups of 8 rows, the multipliers' whole width"
            );
            assert!(
                Lane::SIZE * RowGroups::SIZE * Low::SIZE * Ring::SIZE * FP8_BYTES <= TRF,
                "a slice's rows with all their inputs exceed the register"
            );
            assert!(
                RowCluster::SIZE == Cluster::SIZE
                    && RowGroup::SIZE == Group::SIZE
                    && RowSlices::SIZE == Ring::SIZE,
                "a group's slices hold its weights and its rows alike"
            );
        }
        // SAFETY: as many clusters and groups, a slice's bytes in place.
        let codes = unsafe {
            (codes.view()).reshape::<Chips, RowCluster, Pair<RowGroup, Ring>, Pair<Out, Low>>()
        };
        let sums: DmTensor<
            f32,
            Chips,
            RowCluster,
            Pair<RowGroup, RowSlices>,
            Pair<Out, Pair<RowGroups, Lane>>,
        > = device
            .main
            .begin(codes)
            .fetch::<m![{ Out }, { Low } / 32], m![{ Low } % 32]>()
            .switch::<Pair<RowGroup, RowSlices>, m![{ Out }, { Low } / 32, { Ring }]>(
                SwitchConfig::Broadcast1 {
                    slice1: Ring::SIZE,
                    slice0: 1,
                },
            )
            .collect::<m![{ Out }, { Low } / 32, { Ring }], m![{ Low } % 32]>()
            .contract_outer::<
                m![{ Out }, { Low } / 32, { Ring } / 2, { RowGroups }],
                m![{ Ring } % 2, { Low } % 32],
                _,
                _,
                _,
            >(rows)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Out }, { RowGroups }]>()
            .contract_lane::<m![{ Out }, { RowGroups }], Lane>(LaneMode::Interleaved)
            .commit_trim::<Lane>()
            .commit();
        // SAFETY: as many clusters and groups, under the names their weights have.
        unsafe { sums.reshape() }
    }
}
