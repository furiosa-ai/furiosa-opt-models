//! An FP8 contraction whose rows stay in their register, each with all its inputs, while the switch
//! brings every slice the weights of its group.
//!
//! - It reduces all inputs itself and leaves the vector engine free: `Sub` runs the passes around it
//!   while `Main` multiplies.
//! - Its sums are of codes. [`Descale`] gives their values.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Contract, FP8_BYTES};
use crate::Module;
use crate::ops::primitives::method::TRF;
use crate::ops::primitives::method::{Main, Switch};
use crate::tensor::map::{ConstMapping, SizeOf};

/// All inputs of a slice's rows: a ring's slices hold `Low` of them each.
type Inputs<RowGroups, Low, Ring> = Pair<RowGroups, m![{ Low } / 32, { Ring }, { Low } % 32]>;

impl<Chips, RowCluster, Cluster, RowGroup, Group, RowSlices, Ring, Lane, RowGroups, Low, Out>
    Module<(
        &TrfTensor<
            f8e4m3,
            Chips,
            RowCluster,
            Pair<RowGroup, RowSlices>,
            Lane,
            Inputs<RowGroups, Low, Ring>,
        >,
        &DmTensor<f8e4m3, Chips, Cluster, Pair<Group, Ring>, Pair<Out, Low>>,
    )>
    for Contract<
        DmTensor<f32, Chips, Cluster, Pair<Group, RowSlices>, Pair<Out, Pair<RowGroups, Lane>>>,
        Switch<Main>,
    >
where
    Chips: M,
    RowCluster: M,
    Cluster: M,
    RowGroup: M + 'static,
    Group: M + 'static,
    RowSlices: M + 'static,
    Ring: M + 'static,
    Lane: ConstMapping + 'static,
    RowGroups: M + 'static,
    Low: M + 'static,
    Out: M + 'static,
{
    type Output =
        DmTensor<f32, Chips, Cluster, Pair<Group, RowSlices>, Pair<Out, Pair<RowGroups, Lane>>>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, codes): (
            &TrfTensor<
                f8e4m3,
                Chips,
                RowCluster,
                Pair<RowGroup, RowSlices>,
                Lane,
                Inputs<RowGroups, Low, Ring>,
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

/// Sums of codes as values, each times its row's and its output's scale, in place `slot`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Descale<Dst>(PhantomData<fn() -> Dst>);

impl<Dst> Descale<Dst> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

type Sums<Chips, Cluster, Slice, Out, RowGroups, Lane> =
    DmTensor<f32, Chips, Cluster, Slice, Pair<Out, Pair<RowGroups, Lane>>>;

impl<
    Chips,
    Cluster,
    Slice,
    ScaleCluster,
    ScaleSlice,
    RowScale,
    OutScale,
    Out,
    RowGroups,
    Lane,
    Slots,
    Elem,
>
    Module<(
        DmTensor<bf16, Chips, Cluster, Slice, Pair<Slots, Elem>>,
        usize,
        (
            &Sums<Chips, Cluster, Slice, Out, RowGroups, Lane>,
            &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, RowScale>,
            &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, OutScale>,
        ),
    )> for Descale<DmTensor<bf16, Chips, Cluster, Slice, Pair<Slots, Elem>>>
where
    Chips: M,
    Cluster: M,
    Slice: M,
    ScaleCluster: M,
    ScaleSlice: M,
    RowScale: M,
    OutScale: M,
    Out: M + 'static,
    RowGroups: M + 'static,
    Lane: M + 'static,
    Slots: M + 'static,
    Elem: M + 'static,
{
    type Output = DmTensor<bf16, Chips, Cluster, Slice, Pair<Slots, Elem>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, slot, (sums, rows, outputs)): (
            DmTensor<bf16, Chips, Cluster, Slice, Pair<Slots, Elem>>,
            usize,
            (
                &Sums<Chips, Cluster, Slice, Out, RowGroups, Lane>,
                &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, RowScale>,
                &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, OutScale>,
            ),
        ),
    ) -> Self::Output {
        const {
            assert!(
                Cluster::SIZE == ScaleCluster::SIZE && Slice::SIZE == ScaleSlice::SIZE,
                "sums and their scales lie on the same slices"
            );
        }
        // SAFETY: as many clusters and slices, under the names the scales have.
        let (sums, places) = unsafe {
            (
                (sums.view())
                    .reshape::<Chips, ScaleCluster, ScaleSlice, Pair<Out, Pair<RowGroups, Lane>>>(),
                (dst.view_mut()).reshape::<Chips, ScaleCluster, ScaleSlice, Pair<Slots, Elem>>(),
            )
        };
        let place = places.tile::<Slots, 1, m![1 #{!} ({ Symbol<SizeOf<Slots>> }), { Elem }]>(slot);
        device
            .sub
            .begin(sums)
            .fetch::<m![{ Out }, { RowGroups }], Lane>()
            .collect::<m![{ Out }, { RowGroups }], Lane>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Out }, { RowGroups }, { Lane } / 4], m![{ Lane } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), outputs)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), rows)
            .vector_widen_concat::<m![{ Out }, { RowGroups }], Lane>()
            .vector_final()
            .cast::<bf16, m![{ Lane } # 16]>()
            .transpose::<m![{ Out } / 4, { RowGroups }, { Lane }], m![{ Out } % 4 # 16]>()
            .commit_trim::<m![{ Out } % 4]>()
            .commit_view(place);
        dst
    }
}

impl<
    Chips,
    Cluster,
    Slice,
    ScaleCluster,
    ScaleSlice,
    RowScale,
    OutScale,
    Out,
    RowGroups,
    Lane,
    Elem,
>
    Module<(
        &Sums<Chips, Cluster, Slice, Out, RowGroups, Lane>,
        &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, RowScale>,
        &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, OutScale>,
    )> for Descale<DmTensor<bf16, Chips, Cluster, Slice, Elem>>
where
    Chips: M,
    Cluster: M,
    Slice: M,
    ScaleCluster: M,
    ScaleSlice: M,
    RowScale: M,
    OutScale: M,
    Out: M + 'static,
    RowGroups: M + 'static,
    Lane: M + 'static,
    Elem: M + 'static,
{
    type Output = DmTensor<bf16, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        scaled: (
            &Sums<Chips, Cluster, Slice, Out, RowGroups, Lane>,
            &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, RowScale>,
            &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, OutScale>,
        ),
    ) -> Self::Output {
        type Slot<X, C, S, E> = DmTensor<bf16, X, C, S, Pair<m![1], E>>;
        let values = Descale::<Slot<Chips, Cluster, Slice, Elem>>::new().forward(
            device,
            (Slot::<Chips, Cluster, Slice, Elem>::new(), 0, scaled),
        );
        // SAFETY: one slot is the whole.
        unsafe { values.reshape() }
    }
}
