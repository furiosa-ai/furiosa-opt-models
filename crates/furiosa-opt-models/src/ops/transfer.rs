//! Generic tensor transfers over arbitrary 5-level mappings, parameterized by `(Dst, Method)`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

pub use indexed::{Gather, PosDomain, Scatter};
pub use map::{AxisFactor, ConstAtom, ConstMap, ConstMapping, SizeOf};
pub use peer::{ChipPermutation, Cross4, Peer, PermutationSpec, RevRing4, Ring4, Swap2, Swap4};
pub use quantize::QuantCodes;
pub use route::{AlignSlice, Route, route, switch_config};
pub use slot::check_slot;
pub use tile::{LeadingAxis, TrfElemSplit, trf_chunk_valid};

use crate::Op;
use crate::ops::method::{Direct, Main, Pdma, Sub, Tdma, TensorUnit, TransferMethod};
use crate::ops::scaled::{ScaleFormat, Scaled};
use crate::specialize::{SLICES, TRF, VRF};
use crate::tensor::mapping::Packet;

mod collective;
pub mod indexed;
pub mod map;
pub mod peer;
mod quantize;
pub mod route;
mod slot;
mod switch;
mod tile;

/// Generic transfer operator moving a source tensor into destination `Dst` under `Method`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Transfer<Dst, Method: TransferMethod>(PhantomData<fn() -> (Dst, Method)>);

impl<Dst, Method: TransferMethod> Transfer<Dst, Method> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<SrcC, SrcS, DstC, DstS, F, Method> Op<&Scaled<SrcC, SrcS, F>>
    for Transfer<Scaled<DstC, DstS, F>, Method>
where
    F: ScaleFormat,
    Method: TransferMethod,
    Transfer<DstC, Method>: for<'a> Op<&'a SrcC, Output = DstC>,
    Transfer<DstS, Method>: for<'a> Op<&'a SrcS, Output = DstS>,
{
    type Output = Scaled<DstC, DstS, F>;

    fn forward(&self, device: &mut Device, input: &Scaled<SrcC, SrcS, F>) -> Self::Output {
        let codes = Op::forward(&Transfer::<DstC, Method>::new(), device, &input.codes);
        let scales = Op::forward(&Transfer::<DstS, Method>::new(), device, &input.scales);
        Scaled::new(codes, scales)
    }
}

impl<'a, SrcC, SrcS, DstC, DstS, F, U> Op<(&'a Scaled<SrcC, SrcS, F>, usize)>
    for Transfer<Scaled<DstC, DstS, F>, Direct<U>>
where
    F: ScaleFormat,
    U: TensorUnit,
    Transfer<DstC, Direct<U>>: Op<(&'a SrcC, usize), Output = DstC>,
    Transfer<DstS, Direct<U>>: Op<(&'a SrcS, usize), Output = DstS>,
{
    type Output = Scaled<DstC, DstS, F>;

    fn forward(
        &self,
        device: &mut Device,
        (input, index): (&'a Scaled<SrcC, SrcS, F>, usize),
    ) -> Self::Output {
        let codes = Op::forward(
            &Transfer::<DstC, Direct<U>>::new(),
            device,
            (&input.codes, index),
        );
        let scales = Op::forward(
            &Transfer::<DstS, Direct<U>>::new(),
            device,
            (&input.scales, index),
        );
        Scaled::new(codes, scales)
    }
}

impl<D, SrcChips, SrcElem, DstChips, DstElem> Op<&HbmTensor<D, SrcChips, SrcElem>>
    for Transfer<HbmTensor<D, DstChips, DstElem>, Tdma>
where
    D: MaterializableScalar,
    SrcChips: M,
    SrcElem: M,
    DstChips: M,
    DstElem: M,
{
    type Output = HbmTensor<D, DstChips, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, SrcChips, SrcElem>,
    ) -> Self::Output {
        let mut dst = HbmTensor::new();
        input.view().to_hbm_view(&mut device.tdma, dst.view_mut());
        dst
    }
}

impl<D, Chips, HbmElem, Cluster, Slice, Elem> Op<&HbmTensor<D, Chips, HbmElem>>
    for Transfer<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    HbmElem: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, HbmElem>) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        input.to_dm(&mut device.tdma)
    }
}

impl<D, const N: usize, A, HbmElem, Cluster, Slice, Elem> Op<&HbmTensor<D, Broadcast<N>, HbmElem>>
    for Transfer<DmTensor<D, Symbol<A>, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    A: AxisName,
    HbmElem: ConstMapping,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Symbol<A>, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, Broadcast<N>, HbmElem>,
    ) -> Self::Output {
        const {
            assert!(
                N >= 2 && A::SIZE == N,
                "Broadcast<N> HBM -> sharded DM read requires matching chip count"
            );
        }
        check_dm_bounds::<Cluster, Slice>();
        if const { HbmElem::MAP.contains_map(Symbol::<A>::MAP) } {
            let mut dst = DmTensor::new();
            input.view().to_dm_view(&mut device.tdma, dst.view_mut());
            dst
        } else {
            // SAFETY: equal chip counts; Broadcast<N> HBM already replicates HbmElem on every chip.
            unsafe { input.view().reshape::<Symbol<A>, HbmElem>() }.to_dm(&mut device.tdma)
        }
    }
}

impl<D, Chips, Cluster, Slice, Elem, HbmElem> Op<&DmTensor<D, Chips, Cluster, Slice, Elem>>
    for Transfer<HbmTensor<D, Chips, HbmElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    Elem: M,
    HbmElem: M,
{
    type Output = HbmTensor<D, Chips, HbmElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, Cluster, Slice, Elem>,
    ) -> Self::Output {
        input.to_hbm(&mut device.tdma)
    }
}

impl<D, SrcChips, SrcCluster, SrcSlice, SrcElem, DstChips, DstCluster, DstSlice, DstElem>
    Op<&DmTensor<D, SrcChips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<DmTensor<D, DstChips, DstCluster, DstSlice, DstElem>, Tdma>
where
    D: MaterializableScalar,
    SrcChips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcElem: M,
    DstChips: M,
    DstCluster: M,
    DstSlice: M,
    DstElem: M,
{
    type Output = DmTensor<D, DstChips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, SrcChips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        check_dm_bounds::<DstCluster, DstSlice>();
        input.to_dm(&mut device.tdma)
    }
}

impl<'a, 'b, D, Chips, SrcCluster, SrcSlice, SrcElem, DstCluster, DstSlice, Outer, InnerElem>
    Op<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
        &'b DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    )> for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, InnerElem>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcElem: M,
    DstCluster: M,
    DstSlice: M,
    Outer: M,
    InnerElem: M,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, InnerElem>>;

    fn forward(
        &self,
        device: &mut Device,
        (first, second): (
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
            &'b DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Outer::SIZE == 2,
                "2-input DM pair-concat requires a size-2 leading destination axis"
            );
        }
        check_dm_bounds::<DstCluster, DstSlice>();
        let mut dst: Self::Output = DmTensor::new();
        first.view().to_dm_view(
            &mut device.tdma,
            dst.view_mut()
                .tile::<Outer, 1, m![1 #{!} 2, { InnerElem }]>(0),
        );
        second.view().to_dm_view(
            &mut device.tdma,
            dst.view_mut()
                .tile::<Outer, 1, m![1 #{!} 2, { InnerElem }]>(1),
        );
        dst
    }
}

impl<D: RuntimeScalar> Op<&HbmScalar<D>> for Transfer<D, Tdma> {
    type Output = D;

    fn forward(&self, device: &mut Device, input: &HbmScalar<D>) -> Self::Output {
        input.to_spm(&mut device.tdma)
    }
}

impl<D, Chips, Elem> Op<&HbmTensor<D, Chips, Elem>> for Transfer<D, Tdma>
where
    D: RuntimeScalar<Storage = D> + MaterializableScalar,
    Chips: M,
    Elem: M,
{
    type Output = D;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, Elem>) -> Self::Output {
        input.view().to_spm(&mut device.tdma)
    }
}

impl<D, Chips, Cluster, Slice, SrcElem, Pe, DstElem>
    Op<&DmTensor<D, Chips, Cluster, Slice, SrcElem>>
    for Transfer<SpmTensor<D, Chips, Cluster, Pe, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    Pe: M,
    DstElem: M,
{
    type Output = SpmTensor<D, Chips, Cluster, Pe, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        input.to_spm(&mut device.tdma)
    }
}

impl<D, Chips, Cluster, Pe, SrcElem, Slice, DstElem> Op<&SpmTensor<D, Chips, Cluster, Pe, SrcElem>>
    for Transfer<DmTensor<D, Chips, Cluster, Slice, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Pe: M,
    SrcElem: M,
    Slice: M,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &SpmTensor<D, Chips, Cluster, Pe, SrcElem>,
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        input.to_dm(&mut device.tdma)
    }
}

impl<D, SrcChips, SrcElem, DstChips, DstElem> Op<&HbmTensor<D, SrcChips, SrcElem>>
    for Transfer<HbmTensor<D, DstChips, DstElem>, Pdma>
where
    D: MaterializableScalar,
    SrcChips: M,
    SrcElem: M,
    DstChips: M,
    DstElem: M,
{
    type Output = HbmTensor<D, DstChips, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, SrcChips, SrcElem>,
    ) -> Self::Output {
        let mut dst = HbmTensor::new();
        input.view().to_hbm_view(&mut device.pdma, dst.view_mut());
        dst
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, Lane, TrfElem>
    Op<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, TrfElem>, Direct<Sub>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: M,
    DstSlice: M,
    SrcElem: ConstMapping,
    Lane: ConstMapping,
    TrfElem: ConstMapping,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, TrfElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE && SrcSlice::SIZE == DstSlice::SIZE,
                "Direct Dm -> Trf cluster and slice counts must match"
            );
        }
        // SAFETY: equivalent physical cluster/slice counts; preserves per-slice data ownership.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, DstSlice, SrcElem>()
        };
        direct_to_trf(&mut device.sub, view)
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, Scales, Format, Lane, TrfElem>
    Op<&Scaled<DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, Scales, Format>>
    for Transfer<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, TrfElem>, Direct<Sub>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: M,
    DstSlice: M,
    SrcElem: ConstMapping,
    Format: ScaleFormat,
    Lane: ConstMapping,
    TrfElem: ConstMapping,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, TrfElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Scaled<DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, Scales, Format>,
    ) -> Self::Output {
        Op::forward(self, device, &input.codes)
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, Lane, TrfElem>
    Op<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, TrfElem>, Direct<Main>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: M,
    DstSlice: M,
    SrcElem: ConstMapping,
    Lane: ConstMapping,
    TrfElem: ConstMapping,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, TrfElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE && SrcSlice::SIZE == DstSlice::SIZE,
                "Direct Dm -> Trf cluster and slice counts must match"
            );
        }
        // SAFETY: equivalent physical cluster/slice counts; preserves per-slice data ownership.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, DstSlice, SrcElem>()
        };
        direct_to_trf(&mut device.main, view)
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, DstElem>
    Op<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>, Direct<Sub>>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: M,
    DstSlice: M,
    SrcElem: M,
    DstElem: M,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE
                    && SrcSlice::SIZE == DstSlice::SIZE
                    && SrcElem::SIZE == DstElem::SIZE,
                "Direct Dm -> Vrf cluster, slice, and element counts must match"
            );
        }
        check_vrf::<D, DstElem>();
        // SAFETY: equivalent physical cluster/slice/element counts; preserves per-slice elements.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, DstSlice, DstElem>()
        };
        device
            .sub
            .begin(view)
            .fetch::<m![{ DstElem } / ({ Symbol<Packet<D>> })], m![{ DstElem } % ({ Symbol<Packet<D>> })]>()
            .collect::<m![{ DstElem } / ({ Symbol<Packet<D>> })], m![{ DstElem } % ({ Symbol<Packet<D>> })]>()
            .to_vrf()
    }
}

impl<C, D, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, DstElem, F>
    Op<&Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, F>>
    for Transfer<VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>, Direct<Sub>>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: M,
    DstSlice: M,
    SrcElem: M,
    DstElem: M,
    F: ScaleFormat,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, F>,
    ) -> Self::Output {
        Op::forward(self, device, &input.scales)
    }
}

impl<SrcD, DstD, Chips, Cluster, Slice, Elem> Op<&DmTensor<SrcD, Chips, Cluster, Slice, Elem>>
    for Transfer<VrfTensor<DstD, Chips, Cluster, Slice, Elem>, Direct<Main>>
where
    SrcD: MaterializableScalar + FetchCast<DstD>,
    DstD: VeScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = VrfTensor<DstD, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<SrcD, Chips, Cluster, Slice, Elem>,
    ) -> Self::Output {
        check_vrf::<DstD, Elem>();
        device
            .main
            .begin(input.view())
            .fetch::<m![{ Elem } / ({ Symbol<Packet<DstD>> })], m![{ Elem } % ({ Symbol<Packet<DstD>> })]>()
            .fetch_cast::<DstD>()
            .collect::<m![{ Elem } / ({ Symbol<Packet<DstD>> })], m![{ Elem } % ({ Symbol<Packet<DstD>> })]>()
            .to_vrf(&mut device.sub)
    }
}

pub(super) fn check_dm_bounds<Cluster: M, Slice: M>() {
    const {
        assert!(
            Cluster::SIZE <= 2 && Slice::SIZE <= SLICES,
            "DM destination exceeds cluster/slice hardware bounds"
        );
    }
}

pub(super) fn check_vrf<DstD: VeScalar, Elem: M>() {
    const {
        let bytes = Elem::SIZE * DstD::BITS / 8;
        assert!(bytes <= VRF, "VRF transfer exceeds 8 KiB per slice");
        assert!(
            Elem::SIZE.is_multiple_of(Packet::<DstD>::SIZE),
            "VRF transfer must be flit-aligned"
        );
    }
}

fn direct_to_trf<const T: Tu, D, Chips, Cluster, Slice, SrcElem, Lane, TrfElem>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, D, Chips, Cluster, Slice, SrcElem>,
) -> TrfTensor<D, Chips, Cluster, Slice, Lane, TrfElem>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: ConstMapping,
    Lane: ConstMapping,
    TrfElem: ConstMapping,
{
    const {
        let bytes = Lane::SIZE * TrfElem::SIZE * D::BITS / 8;
        assert!(bytes <= TRF, "Direct TRF transfer exceeds 64 KiB per slice");
        assert!(
            SrcElem::SIZE == Lane::SIZE * TrfElem::SIZE,
            "Direct Dm -> Trf element count must match"
        );
        assert!(
            TrfElem::SIZE.is_multiple_of(Packet::<D>::SIZE),
            "Direct TRF transfer must be flit-aligned"
        );
    }
    type Time<D, Lane, TrfElem> = m![{ Lane }, { TrfElem } / ({ Symbol<Packet<D>> })];
    type Pkt<D, TrfElem> = m![{ TrfElem } % ({ Symbol<Packet<D>> })];
    tu.begin(input)
        .fetch::<Time<D, Lane, TrfElem>, Pkt<D, TrfElem>>()
        .collect::<Time<D, Lane, TrfElem>, Pkt<D, TrfElem>>()
        .to_trf()
}
