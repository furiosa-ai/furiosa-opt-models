//! Generic tensor transfers over arbitrary 5-level mappings, parameterized by `(Dst, Method)`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

pub use collective::{
    AllGather, AllToAll, ChipPermutation, ClusterSwap, Cross4, Peer, Swap2, Swap4, TileWindow,
};
pub use quantize::QuantCodes;
pub use route::{AlignSlice, Route, route, switch_config};
pub use tile::InnerTile;

use crate::Module;
use crate::ops::method::{Direct, Main, Sub, Tdma, TransferMethod};
use crate::specialize::{SLICES, TRF, VRF};
use crate::tensor::map::ConstMapping;
use crate::tensor::mapping::Packet;
use crate::tensor::memory::StackedTensor;
use crate::tensor::scaled::{ScaleFormat, Scaled};

mod chunk;
mod collective;
mod quantize;
pub mod route;
mod tile;

/// Generic transfer operator moving a source tensor into destination `Dst` under `Method`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Transfer<Dst, Method: TransferMethod>(PhantomData<fn() -> (Dst, Method)>);

impl<Dst, Method: TransferMethod> Transfer<Dst, Method> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, 'b, SrcC, SrcS, DstC, DstS, F, Method> Module<(&'a SrcC, &'b SrcS)>
    for Transfer<Scaled<DstC, DstS, F>, Method>
where
    F: ScaleFormat,
    Method: TransferMethod,
    Transfer<DstC, Method>: Module<&'a SrcC, Output = DstC>,
    Transfer<DstS, Method>: Module<&'b SrcS, Output = DstS>,
{
    type Output = Scaled<DstC, DstS, F>;

    fn forward(&self, device: &mut Device, (codes, scales): (&'a SrcC, &'b SrcS)) -> Self::Output {
        let codes = Transfer::<DstC, Method>::new().forward(device, codes);
        let scales = Transfer::<DstS, Method>::new().forward(device, scales);
        Scaled::new(codes, scales)
    }
}

/// Transfers one layer selected by runtime `index` from a contiguous [`StackedTensor`].
impl<'a, D, Chips, Elem, const N: usize, Dst, Method>
    Module<(&'a StackedTensor<D, Chips, Elem, N>, usize)> for Transfer<Dst, Method>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    Elem: M + 'static,
    Method: TransferMethod,
    Transfer<Dst, Method>: for<'b> Module<&'b HbmTensor<D, Chips, Elem>, Output = Dst>,
{
    type Output = Dst;

    fn forward(
        &self,
        device: &mut Device,
        (input, index): (&'a StackedTensor<D, Chips, Elem, N>, usize),
    ) -> Self::Output {
        let layer = input.layer(index);
        self.forward(device, &layer)
    }
}

/// Transfers one `Scaled` layer selected by runtime `index` from stacked codes and scales.
impl<'a, D, S, Chips, CE, SE, const N: usize, DstC, DstS, F>
    Module<(
        &'a Scaled<StackedTensor<D, Chips, CE, N>, StackedTensor<S, Chips, SE, N>, F>,
        usize,
    )> for Transfer<Scaled<DstC, DstS, F>, Tdma>
where
    D: MaterializableScalar,
    S: MaterializableScalar,
    Chips: M + 'static,
    CE: M + 'static,
    SE: M + 'static,
    F: ScaleFormat,
    Transfer<DstC, Tdma>: for<'b> Module<&'b HbmTensor<D, Chips, CE>, Output = DstC>,
    Transfer<DstS, Tdma>: for<'b> Module<&'b HbmTensor<S, Chips, SE>, Output = DstS>,
{
    type Output = Scaled<DstC, DstS, F>;

    fn forward(
        &self,
        device: &mut Device,
        (input, index): (
            &'a Scaled<StackedTensor<D, Chips, CE, N>, StackedTensor<S, Chips, SE, N>, F>,
            usize,
        ),
    ) -> Self::Output {
        let codes = Transfer::<DstC, Tdma>::new().forward(device, &input.codes.layer(index));
        let scales = Transfer::<DstS, Tdma>::new().forward(device, &input.scales.layer(index));
        Scaled::new(codes, scales)
    }
}

impl<D, SrcChips, SrcElem, DstChips, DstElem> Module<&HbmTensor<D, SrcChips, SrcElem>>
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

impl<D, Chips, HbmElem, Cluster, Slice, Elem> Module<&HbmTensor<D, Chips, HbmElem>>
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

impl<D, Chips, Cluster, Slice, Elem, HbmElem> Module<&DmTensor<D, Chips, Cluster, Slice, Elem>>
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
    Module<&DmTensor<D, SrcChips, SrcCluster, SrcSlice, SrcElem>>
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

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, Lane, TrfElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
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

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, Lane, TrfElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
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

impl<SrcD, DstD, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, DstElem>
    Module<&DmTensor<SrcD, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<VrfTensor<DstD, Chips, DstCluster, DstSlice, DstElem>, Direct<Sub>>
where
    SrcD: MaterializableScalar + FetchCast<DstD>,
    DstD: VeScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: M,
    DstSlice: M,
    SrcElem: M,
    DstElem: M,
{
    type Output = VrfTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<SrcD, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE
                    && SrcSlice::SIZE == DstSlice::SIZE
                    && SrcElem::SIZE == DstElem::SIZE,
                "Direct Dm -> Vrf cluster, slice, and element counts must match"
            );
        }
        check_vrf::<DstD, DstElem>();
        // SAFETY: equivalent physical cluster/slice/element counts; preserves per-slice elements.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, DstSlice, DstElem>()
        };
        device
            .sub
            .begin(view)
            .fetch::<m![{ DstElem } / ({ Symbol<Packet<DstD>> })], m![{ DstElem } % ({ Symbol<Packet<DstD>> })]>()
            .fetch_cast::<DstD>()
            .collect::<m![{ DstElem } / ({ Symbol<Packet<DstD>> })], m![{ DstElem } % ({ Symbol<Packet<DstD>> })]>()
            .to_vrf()
    }
}

impl<C, D, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, DstElem, F>
    Module<&Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, F>>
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
        self.forward(device, &input.scales)
    }
}

#[derive(Clone, Debug)]
struct HalfPacket<D>(PhantomData<D>);

impl<D: MaterializableScalar + 'static> AxisName for HalfPacket<D> {
    const NAME: Ident = Ident::new("HalfPacket");
    const SIZE: usize = if D::BITS == 8 { 16 } else { Packet::<D>::SIZE };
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
        let per_lane = if Lane::SIZE > 0 && SrcElem::SIZE.is_multiple_of(Lane::SIZE) {
            SrcElem::SIZE / Lane::SIZE
        } else {
            0
        };
        let half_flit = D::BITS == 8
            && per_lane > 0
            && !per_lane.is_multiple_of(Packet::<D>::SIZE)
            && per_lane.is_multiple_of(16)
            && SrcElem::SIZE * 2 == Lane::SIZE * TrfElem::SIZE;
        assert!(
            half_flit || SrcElem::SIZE == Lane::SIZE * TrfElem::SIZE,
            "Direct Dm -> Trf element count must match"
        );
        assert!(
            TrfElem::SIZE.is_multiple_of(Packet::<D>::SIZE),
            "Direct TRF transfer must be flit-aligned"
        );
    }
    if const {
        let per_lane = if Lane::SIZE > 0 && SrcElem::SIZE.is_multiple_of(Lane::SIZE) {
            SrcElem::SIZE / Lane::SIZE
        } else {
            0
        };
        D::BITS == 8
            && per_lane > 0
            && !per_lane.is_multiple_of(Packet::<D>::SIZE)
            && per_lane.is_multiple_of(16)
            && SrcElem::SIZE * 2 == Lane::SIZE * TrfElem::SIZE
    } {
        type Time16<D, SrcElem> = m![{ SrcElem } / ({ Symbol<HalfPacket<D>> })];
        type Pkt16<D, SrcElem> = m![{ SrcElem } % ({ Symbol<HalfPacket<D>> })];
        type PadPkt<D, SrcElem> =
            m![{ SrcElem } % ({ Symbol<HalfPacket<D>> }) # ({ Symbol<Packet<D>> })];
        tu.begin(input)
            .fetch::<Time16<D, SrcElem>, Pkt16<D, SrcElem>>()
            .collect::<Time16<D, SrcElem>, PadPkt<D, SrcElem>>()
            .to_trf()
    } else {
        type Time<D, Lane, TrfElem> = m![{ Lane }, { TrfElem } / ({ Symbol<Packet<D>> })];
        type Pkt<D, TrfElem> = m![{ TrfElem } % ({ Symbol<Packet<D>> })];
        tu.begin(input)
            .fetch::<Time<D, Lane, TrfElem>, Pkt<D, TrfElem>>()
            .collect::<Time<D, Lane, TrfElem>, Pkt<D, TrfElem>>()
            .to_trf()
    }
}
