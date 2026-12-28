//! Tensors loaded from DM into the register files.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Contramap, PktElem, PktTime};
use crate::Module;
use crate::ops::primitives::method::{Direct, Sub, TRF, TensorUnit, VRF};
use crate::tensor::map::{ConstMapping, SizeOf};
use crate::tensor::mapping::Packet;
use crate::tensor::quant::scaled::{ScaleFormat, Scaled};

type DmChunks<Src, Dst> = Stride<Symbol<SizeOf<Src>>, Symbol<SizeOf<Dst>>>;

#[derive(Clone, Debug)]
struct HalfPacket<D>(PhantomData<D>);

impl<D: MaterializableScalar + 'static> AxisName for HalfPacket<D> {
    const NAME: Ident = Ident::new("HalfPacket");
    const SIZE: usize = if D::BITS == 8 { 16 } else { Packet::<D>::SIZE };
}

impl<const T: Tu, U, D, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, Lane, TrfElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, TrfElem>, Direct<U>>
where
    U: TensorUnit<Context = TuContext<T>>,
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
        direct_to_trf(U::context(device), view)
    }
}

impl<SrcD, DstD, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, DstElem>
    Module<&DmTensor<SrcD, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<VrfTensor<DstD, Chips, DstCluster, DstSlice, DstElem>, Direct<Sub>>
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
        self.forward(device, view)
    }
}

impl<C, D, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, DstElem, F>
    Module<&Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, F>>
    for Contramap<VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>, Direct<Sub>>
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

impl<'a, D, Chips, SrcCluster, SrcSlice, SrcOut, SrcIn, DstCluster, DstSlice, Outer, Inner>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>,
        usize,
    )> for Contramap<VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>, Direct<Sub>>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcOut: M + 'static,
    SrcIn: M + 'static,
    DstCluster: M,
    DstSlice: M,
    Outer: M + 'static,
    Inner: M + 'static,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>,
            usize,
        ),
    ) -> Self::Output {
        type Ch<S, D> = DmChunks<S, D>;
        type ViewElem<S, O, I> = m![
            { Ch<S, Pair<O, I>> } = 1 # ({ Ch<S, Pair<O, I>> }),
            { O },
            { I }
        ];
        const {
            assert!(
                SrcIn::SIZE == Inner::SIZE,
                "Direct VRF chunk transfer requires matching inner extent"
            );
        }
        check_vrf::<D, Pair<Outer, Inner>>();
        let chunk = index % const { (SrcOut::SIZE * SrcIn::SIZE) / (Outer::SIZE * Inner::SIZE) };
        // SAFETY: `SrcOut == Chunks * Outer` and `SrcIn == Inner`.
        let view = unsafe {
            src.view().reshape::<Chips, DstCluster, DstSlice, m![
                { Ch<Pair<SrcOut, SrcIn>, Pair<Outer, Inner>> },
                { Outer },
                { Inner }
            ]>()
        }
        .tile::<Ch<Pair<SrcOut, SrcIn>, Pair<Outer, Inner>>, 1, ViewElem<Pair<SrcOut, SrcIn>, Outer, Inner>>(chunk);
        device
            .sub
            .begin(view)
            .fetch::<PktTime<D, Pair<Outer, Inner>>, PktElem<D, Pair<Outer, Inner>>>()
            .collect::<PktTime<D, Pair<Outer, Inner>>, PktElem<D, Pair<Outer, Inner>>>()
            .to_vrf()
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
    const fn is_half_flit<D: Scalar, SrcElem: M, Lane: M, TrfElem: M>() -> bool {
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
    }
    const {
        let bytes = Lane::SIZE * TrfElem::SIZE * D::BITS / 8;
        assert!(bytes <= TRF, "Direct TRF transfer exceeds 64 KiB per slice");
        assert!(
            is_half_flit::<D, SrcElem, Lane, TrfElem>()
                || SrcElem::SIZE == Lane::SIZE * TrfElem::SIZE,
            "Direct Dm -> Trf element count must match"
        );
        assert!(
            TrfElem::SIZE.is_multiple_of(Packet::<D>::SIZE),
            "Direct TRF transfer must be flit-aligned"
        );
    }
    if const { is_half_flit::<D, SrcElem, Lane, TrfElem>() } {
        type Time16<D, SrcElem> = m![{ SrcElem } / ({ Symbol<HalfPacket<D>> })];
        type Pkt16<D, SrcElem> = m![{ SrcElem } % ({ Symbol<HalfPacket<D>> })];
        type PadPkt<D, SrcElem> =
            m![{ SrcElem } % ({ Symbol<HalfPacket<D>> }) # ({ Symbol<Packet<D>> })];
        tu.begin(input)
            .fetch::<Time16<D, SrcElem>, Pkt16<D, SrcElem>>()
            .collect::<Time16<D, SrcElem>, PadPkt<D, SrcElem>>()
            .to_trf()
    } else {
        tu.begin(input)
            .fetch::<m![{ Lane }, { PktTime<D, TrfElem> }], PktElem<D, TrfElem>>()
            .collect::<m![{ Lane }, { PktTime<D, TrfElem> }], PktElem<D, TrfElem>>()
            .to_trf()
    }
}
