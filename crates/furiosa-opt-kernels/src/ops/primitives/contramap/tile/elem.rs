//! A tile of the leading element axis of a tensor in data memory.

use furiosa_opt_std::prelude::*;

use super::super::{Contramap, check_dm_bounds};
use crate::Module;
use crate::ops::primitives::method::Tdma;

impl<'a, D, Chips, SrcCluster, SrcSlice, Cap, Inner, DstCluster, DstSlice, DstElem>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<Symbol<Cap>, Inner>>,
        usize,
    )> for Contramap<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    Cap: AxisName,
    Inner: M,
    DstCluster: M,
    DstSlice: M,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<Symbol<Cap>, Inner>>,
            usize,
        ),
    ) -> Self::Output {
        check_dm_bounds::<DstCluster, DstSlice>();
        const {
            assert!(Cap::SIZE > 0, "DM Elem tile axis must have non-zero size");
        }
        let mut dst = DmTensor::new();
        src.view()
            .tile::<m![Cap], 1, m![Cap = 1 # Cap, { Inner }]>(index % Cap::SIZE)
            .to_dm_view(&mut device.tdma, dst.view_mut());
        dst
    }
}

impl<'a, D, Chips, Cluster, Slice, Cap, Inner, SrcCluster, SrcSlice, SrcElem>
    Module<(
        DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    )> for Contramap<DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    Cap: AxisName,
    Inner: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcElem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
        ),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        const {
            assert!(Cap::SIZE > 0, "DM Elem tile axis must have non-zero size");
        }
        src.view().to_dm_view(
            &mut device.tdma,
            dst.view_mut()
                .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { Inner }]>(index % Cap::SIZE),
        );
        dst
    }
}
