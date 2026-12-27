//! [`Contramap`]: a tensor moved without computing, over any five-level mapping.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

pub use collective::{
    AllGather, AllToAll, ChipPermutation, ChipShard, ClusterSwap, Cross4, Peer, SlicePrefix, Swap2,
    Swap4, TileWindow,
};
pub use halves::{Halves, LandHalves, SendHalves, SplitHalves};
pub use place::{LandTile, LoadTile, StageTile, StoreTile};
pub use quantize::QuantCodes;
pub use reorder::{Ring, Turn};
pub use route::{AlignSlice, Route, route, switch_config};
pub use tile::{InnerTile, LeadingAxis};
pub use view::{Prefix, at, at_mut};

use crate::Module;
use crate::ops::primitives::method::SLICES;
use crate::ops::primitives::method::{Tdma, TransferMethod};
use crate::tensor::memory::StackedTensor;
use crate::tensor::quant::scaled::{ScaleFormat, Scaled};

use register::check_vrf;

mod chunk;
mod collective;
mod halves;
mod place;
mod quantize;
mod register;
mod reorder;
pub mod route;
mod tile;
mod view;

/// The values of a tensor at the places of `Dst`, moved by `Method`. It computes nothing: the
/// destination's mapping names where every value comes from.
///
/// `Method` is the engine and its route: `Tdma`, `Direct<Sub>` and `Switch<Sub>` into data memory or
/// registers, and `AllGather<Pdma>`, `AllToAll<Pdma>` or `Peer` between chips.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Contramap<Dst, Method: TransferMethod>(PhantomData<fn() -> (Dst, Method)>);

impl<Dst, Method: TransferMethod> Contramap<Dst, Method> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// A batch: `N` transfers issued one after the other.
impl<Source, Dst, Method, const N: usize> Module<[Source; N]> for Contramap<[Dst; N], Method>
where
    Method: TransferMethod,
    Contramap<Dst, Method>: Module<Source, Output = Dst>,
{
    type Output = [Dst; N];

    fn forward(&self, device: &mut Device, sources: [Source; N]) -> Self::Output {
        sources.map(|source| Contramap::<Dst, Method>::new().forward(device, source))
    }
}

impl<'a, 'b, SrcC, SrcS, DstC, DstS, F, Method> Module<(&'a SrcC, &'b SrcS)>
    for Contramap<Scaled<DstC, DstS, F>, Method>
where
    F: ScaleFormat,
    Method: TransferMethod,
    Contramap<DstC, Method>: Module<&'a SrcC, Output = DstC>,
    Contramap<DstS, Method>: Module<&'b SrcS, Output = DstS>,
{
    type Output = Scaled<DstC, DstS, F>;

    fn forward(&self, device: &mut Device, (codes, scales): (&'a SrcC, &'b SrcS)) -> Self::Output {
        let codes = Contramap::<DstC, Method>::new().forward(device, codes);
        let scales = Contramap::<DstS, Method>::new().forward(device, scales);
        Scaled::new(codes, scales)
    }
}

/// Transfers one layer selected by runtime `index` from a contiguous [`StackedTensor`].
impl<'a, D, Chips, Elem, const N: usize, Dst, Method>
    Module<(&'a StackedTensor<D, Chips, Elem, N>, usize)> for Contramap<Dst, Method>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    Elem: M + 'static,
    Method: TransferMethod,
    Contramap<Dst, Method>: for<'b> Module<&'b HbmTensor<D, Chips, Elem>, Output = Dst>,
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
    )> for Contramap<Scaled<DstC, DstS, F>, Tdma>
where
    D: MaterializableScalar,
    S: MaterializableScalar,
    Chips: M + 'static,
    CE: M + 'static,
    SE: M + 'static,
    F: ScaleFormat,
    Contramap<DstC, Tdma>: for<'b> Module<&'b HbmTensor<D, Chips, CE>, Output = DstC>,
    Contramap<DstS, Tdma>: for<'b> Module<&'b HbmTensor<S, Chips, SE>, Output = DstS>,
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
        let codes = Contramap::<DstC, Tdma>::new().forward(device, &input.codes.layer(index));
        let scales = Contramap::<DstS, Tdma>::new().forward(device, &input.scales.layer(index));
        Scaled::new(codes, scales)
    }
}

impl<D, SrcChips, SrcElem, DstChips, DstElem> Module<&HbmTensor<D, SrcChips, SrcElem>>
    for Contramap<HbmTensor<D, DstChips, DstElem>, Tdma>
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
    for Contramap<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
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
    for Contramap<HbmTensor<D, Chips, HbmElem>, Tdma>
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
    for Contramap<DmTensor<D, DstChips, DstCluster, DstSlice, DstElem>, Tdma>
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

pub(super) fn check_dm_bounds<Cluster: M, Slice: M>() {
    const {
        assert!(
            Cluster::SIZE <= 2 && Slice::SIZE <= SLICES,
            "DM destination exceeds cluster/slice hardware bounds"
        );
    }
}
