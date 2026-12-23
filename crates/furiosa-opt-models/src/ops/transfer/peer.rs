//! Validated static inter-chip permutations (`Peer<Permutation, Dst, Tdma|Pdma|ChipSlice>`) and
//! per-chip SRAM slicing (`Transfer<Dst, ChipSlice>`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::map::{ConstMapping, SizeOf};
use super::{Transfer, check_dm_bounds};
use crate::Op;
use crate::ops::method::{ChipSlice, Pdma, Tdma, TransferMethod};

mod sealed {
    pub trait Sealed {}
}

/// Validated static permutation metadata (`order[dst_chip] = src_chip`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PermutationSpec {
    pub name: &'static str,
    pub chips: usize,
    pub order: &'static [usize],
}

/// Compile-time validated static chip permutation (`order[dst_chip] = src_chip`).
pub trait ChipPermutation: sealed::Sealed + Copy + Default + 'static {
    const CHIPS: usize;
    const NAME: &'static str;
    const ORDER: &'static [usize];

    fn spec() -> PermutationSpec {
        const {
            assert!(
                valid_permutation(Self::ORDER, Self::CHIPS),
                "Peer permutation must be a valid bijection over 0..CHIPS"
            );
        }
        PermutationSpec {
            name: Self::NAME,
            chips: Self::CHIPS,
            order: Self::ORDER,
        }
    }

    fn hbm_shuffle<D, Chips, Elem, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem>
    where
        D: MaterializableScalar,
        Chips: M,
        Elem: M;

    fn dm_shuffle<D, Chips, Cluster, Slice, SrcElem, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M;

    fn dm_shuffle_slice<D, Chips, Cluster, Slice, SrcElem, AxisToSlice, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        AxisToSlice: M,
        DstElem: M;
}

/// Four-chip cross-pair swap `[2, 3, 0, 1]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Cross4;

/// Four-chip cyclic shift `[1, 2, 3, 0]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Ring4;

/// Four-chip reverse cyclic shift `[3, 0, 1, 2]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct RevRing4;

/// Two-chip peer swap `[1, 0]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Swap2;

/// Four-chip adjacent-pair swap `[1, 0, 3, 2]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Swap4;

impl sealed::Sealed for Cross4 {}
impl sealed::Sealed for Ring4 {}
impl sealed::Sealed for RevRing4 {}
impl sealed::Sealed for Swap2 {}
impl sealed::Sealed for Swap4 {}

impl ChipPermutation for Cross4 {
    const CHIPS: usize = 4;
    const NAME: &'static str = "Cross4";
    const ORDER: &'static [usize] = &[2, 3, 0, 1];

    fn hbm_shuffle<D, Chips, Elem, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem>
    where
        D: MaterializableScalar,
        Chips: M,
        Elem: M,
    {
        input.view().hbm_chip_shuffle::<4, DMA>(dma, &[2, 3, 0, 1])
    }

    fn dm_shuffle<D, Chips, Cluster, Slice, SrcElem, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    {
        input.view().chip_shuffle([2, 3, 0, 1]).to_dm(dma)
    }

    fn dm_shuffle_slice<D, Chips, Cluster, Slice, SrcElem, AxisToSlice, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        AxisToSlice: M,
        DstElem: M,
    {
        let idx: [usize; 4] = const { slice_indices::<4>(AxisToSlice::SIZE) };
        input
            .view()
            .chip_shuffle([2, 3, 0, 1])
            .chip_slice::<AxisToSlice, DstElem>(idx)
            .to_dm(dma)
    }
}

impl ChipPermutation for Ring4 {
    const CHIPS: usize = 4;
    const NAME: &'static str = "Ring4";
    const ORDER: &'static [usize] = &[1, 2, 3, 0];

    fn hbm_shuffle<D, Chips, Elem, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem>
    where
        D: MaterializableScalar,
        Chips: M,
        Elem: M,
    {
        input.view().hbm_chip_shuffle::<4, DMA>(dma, &[1, 2, 3, 0])
    }

    fn dm_shuffle<D, Chips, Cluster, Slice, SrcElem, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    {
        input.view().chip_shuffle([1, 2, 3, 0]).to_dm(dma)
    }

    fn dm_shuffle_slice<D, Chips, Cluster, Slice, SrcElem, AxisToSlice, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        AxisToSlice: M,
        DstElem: M,
    {
        let idx: [usize; 4] = const { slice_indices::<4>(AxisToSlice::SIZE) };
        input
            .view()
            .chip_shuffle([1, 2, 3, 0])
            .chip_slice::<AxisToSlice, DstElem>(idx)
            .to_dm(dma)
    }
}

impl ChipPermutation for RevRing4 {
    const CHIPS: usize = 4;
    const NAME: &'static str = "RevRing4";
    const ORDER: &'static [usize] = &[3, 0, 1, 2];

    fn hbm_shuffle<D, Chips, Elem, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem>
    where
        D: MaterializableScalar,
        Chips: M,
        Elem: M,
    {
        input.view().hbm_chip_shuffle::<4, DMA>(dma, &[3, 0, 1, 2])
    }

    fn dm_shuffle<D, Chips, Cluster, Slice, SrcElem, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    {
        input.view().chip_shuffle([3, 0, 1, 2]).to_dm(dma)
    }

    fn dm_shuffle_slice<D, Chips, Cluster, Slice, SrcElem, AxisToSlice, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        AxisToSlice: M,
        DstElem: M,
    {
        let idx: [usize; 4] = const { slice_indices::<4>(AxisToSlice::SIZE) };
        input
            .view()
            .chip_shuffle([3, 0, 1, 2])
            .chip_slice::<AxisToSlice, DstElem>(idx)
            .to_dm(dma)
    }
}

impl ChipPermutation for Swap2 {
    const CHIPS: usize = 2;
    const NAME: &'static str = "Swap2";
    const ORDER: &'static [usize] = &[1, 0];

    fn hbm_shuffle<D, Chips, Elem, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem>
    where
        D: MaterializableScalar,
        Chips: M,
        Elem: M,
    {
        input.view().hbm_chip_shuffle::<2, DMA>(dma, &[1, 0])
    }

    fn dm_shuffle<D, Chips, Cluster, Slice, SrcElem, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    {
        input.view().chip_shuffle([1, 0]).to_dm(dma)
    }

    fn dm_shuffle_slice<D, Chips, Cluster, Slice, SrcElem, AxisToSlice, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        AxisToSlice: M,
        DstElem: M,
    {
        let idx: [usize; 2] = const { slice_indices::<2>(AxisToSlice::SIZE) };
        input
            .view()
            .chip_shuffle([1, 0])
            .chip_slice::<AxisToSlice, DstElem>(idx)
            .to_dm(dma)
    }
}

impl ChipPermutation for Swap4 {
    const CHIPS: usize = 4;
    const NAME: &'static str = "Swap4";
    const ORDER: &'static [usize] = &[1, 0, 3, 2];

    fn hbm_shuffle<D, Chips, Elem, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem>
    where
        D: MaterializableScalar,
        Chips: M,
        Elem: M,
    {
        input.view().hbm_chip_shuffle::<4, DMA>(dma, &[1, 0, 3, 2])
    }

    fn dm_shuffle<D, Chips, Cluster, Slice, SrcElem, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    {
        input.view().chip_shuffle([1, 0, 3, 2]).to_dm(dma)
    }

    fn dm_shuffle_slice<D, Chips, Cluster, Slice, SrcElem, AxisToSlice, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        AxisToSlice: M,
        DstElem: M,
    {
        let idx: [usize; 4] = const { slice_indices::<4>(AxisToSlice::SIZE) };
        input
            .view()
            .chip_shuffle([1, 0, 3, 2])
            .chip_slice::<AxisToSlice, DstElem>(idx)
            .to_dm(dma)
    }
}

const MAX_SLICE_CHIPS: usize = 8;

const fn slice_indices<const N: usize>(axis: usize) -> [usize; N] {
    let mut out = [0; N];
    let mut c = 0;
    while c < N {
        out[c] = c % axis;
        c += 1;
    }
    out
}

pub const fn valid_permutation(order: &[usize], chips: usize) -> bool {
    if order.len() != chips || chips == 0 {
        return false;
    }
    let mut dst = 0;
    while dst < chips {
        let src = order[dst];
        if src >= chips {
            return false;
        }
        let mut prev = 0;
        while prev < dst {
            if order[prev] == src {
                return false;
            }
            prev += 1;
        }
        dst += 1;
    }
    true
}

/// Pure inter-chip permutation (`Tdma` DM->DM, `Pdma` HBM->HBM, or `ChipSlice` fused DM half-shard).
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Peer<Permutation, Dst, Method: TransferMethod = Tdma>(
    PhantomData<fn() -> (Permutation, Dst, Method)>,
);

impl<Permutation: ChipPermutation, Dst, Method: TransferMethod> Peer<Permutation, Dst, Method> {
    pub const fn new() -> Self {
        const {
            assert!(
                valid_permutation(Permutation::ORDER, Permutation::CHIPS),
                "Peer permutation must be a valid bijection over 0..CHIPS"
            );
        }
        Self(PhantomData)
    }
}

impl<'a, P, D, Chips, Cluster, Slice, SrcElem, DstElem>
    Op<&'a DmTensor<D, Chips, Cluster, Slice, SrcElem>>
    for Peer<P, DmTensor<D, Chips, Cluster, Slice, DstElem>, Tdma>
where
    P: ChipPermutation,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                Chips::SIZE == P::CHIPS,
                "Peer chip count must match static permutation"
            );
            assert!(
                valid_permutation(P::ORDER, P::CHIPS),
                "Peer permutation must be a valid bijection over 0..CHIPS"
            );
        }
        check_dm_bounds::<Cluster, Slice>();
        P::dm_shuffle(input, &mut device.tdma)
    }
}

impl<'a, P, D, Chips, Elem> Op<&'a HbmTensor<D, Chips, Elem>>
    for Peer<P, HbmTensor<D, Chips, Elem>, Pdma>
where
    P: ChipPermutation,
    D: MaterializableScalar,
    Chips: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Elem>;

    fn forward(&self, device: &mut Device, input: &'a HbmTensor<D, Chips, Elem>) -> Self::Output {
        const {
            assert!(
                Chips::SIZE == P::CHIPS,
                "Peer Pdma chip count must match static permutation"
            );
            assert!(
                valid_permutation(P::ORDER, P::CHIPS),
                "Peer permutation must be a valid bijection over 0..CHIPS"
            );
        }
        P::hbm_shuffle(input, &mut device.pdma)
    }
}

impl<'a, P, D, Chips, Cluster, Slice, SrcElem, DstElem>
    Op<&'a DmTensor<D, Chips, Cluster, Slice, SrcElem>>
    for Peer<P, DmTensor<D, Chips, Cluster, Slice, DstElem>, ChipSlice>
where
    P: ChipPermutation,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        type AxisToSlice<S, Dst> = m![{ S } / ({ Symbol<SizeOf<Dst>> })];
        const {
            assert!(
                Chips::SIZE == P::CHIPS && Chips::SIZE <= MAX_SLICE_CHIPS,
                "Peer ChipSlice chip count must match static permutation"
            );
            assert!(
                valid_permutation(P::ORDER, P::CHIPS),
                "Peer permutation must be a valid bijection over 0..CHIPS"
            );
            assert!(
                DstElem::SIZE > 0
                    && SrcElem::SIZE.is_multiple_of(DstElem::SIZE)
                    && SrcElem::SIZE / DstElem::SIZE >= 2
                    && Chips::SIZE.is_multiple_of(SrcElem::SIZE / DstElem::SIZE),
                "Peer ChipSlice requires outer slice axis >= 2 dividing chip count"
            );
        }
        check_dm_bounds::<Cluster, Slice>();
        P::dm_shuffle_slice::<
            D,
            Chips,
            Cluster,
            Slice,
            SrcElem,
            AxisToSlice<SrcElem, DstElem>,
            DstElem,
        >(input, &mut device.tdma)
    }
}

impl<'a, D, Chips, Cluster, Slice, SrcElem, DstElem>
    Op<&'a DmTensor<D, Chips, Cluster, Slice, SrcElem>>
    for Transfer<DmTensor<D, Chips, Cluster, Slice, DstElem>, ChipSlice>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        type AxisToSlice<S, Dst> = m![{ S } / ({ Symbol<SizeOf<Dst>> })];
        const {
            assert!(
                matches!(Chips::SIZE, 2 | 4 | 8),
                "ChipSlice requires 2, 4, or 8 chips"
            );
            assert!(
                DstElem::SIZE > 0
                    && SrcElem::SIZE.is_multiple_of(DstElem::SIZE)
                    && SrcElem::SIZE / DstElem::SIZE >= 2
                    && Chips::SIZE.is_multiple_of(SrcElem::SIZE / DstElem::SIZE),
                "ChipSlice requires outer slice axis >= 2 dividing chip count"
            );
        }
        check_dm_bounds::<Cluster, Slice>();
        if const { Chips::SIZE == 2 } {
            let idx: [usize; 2] = const { slice_indices::<2>(SrcElem::SIZE / DstElem::SIZE) };
            input
                .view()
                .chip_slice::<AxisToSlice<SrcElem, DstElem>, DstElem>(idx)
                .to_dm(&mut device.tdma)
        } else if const { Chips::SIZE == 4 } {
            let idx: [usize; 4] = const { slice_indices::<4>(SrcElem::SIZE / DstElem::SIZE) };
            input
                .view()
                .chip_slice::<AxisToSlice<SrcElem, DstElem>, DstElem>(idx)
                .to_dm(&mut device.tdma)
        } else {
            let idx: [usize; 8] = const { slice_indices::<8>(SrcElem::SIZE / DstElem::SIZE) };
            input
                .view()
                .chip_slice::<AxisToSlice<SrcElem, DstElem>, DstElem>(idx)
                .to_dm(&mut device.tdma)
        }
    }
}
