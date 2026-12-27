//! Whole tensors exchanged between chips under a fixed permutation.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::check_dm_bounds;
use crate::Module;
use crate::ops::primitives::method::{Pdma, Tdma, TransferMethod};

mod sealed {
    pub trait Sealed {}
}

/// Compile-time validated static chip permutation (`order[dst_chip] = src_chip`).
pub trait ChipPermutation: sealed::Sealed + Copy + Default + 'static {
    const CHIPS: usize;
    const ORDER: &'static [usize];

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
}

/// Four-chip cross-pair swap `[2, 3, 0, 1]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Cross4;

/// Two-chip peer swap `[1, 0]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Swap2;

/// Four-chip adjacent-pair swap `[1, 0, 3, 2]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Swap4;

impl sealed::Sealed for Cross4 {}
impl sealed::Sealed for Swap2 {}
impl sealed::Sealed for Swap4 {}

impl ChipPermutation for Cross4 {
    const CHIPS: usize = 4;
    const ORDER: &'static [usize] = &[2, 3, 0, 1];

    fn hbm_shuffle<D: MaterializableScalar, Chips: M, Elem: M, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem> {
        input.view().hbm_chip_shuffle::<4, DMA>(dma, &[2, 3, 0, 1])
    }

    fn dm_shuffle<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        input.view().chip_shuffle([2, 3, 0, 1]).to_dm(dma)
    }
}

impl ChipPermutation for Swap2 {
    const CHIPS: usize = 2;
    const ORDER: &'static [usize] = &[1, 0];

    fn hbm_shuffle<D: MaterializableScalar, Chips: M, Elem: M, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem> {
        input.view().hbm_chip_shuffle::<2, DMA>(dma, &[1, 0])
    }

    fn dm_shuffle<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        input.view().chip_shuffle([1, 0]).to_dm(dma)
    }
}

impl ChipPermutation for Swap4 {
    const CHIPS: usize = 4;
    const ORDER: &'static [usize] = &[1, 0, 3, 2];

    fn hbm_shuffle<D: MaterializableScalar, Chips: M, Elem: M, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem> {
        input.view().hbm_chip_shuffle::<4, DMA>(dma, &[1, 0, 3, 2])
    }

    fn dm_shuffle<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        input.view().chip_shuffle([1, 0, 3, 2]).to_dm(dma)
    }
}

/// Pure inter-chip permutation (`Tdma` DM->DM, `Pdma` HBM->HBM).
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
    Module<&'a DmTensor<D, Chips, Cluster, Slice, SrcElem>>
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

impl<'a, P, D, Chips, Elem> Module<&'a HbmTensor<D, Chips, Elem>>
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

/// Validates that `order` is a bijection over `0..chips`.
pub(super) const fn valid_permutation(order: &[usize], chips: usize) -> bool {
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
