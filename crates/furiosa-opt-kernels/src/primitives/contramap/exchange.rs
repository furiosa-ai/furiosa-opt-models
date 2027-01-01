//! Transfers between clusters ([`ClusterSwap`]) and between chips ([`Permute`]), each one DMA command.
//! A mapping does not tell which cluster or chip a value came from, so the order does.

use furiosa_opt_std::prelude::*;

use super::Contramap;
use crate::primitives::Command;
use crate::primitives::hardware::engine::Transport;

/// Every cluster takes what the other of its chip holds; compose with `Add` to reduce.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClusterSwap;

/// Every chip takes what another holds, `ORDER[to] = from`: by `Tdma` in data memory, by `Pdma` in
/// HBM.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Permute<const ORDER: &'static [usize]>;

impl<const ORDER: &'static [usize]> Permute<ORDER> {
    /// The source of each chip, or zeros where there are not `N` of them: the branch for `N` is
    /// evaluated even if not taken.
    const fn sources<const N: usize>() -> [usize; N] {
        match ORDER.first_chunk() {
            Some(order) if ORDER.len() == N => *order,
            _ => [0; N],
        }
    }

    const fn check(chips: usize) {
        assert!(
            ORDER.len() == chips && (chips == 2 || chips == 4),
            "a permutation names a source for each of two or four chips"
        );
        let (mut to, mut taken) = (0, 0_usize);
        while to < chips {
            assert!(
                ORDER[to] < chips && taken & (1 << ORDER[to]) == 0,
                "a permutation takes every chip once"
            );
            taken |= 1 << ORDER[to];
            to += 1;
        }
    }
}

impl<D, Chips, Cluster, Slice, SrcElem, DstElem>
    Command<&DmTensor<D, Chips, Cluster, Slice, SrcElem>>
    for Contramap<DmTensor<D, Chips, Cluster, Slice, DstElem>, { Transport::Tdma }, ClusterSwap>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                Cluster::SIZE == 2,
                "ClusterSwap requires exactly 2 clusters"
            );
        }
        input.view().cluster_swap().to_dm(&mut device.tdma)
    }
}

impl<const ORDER: &'static [usize], D, Chips, Cluster, Slice, SrcElem, DstElem>
    Command<&DmTensor<D, Chips, Cluster, Slice, SrcElem>>
    for Contramap<DmTensor<D, Chips, Cluster, Slice, DstElem>, { Transport::Tdma }, Permute<ORDER>>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        const { Permute::<ORDER>::check(Chips::SIZE) };
        Self::check_bounds();
        if const { ORDER.len() == 2 } {
            input
                .view()
                .chip_shuffle(const { Permute::<ORDER>::sources::<2>() })
                .to_dm(&mut device.tdma)
        } else {
            input
                .view()
                .chip_shuffle(const { Permute::<ORDER>::sources::<4>() })
                .to_dm(&mut device.tdma)
        }
    }
}

/// As [`Permute`], where the round of an unrolled loop picks the order.
impl<const N: usize, D, Chips, Cluster, Slice, SrcElem, DstElem>
    Command<(&DmTensor<D, Chips, Cluster, Slice, SrcElem>, [usize; N])>
    for Contramap<DmTensor<D, Chips, Cluster, Slice, DstElem>, { Transport::Tdma }>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        (input, order): (&DmTensor<D, Chips, Cluster, Slice, SrcElem>, [usize; N]),
    ) -> Self::Output {
        Self::check_bounds();
        input.view().chip_shuffle(order).to_dm(&mut device.tdma)
    }
}

/// Every chip takes the part of a tensor that a view picks for it.
impl<'a, D, Chips, Cluster, Slice, Part, Whole, Axes, Stage, DstElem>
    Command<DmRedistributeView<'a, D, Chips, Cluster, Slice, Part, Whole, Axes, Stage>>
    for Contramap<DmTensor<D, Chips, Cluster, Slice, DstElem>, { Transport::Tdma }>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    Part: M,
    Whole: M,
    Axes: AxesToSlice,
    Stage: RedistributionStage,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        input: DmRedistributeView<'a, D, Chips, Cluster, Slice, Part, Whole, Axes, Stage>,
    ) -> Self::Output {
        Self::check_bounds();
        input.to_dm(&mut device.tdma)
    }
}

/// Between the HBM of the chips, by the tensor DMA of each.
impl<const ORDER: &'static [usize], D, Chips, Elem> Command<&HbmTensor<D, Chips, Elem>>
    for Contramap<HbmTensor<D, Chips, Elem>, { Transport::Tdma }, Permute<ORDER>>
where
    D: MaterializableScalar,
    Chips: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Elem>;

    fn execute(self, device: &mut Device, input: &HbmTensor<D, Chips, Elem>) -> Self::Output {
        const { Permute::<ORDER>::check(Chips::SIZE) };
        if const { ORDER.len() == 2 } {
            input.view().hbm_chip_shuffle::<2, { Dma::Tensor }>(
                &mut device.tdma,
                &const { Permute::<ORDER>::sources::<2>() },
            )
        } else {
            input.view().hbm_chip_shuffle::<4, { Dma::Tensor }>(
                &mut device.tdma,
                &const { Permute::<ORDER>::sources::<4>() },
            )
        }
    }
}

impl<const ORDER: &'static [usize], D, Chips, Elem> Command<&HbmTensor<D, Chips, Elem>>
    for Contramap<HbmTensor<D, Chips, Elem>, { Transport::Pdma }, Permute<ORDER>>
where
    D: MaterializableScalar,
    Chips: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Elem>;

    fn execute(self, device: &mut Device, input: &HbmTensor<D, Chips, Elem>) -> Self::Output {
        const { Permute::<ORDER>::check(Chips::SIZE) };
        if const { ORDER.len() == 2 } {
            input.view().hbm_chip_shuffle::<2, { Dma::Pcie }>(
                &mut device.pdma,
                &const { Permute::<ORDER>::sources::<2>() },
            )
        } else {
            input.view().hbm_chip_shuffle::<4, { Dma::Pcie }>(
                &mut device.pdma,
                &const { Permute::<ORDER>::sources::<4>() },
            )
        }
    }
}
