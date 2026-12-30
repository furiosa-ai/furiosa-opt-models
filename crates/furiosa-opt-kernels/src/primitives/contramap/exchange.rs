//! Transfers between clusters ([`ClusterSwap`]) and between chips ([`Permute`]), each one DMA command.
//! A mapping does not tell which cluster or chip a value came from, so the order does.

use furiosa_opt_std::prelude::*;

use super::Contramap;
use super::dma::check_dm_bounds;
use crate::primitives::Command;
use crate::primitives::hardware::engine::Transport;

/// Every cluster takes what the other of its chip holds; compose with `Add` to reduce.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClusterSwap;

/// Every chip takes what another holds, `ORDER[to] = from`: by `Tdma` in data memory, by `Pdma` in
/// HBM.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Permute<const ORDER: &'static [usize]>;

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
        const { check_order(ORDER, Chips::SIZE) };
        check_dm_bounds::<Cluster, Slice>();
        if const { ORDER.len() == 2 } {
            input
                .view()
                .chip_shuffle(const { order_n::<2>(ORDER) })
                .to_dm(&mut device.tdma)
        } else {
            input
                .view()
                .chip_shuffle(const { order_n::<4>(ORDER) })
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
        check_dm_bounds::<Cluster, Slice>();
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
        check_dm_bounds::<Cluster, Slice>();
        input.to_dm(&mut device.tdma)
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
        const { check_order(ORDER, Chips::SIZE) };
        if const { ORDER.len() == 2 } {
            input.view().hbm_chip_shuffle::<2, { Dma::Pcie }>(
                &mut device.pdma,
                &const { order_n::<2>(ORDER) },
            )
        } else {
            input.view().hbm_chip_shuffle::<4, { Dma::Pcie }>(
                &mut device.pdma,
                &const { order_n::<4>(ORDER) },
            )
        }
    }
}

/// `order`, or zeros where it is not of `N` chips: the branch for `N` is evaluated even if not taken.
const fn order_n<const N: usize>(order: &[usize]) -> [usize; N] {
    match order.first_chunk() {
        Some(order) if order.len() == N => *order,
        _ => [0; N],
    }
}

const fn check_order(order: &[usize], chips: usize) {
    assert!(
        order.len() == chips && (chips == 2 || chips == 4),
        "a permutation names a source for each of two or four chips"
    );
    let (mut to, mut taken) = (0, 0_usize);
    while to < chips {
        assert!(
            order[to] < chips && taken & (1 << order[to]) == 0,
            "a permutation takes every chip once"
        );
        taken |= 1 << order[to];
        to += 1;
    }
}
