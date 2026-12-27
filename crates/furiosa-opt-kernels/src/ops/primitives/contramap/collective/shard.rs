//! Two chips' own and peer halves of a tensor whose clusters hold one half each.

use furiosa_opt_std::prelude::*;

use super::AllGather;
use crate::Module;
use crate::ops::primitives::contramap::{Contramap, check_dm_bounds};
use crate::ops::primitives::method::Tdma;

type From<Two> = m![{ Two } = 1 # 2];
type Into<Two> = m![{ Two } = 1 #{!} 2];

/// Splits two chips' halves: chip `c` keeps cluster `c`, and sends the other to its peer.
///
/// Each chip's copy is a call of its own, since a chip's tile takes a constant index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChipShard;

/// Writes the half each chip keeps.
impl<'a, D, Chips, HbmElem, Cluster, Slice, Elem>
    Module<(ChipShard, &'a DmTensor<D, Chips, Cluster, Slice, Elem>)>
    for Contramap<HbmTensor<D, Chips, HbmElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    HbmElem: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, HbmElem>;

    fn forward(
        &self,
        device: &mut Device,
        (_, src): (ChipShard, &'a DmTensor<D, Chips, Cluster, Slice, Elem>),
    ) -> Self::Output {
        let mut dst = Self::Output::new();
        let mut copy = |chip: usize| {
            let kept = dst.view_mut().chip_tile::<Chips, 1, Into<Chips>>(chip);
            src.view()
                .chip_tile::<Chips, 1, From<Chips>>(chip)
                .cluster_tile::<Cluster, 1, From<Cluster>>(chip)
                .to_hbm_view(&mut device.tdma, kept);
        };
        copy(0);
        copy(1);
        dst
    }
}

/// Writes the half each chip sends to every chip, in the slot of its sender.
impl<'a, D, Chips, Sender, Rest, Cluster, Slice, Elem>
    Module<(ChipShard, &'a DmTensor<D, Chips, Cluster, Slice, Elem>)>
    for Contramap<HbmTensor<D, Chips, Pair<Sender, Rest>>, AllGather<Tdma>>
where
    D: MaterializableScalar,
    Chips: M,
    Sender: M,
    Rest: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Pair<Sender, Rest>>;

    fn forward(
        &self,
        device: &mut Device,
        (_, src): (ChipShard, &'a DmTensor<D, Chips, Cluster, Slice, Elem>),
    ) -> Self::Output {
        const {
            assert!(
                Sender::SIZE == 2,
                "a slot for each of the two senders is required"
            )
        }
        let mut dst = Self::Output::new();
        let mut sent: DmTensor<D, Chips, m![1 # 2], Slice, Elem> = DmTensor::new();
        let mut copy = |chip: usize| {
            src.view()
                .chip_tile::<Chips, 1, From<Chips>>(chip)
                .cluster_tile::<Cluster, 1, From<Cluster>>(1 - chip)
                .to_dm_view(
                    &mut device.tdma,
                    sent.view_mut().chip_tile::<Chips, 1, Into<Chips>>(chip),
                );
        };
        copy(0);
        copy(1);
        // SAFETY: each sender writes only its own slot, on both chips.
        let every = unsafe {
            dst.view_mut()
                .reshape::<Broadcast<2>, m![{ Chips }, { Rest }]>()
        };
        sent.view().to_hbm_view(&mut device.tdma, every);
        dst
    }
}

/// Reads the half each chip's peer sent.
impl<'a, D, Chips, Sender, Rest, Cluster, Slice, Elem>
    Module<(&'a HbmTensor<D, Chips, Pair<Sender, Rest>>, ChipShard)>
    for Contramap<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Sender: M,
    Rest: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, _): (&'a HbmTensor<D, Chips, Pair<Sender, Rest>>, ChipShard),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        let mut dst = Self::Output::new();
        let mut copy = |chip: usize| {
            let received = dst.view_mut().chip_tile::<Chips, 1, Into<Chips>>(chip);
            src.view()
                .chip_tile::<Chips, 1, From<Chips>>(chip)
                .tile::<Sender, 1, m![{ Sender } = 1 # 2, { Rest }]>(1 - chip)
                .to_dm_view(&mut device.tdma, received);
        };
        copy(0);
        copy(1);
        dst
    }
}
