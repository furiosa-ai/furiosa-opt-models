//! The rows a vector packet carries, and the broadcast, flat and packet axes that device layouts share.

use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

use super::relate::innermost_divisible;

axes![Single = 1, Eight = 8, Sixteen = 16];

/// Row tile bounded by N; a non-divisible capacity falls back to one lane group.
pub struct Tile<R, const N: usize>(PhantomData<R>);

impl<R: AxisName, const N: usize> AxisName for Tile<R, N> {
    const NAME: Ident = Ident::new("Tile");

    const SIZE: usize = {
        assert!(N >= 8 && N.is_multiple_of(8));
        if R::SIZE <= N {
            R::SIZE
        } else if R::SIZE % N == 0 {
            N
        } else {
            Lanes::<R>::SIZE
        }
    };
}

/// Row lanes in a vector packet: the greatest divisor of the row count within the hardware's
/// eight lanes, so every group of rows fills the same lanes.
pub struct Lanes<R>(PhantomData<R>);

impl<R: AxisName> AxisName for Lanes<R> {
    const NAME: Ident = Ident::new("Lanes");

    const SIZE: usize = {
        let mut lanes = if R::SIZE < 8 { R::SIZE } else { 8 };
        while R::SIZE % lanes != 0 {
            lanes -= 1;
        }
        lanes
    };
}

pub(crate) type BroadcastClusters = m![1 # 2];
pub(crate) type BroadcastSlices = m![1 # 256];

/// Flattened logical element count, independent of the input's named axes.
#[derive(Clone, Debug)]
pub struct Flat<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Flat<S> {
    const NAME: Ident = Ident::new("Flat");
    const SIZE: usize = S::SIZE;
}

/// Packet-padded rows retain the logical lane count for short batches.
pub type Packets<R> = m![R / ({ Symbol<Lanes<R>> }), R % ({ Symbol<Lanes<R>> }) # 8];

/// Row groups and lane coordinates for projections sharing eight-lane vector packets.
pub struct RowGroups<R>(PhantomData<R>);

/// One cluster for one lane group, both clusters when the rows span several groups.
pub struct Clusters<R>(PhantomData<R>);

impl<R: AxisName> AxisName for Clusters<R> {
    const NAME: Ident = Ident::new("Clusters");
    const SIZE: usize = if Lanes::<R>::SIZE < R::SIZE { 2 } else { 1 };
}

impl<R: AxisName> RowGroups<R> {
    pub type Groups = m![R / ({ Symbol<Lanes<R>> })];
    pub type Lanes = m![R % ({ Symbol<Lanes<R>> })];
    pub type Spatial = m![R / ({ Symbol<Lanes<R>> }) % ({ Symbol<Clusters<R>> })];
    pub type Serial = m![R / ({ Symbol<Lanes<R>> }) / ({ Symbol<Clusters<R>> })];
    pub type Selected = m![{ Self::Groups } = 1 # ({ Self::Groups })];
    pub type SelectedMut = m![{ Self::Groups } = 1 #{!} ({ Self::Groups })];
    pub type Elements<Inner: M> = m![{ Self::Selected }, { Self::Lanes }, { Inner }];
    pub type GroupMut<Inner: M> = m![{ Self::SelectedMut }, { Self::Lanes }, { Inner }];

    pub fn group<'a, D: Scalar, Chips: M, S: M, I: M>(
        rows: DmTensorView<'a, D, m![1], Chips, S, m![R, { I }]>,
        at: usize,
    ) -> DmTensorView<'a, D, m![1], Chips, S, Self::Elements<I>> {
        rows.tile::<Self::Groups, 1, Self::Elements<I>>(at)
    }
}

/// Elements in a 256-bit DMA packet.
#[derive(Clone, Debug)]
pub struct Packet<D>(PhantomData<D>);

impl<D: Scalar> AxisName for Packet<D> {
    const NAME: Ident = Ident::new("Packet");
    const SIZE: usize = 256 / D::BITS;
}

/// Values of `D` a fetch of `E` takes a packet: 16 where they are two bytes each and lie together.
#[derive(Clone, Debug)]
pub(crate) struct FetchWidth<D, E>(PhantomData<(D, E)>);

impl<D: Scalar, E: M + 'static> AxisName for FetchWidth<D, E> {
    const NAME: Ident = Ident::new("Fetched");
    const SIZE: usize = if D::BITS == 16 && innermost_divisible(E::CONST, 16) {
        16
    } else {
        8
    };
}
