//! A tile of an HBM tensor's leading axis, named by its index: the mapping of the tensor in data memory
//! says how many rows it holds.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::Contramap;
use super::check_dm_bounds;
use crate::primitives::Command;
use crate::primitives::hardware::engine::Transport;
use crate::primitives::hardware::layout::ConstMapping;

type Tiles<Cap, C, S, E, I> = m![Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> })];
type TileRows<Cap, C, S, E, I> =
    m![({ Symbol<TileAxis<Cap, C, S, E, I>> }) % ({ Symbol<TileCount<Cap, C, S, E, I>> })];
type ReadTile<Cap, C, S, E, I> = m![
    Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> })
        = 1 # (Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> }))
];
type WriteTile<Cap, C, S, E, I> = m![
    Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> })
        = 1 #{!} (Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> }))
];

/// The part `I` of an HBM row, under the name of the axis behind the leading one of `E`.
#[derive(Clone, Debug)]
struct MatchedInner<E, I>(PhantomData<(E, I)>);

impl<E: ConstMapping + 'static, I: M + 'static> AxisName for MatchedInner<E, I> {
    const NAME: Ident = match E::MAP.leading_axes().1 {
        Some(axis) if axis.full_size == I::SIZE => axis.ident,
        _ => Ident::new("Inner"),
    };
    const SIZE: usize = I::SIZE;
}

#[derive(Clone, Debug)]
struct TileAxis<Cap, C, S, E, I>(PhantomData<(Cap, C, S, E, I)>);

#[derive(Clone, Debug)]
struct TileCount<Cap, C, S, E, I>(PhantomData<(Cap, C, S, E, I)>);

impl<
    Cap: AxisName,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    I: ConstMapping + 'static,
> AxisName for TileAxis<Cap, C, S, E, I>
{
    const NAME: Ident = resolve::<Cap, C, S, E, I>().0;
    const SIZE: usize = resolve::<Cap, C, S, E, I>().1;
}

impl<
    Cap: AxisName,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    I: ConstMapping + 'static,
> AxisName for TileCount<Cap, C, S, E, I>
{
    const NAME: Ident = Ident::new("TileCount");
    const SIZE: usize = {
        let rows = resolve::<Cap, C, S, E, I>().2;
        assert!(
            rows > 0 && Cap::SIZE.is_multiple_of(rows),
            "a tile's rows divide the rows HBM holds"
        );
        rows
    };
}

/// Reads tile `.1` of the leading axis.
impl<'a, D, Chips, Cap, Inner, Cluster, Slice, Elem>
    Command<(&'a HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, usize)>
    for Contramap<DmTensor<D, Chips, Cluster, Slice, Elem>, { Transport::Tdma }>
where
    D: MaterializableScalar,
    Chips: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (src, index): (&'a HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, usize),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        if const { matches!(Elem::MAP.leading_axes().1, Some(axis) if axis.full_size == Inner::SIZE) }
        {
            read::<_, _, _, _, _, _, _, Symbol<MatchedInner<Elem, Inner>>>(device, src, index)
        } else {
            read::<_, _, _, _, _, _, _, Inner>(device, src, index)
        }
    }
}

/// Writes `.2` as tile `.1` of the leading axis, and gives the tensor back.
impl<'a, D, Chips, Cap, Inner, Cluster, Slice, Elem>
    Command<(
        HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Contramap<HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, { Transport::Tdma }>
where
    D: MaterializableScalar,
    Chips: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
{
    type Output = HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>;

    fn execute(
        self,
        device: &mut Device,
        (mut dst, index, src): (
            HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        let tile = index % const { Tiles::<Cap, Cluster, Slice, Elem, Inner>::SIZE };
        // SAFETY: the tiles' rows are HBM's in order.
        let rows = unsafe {
            dst.view_mut().reshape::<Chips, m![
                { Tiles<Cap, Cluster, Slice, Elem, Inner> },
                { TileRows<Cap, Cluster, Slice, Elem, Inner> },
                { Inner }
            ]>()
        };
        let place = rows.tile::<Tiles<Cap, Cluster, Slice, Elem, Inner>, 1, m![
            { WriteTile<Cap, Cluster, Slice, Elem, Inner> },
            { TileRows<Cap, Cluster, Slice, Elem, Inner> },
            { Inner }
        ]>(tile);
        src.view().to_hbm_view(&mut device.tdma, place);
        dst
    }
}

fn read<
    D: MaterializableScalar,
    X: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    Named: M,
>(
    device: &mut Device,
    src: &HbmTensor<D, X, Pair<Symbol<Cap>, Inner>>,
    index: usize,
) -> DmTensor<D, X, C, S, E> {
    let tile = index % const { Tiles::<Cap, C, S, E, Inner>::SIZE };
    // SAFETY: the tiles' rows are HBM's in order.
    let rows = unsafe {
        src.view().reshape::<X, m![
            { Tiles<Cap, C, S, E, Inner> },
            { TileRows<Cap, C, S, E, Inner> },
            { Named }
        ]>()
    };
    rows.tile::<Tiles<Cap, C, S, E, Inner>, 1, m![
        { ReadTile<Cap, C, S, E, Inner> },
        { TileRows<Cap, C, S, E, Inner> },
        { Named }
    ]>(tile)
        .to_dm(&mut device.tdma)
}

/// The axis a tile runs along, its size, and the rows of it that a tile holds.
const fn resolve<
    Cap: AxisName,
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    I: ConstMapping,
>() -> (Ident, usize, usize) {
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    if let Some(axis) = E::MAP.leading_axes().0
        && axis.full_size > 1
        && !I::MAP.holds(axis)
    {
        let extent = all.extent_of(axis);
        if extent > 1 && Cap::SIZE.is_multiple_of(extent) {
            return (axis.ident, axis.full_size, extent);
        }
        if Cap::SIZE.is_multiple_of(axis.full_size) {
            return (axis.ident, axis.full_size, axis.full_size);
        }
    }
    match all.disjoint_axis_dividing(I::MAP, Cap::SIZE) {
        Some(info) => info,
        None => (Ident::new("Tile"), 1, 1),
    }
}
