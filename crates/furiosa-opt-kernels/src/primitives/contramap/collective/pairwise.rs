//! [`AllToAll`], and an [`AllGather`] of as many rows as a launch has.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::Contramap;
use super::AllGather;
use crate::primitives::Command;
use crate::primitives::hardware::engine::{Prefix, Transport};
use crate::tensor::layout::{Cells, disjoint_axis};
use crate::tensor::view;

/// `Chips` under a second name, for the chip on the other side of an exchange.
#[derive(Clone, Debug)]
struct Peer<Chips>(PhantomData<fn() -> Chips>);

impl<Chips: M + 'static> AxisName for Peer<Chips> {
    const NAME: Ident = Ident::new("PeerChip");
    const SIZE: usize = Chips::SIZE;
}

/// The leading axis of `H` that is not the chips `X`.
#[derive(Clone, Debug)]
struct Rows<X, H>(PhantomData<(X, H)>);

impl<X: M + 'static, H: M + 'static> AxisName for Rows<X, H> {
    const NAME: Ident = leading::<X, H>().0;
    const SIZE: usize = leading::<X, H>().1;
}

/// Every chip sends each of the others the part that names it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AllToAll;

/// The first rows of every chip, a number known at run time, gathered on all of them.
impl<D, X, C, S, E, Y, H> Command<(&DmTensor<D, X, C, S, E>, usize)>
    for Contramap<HbmTensor<D, Y, H>, { Transport::Tdma }, AllGather>
where
    D: MaterializableScalar,
    X: M + 'static,
    C: M,
    S: M,
    E: M,
    Y: M,
    H: M + 'static,
{
    type Output = HbmTensor<D, Y, H>;

    fn execute(
        self,
        device: &mut Device,
        (input, count): (&DmTensor<D, X, C, S, E>, usize),
    ) -> Self::Output {
        const {
            assert!(
                X::SIZE >= 2 && Y::SIZE == X::SIZE && H::CONST.contains_map(X::CONST),
                "a gathered prefix names its source chips"
            )
        };
        let mut out = HbmTensor::new();
        let every = AllGather::every_chip::<_, X, _, _, H>(&mut out);
        input
            .view()
            .to_hbm_prefix::<Symbol<Rows<X, H>>, _, _, _>(&mut device.tdma, every, count);
        out
    }
}

impl<D, SrcChips, DstChips, Inner, const BY: Transport>
    Command<&HbmTensor<D, SrcChips, Pair<DstChips, Inner>>>
    for Contramap<HbmTensor<D, DstChips, Pair<SrcChips, Inner>>, BY, AllToAll>
where
    D: MaterializableScalar,
    SrcChips: M + 'static,
    DstChips: M,
    Inner: M,
{
    type Output = HbmTensor<D, DstChips, Pair<SrcChips, Inner>>;

    fn execute(
        self,
        device: &mut Device,
        input: &HbmTensor<D, SrcChips, Pair<DstChips, Inner>>,
    ) -> Self::Output {
        const {
            assert!(
                SrcChips::SIZE >= 2 && DstChips::SIZE == SrcChips::SIZE,
                "an exchange has as many chips on either side"
            );
        }
        let mut out = HbmTensor::new();
        Self::copy(device, input.view(), out.view_mut());
        out
    }
}

/// Exchanges the first of the rows `Row` alone, a number known at run time.
impl<'a, D, SrcChips, DstChips, Inner, Row>
    Command<(
        &'a HbmTensor<D, SrcChips, Pair<DstChips, Inner>>,
        Prefix<Row>,
    )> for Contramap<HbmTensor<D, DstChips, Pair<SrcChips, Inner>>, { Transport::Tdma }, AllToAll>
where
    D: MaterializableScalar,
    SrcChips: M + 'static,
    DstChips: M,
    Inner: M,
    Row: M,
{
    type Output = HbmTensor<D, DstChips, Pair<SrcChips, Inner>>;

    fn execute(
        self,
        device: &mut Device,
        (input, rows): (
            &'a HbmTensor<D, SrcChips, Pair<DstChips, Inner>>,
            Prefix<Row>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                SrcChips::SIZE >= 2 && DstChips::SIZE == SrcChips::SIZE,
                "an exchange has as many chips on either side"
            );
        }
        let mut out = HbmTensor::new();
        (input.view()).to_hbm_prefix::<Row, _, _, _, _>(&mut device.tdma, out.view_mut(), rows.0);
        out
    }
}

/// Gathers the first of the rows `Row` that every chip holds in HBM, a number known at run time.
impl<'a, D, X, E, Y, H, Row> Command<(&'a HbmTensor<D, X, E>, Prefix<Row>)>
    for Contramap<HbmTensor<D, Y, H>, { Transport::Tdma }, AllGather>
where
    D: MaterializableScalar,
    X: M + 'static,
    E: M,
    Y: M,
    H: M + 'static,
    Row: M,
{
    type Output = HbmTensor<D, Y, H>;

    fn execute(
        self,
        device: &mut Device,
        (input, rows): (&'a HbmTensor<D, X, E>, Prefix<Row>),
    ) -> Self::Output {
        const {
            assert!(
                X::SIZE >= 2 && Y::SIZE == X::SIZE && H::CONST.contains_map(X::CONST),
                "a gathered prefix names its source chips"
            )
        };
        let mut out = HbmTensor::new();
        let every = AllGather::every_chip::<_, X, _, _, H>(&mut out);
        (input.view()).to_hbm_prefix::<Row, _, _, _, _>(&mut device.tdma, every, rows.0);
        out
    }
}

/// Exchanges row `.1` of the axis `Row` alone, and gives the tensor back.
impl<'a, D, X, DstX, Head, Row, Rest, Source, const BY: Transport>
    Command<(
        HbmTensor<D, DstX, Pair<Head, Pair<Symbol<Row>, Rest>>>,
        usize,
        &'a HbmTensor<D, X, Source>,
    )> for Contramap<HbmTensor<D, DstX, Pair<Head, Pair<Symbol<Row>, Rest>>>, BY, AllToAll>
where
    D: MaterializableScalar,
    X: M + 'static,
    DstX: M,
    Head: M + 'static,
    Row: AxisName,
    Rest: Cells,
    Source: Cells,
{
    type Output = HbmTensor<D, DstX, Pair<Head, Pair<Symbol<Row>, Rest>>>;

    fn execute(
        self,
        device: &mut Device,
        (mut out, at, source): (
            HbmTensor<D, DstX, Pair<Head, Pair<Symbol<Row>, Rest>>>,
            usize,
            &'a HbmTensor<D, X, Source>,
        ),
    ) -> Self::Output {
        type Other<Chips> = Symbol<Peer<Chips>>;
        const {
            assert!(
                matches!(X::SIZE, 2 | 4 | 8) && DstX::SIZE == X::SIZE && Head::SIZE == X::SIZE,
                "an exchange has as many chips on either side"
            );
            assert!(
                Source::SIZE == Head::SIZE * Row::SIZE * Rest::SIZE,
                "an exchanged tensor has a part for every chip"
            );
        }
        // The source's elements, by the chip that takes them, the row and the rest.
        let from =
            view::relabel::<HbmTensorView<_, X, m![{ Other<X> }, Row, { Rest }]>, _>(source.view());
        let from = from.tile::<m![Row], 1, m![{ Other<X> }, Row = 1 # Row, { Rest }]>(at);
        // SAFETY: the destination's elements under the names of their source chips.
        let into = unsafe {
            out.view_mut()
                .reshape::<Other<X>, m![{ X }, Row, { Rest }]>()
        }
        .tile::<m![Row], 1, m![{ X }, Row = 1 #{!} Row, { Rest }]>(at);
        Self::copy(device, from, into);
        out
    }
}

const fn leading<X: M + 'static, H: M + 'static>() -> (Ident, usize) {
    match disjoint_axis(H::CONST, X::CONST, H::SIZE) {
        Some((name, size, _)) => (name, size),
        None => panic!("a gathered prefix requires a leading axis besides the chips"),
    }
}
