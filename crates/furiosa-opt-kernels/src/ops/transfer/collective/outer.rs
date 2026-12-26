//! A join whose chips' parts are the outer factor of an axis that HBM splits around other axes.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::map::ConstMapping;

/// HBM's elements `H` of a tensor in `C`, `S` and `E`, each of chips `X` holding one outer part.
pub(super) type OuterJoined<X, C, S, E, H> = m![
    { X },
    ({ Symbol<OuterAxis<X, C, S, E, H>> })
        % ({ Symbol<OuterHalf<X, C, S, E, H>> })
        / ({ Symbol<OuterChunk<X, C, S, E, H>> }),
    { H } % ({ Symbol<OuterRest<X, C, S, E, H>> })
];

/// The split axis.
#[derive(Clone, Debug)]
pub(super) struct OuterAxis<X, C, S, E, H>(PhantomData<(X, C, S, E, H)>);

impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for OuterAxis<X, C, S, E, H>
{
    const NAME: Ident = resolve::<X, C, S, E, H>().0;
    const SIZE: usize = resolve::<X, C, S, E, H>().1;
}

/// One chip's part of it.
#[derive(Clone, Debug)]
pub(super) struct OuterHalf<X, C, S, E, H>(PhantomData<(X, C, S, E, H)>);

impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for OuterHalf<X, C, S, E, H>
{
    const NAME: Ident = Ident::new("OuterHalf");
    const SIZE: usize = resolve::<X, C, S, E, H>().2;
}

/// The stride HBM splits it at.
#[derive(Clone, Debug)]
pub(super) struct OuterChunk<X, C, S, E, H>(PhantomData<(X, C, S, E, H)>);

impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for OuterChunk<X, C, S, E, H>
{
    const NAME: Ident = Ident::new("OuterChunk");
    const SIZE: usize = resolve::<X, C, S, E, H>().3;
}

/// HBM's elements below it.
#[derive(Clone, Debug)]
pub(super) struct OuterRest<X, C, S, E, H>(PhantomData<(X, C, S, E, H)>);

impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for OuterRest<X, C, S, E, H>
{
    const NAME: Ident = Ident::new("OuterRest");
    const SIZE: usize = resolve::<X, C, S, E, H>().4;
}

/// Whether HBM's leading factor is the outer part of an axis whose halves the chips hold.
pub(super) const fn joins_outer<
    X: ConstMapping,
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    H: ConstMapping,
>() -> bool {
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    all.split_outer_join(H::MAP, X::SIZE).is_some()
}

const fn resolve<
    X: ConstMapping,
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    H: ConstMapping,
>() -> (Ident, usize, usize, usize, usize) {
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    match all.split_outer_join(H::MAP, X::SIZE) {
        Some(found) => found,
        // Keeps `OuterJoined` as large as `H`: a branch not taken still checks its sizes.
        None => (Ident::new("SplitOuter"), 1, 1, 1, H::SIZE / X::SIZE),
    }
}
