//! How the slices of both clusters own a projection's outputs: an owner is a ring of slices, one for
//! each part of the inputs, so each owner holds a copy of the rows.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::primitives::hardware::engine::SLICES;

// The clusters, each with the same rows.
axes![Halves = 2];

/// The slices of an owner of `I` inputs in parts of `P`, padded to a power of two.
#[derive(Clone, Debug)]
pub(crate) struct Ring<I, P>(PhantomData<(I, P)>);

impl<I: AxisName, P: AxisName> AxisName for Ring<I, P> {
    const NAME: Ident = Ident::new("Ring");
    const SIZE: usize = (I::SIZE / P::SIZE).next_power_of_two();
}

/// The owners of a cluster, each a ring of `R` slices with a copy of the rows.
#[derive(Clone, Debug)]
pub(crate) struct Copies<R>(PhantomData<R>);

impl<R: AxisName> AxisName for Copies<R> {
    const NAME: Ident = Ident::new("Copies");
    const SIZE: usize = SLICES / R::SIZE;
}

/// The rows of the output `O` that one ring of `R` slices owns.
#[derive(Clone, Debug)]
pub(crate) struct Owned<O, R>(PhantomData<(O, R)>);

impl<O: AxisName, R: AxisName> AxisName for Owned<O, R> {
    const NAME: Ident = Ident::new("Owned");
    const SIZE: usize = {
        let owners = 2 * Copies::<R>::SIZE;
        assert!(
            O::SIZE.is_multiple_of(owners),
            "the owners split the outputs"
        );
        O::SIZE / owners
    };
}
