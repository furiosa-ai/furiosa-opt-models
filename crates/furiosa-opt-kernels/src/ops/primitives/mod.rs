//! The six primitives an op is written in, each a [`Module`](crate::Module).
//!
//! | Primitive | What it computes | Where |
//! |---|---|---|
//! | [`Contramap`] | Nothing: its destination names where every value comes from | DMA, switch, registers, chips |
//! | [`Map`] | A function of every value | One vector-engine pass |
//! | [`ZipWith`] | A function of the values of two tensors at one place | One vector-engine pass |
//! | [`Fold`] | An axis combined under a [`Monoid`] | A contraction, or one vector-engine pass |
//! | [`Scan`] | A state carried along an axis, and what every step emits | A loop, or one vector-engine pass |
//! | [`FlatMap`] | The rows that indices name at run time, read or written | DMA |
//!
//! A caller names the destination, then the unit and a stage function over the pass's
//! [`Lanes`]: `Map::<Roots>::on(Sub, |x| x.rsqrt())`. Stage functions compose inside one pass:
//! `|x| x.mul(inverse).mul1(gain)` is still one command. A pass whose order is not that of its
//! destination names its [`Packets`].

#![deny(clippy::arbitrary_source_item_ordering)]

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::map::{ConstMap, ConstMapping};

pub use contramap::{Contramap, Prefix, Ring, Turn, at, at_mut};
pub use flat_map::FlatMap;
pub(crate) use float::Finite;
pub use float::Float;
pub use fold::{
    Across, Along, Dense, Dot, Down, Each, Everywhere, Fold, Monoid, Parts, SliceReduce, Slices,
    Span,
};
pub use map::Map;
pub use method::{Direct, Main, Pdma, Sub, Switch, Tdma};
pub(crate) use pass::Sink;
pub use pass::{InOrder, Interleaved, Looked, Ordered, Packets, ReadAs, Routed};
pub use scan::{Cumsum, Scan};
pub use stream::{Bare, Lanes, Pairs, Words};
pub(crate) use zip_with::Term;
pub use zip_with::{Interleave, Unzip, ZipWith};

pub(crate) mod contramap;
pub mod copy;
mod flat_map;
mod float;
pub(crate) mod fold;
mod map;
pub mod method;
mod pass;
pub(crate) mod scalar;
mod scan;
mod stream;
mod zip_with;

/// Values of `D` a fetch of `E` takes a packet: 16 where they are two bytes each and lie together.
#[derive(Clone, Debug)]
pub struct Fetched<D, E>(PhantomData<(D, E)>);

impl<D: Scalar, E: ConstMapping> AxisName for Fetched<D, E> {
    const NAME: Ident = Ident::new("Fetched");
    const SIZE: usize = if D::BITS == 16 && innermost_divisible(E::MAP, 16) {
        16
    } else {
        8
    };
}

/// Whether the innermost `factor` elements split at every power of two without sharing an axis.
pub(crate) const fn innermost_divisible(map: ConstMap, factor: usize) -> bool {
    let Some((_, tail)) = map.try_split_tail(factor) else {
        return false;
    };
    let mut divisor = 2;
    while divisor < factor {
        if let Some((hi, lo)) = tail.try_split_tail(divisor)
            && !hi.shares_axis(lo)
        {
            return false;
        }
        divisor *= 2;
    }
    true
}
