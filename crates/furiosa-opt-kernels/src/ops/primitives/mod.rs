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

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::Tag;
use furiosa_opt_std::prelude::*;

use crate::tensor::map::{ConstMap, ConstMapping};

pub use along::{Along, Dense, Down, Everywhere, Slices};
pub use contramap::{Contramap, Prefix, Ring, Turn, at, at_mut};
pub use eights::Eights;
pub use flat_map::FlatMap;
pub(crate) use float::Finite;
pub use float::Float;
pub use fold::{Across, Dot, Each, Fold, Monoid, SliceReduce};
pub use map::Map;
pub use packets::{InOrder, Ordered, Packets};
pub use parts::Parts;
pub use scan::{Cumsum, Scan};
pub use stream::{Lanes, Pairs, Words};
pub(crate) use zip_with::Term;
pub use zip_with::{Interleave, Unzip, ZipWith};

mod along;
pub mod contract;
pub mod contramap;
mod eights;
mod flat_map;
mod float;
mod fold;
mod map;
mod packets;
mod parts;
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

/// The FP32 stream of `Elem` that `input` holds, four lanes wide.
fn lanes<
    'l,
    const T: Tu,
    In: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: ConstMapping,
>(
    unit: &'l mut TuContext<T>,
    input: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
) -> Lanes<'l, T, stage::Narrow, Chip, Cluster, Slice, m![{ Elem } / 4], m![{ Elem } % 4]> {
    Lanes(
        unit.begin(input)
            .fetch::<m![{ Elem } / ({ Symbol<Fetched<In, Elem>> })], m![{ Elem } % ({ Symbol<Fetched<In, Elem>> })]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Elem } / 8], m![{ Elem } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Elem } / 4], m![{ Elem } % 4]>(),
    )
}

/// The comparisons that tag every value of an I32 stream, if it takes any.
type Tags = Option<[Cmp<i32>; 4]>;

/// The I32 stream of `Elem` that `input` holds, under `tags`.
fn words<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Source: M, Elem: M>(
    unit: &'l mut TuContext<T>,
    input: DmTensorView<'l, i32, Chip, Cluster, Slice, Source>,
    tags: Tags,
) -> Words<'l, T, Tag, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]> {
    Lanes(
        unit.begin(input)
            .fetch::<m![{ Elem } / 8], m![{ Elem } % 8]>()
            .collect::<m![{ Elem } / 8], m![{ Elem } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(match tags {
                Some(comparisons) => TagMode::Comparison(comparisons),
                None => TagMode::Zero,
            }),
    )
}
