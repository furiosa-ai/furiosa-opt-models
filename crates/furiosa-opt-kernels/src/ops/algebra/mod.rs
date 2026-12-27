//! The five primitives a tensor op is written in, each a [`Module`](crate::Module).
//!
//! - [`Contramap`] moves values without computing any: its destination names where every value
//!   comes from, and its method is a route over an engine, such as `Switch<Sub>`.
//! - [`Map`], [`ZipWith`] and [`Fold`] are one Tensor Unit command each. A stage function gives the
//!   command its arithmetic, as a map over an FP32 stream of [`Lanes`].
//! - [`FlatMap`] reads a run of values for every index that a tensor holds at run time.
//!
//! Stage functions compose inside one command: `|x| g(f(x))` is still one pass, and the stream's
//! type refuses a stage the vector engine has already passed.

use furiosa_opt_std::prelude::stage::VeOrder::{self, IntraFirst};
use furiosa_opt_std::prelude::stage::{Standalone, Way::Way4};
use furiosa_opt_std::prelude::*;

use super::pointwise::{Float, arithmetic::innermost_divisible};
use crate::tensor::map::ConstMapping;
use core::marker::PhantomData;

pub use super::transfer::Transfer as Contramap;
pub use fold::{Across, Dot, Fold, Monoid};
pub use map::Map;
pub use route::{at, at_mut};
pub use select::FlatMap;
pub use zip::{Turns, ZipWith};

mod fold;
mod map;
mod route;
mod select;
mod zip;

/// An FP32 stream four lanes wide, `Time` packets of `Packet`, past stage `P` of the vector engine.
pub type Lanes<
    'l,
    const T: Tu,
    P,
    X,
    C,
    S,
    Time,
    Packet,
    H = Fresh,
    K = Standalone,
    const O: VeOrder = { IntraFirst },
> = VectorTensor<'l, T, P, f32, X, C, S, Time, Packet, H, O, K, { Way4 }>;

/// The unit that contracts; its vector engine waits while a contraction reduces.
pub const fn main() -> impl Fn(&mut Device) -> &mut TuContext<{ Tu::Main }> {
    |device| &mut device.main
}

/// The unit that also fills registers.
pub const fn sub() -> impl Fn(&mut Device) -> &mut TuContext<{ Tu::Sub }> {
    |device| &mut device.sub
}

/// Values of `D` a fetch of `E` takes a packet: 16 where they are two bytes each and lie together.
#[derive(Clone, Debug)]
struct Fetched<D, E>(PhantomData<(D, E)>);

impl<D: Scalar, E: ConstMapping> AxisName for Fetched<D, E> {
    const NAME: Ident = Ident::new("Fetched");
    const SIZE: usize = if D::BITS == 16 && innermost_divisible(E::MAP, 16) {
        16
    } else {
        8
    };
}

/// The FP32 stream of `E` that `input` holds, four lanes wide.
fn lanes<'l, const T: Tu, A: Float, X: M, C: M, S: M, Source: M, E: ConstMapping>(
    unit: &'l mut TuContext<T>,
    input: DmTensorView<'l, A, X, C, S, Source>,
) -> Lanes<'l, T, stage::Narrow, X, C, S, m![{ E } / 4], m![{ E } % 4]> {
    unit.begin(input)
        .fetch::<m![{ E } / ({ Symbol<Fetched<A, E>> })], m![{ E } % ({ Symbol<Fetched<A, E>> })]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ E } / 4], m![{ E } % 4]>()
}
