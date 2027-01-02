//! What the type of a mapping says that its value does not.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Cells;

/// The slices a switch reads: `NamedBy<Dst>` is `Self` with its copies under the names that `Dst`
/// has at their places, and its digits as they are.
pub(crate) trait Switched: Cells {
    type NamedBy<Dst: M>: M;
}

impl<const SIZE: usize> Switched for Broadcast<SIZE> {
    type NamedBy<Dst: M> = Dst;
}

impl<L: Switched, R: Switched> Switched for Pair<L, R> {
    type NamedBy<Dst: M> = Pair<
        L::NamedBy<Stride<Dst, Symbol<SizeOf<R>>>>,
        R::NamedBy<Modulo<Dst, Symbol<SizeOf<R>>>>,
    >;
}

impl<S: AxisName> Switched for Symbol<S> {
    type NamedBy<Dst: M> = Self;
}

impl<L: M + 'static, F: Count + 'static> Switched for Stride<L, F> {
    type NamedBy<Dst: M> = Self;
}

impl<L: M + 'static, F: Count + 'static> Switched for Modulo<L, F> {
    type NamedBy<Dst: M> = Self;
}

impl<L: M + 'static, F: Count + 'static> Switched for Resize<L, F> {
    type NamedBy<Dst: M> = Self;
}

impl<L: M + 'static, F: Count + 'static, const KIND: PaddingKind> Switched for Padding<L, F, KIND> {
    type NamedBy<Dst: M> = Self;
}

/// A mapping of one axis or a part of it, which tells a digit from a [`Pair`].
pub(crate) trait AxisFactor: M + 'static {
    type Axis: AxisName;
}

impl<A: AxisName> AxisFactor for Symbol<A> {
    type Axis = A;
}

impl<L: AxisFactor, F: Count + 'static> AxisFactor for Modulo<L, F> {
    type Axis = L::Axis;
}

impl<L: AxisFactor, F: Count + 'static> AxisFactor for Stride<L, F> {
    type Axis = L::Axis;
}

impl<L: AxisFactor, F: Count + 'static> AxisFactor for Resize<L, F> {
    type Axis = L::Axis;
}

impl<L: AxisFactor, F: Count + 'static, const KIND: PaddingKind> AxisFactor
    for Padding<L, F, KIND>
{
    type Axis = L::Axis;
}

/// `AxisName` carrying the static size of any mapping `E`, usable as a `Count` factor.
#[derive(Clone, Debug)]
pub(crate) struct SizeOf<E>(PhantomData<E>);

impl<E: M + 'static> AxisName for SizeOf<E> {
    const NAME: Ident = Ident::new("SizeOf");
    const SIZE: usize = E::SIZE;
}
