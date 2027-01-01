//! What the type of a mapping says that its value does not.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Cells;
use super::relate::has_axis;

/// The slices a switch reads: `NamedBy<Dst>` is `Self` with its copies under the names that `Dst`
/// has at their places, and its digits as they are.
pub trait Switched: Cells {
    type NamedBy<Dst: Cells>: Cells;
}

impl<const SIZE: usize> Switched for Broadcast<SIZE> {
    type NamedBy<Dst: Cells> = Dst;
}

impl<L: Switched, R: Switched> Switched for Pair<L, R> {
    type NamedBy<Dst: Cells> = Pair<
        L::NamedBy<Stride<Dst, Symbol<SizeOf<R>>>>,
        R::NamedBy<Modulo<Dst, Symbol<SizeOf<R>>>>,
    >;
}

impl<S: AxisName> Switched for Symbol<S> {
    type NamedBy<Dst: Cells> = Self;
}

impl<L: M + 'static, F: Count + 'static> Switched for Stride<L, F> {
    type NamedBy<Dst: Cells> = Self;
}

impl<L: M + 'static, F: Count + 'static> Switched for Modulo<L, F> {
    type NamedBy<Dst: Cells> = Self;
}

impl<L: M + 'static, F: Count + 'static> Switched for Resize<L, F> {
    type NamedBy<Dst: Cells> = Self;
}

impl<L: M + 'static, F: Count + 'static, const KIND: PaddingKind> Switched for Padding<L, F, KIND> {
    type NamedBy<Dst: Cells> = Self;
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

/// A mapping that lists the axes it names, under padding of any size too.
pub trait Named: M + 'static {
    const AXES: &'static Axes;
}

/// The axes that a mapping names.
pub enum Axes {
    None,
    One(Factor),
    Both(&'static Axes, &'static Axes),
}

impl Axes {
    /// Whether `map` names one of them.
    pub(crate) const fn meet(&self, map: ConstMapping) -> bool {
        match self {
            Axes::None => false,
            Axes::One(axis) => has_axis(map, *axis),
            Axes::Both(left, right) => left.meet(map) || right.meet(map),
        }
    }
}

impl<const SIZE: usize> Named for Broadcast<SIZE> {
    const AXES: &'static Axes = &Axes::None;
}

impl<A: AxisName> Named for Symbol<A> {
    const AXES: &'static Axes = &Axes::One(Factor::axis::<A>());
}

impl<L: Named, R: Named> Named for Pair<L, R> {
    const AXES: &'static Axes = &Axes::Both(L::AXES, R::AXES);
}

impl<L: Named, F: Count + 'static> Named for Stride<L, F> {
    const AXES: &'static Axes = L::AXES;
}

impl<L: Named, F: Count + 'static> Named for Modulo<L, F> {
    const AXES: &'static Axes = L::AXES;
}

impl<L: Named, F: Count + 'static> Named for Resize<L, F> {
    const AXES: &'static Axes = L::AXES;
}

impl<L: Named, F: Count + 'static, const KIND: PaddingKind> Named for Padding<L, F, KIND> {
    const AXES: &'static Axes = L::AXES;
}

/// `AxisName` carrying the static size of any mapping `E`, usable as a `Count` factor.
#[derive(Clone, Debug)]
pub struct SizeOf<E>(PhantomData<E>);

impl<E: M + 'static> AxisName for SizeOf<E> {
    const NAME: Ident = Ident::new("SizeOf");
    const SIZE: usize = E::SIZE;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An axis under padding of no multiple of its size is still named.
    #[test]
    fn padding_hides_no_axis() {
        axes![Rows = 3, Width = 8];
        let axes = <m![Rows # 4, 2] as Named>::AXES;
        assert!(axes.meet(<m![Width, Rows]>::CONST));
        assert!(!axes.meet(<m![Width]>::CONST));
    }
}
