//! What a mapping is, read from its type when the kernel compiles.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::map::ConstMap;

/// Compile-time structural reflection for every `furiosa_mapping::M` expression.
pub trait ConstMapping: M + 'static {
    /// `Self` with its copies named as `Dst` names their places, and its digits as they are.
    type NamedBy<Dst: M>: M;

    const MAP: ConstMap;
}

impl<const SIZE: usize> ConstMapping for Broadcast<SIZE> {
    type NamedBy<Dst: M> = Dst;

    const MAP: ConstMap = ConstMap::broadcast(SIZE);
}

impl<S: AxisName> ConstMapping for Symbol<S> {
    type NamedBy<Dst: M> = Self;

    const MAP: ConstMap = ConstMap::symbol::<S>();
}

impl<L: ConstMapping, R: ConstMapping> ConstMapping for Pair<L, R> {
    type NamedBy<Dst: M> = Pair<
        L::NamedBy<Stride<Dst, Symbol<SizeOf<R>>>>,
        R::NamedBy<Modulo<Dst, Symbol<SizeOf<R>>>>,
    >;

    const MAP: ConstMap = L::MAP.concat(R::MAP);
}

impl<L: ConstMapping, F: Count + 'static> ConstMapping for Stride<L, F> {
    type NamedBy<Dst: M> = Self;

    const MAP: ConstMap = L::MAP.split_tail(F::SIZE).0;
}

impl<L: ConstMapping, F: Count + 'static> ConstMapping for Modulo<L, F> {
    type NamedBy<Dst: M> = Self;

    const MAP: ConstMap = L::MAP.split_tail(F::SIZE).1;
}

impl<L: ConstMapping, F: Count + 'static> ConstMapping for Resize<L, F> {
    type NamedBy<Dst: M> = Self;

    const MAP: ConstMap = match L::MAP.try_prefix(F::SIZE) {
        Some(prefix) => prefix,
        None => panic!("resize must keep whole inner digits of its mapping"),
    };
}

impl<L: ConstMapping, F: Count + 'static, const KIND: PaddingKind> ConstMapping
    for Padding<L, F, KIND>
{
    type NamedBy<Dst: M> = Self;

    const MAP: ConstMap = if F::SIZE == L::SIZE {
        L::MAP
    } else if L::SIZE == 1 {
        ConstMap::padding(F::SIZE, KIND)
    } else if F::SIZE.is_multiple_of(L::SIZE) {
        ConstMap::padding(F::SIZE / L::SIZE, KIND).concat(L::MAP)
    } else {
        ConstMap::partial(F::SIZE)
    };
}

/// A mapping of one axis or a part of it, which tells a digit from a [`Pair`].
pub(crate) trait AxisFactor: ConstMapping {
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
pub struct SizeOf<E>(PhantomData<E>);

impl<E: M + 'static> AxisName for SizeOf<E> {
    const NAME: Ident = Ident::new("SizeOf");
    const SIZE: usize = E::SIZE;
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![Rows = 64, Width = 128];

    /// Splitting a symbol into stride/modulo digits and concatenating them back recovers the axis.
    #[test]
    fn split_and_concat_recombine_axis() {
        type Split = m![Rows / 8, Rows % 8];
        assert!(Split::MAP.eq(ConstMap::symbol::<Rows>()));
        assert_eq!(SizeOf::<Split>::SIZE, Rows::SIZE);

        let (outer, inner) = <m![Rows, Width]>::MAP.split_tail(16);
        assert_eq!(outer.size(), 512);
        assert_eq!(inner.size(), 16);
        assert!(outer.concat(inner).eq(<m![Rows, Width]>::MAP));
        assert!(<m![Rows, Width]>::MAP.try_split_tail(7).is_none());
    }

    /// A reduction shrinks the digits of its own axis and no other.
    #[test]
    fn a_reduction_shrinks_one_axis() {
        assert!(<m![Rows, Width]>::MAP.reduces_only_axis::<Width>(<m![Rows]>::MAP));
        assert!(!<m![Rows, Width]>::MAP.reduces_only_axis::<Width>(<m![Width]>::MAP));
    }
}
