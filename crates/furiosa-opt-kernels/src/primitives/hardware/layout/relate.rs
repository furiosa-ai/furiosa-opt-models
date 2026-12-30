//! What a pass asks of two mappings beyond what [`ConstMapping`] answers.

use furiosa_opt_std::prelude::*;

/// Whether `dst` is `src` with its copies under names that neither the slices nor the packets of
/// the source hold.
pub(crate) const fn matches_broadcast(
    src: ConstMapping,
    dst: ConstMapping,
    in_slice: ConstMapping,
    in_time: ConstMapping,
) -> bool {
    let (from, to) = (src.factors(), dst.factors());
    if from.len() != to.len() {
        return false;
    }
    let mut i = 0;
    while i < from.len() {
        let name = ConstMapping::of(to[i]);
        let named = matches!(from[i], Factor::Copies { .. })
            && from[i].extent() == to[i].extent()
            && in_slice.disjoint(name)
            && in_time.disjoint(name);
        if !named && !ConstMapping::of(from[i]).eq(name) {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether more than one copy of the axes lies in `map`.
pub(crate) const fn has_copies(map: ConstMapping) -> bool {
    let mut i = 0;
    while i < map.factors().len() {
        if matches!(map.factors()[i], Factor::Copies { .. }) {
            return true;
        }
        i += 1;
    }
    false
}

/// Whether `dst` shrinks the digits of `A` alone and keeps every other one of `src`.
pub(crate) const fn reduces_only_axis<A: AxisName>(src: ConstMapping, dst: ConstMapping) -> bool {
    let axis = Factor::axis::<A>();
    let (from, to) = (src.factors(), dst.factors());
    if dst.extent_of(axis) >= src.extent_of(axis) {
        return false;
    }
    let (mut i, mut j) = (0, 0);
    loop {
        while i < from.len() && !is_other_axis(from[i], axis) {
            i += 1;
        }
        while j < to.len() && !is_other_axis(to[j], axis) {
            if to[j].same_axis(axis) && !src.contains(to[j]) {
                return false;
            }
            j += 1;
        }
        if i == from.len() || j == to.len() {
            return i == from.len() && j == to.len();
        }
        if !ConstMapping::of(from[i]).eq(ConstMapping::of(to[j])) {
            return false;
        }
        (i, j) = (i + 1, j + 1);
    }
}

const fn is_other_axis(factor: Factor, axis: Factor) -> bool {
    matches!(factor, Factor::Axis { .. }) && !factor.same_axis(axis)
}

/// The axis of the outermost digit, and the axis behind it.
pub(crate) const fn leading_axes(map: ConstMapping) -> (Option<Factor>, Option<Factor>) {
    let mut lead = None;
    let mut i = 0;
    while i < map.factors().len() {
        let factor = map.factors()[i];
        i += 1;
        match (factor, lead) {
            (Factor::Padding { .. } | Factor::Opaque { .. }, _) => {}
            (Factor::Copies { .. }, _) => return (lead, None),
            (Factor::Axis { .. }, None) => lead = Some(factor),
            (Factor::Axis { .. }, Some(axis)) if factor.same_axis(axis) => {}
            (Factor::Axis { .. }, Some(_)) => return (lead, Some(factor)),
        }
    }
    (lead, None)
}

/// Whether a digit of `factor`'s axis, of its name and size, is in `map`. A chip's part of an axis
/// has the name of the whole and another size, so [`ConstMapping::holds`] takes the two for one.
pub(crate) const fn has_axis(map: ConstMapping, factor: Factor) -> bool {
    let mut i = 0;
    while i < map.factors().len() {
        if map.factors()[i].same_axis(factor) {
            return true;
        }
        i += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![Rows = 64, Width = 128];

    /// A reduction shrinks the digits of its own axis and no other.
    #[test]
    fn a_reduction_shrinks_one_axis() {
        let both = <m![Rows, Width]>::CONST;
        assert!(reduces_only_axis::<Width>(both, <m![Rows]>::CONST));
        assert!(!reduces_only_axis::<Width>(both, <m![Width]>::CONST));
    }
}
