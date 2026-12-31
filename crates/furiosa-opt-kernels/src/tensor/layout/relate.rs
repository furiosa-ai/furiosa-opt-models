//! What a pass asks of two mappings beyond what [`ConstMapping`] answers.

use core::any::TypeId;

use furiosa_opt_std::prelude::*;

/// Whether `A` and `B` are one mapping. [`Factor::Opaque`] cells equal nothing, themselves
/// included, so a mapping that holds them is known by its type.
pub(crate) const fn same_mapping<A: M + 'static, B: M + 'static>() -> bool {
    TypeId::of::<A>() == TypeId::of::<B>() || A::CONST.eq(B::CONST)
}

/// Whether `B` names the elements of `A`, one level of a tensor of `whole`, where they lie: the one
/// mapping, or other names for its digits, and for its copies where `COPIES`. A name that another
/// level has is none for these.
pub(crate) const fn keeps_places<A: M + 'static, B: M + 'static, const COPIES: bool>(
    whole: ConstMapping,
) -> bool {
    if same_mapping::<A, B>() {
        return true;
    }
    let mut i = 0;
    while i < whole.factors().len() {
        let digit = ConstMapping::of(whole.factors()[i]);
        let named =
            matches!(whole.factors()[i], Factor::Axis { .. }) && B::CONST.shares_axis(digit);
        if named && !A::CONST.shares_axis(digit) {
            return false;
        }
        i += 1;
    }
    A::CONST.relabels(B::CONST, COPIES as usize)
}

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
pub(crate) const fn only_axis<A: AxisName>(src: ConstMapping, dst: ConstMapping) -> bool {
    let axis = Factor::axis::<A>();
    let (from, to) = (src.factors(), dst.factors());
    if dst.extent_of(axis) >= src.extent_of(axis) {
        return false;
    }
    let (mut i, mut j) = (0, 0);
    loop {
        while i < from.len() && !other_axis(from[i], axis) {
            i += 1;
        }
        while j < to.len() && !other_axis(to[j], axis) {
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

const fn other_axis(factor: Factor, axis: Factor) -> bool {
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

/// Whether the innermost `factor` elements split at every power of two without sharing an axis.
pub(crate) const fn innermost_divisible(map: ConstMapping, factor: usize) -> bool {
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

#[cfg(test)]
mod tests {
    use super::*;

    axes![Rows = 64, Width = 128, Odd = 3];

    /// A mapping padded to no multiple of its size is still itself, and no other.
    #[test]
    fn a_mapping_with_opaque_cells_is_itself() {
        type Padded = m![Odd # 4, Rows];
        assert!(same_mapping::<Padded, Padded>());
        assert!(!same_mapping::<Padded, m![Rows, Odd # 4]>());
        assert!(same_mapping::<m![Rows / 8, Rows % 8], m![Rows]>());
    }

    /// A level takes other names for its digits in their places, and none that another level has.
    #[test]
    fn a_level_keeps_its_places() {
        axes![Slot = 64];
        let whole = <m![Odd # 4, Rows]>::CONST;
        assert!(keeps_places::<m![Rows], m![Slot], false>(whole));
        assert!(keeps_places::<m![Odd # 4], m![Odd # 4], false>(whole));
        assert!(keeps_places::<m![64], m![Slot], true>(whole));
        assert!(!keeps_places::<m![64], m![Slot], false>(whole));
        assert!(!keeps_places::<m![Rows], m![Rows % 8, Rows / 8], true>(
            whole
        ));
        assert!(!keeps_places::<m![Width], m![Rows, Slot = 2], true>(
            <m![Rows, Width]>::CONST
        ));
    }

    /// A reduction shrinks the digits of its own axis and no other.
    #[test]
    fn a_reduction_shrinks_one_axis() {
        let both = <m![Rows, Width]>::CONST;
        assert!(only_axis::<Width>(both, <m![Rows]>::CONST));
        assert!(!only_axis::<Width>(both, <m![Width]>::CONST));
    }
}
