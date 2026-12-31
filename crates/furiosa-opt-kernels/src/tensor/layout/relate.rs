//! What a pass asks of two mappings beyond what [`ConstMapping`] answers.

use core::any::TypeId;

use furiosa_opt_std::prelude::*;

/// Whether `A` and `B` are one mapping. [`Factor::Opaque`] cells equal nothing, themselves
/// included, so a mapping that holds them is known by its type.
pub(crate) const fn same_mapping<A: M + 'static, B: M + 'static>() -> bool {
    TypeId::of::<A>() == TypeId::of::<B>() || A::CONST.eq(B::CONST)
}

/// Whether `to` names the elements of a tensor of `from` where they lie, so that reading one as the
/// other moves nothing.
///
/// - A digit that `from` holds keeps its place; any other is a new name for what lies there.
/// - Copies stay copies or take names, and what `to` reads as padding may hold anything.
/// - What `to` reads as an element or as copies is one in `from` too: no padding, and no values that
///   differ.
/// - With `WRITES`, every cell that `to` names is written: copies in `from` stay copies, as naming
///   them would write one alone, and only padding that a write may fill is.
///
/// Cells of [`Factor::Opaque`] are known by their place alone: they are one in both, or copies in
/// `from`, whatever `to` says of them.
pub(crate) const fn renames<const WRITES: bool>(from: ConstMapping, to: ConstMapping) -> bool {
    /// Whether the elements that lie from `at` on, as many as `name` tells apart, are what it says.
    const fn lies<const WRITES: bool>(from: ConstMapping, name: Factor, at: usize) -> bool {
        let end = at * name.extent();
        let (mut i, mut start) = (from.factors().len(), 1);
        while i > 0 {
            i -= 1;
            let source = from.factors()[i];
            let stop = start * source.extent();
            let low = if start > at { start } else { at };
            let high = if stop < end { stop } else { end };
            if low < high {
                // The part of each factor between the two bounds, a digit where they divide it.
                let aligned = low.is_multiple_of(start)
                    && low.is_multiple_of(at)
                    && high.is_multiple_of(low)
                    && stop.is_multiple_of(high)
                    && end.is_multiple_of(high);
                let named = ConstMapping::of(digit(name, low / at, high / low));
                // The digit is of a new axis, or `from` holds it here or nowhere.
                let free = !has_axis(from, name)
                    || aligned
                        && (lacks(from, digit(name, low / at, high / low))
                            || ConstMapping::of(digit(source, low / start, high / low)).eq(named));
                let filler = matches!(
                    source,
                    Factor::Padding {
                        kind: PaddingKind::Top,
                        ..
                    }
                );
                let kept = match (source, name) {
                    (Factor::Axis { .. }, Factor::Axis { .. }) => free,
                    (Factor::Axis { .. }, Factor::Copies { .. }) => WRITES,
                    (Factor::Copies { .. }, Factor::Copies { .. }) => aligned,
                    (Factor::Copies { .. }, Factor::Axis { .. }) => !WRITES && free,
                    (Factor::Copies { .. }, _) => !WRITES,
                    (
                        Factor::Padding { .. } | Factor::Axis { .. },
                        Factor::Padding { kind: to, .. },
                    ) => !WRITES || filler || matches!(to, PaddingKind::Bottom),
                    (Factor::Padding { .. }, Factor::Axis { .. }) => WRITES && filler && free,
                    (Factor::Padding { .. }, Factor::Copies { .. }) => WRITES && filler,
                    (Factor::Opaque { .. }, Factor::Opaque { .. }) => start == at && stop == end,
                    (Factor::Opaque { .. }, _) | (_, Factor::Opaque { .. }) => false,
                };
                if !kept {
                    return false;
                }
            }
            start = stop;
        }
        true
    }

    if from.size() == 0 || from.size() != to.size() {
        return false;
    }
    let (mut i, mut at) = (to.factors().len(), 1);
    while i > 0 {
        i -= 1;
        let name = to.factors()[i];
        // One name for two digits, or for two axes.
        if let Some((outer, _)) = to.try_split_tail(at * name.extent())
            && !lacks(outer, name)
        {
            return false;
        }
        if !lies::<WRITES>(from, name, at) {
            return false;
        }
        at *= name.extent();
    }
    true
}

/// Whether no factor of `map` overlaps `digit` or names another axis alike.
const fn lacks(map: ConstMapping, digit: Factor) -> bool {
    let mut i = 0;
    while i < map.factors().len() {
        let factor = map.factors()[i];
        if matches!((factor, digit), (Factor::Axis { .. }, Factor::Axis { .. }))
            && !ConstMapping::of(factor).disjoint(ConstMapping::of(digit))
        {
            return false;
        }
        i += 1;
    }
    true
}

/// `extent` steps of `factor`, `step` of its own each.
const fn digit(factor: Factor, step: usize, extent: usize) -> Factor {
    match factor {
        Factor::Axis {
            name, size, stride, ..
        } => Factor::Axis {
            name,
            size,
            stride: stride * step,
            extent,
        },
        factor => factor,
    }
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

    /// A tensor takes new names for its digits and copies in their places, and reads no padding.
    #[test]
    fn a_renaming_moves_nothing() {
        axes![Slot = 64, Half = 32];
        const fn reads(from: ConstMapping, to: ConstMapping) -> (bool, bool) {
            (renames::<false>(from, to), renames::<true>(from, to))
        }
        let (rows, both) = (<m![Rows]>::CONST, <m![Rows, Width]>::CONST);
        for (from, to, kept) in [
            (rows, <m![Slot]>::CONST, (true, true)),
            (rows, <m![Rows / 8, Rows % 8]>::CONST, (true, true)),
            (rows, <m![Slot / 8, Rows % 8]>::CONST, (true, true)),
            (rows, <m![Rows % 8, Rows / 8]>::CONST, (false, false)),
            (both, <m![Width, Rows]>::CONST, (false, false)),
            (both, <m![Rows, Slot, 1 # 2]>::CONST, (true, false)),
            (<m![Rows / 8, Slot % 8]>::CONST, rows, (true, true)),
            (both, <m![Rows, Slot, 1 #{!} 2]>::CONST, (true, true)),
            (both, <m![Rows, Slot, 2]>::CONST, (false, true)),
            (both, <m![Slot, Slot, Rows % 2]>::CONST, (false, false)),
            (<m![64]>::CONST, <m![Slot]>::CONST, (true, false)),
            (<m![64]>::CONST, <m![Half # 64]>::CONST, (true, false)),
            (<m![8, Rows % 8]>::CONST, rows, (true, false)),
            (
                <m![8, Rows % 8]>::CONST,
                <m![Rows % 8, Slot % 8]>::CONST,
                (false, false),
            ),
            (<m![Half # 64]>::CONST, <m![Slot]>::CONST, (false, true)),
            (<m![Half #{!} 64]>::CONST, <m![Slot]>::CONST, (false, false)),
            (
                <m![Half # 64]>::CONST,
                <m![Rows = 32 # 64]>::CONST,
                (true, true),
            ),
            (<m![Odd # 4]>::CONST, <m![Odd # 4]>::CONST, (true, true)),
            (<m![4]>::CONST, <m![Odd # 4]>::CONST, (true, false)),
            (<m![Rows / 16]>::CONST, <m![Odd # 4]>::CONST, (false, false)),
        ] {
            assert_eq!(reads(from, to), kept, "{from:?} as {to:?}");
        }
    }

    /// A reduction shrinks the digits of its own axis and no other.
    #[test]
    fn a_reduction_shrinks_one_axis() {
        let both = <m![Rows, Width]>::CONST;
        assert!(only_axis::<Width>(both, <m![Rows]>::CONST));
        assert!(!only_axis::<Width>(both, <m![Width]>::CONST));
    }
}
