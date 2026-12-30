//! Axes that span chips or an outer split, resolved from two mappings at compile time.

use furiosa_opt_std::prelude::*;

use super::relate::has_axis;

/// The first axis of `map` that `other` lacks and whose full extent divides `cap`: its name, its
/// size and its extent here.
pub(crate) const fn disjoint_axis_dividing(
    map: ConstMapping,
    other: ConstMapping,
    cap: usize,
) -> Option<(Ident, usize, usize)> {
    let mut i = 0;
    while i < map.factors().len() {
        let factor = map.factors()[i];
        if let Factor::Axis { name, size, .. } = factor
            && !has_axis(other, factor)
            && map.extent_of(factor) == size
            && cap.is_multiple_of(size)
        {
            return Some((name, size, size));
        }
        i += 1;
    }
    None
}

/// `(name, size, local half, chunk, rest)` where `hbm` leads with a strided outer split of an axis
/// whose part on each of `chips` chips lies in `local`.
pub(crate) const fn split_outer_join(
    local: ConstMapping,
    hbm: ConstMapping,
    chips: usize,
) -> Option<(Ident, usize, usize, usize, usize)> {
    let factors = hbm.factors();
    if factors.len() < 2 {
        return None;
    }
    let Factor::Axis {
        name,
        size,
        stride,
        extent,
    } = factors[0]
    else {
        return None;
    };
    if stride <= 1
        || !extent.is_multiple_of(chips)
        || !size.is_multiple_of(chips)
        || local.extent_of(factors[0]) * chips != hbm.extent_of(factors[0])
    {
        return None;
    }
    Some((name, size, size / chips, stride, inside(hbm, 0)))
}

/// `(name, size, local half, elements inside)` for joining `chips` parts of one axis of `local`
/// into a contiguous axis of `hbm`, whatever leads it.
pub(crate) const fn join_axis(
    local: ConstMapping,
    hbm: ConstMapping,
    chips: usize,
) -> Option<(Ident, usize, usize, usize)> {
    let factors = local.factors();
    let mut i = 0;
    while i < factors.len() {
        if let Factor::Axis { name, size, .. } = factors[i]
            && !has_axis(hbm, factors[i])
        {
            let half = local.extent_of(factors[i]);
            if let Some(inner) = trailing_after(local, hbm, None, chips * half) {
                return Some((name, size, half, inner));
            }
        }
        i += 1;
    }
    let mut i = 0;
    while i < factors.len() {
        if let Factor::Axis { name, size, .. } = factors[i] {
            let half = local.extent_of(factors[i]);
            if hbm.extent_of(factors[i]) == half * chips
                && let Some(inner) = trailing_after(local, hbm, Some(factors[i]), chips * half)
            {
                return Some((name, size, half, inner));
            }
        }
        i += 1;
    }
    None
}

/// The elements of `hbm` inside its digit of `extent`: `axis`'s, or one that `local` does not name.
const fn trailing_after(
    local: ConstMapping,
    hbm: ConstMapping,
    axis: Option<Factor>,
    extent: usize,
) -> Option<usize> {
    let mut i = 0;
    while i < hbm.factors().len() {
        let factor = hbm.factors()[i];
        let matched = match axis {
            Some(axis) => factor.same_axis(axis),
            None => matches!(factor, Factor::Axis { .. }) && !has_axis(local, factor),
        };
        if matched && factor.extent() == extent {
            return Some(inside(hbm, i));
        }
        i += 1;
    }
    None
}

/// The elements inside factor `at`.
const fn inside(map: ConstMapping, at: usize) -> usize {
    let mut elements = 1;
    let mut i = at + 1;
    while i < map.factors().len() {
        elements *= map.factors()[i].extent();
        i += 1;
    }
    elements
}
