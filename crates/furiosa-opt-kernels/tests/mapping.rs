//! What the layouts of the kernels take from the constant of a mapping.

use std::collections::BTreeMap;

use furiosa_opt_kernels::tensor::view::{Regroup, Rename};
use furiosa_opt_std::prelude::*;

axes![Row = 64, Outer = 4, Inner = 8];

mod other {
    use furiosa_opt_std::prelude::*;

    axes![Row = 64, Inner = 16];
}

/// The value of each axis that `map` places at element `at`, by the axis's name and size.
fn coordinates(map: &ConstMapping, mut at: usize) -> BTreeMap<(&'static str, usize), usize> {
    let mut found = BTreeMap::new();
    for factor in map.factors().iter().rev() {
        let digit = at % factor.extent();
        at /= factor.extent();
        if let Factor::Axis {
            name, size, stride, ..
        } = factor
        {
            *found.entry((name.as_str(), *size)).or_default() += digit * stride;
        }
    }
    assert_eq!(at, 0, "an element past the mapping");
    found
}

/// A resize keeps the first elements of an axis, whether or not their count divides it.
#[test]
fn resize_keeps_the_leading_elements() {
    let prefix = |map: ConstMapping, size: usize| {
        assert_eq!(map.size(), size);
        for at in 0..size {
            let want = BTreeMap::from([(("Row", 64), at)]);
            assert_eq!(coordinates(&map, at), want, "{at} of {size}");
        }
    };
    prefix(<m![Row = 3]>::CONST, 3);
    prefix(<m![Row = 4]>::CONST, 4);
    prefix(<m![Row = 64]>::CONST, 64);
    assert_eq!(<m![Row = 3]>::SIZE, 3);
}

/// A prefix of several axes is a product of digits only when it holds whole inner ones.
#[test]
fn a_prefix_that_cuts_inner_digits_is_refused() {
    let whole = <m![Outer, Inner]>::CONST;
    for size in 0..=2 * whole.size() {
        let held = size <= 8 && size > 0 || matches!(size, 16 | 24 | 32);
        let Some(prefix) = whole.try_prefix(size) else {
            assert!(!held, "{size} refused");
            continue;
        };
        assert!(held, "{size} taken");
        assert_eq!(prefix.size(), size);
        for at in 0..size {
            let mut found = coordinates(&prefix, at);
            found.retain(|_, value| *value > 0);
            let mut want = BTreeMap::from([(("Outer", 4), at / 8), (("Inner", 8), at % 8)]);
            want.retain(|_, value| *value > 0);
            assert_eq!(found, want, "{at} of {size}");
        }
    }
}

/// The device knows an axis by its name: two types that share it collide, and they are one axis only
/// where they share the size too.
#[test]
fn axes_of_one_name_collide() {
    assert_eq!(
        <m![Row]>::to_value(),
        <Symbol<other::Row> as M>::to_value(),
        "the device's own view"
    );
    let (here, there) = (<m![Row]>::CONST, <Symbol<other::Row>>::CONST);
    assert!(here.eq(there));
    assert!(!here.disjoint(there));
    assert!(!there.disjoint(<m![Row / 8]>::CONST));
    assert!(here.shares_axis(there));
    assert!(here.contains_map(there));
    assert!(<m![Row / 8]>::CONST.disjoint(<Modulo<Symbol<other::Row>, Broadcast<8>>>::CONST));

    let (narrow, wide) = (<m![Inner]>::CONST, <Symbol<other::Inner>>::CONST);
    assert!(!narrow.eq(wide));
    assert!(!narrow.disjoint(wide));
    assert!(narrow.shares_axis(wide));
    assert!(!narrow.contains_map(wide));
}

/// A view takes the names that leave each element in its place: new ones for digits and for the
/// copies of slices, but none in another order, none for copies in a write, and none for cells that
/// no digit names unless their level stays as it is.
#[test]
fn a_view_renames_elements_in_their_places() {
    axes![Lane = 64, Slot = 64];
    type Chips = m![1];
    type Rows<S, E> = DmTensorView<'static, bf16, Chips, m![1], S, E>;
    type RowsMut<S, E> = DmTensorViewMut<'static, bf16, Chips, m![1], S, E>;
    type Padded = m![Outer # 6, Inner];

    let read = [
        <Rows<m![64], m![Row]> as Rename<Rows<m![Lane], m![Slot / 8, Slot % 8]>>>::RELABELS,
        <Rows<m![Lane], Padded> as Regroup<Rows<m![Slot], Padded>>>::REGROUPS,
        <Rows<m![64], Padded> as Regroup<Rows<m![Lane], Padded>>>::RECASTS,
    ];
    assert_eq!(read, [true; 3]);
    let moved = [
        <Rows<m![64], m![Outer, Inner]> as Rename<Rows<m![64], m![Inner, Outer]>>>::RELABELS,
        <Rows<m![Lane], Padded> as Regroup<Rows<m![Inner, Slot % 8], Padded>>>::REGROUPS,
        <Rows<m![64], Padded> as Regroup<Rows<m![Inner, Slot % 8], Padded>>>::RECASTS,
    ];
    assert_eq!(moved, [false; 3]);
    let written = [
        <RowsMut<m![64], m![Row]> as Rename<RowsMut<m![Lane], m![Row]>>>::RELABELS,
        <RowsMut<m![64], Padded> as Regroup<RowsMut<m![Lane], Padded>>>::RECASTS,
    ];
    assert_eq!(written, [false; 2]);
}
