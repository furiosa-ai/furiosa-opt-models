//! What the compile-time reflection of a mapping says against the mapping itself.

use furiosa_opt_kernels::primitives::hardware::layout::ConstMap;
use furiosa_opt_std::prelude::*;
use std::collections::BTreeMap;

axes![Row = 64, Outer = 4, Inner = 8];

mod other {
    use furiosa_opt_std::prelude::*;

    axes![Row = 64, Inner = 16];
}

/// The value of each axis that `map` places at element `at`, by the axis's name and size.
fn coordinates(map: &ConstMap, mut at: usize) -> BTreeMap<(&'static str, usize), usize> {
    let mut found = BTreeMap::new();
    for atom in map.atoms().iter().rev() {
        let digit = at % atom.extent;
        at /= atom.extent;
        if atom.named {
            *found
                .entry((atom.ident.as_str(), atom.full_size))
                .or_default() += digit * atom.stride;
        }
    }
    assert_eq!(at, 0, "an element past the mapping");
    found
}

/// A resize keeps the first elements of an axis, whether or not their count divides it.
#[test]
fn resize_keeps_the_leading_elements() {
    let prefix = |map: ConstMap, size: usize| {
        assert_eq!(map.size(), size);
        for at in 0..size {
            let want = BTreeMap::from([(("Row", 64), at)]);
            assert_eq!(coordinates(&map, at), want, "{at} of {size}");
        }
    };
    prefix(ConstMap::of::<m![Row = 3]>(), 3);
    prefix(ConstMap::of::<m![Row = 4]>(), 4);
    prefix(ConstMap::of::<m![Row = 64]>(), 64);
    assert_eq!(<m![Row = 3]>::SIZE, 3);
}

/// A prefix of several axes is a product of digits only when it holds whole inner ones.
#[test]
fn a_prefix_that_cuts_inner_digits_is_refused() {
    let whole = ConstMap::of::<m![Outer, Inner]>();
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

/// The device knows an axis by its name and size: two types that share both collide as one axis
/// does with itself, and a type that shares the name alone does not.
#[test]
fn axes_of_one_name_and_size_collide() {
    assert_eq!(
        <m![Row]>::to_value(),
        <Symbol<other::Row> as M>::to_value(),
        "the device's own view"
    );
    let (here, there) = (ConstMap::of::<m![Row]>(), ConstMap::symbol::<other::Row>());
    assert!(here.eq(there));
    assert!(!here.disjoint(there));
    assert!(!there.disjoint(ConstMap::of::<m![Row / 8]>()));
    assert!(here.shares_axis(there));
    assert!(here.contains_map(there));
    assert!(
        ConstMap::of::<m![Row / 8]>()
            .disjoint(ConstMap::of::<Modulo<Symbol<other::Row>, Broadcast<8>>>())
    );

    let (narrow, wide) = (
        ConstMap::of::<m![Inner]>(),
        ConstMap::symbol::<other::Inner>(),
    );
    assert!(!narrow.eq(wide));
    assert!(narrow.disjoint(wide));
    assert!(!narrow.shares_axis(wide));
}
