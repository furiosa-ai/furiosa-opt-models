//! A tensor under other names for the places it already has.
//!
//! The standard library's `reshape` is unsafe, because it checks the sizes of two layouts and not
//! what they say of each place. Here both are read when the kernel compiles, and a reshape that
//! would move a value, or name one that is not there, does not compile.
//!
//! `Dm::<m![1], m![1 # 2], m![Head], m![Key / 8, Key % 8]>::view_as(view)`

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{ConstMap, ConstMapping};

/// A layout in data memory, for a tensor that has another of the same places.
///
/// [`regroup`](Self::regroup) takes any mapping for the levels it leaves alone, so generic code needs
/// to read only the elements.
///
/// Digits of an axis may split and join within a level, and the copies of a broadcast may take the
/// names of axes that no value depends on. Nothing else is proven to stay in place: neither a
/// permutation nor padding that ends partway through a digit.
pub struct Dm<X, C, S, E>(PhantomData<fn() -> (X, C, S, E)>);

impl<X: ConstMapping, C: ConstMapping, S: ConstMapping, E: ConstMapping> Dm<X, C, S, E> {
    pub fn reshape<D: Scalar, X1, C1, S1, E1>(
        tensor: DmTensor<D, X1, C1, S1, E1>,
    ) -> DmTensor<D, X, C, S, E>
    where
        X1: ConstMapping,
        C1: ConstMapping,
        S1: ConstMapping,
        E1: ConstMapping,
    {
        const { check([X1::MAP, C1::MAP, S1::MAP, E1::MAP], Self::MAPS) };
        // SAFETY: every place keeps its value under both layouts, as checked above.
        unsafe { tensor.reshape() }
    }

    /// [`reshape`](Self::reshape) of a view.
    pub fn view_as<D: Scalar, X1, C1, S1, E1>(
        view: DmTensorView<'_, D, X1, C1, S1, E1>,
    ) -> DmTensorView<'_, D, X, C, S, E>
    where
        X1: ConstMapping,
        C1: ConstMapping,
        S1: ConstMapping,
        E1: ConstMapping,
    {
        const { check([X1::MAP, C1::MAP, S1::MAP, E1::MAP], Self::MAPS) };
        // SAFETY: every place keeps its value under both layouts, as checked above.
        unsafe { view.reshape() }
    }

    /// [`reshape`](Self::reshape) of a view to write. Its copies keep their name: under another, the
    /// values written to them could differ.
    pub fn view_mut_as<D: Scalar, X1, C1, S1, E1>(
        view: DmTensorViewMut<'_, D, X1, C1, S1, E1>,
    ) -> DmTensorViewMut<'_, D, X, C, S, E>
    where
        X1: ConstMapping,
        C1: ConstMapping,
        S1: ConstMapping,
        E1: ConstMapping,
    {
        const { check_exact([X1::MAP, C1::MAP, S1::MAP, E1::MAP], Self::MAPS) };
        // SAFETY: both layouts give every place the same coordinates, as checked above.
        unsafe { view.reshape() }
    }

    const MAPS: [ConstMap; 4] = [X::MAP, C::MAP, S::MAP, E::MAP];
}

impl<X: M, C: M, S: M, E: ConstMapping> Dm<X, C, S, E> {
    /// The elements under other digits of the same coordinates.
    pub fn regroup<D: Scalar, E1: ConstMapping>(
        tensor: DmTensor<D, X, C, S, E1>,
    ) -> DmTensor<D, X, C, S, E> {
        const { check_exact([E1::MAP], [E::MAP]) };
        // SAFETY: both layouts give every place the same coordinates, as checked above.
        unsafe { tensor.reshape() }
    }

    /// [`regroup`](Self::regroup) of a view.
    pub fn regroup_view<D: Scalar, E1: ConstMapping>(
        view: DmTensorView<'_, D, X, C, S, E1>,
    ) -> DmTensorView<'_, D, X, C, S, E> {
        const { check_exact([E1::MAP], [E::MAP]) };
        // SAFETY: both layouts give every place the same coordinates, as checked above.
        unsafe { view.reshape() }
    }

    /// [`regroup`](Self::regroup) of a view to write.
    pub fn regroup_view_mut<D: Scalar, E1: ConstMapping>(
        view: DmTensorViewMut<'_, D, X, C, S, E1>,
    ) -> DmTensorViewMut<'_, D, X, C, S, E> {
        const { check_exact([E1::MAP], [E::MAP]) };
        // SAFETY: both layouts give every place the same coordinates, as checked above.
        unsafe { view.reshape() }
    }
}

/// [`Dm`] in HBM.
pub struct Hbm<X, E>(PhantomData<fn() -> (X, E)>);

impl<X: ConstMapping, E: ConstMapping> Hbm<X, E> {
    pub fn reshape<D: Scalar, X1: ConstMapping, E1: ConstMapping>(
        tensor: HbmTensor<D, X1, E1>,
    ) -> HbmTensor<D, X, E> {
        const { check([X1::MAP, E1::MAP], Self::MAPS) };
        // SAFETY: every place keeps its value under both layouts, as checked above.
        unsafe { tensor.reshape() }
    }

    /// [`reshape`](Self::reshape) of a view.
    pub fn view_as<D: Scalar, X1: ConstMapping, E1: ConstMapping, Chips>(
        view: HbmTensorView<'_, D, X1, E1, CurrentBackend, Chips>,
    ) -> HbmTensorView<'_, D, X, E, CurrentBackend, Chips> {
        const { check([X1::MAP, E1::MAP], Self::MAPS) };
        // SAFETY: every place keeps its value under both layouts, as checked above.
        unsafe { view.reshape() }
    }

    /// [`Dm::view_mut_as`] in HBM.
    pub fn view_mut_as<D: Scalar, X1: ConstMapping, E1: ConstMapping, Chips>(
        view: HbmTensorViewMut<'_, D, X1, E1, CurrentBackend, Chips>,
    ) -> HbmTensorViewMut<'_, D, X, E, CurrentBackend, Chips> {
        const { check_exact([X1::MAP, E1::MAP], Self::MAPS) };
        // SAFETY: both layouts give every place the same coordinates, as checked above.
        unsafe { view.reshape() }
    }

    const MAPS: [ConstMap; 2] = [X::MAP, E::MAP];
}

impl<X: M, E: ConstMapping> Hbm<X, E> {
    /// [`Dm::regroup`] in HBM.
    pub fn regroup<D: Scalar, E1: ConstMapping>(tensor: HbmTensor<D, X, E1>) -> HbmTensor<D, X, E> {
        const { check_exact([E1::MAP], [E::MAP]) };
        // SAFETY: both layouts give every place the same coordinates, as checked above.
        unsafe { tensor.reshape() }
    }

    /// [`regroup`](Self::regroup) of a view.
    pub fn regroup_view<D: Scalar, E1: ConstMapping, Chips>(
        view: HbmTensorView<'_, D, X, E1, CurrentBackend, Chips>,
    ) -> HbmTensorView<'_, D, X, E, CurrentBackend, Chips> {
        const { check_exact([E1::MAP], [E::MAP]) };
        // SAFETY: both layouts give every place the same coordinates, as checked above.
        unsafe { view.reshape() }
    }

    /// [`regroup`](Self::regroup) of a view to write.
    pub fn regroup_view_mut<D: Scalar, E1: ConstMapping, Chips>(
        view: HbmTensorViewMut<'_, D, X, E1, CurrentBackend, Chips>,
    ) -> HbmTensorViewMut<'_, D, X, E, CurrentBackend, Chips> {
        const { check_exact([E1::MAP], [E::MAP]) };
        // SAFETY: both layouts give every place the same coordinates, as checked above.
        unsafe { view.reshape() }
    }
}

const fn check<const N: usize>(from: [ConstMap; N], to: [ConstMap; N]) {
    assert!(
        keeps_values(from, to),
        "a reshape keeps every value in its place, and names only copies anew"
    );
}

const fn check_exact<const N: usize>(from: [ConstMap; N], to: [ConstMap; N]) {
    let mut level = 0;
    while level < N {
        assert!(
            from[level].eq(to[level]) && from[level].fills_like(to[level]),
            "a reshape to write through keeps the coordinates of every place"
        );
        level += 1;
    }
}

/// Whether each level of `to` is that of `from`, but for copies under names that no digit of `to`
/// beside them has.
const fn keeps_values<const N: usize>(from: [ConstMap; N], to: [ConstMap; N]) -> bool {
    let mut level = 0;
    while level < N {
        let mut held = ConstMap::unit();
        let mut other = 0;
        while other < N {
            if other != level {
                held = held.concat(to[other]);
            }
            other += 1;
        }
        if !from[level].names_copies(to[level], held) || !from[level].fills_like(to[level]) {
            return false;
        }
        level += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![Rows = 64, Width = 128, Few = 5, Some = 5];

    fn keeps<From: ConstMapping, To: ConstMapping>() -> bool {
        keeps_values([From::MAP], [To::MAP])
    }

    /// Digits split and join in place; a permutation, another axis and another end of the values do
    /// not pass for one.
    #[test]
    fn takes_the_same_places_alone() {
        assert!(keeps::<m![Rows, Width], m![Rows / 8, Rows % 8, Width]>());
        assert!(keeps::<m![Rows # 128], m![1 # 2, Rows]>());
        assert!(!keeps::<m![Rows / 8, Rows % 8], m![Rows % 8, Rows / 8]>());
        assert!(!keeps::<m![Rows], m![Width / 2]>());
        assert!(!keeps::<m![Few # 8], m![Some # 8]>());
        assert!(!keeps::<m![1 # 8], m![8]>());
    }

    /// Padding of another kind is another promise to its reader, where two factors join too.
    #[test]
    fn refuses_padding_of_another_kind() {
        assert!(keeps::<m![Rows #{!} 128], m![Rows #{!} 128]>());
        assert!(!keeps::<m![Rows # 128], m![Rows #{!} 128]>());
        assert!(!keeps::<m![1 # 2, 1 #{!} 4], m![1 # 8]>());
    }

    /// Copies take any names their values do not depend on; named digits keep their place.
    #[test]
    fn copies_take_only_independent_names() {
        type Copies = m![8, Width / 32];
        let beside = |to: ConstMap, held: ConstMap| keeps_values([Copies::MAP, held], [to, held]);
        let (none, inner) = (ConstMap::unit(), <m![Width % 32]>::MAP);
        assert!(beside(<m![Rows / 8, Width / 32]>::MAP, inner));
        assert!(beside(<m![Rows / 32, Rows % 4, Width / 32]>::MAP, inner));
        assert!(!beside(
            <m![Rows / 8, Width / 32]>::MAP,
            <m![Rows % 16]>::MAP
        ));
        assert!(!beside(<m![Width % 64 / 8, Width / 32]>::MAP, none));
        assert!(!beside(<m![Width / 32, Rows / 8]>::MAP, none));
        assert!(!beside(<m![Rows / 16, Width / 32]>::MAP, none));
        assert!(!keeps::<m![8 # 16], m![Rows / 4]>());
    }

    /// Two factors of copies cannot both be one digit, in a level or across two.
    #[test]
    fn copies_do_not_share_a_name() {
        assert!(!keeps::<m![4], m![Rows % 2, Rows % 2]>());
        let (two, digit) = (<m![2]>::MAP, <m![Rows % 2]>::MAP);
        assert!(keeps_values([two, two], [digit, two]));
        assert!(!keeps_values([two, two], [digit, digit]));
    }
}
