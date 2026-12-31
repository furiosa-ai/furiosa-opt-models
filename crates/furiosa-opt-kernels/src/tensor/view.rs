//! A tensor read or written under another mapping, which moves nothing.
//!
//! - [`relabel`], [`regroup`] and [`recast`] name the same elements anew; [`flatten`] names them as
//!   one axis, and [`unflatten`] undoes it.
//! - [`tile`] and [`pad`] take a part of a view, or the footprint that it lies in.
//! - [`alias_tile`] takes a part of a table in HBM as a tensor of its own.
//!
//! Each holds only where the two mappings prove it, or the kernel does not compile. A branch that is
//! not taken may name mappings that prove nothing.

use core::marker::PhantomData;
use core::ops::Deref;

use furiosa_opt_std::prelude::*;

use super::layout::{Flat, SizeOf, has_axis, keeps_places};

/// A tensor, or a view of one, whose elements a `Dst` may name in their places.
pub trait Rename<Dst>: Sized {
    /// Every digit keeps its place under its own name or a new one, across all levels.
    const RELABELS: bool;

    /// # Safety
    ///
    /// `Dst` names every element where it lies.
    unsafe fn rename(self) -> Dst;
}

/// As [`Rename`], decided for each level by itself. A mapping of cells that no digit names is known
/// by its type alone.
pub trait Regroup<Dst>: Rename<Dst> {
    /// Every level keeps the places of its elements, by the same rule or as the one mapping.
    const REGROUPS: bool;
    /// As [`REGROUPS`](Self::REGROUPS), with names for the copies that chips, clusters or slices hold
    /// too, unless the view writes: that reaches one copy.
    const RECASTS: bool;
}

/// A view that has a part of `LEN` positions of `Index`.
pub trait Window<Index, const LEN: usize, Dst> {
    fn window(self, at: usize) -> Dst;
}

/// A view that lies in a wider footprint.
pub trait Pad<Dst> {
    fn pad_to(self) -> Dst;
}

/// A part of a table that nothing writes while this borrows it.
#[derive(Debug)]
pub struct Alias<'a, T> {
    part: T,
    table: PhantomData<&'a T>,
}

impl<T> Deref for Alias<'_, T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        &self.part
    }
}

/// `$writes` refuses a name for copies.
macro_rules! dm {
    ($($name:ident $(<$l:lifetime>)?: $writes:literal),*) => {$(
        impl<$($l,)? D, X, C, S, E, X2, C2, S2, E2>
            Rename<$name<$($l,)? D, X2, C2, S2, E2>> for $name<$($l,)? D, X, C, S, E>
        where
            D: Scalar,
            X: M,
            C: M,
            S: M,
            E: M,
            X2: M,
            C2: M,
            S2: M,
            E2: M,
        {
            const RELABELS: bool = {
                let from = X::CONST.concat(C::CONST).concat(S::CONST).concat(E::CONST);
                let to = X2::CONST.concat(C2::CONST).concat(S2::CONST).concat(E2::CONST);
                X::SIZE == X2::SIZE
                    && C::SIZE == C2::SIZE
                    && S::SIZE == S2::SIZE
                    && from.relabels(to, if $writes { usize::MAX } else { E::SIZE })
            };
            #[inline(always)]
            unsafe fn rename(self) -> $name<$($l,)? D, X2, C2, S2, E2> {
                // SAFETY: the caller's.
                unsafe { self.reshape() }
            }
        }

        impl<$($l,)? D, X, C, S, E, X2, C2, S2, E2>
            Regroup<$name<$($l,)? D, X2, C2, S2, E2>> for $name<$($l,)? D, X, C, S, E>
        where
            D: Scalar,
            X: M + 'static,
            C: M + 'static,
            S: M + 'static,
            E: M + 'static,
            X2: M + 'static,
            C2: M + 'static,
            S2: M + 'static,
            E2: M + 'static,
        {
            const REGROUPS: bool = {
                let whole = X::CONST.concat(C::CONST).concat(S::CONST).concat(E::CONST);
                keeps_places::<X, X2, false>(whole)
                    && keeps_places::<C, C2, false>(whole)
                    && keeps_places::<S, S2, false>(whole)
                    && keeps_places::<E, E2, false>(whole)
            };
            const RECASTS: bool = {
                let whole = X::CONST.concat(C::CONST).concat(S::CONST).concat(E::CONST);
                keeps_places::<X, X2, { !$writes }>(whole)
                    && keeps_places::<C, C2, { !$writes }>(whole)
                    && keeps_places::<S, S2, { !$writes }>(whole)
                    && keeps_places::<E, E2, false>(whole)
            };
        }
    )*};
}

macro_rules! hbm {
    ($($name:ident $(<$l:lifetime>)?: $writes:literal),*) => {$(
        impl<$($l,)? D, X, E, X2, E2> Rename<$name<$($l,)? D, X2, E2>> for $name<$($l,)? D, X, E>
        where
            D: Scalar,
            X: M,
            E: M,
            X2: M,
            E2: M,
        {
            const RELABELS: bool = X::SIZE == X2::SIZE
                && (X::CONST.concat(E::CONST)).relabels(
                    X2::CONST.concat(E2::CONST),
                    if $writes { usize::MAX } else { E::SIZE },
                );
            #[inline(always)]
            unsafe fn rename(self) -> $name<$($l,)? D, X2, E2> {
                // SAFETY: the caller's.
                unsafe { self.reshape() }
            }
        }

        impl<$($l,)? D, X, E, X2, E2> Regroup<$name<$($l,)? D, X2, E2>> for $name<$($l,)? D, X, E>
        where
            D: Scalar,
            X: M + 'static,
            E: M + 'static,
            X2: M + 'static,
            E2: M + 'static,
        {
            const REGROUPS: bool = {
                let whole = X::CONST.concat(E::CONST);
                keeps_places::<X, X2, false>(whole) && keeps_places::<E, E2, false>(whole)
            };
            const RECASTS: bool = {
                let whole = X::CONST.concat(E::CONST);
                keeps_places::<X, X2, { !$writes }>(whole) && keeps_places::<E, E2, false>(whole)
            };
        }
    )*};
}

dm!(DmTensor: false, DmTensorView<'l>: false, DmTensorViewMut<'l>: true);
hbm!(HbmTensor: false, HbmTensorView<'l>: false, HbmTensorViewMut<'l>: true);

impl<'l, Index, D, X, C, S, E, E2, const LEN: usize>
    Window<Index, LEN, DmTensorView<'l, D, X, C, S, E2>> for DmTensorView<'l, D, X, C, S, E>
where
    Index: M,
    D: Scalar,
    X: M,
    C: M,
    S: M,
    E: M,
    E2: M,
{
    #[inline(always)]
    fn window(self, at: usize) -> DmTensorView<'l, D, X, C, S, E2> {
        self.tile::<Index, LEN, E2>(at)
    }
}

impl<'l, Index, D, X, C, S, E, E2, const LEN: usize>
    Window<Index, LEN, DmTensorViewMut<'l, D, X, C, S, E2>> for DmTensorViewMut<'l, D, X, C, S, E>
where
    Index: M,
    D: Scalar,
    X: M,
    C: M,
    S: M,
    E: M,
    E2: M,
{
    #[inline(always)]
    fn window(self, at: usize) -> DmTensorViewMut<'l, D, X, C, S, E2> {
        self.tile::<Index, LEN, E2>(at)
    }
}

impl<'l, Index: M, D: Scalar, X: M, E: M, E2: M, const LEN: usize>
    Window<Index, LEN, HbmTensorView<'l, D, X, E2>> for HbmTensorView<'l, D, X, E>
{
    #[inline(always)]
    fn window(self, at: usize) -> HbmTensorView<'l, D, X, E2> {
        self.tile::<Index, LEN, E2>(at)
    }
}

impl<'l, Index: M, D: Scalar, X: M, E: M, E2: M, const LEN: usize>
    Window<Index, LEN, HbmTensorViewMut<'l, D, X, E2>> for HbmTensorViewMut<'l, D, X, E>
{
    #[inline(always)]
    fn window(self, at: usize) -> HbmTensorViewMut<'l, D, X, E2> {
        self.tile::<Index, LEN, E2>(at)
    }
}

impl<'l, D: Scalar, X: M, C: M, S: M, E: M, E2: M> Pad<DmTensorView<'l, D, X, C, S, E2>>
    for DmTensorView<'l, D, X, C, S, E>
{
    #[inline(always)]
    fn pad_to(self) -> DmTensorView<'l, D, X, C, S, E2> {
        self.pad::<E2>()
    }
}

impl<'l, D: Scalar, X: M, E: M, E2: M> Pad<HbmTensorView<'l, D, X, E2>>
    for HbmTensorView<'l, D, X, E>
{
    #[inline(always)]
    fn pad_to(self) -> HbmTensorView<'l, D, X, E2> {
        self.pad::<E2>()
    }
}

/// Whether `part` is a new axis over rows of `rest`. A table may have an axis of its name and another
/// size, which is not the same one.
const fn names_run(table: ConstMapping, rest: ConstMapping, part: ConstMapping) -> bool {
    let Some((run, row)) = part.try_split_tail(rest.size()) else {
        return false;
    };
    match run.factors() {
        [axis @ Factor::Axis { stride: 1, .. }] => row.eq(rest) && !has_axis(table, *axis),
        _ => false,
    }
}

/// Stops where the mappings of a taken branch prove nothing. No process has the id 0, and a kernel's
/// compiler, which drops a path that always panics, refuses to read one.
fn refuse(why: &str) {
    assert!(std::process::id() == 0, "{why}");
}

/// `tensor` under other names, which every digit takes in its place.
///
/// `let rows: DmTensorView<_, _, _, m![Lane], _> = relabel(lanes.view());`
#[inline(always)]
pub fn relabel<Dst, Src: Rename<Dst>>(tensor: Src) -> Dst {
    if const { !Src::RELABELS } {
        refuse("a digit moves, repeats or is padded");
    }
    // SAFETY: every digit keeps its place.
    unsafe { tensor.rename() }
}

/// [`relabel`] level by level, where the elements of a level that keeps its mapping are of any kind.
#[inline(always)]
pub fn regroup<Dst, Src: Regroup<Dst>>(tensor: Src) -> Dst {
    if const { !Src::REGROUPS } {
        refuse("a level moves its elements");
    }
    // SAFETY: every level keeps the places of its elements.
    unsafe { tensor.rename() }
}

/// [`regroup`], with names for the copies that chips, clusters or slices hold.
#[inline(always)]
pub fn recast<Dst, Src: Regroup<Dst>>(tensor: Src) -> Dst {
    if const { !Src::RECASTS } {
        refuse("a level moves its elements, or repeats them");
    }
    // SAFETY: the elements stay, and any copy is the value that its name reads.
    unsafe { tensor.rename() }
}

/// The elements of each slice as one axis, for a pass that treats them alike.
#[inline(always)]
pub fn flatten<D: Scalar, X: M, C: M, S: M, E: M + 'static>(
    view: DmTensorView<'_, D, X, C, S, E>,
) -> DmTensorView<'_, D, X, C, S, m![{ Symbol<Flat<E>> }]> {
    // SAFETY: the axis numbers the cells of `E` in their order.
    unsafe { view.reshape() }
}

/// Undoes [`flatten`].
#[inline(always)]
pub fn unflatten<D: Scalar, X: M, C: M, S: M, E: M + 'static>(
    tensor: DmTensor<D, X, C, S, m![{ Symbol<Flat<E>> }]>,
) -> DmTensor<D, X, C, S, E> {
    // SAFETY: the axis numbers the cells of `E` in their order.
    unsafe { tensor.reshape() }
}

/// The `LEN` positions of `Index` from `at`.
///
/// `tile::<m![Row], 8, _, _>(rows.view(), at)`
#[inline(always)]
pub fn tile<Index, const LEN: usize, Dst, Src: Window<Index, LEN, Dst>>(
    view: Src,
    at: usize,
) -> Dst {
    view.window(at)
}

/// `view` in the footprint that it lies in.
#[inline(always)]
pub fn pad<Dst, Src: Pad<Dst>>(view: Src) -> Dst {
    view.pad_to()
}

/// Rows of `table` as a tensor of their own: the `LEN` positions of its outermost digits `Index`
/// from `at`, each of `Rest`, under the names of `Part`.
#[inline(always)]
pub fn alias_tile<Index, const LEN: usize, Rest, Part, D, X, E>(
    table: &HbmTensor<D, X, E>,
    at: usize,
) -> Alias<'_, HbmTensor<D, X, Part>>
where
    Index: M + 'static,
    Rest: M,
    Part: M,
    D: MaterializableScalar,
    X: M,
    E: M + 'static,
{
    if const {
        let rows = <m![{ Index } = { LEN }]>::CONST.concat(Rest::CONST);
        !(E::CONST.relabels(Index::CONST.concat(Rest::CONST), usize::MAX)
            && (rows.relabels(Part::CONST, usize::MAX)
                || names_run(E::CONST, Rest::CONST, Part::CONST)))
    } {
        refuse("a table's part is not whole rows in order");
    }
    // SAFETY: the part is one run of the table's rows in order, and the borrow keeps writes out.
    let part = unsafe {
        table
            .view()
            .reshape::<X, m![{ Index }, { Rest }]>()
            .tile::<Index, LEN, m![{ Index } = { LEN } # ({ Symbol<SizeOf<Index>> }), { Rest }]>(at)
            .reshape::<X, m![{ Part } # ({ Symbol<SizeOf<E>> })]>()
            .alias()
    };
    Alias {
        part,
        table: PhantomData,
    }
}
