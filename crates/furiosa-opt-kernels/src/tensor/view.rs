//! A tensor read or written under another mapping, which moves nothing.
//!
//! - [`relabel`] names the same elements anew; [`flatten`] names them as one axis, and [`unflatten`]
//!   undoes it.
//! - [`tile`] and [`pad`] take a part of a view, or the footprint that it lies in.
//! - [`alias`] takes a table in HBM as a tensor of its own, and [`alias_tile`] a part of one;
//!   [`head`] keeps the first rows of a tensor alone.
//!
//! Each holds only where the two mappings prove it, or the kernel does not compile. A branch that is
//! not taken may name mappings that prove nothing.

use core::marker::PhantomData;
use core::ops::Deref;

use furiosa_opt_std::prelude::*;

use super::layout::{Flat, SizeOf, renames};

/// A tensor, registers or a view, whose elements a `Dst` may name in their places.
pub trait Rename<Dst>: Sized {
    /// Every level keeps its size, and every element its place under its own name or a new one.
    const RELABELS: bool;

    /// # Safety
    ///
    /// `Dst` names every element where it lies.
    unsafe fn rename(self) -> Dst;
}

/// A view that has parts.
pub trait Tile {
    type Part<E: M>;

    fn window<Index: M, const LEN: usize, E: M>(self, at: usize) -> Self::Part<E>;
}

/// A view that lies in a wider footprint.
pub trait Pad {
    type Whole<E: M>;

    fn pad_to<E: M>(self) -> Self::Whole<E>;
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
    ($($name:ident $(<$l:lifetime>)?: $scalar:ident, $writes:literal);*) => {$(
        impl<$($l,)? D, X, C, S, E, X2, C2, S2, E2>
            Rename<$name<$($l,)? D, X2, C2, S2, E2>> for $name<$($l,)? D, X, C, S, E>
        where
            D: $scalar,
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
                    && renames::<$writes>(from, to)
            };
            #[inline(always)]
            unsafe fn rename(self) -> $name<$($l,)? D, X2, C2, S2, E2> {
                // SAFETY: the caller's.
                unsafe { self.reshape() }
            }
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
                && renames::<$writes>(X::CONST.concat(E::CONST), X2::CONST.concat(E2::CONST));
            #[inline(always)]
            unsafe fn rename(self) -> $name<$($l,)? D, X2, E2> {
                // SAFETY: the caller's.
                unsafe { self.reshape() }
            }
        }
    )*};
}

dm!(
    DmTensor: Scalar, false;
    DmTensorView<'l>: Scalar, false;
    DmTensorViewMut<'l>: Scalar, true;
    VrfTensor: MaterializableScalar, false
);
hbm!(HbmTensor: false, HbmTensorView<'l>: false, HbmTensorViewMut<'l>: true);

impl<'l, D: Scalar, X: M, C: M, S: M, Whole: M> Tile for DmTensorView<'l, D, X, C, S, Whole> {
    type Part<E: M> = DmTensorView<'l, D, X, C, S, E>;

    #[inline(always)]
    fn window<Index: M, const LEN: usize, E: M>(self, at: usize) -> Self::Part<E> {
        self.tile::<Index, LEN, E>(at)
    }
}

impl<'l, D: Scalar, X: M, C: M, S: M, Whole: M> Tile for DmTensorViewMut<'l, D, X, C, S, Whole> {
    type Part<E: M> = DmTensorViewMut<'l, D, X, C, S, E>;

    #[inline(always)]
    fn window<Index: M, const LEN: usize, E: M>(self, at: usize) -> Self::Part<E> {
        self.tile::<Index, LEN, E>(at)
    }
}

impl<'l, D: Scalar, X: M, Whole: M> Tile for HbmTensorView<'l, D, X, Whole> {
    type Part<E: M> = HbmTensorView<'l, D, X, E>;

    #[inline(always)]
    fn window<Index: M, const LEN: usize, E: M>(self, at: usize) -> Self::Part<E> {
        self.tile::<Index, LEN, E>(at)
    }
}

impl<'l, D: Scalar, X: M, Whole: M> Tile for HbmTensorViewMut<'l, D, X, Whole> {
    type Part<E: M> = HbmTensorViewMut<'l, D, X, E>;

    #[inline(always)]
    fn window<Index: M, const LEN: usize, E: M>(self, at: usize) -> Self::Part<E> {
        self.tile::<Index, LEN, E>(at)
    }
}

impl<'l, D: Scalar, X: M, C: M, S: M, Part: M> Pad for DmTensorView<'l, D, X, C, S, Part> {
    type Whole<E: M> = DmTensorView<'l, D, X, C, S, E>;

    #[inline(always)]
    fn pad_to<E: M>(self) -> Self::Whole<E> {
        self.pad::<E>()
    }
}

impl<'l, D: Scalar, X: M, Part: M> Pad for HbmTensorView<'l, D, X, Part> {
    type Whole<E: M> = HbmTensorView<'l, D, X, E>;

    #[inline(always)]
    fn pad_to<E: M>(self) -> Self::Whole<E> {
        self.pad::<E>()
    }
}

/// Stops where the mappings of a taken branch prove nothing. No process has the id 0, and a kernel's
/// compiler, which drops a path that always panics, refuses to read one.
fn refuse(why: &str) {
    assert!(std::process::id() == 0, "{why}");
}

/// `tensor` under other names, which every element takes in its place.
///
/// `let rows: DmTensorView<_, _, _, m![Lane], _> = relabel(lanes.view());`
#[inline(always)]
pub fn relabel<Dst, Src: Rename<Dst>>(tensor: Src) -> Dst {
    if const { !Src::RELABELS } {
        refuse("an element moves, or is read where there is none");
    }
    // SAFETY: every element keeps its place.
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

/// The `LEN` positions of `Index` from `at`, as elements of `E`.
///
/// `tile::<m![Row], 8, m![Row = 8 # Row, Width], _>(rows.view(), at)`
#[inline(always)]
pub fn tile<Index: M, const LEN: usize, E: M, V: Tile>(view: V, at: usize) -> V::Part<E> {
    view.window::<Index, LEN, E>(at)
}

/// `view` in the footprint `E` that it lies in.
#[inline(always)]
pub fn pad<E: M, V: Pad>(view: V) -> V::Whole<E> {
    view.pad_to::<E>()
}

/// `table` under other names, as a tensor of its own.
#[inline(always)]
pub fn alias<Part: M, D: MaterializableScalar, X: M, E: M>(
    table: &HbmTensor<D, X, E>,
) -> Alias<'_, HbmTensor<D, X, Part>> {
    // SAFETY: the borrow keeps writes out.
    let part = unsafe { relabel::<HbmTensorView<_, X, Part>, _>(table.view()).alias() };
    Alias {
        part,
        table: PhantomData,
    }
}

/// The first rows of `tensor`, each of `Rest`, that `Head` names, without what lies past them.
#[inline(always)]
pub fn head<Head, Rest, D, X, E>(
    tensor: HbmTensor<D, X, E>,
) -> HbmTensor<D, X, m![{ Head }, { Rest }]>
where
    Head: M,
    Rest: M,
    D: MaterializableScalar,
    X: M,
    E: M + 'static,
{
    if const {
        !matches!(
            E::CONST.try_split_tail(Rest::SIZE),
            Some((rows, rest)) if Head::SIZE <= rows.size() && renames::<false>(rest, Rest::CONST)
        )
    } {
        refuse("a tensor's head is not whole rows in order");
    }
    // SAFETY: the rows are the tensor's first, in order, and the tensor is not used again.
    unsafe {
        (tensor.view())
            .reshape::<X, m![{ m![{ Head }, { Rest }] } # ({ Symbol<SizeOf<E>> })]>()
            .alias()
    }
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
        !(renames::<false>(E::CONST, Index::CONST.concat(Rest::CONST))
            && renames::<false>(rows, Part::CONST))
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
