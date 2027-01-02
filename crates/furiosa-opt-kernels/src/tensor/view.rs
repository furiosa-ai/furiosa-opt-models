//! A tensor read or written under another mapping, which moves nothing.
//!
//! - [`relabel`] names the same elements anew; [`flatten`] names them as one axis, and [`unflatten`]
//!   undoes it.
//! - [`tile`] and [`pad`] take a part of a view, or the footprint that it lies in; [`tile_as`] and
//!   [`front`] name the first elements of one anew.
//! - [`copies`] names the slices of a tensor that all of them hold.
//! - [`alias`] takes a table in HBM as a tensor of its own, and [`alias_tile`] a part of one;
//!   [`head`] keeps the first rows of a tensor alone.
//!
//! Each holds only where the two mappings prove it, or the kernel does not compile. A branch that is
//! not taken may name mappings that prove nothing.

use core::marker::PhantomData;
use core::ops::Deref;

use furiosa_opt_std::prelude::*;

use super::layout::{Cells, Flat, Named, Placed, SizeOf, filled, fronts, renames};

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
pub trait Tile: Sized {
    type Part<E: M>;
    /// `E` in the footprint `Foot`, whose other cells a write leaves alone.
    type Within<E: M, Foot: M + 'static>: M;

    fn window<Index: M, const LEN: usize, E: M>(self, at: usize) -> Self::Part<E>;

    /// A part of the view under `Names`, as `E`.
    ///
    /// # Safety
    ///
    /// `Names` and `E` name every element where it lies.
    unsafe fn window_as<Names: M, Index: M, const LEN: usize, Part: M, E: M>(
        self,
        at: usize,
    ) -> Self::Part<E>;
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

impl<'a, T> Alias<'a, T> {
    /// # Safety
    ///
    /// `part` names only memory of `table`, whose borrow keeps every write to it out.
    pub(super) const unsafe fn new<Table>(part: T, _: &'a Table) -> Self {
        Self {
            part,
            table: PhantomData,
        }
    }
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
            S: Cells,
            E: Cells,
            X2: M,
            C2: M,
            S2: Cells,
            E2: Cells,
        {
            const RELABELS: bool = X::SIZE == X2::SIZE
                && C::SIZE == C2::SIZE
                && S::SIZE == S2::SIZE
                && E::SIZE == E2::SIZE
                && (Placed::of::<X>().concat(Placed::of::<C>()))
                    .concat(S::PLACED.concat(E::PLACED))
                    .renames::<$writes>(
                        (Placed::of::<X2>().concat(Placed::of::<C2>()))
                            .concat(S2::PLACED.concat(E2::PLACED)),
                    );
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
            E: Cells,
            X2: M,
            E2: Cells,
        {
            const RELABELS: bool = X::SIZE == X2::SIZE
                && E::SIZE == E2::SIZE
                && (Placed::of::<X>().concat(E::PLACED))
                    .renames::<$writes>(Placed::of::<X2>().concat(E2::PLACED));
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
    type Within<E: M, Foot: M + 'static> = m![{ E } # ({ Symbol<SizeOf<Foot>> })];

    #[inline(always)]
    fn window<Index: M, const LEN: usize, E: M>(self, at: usize) -> Self::Part<E> {
        self.tile::<Index, LEN, E>(at)
    }

    #[inline(always)]
    unsafe fn window_as<Names: M, Index: M, const LEN: usize, Part: M, E: M>(
        self,
        at: usize,
    ) -> Self::Part<E> {
        // SAFETY: the caller's.
        unsafe {
            self.reshape::<X, C, S, Names>()
                .tile::<Index, LEN, Part>(at)
                .reshape::<X, C, S, E>()
        }
    }
}

impl<'l, D: Scalar, X: M, C: M, S: M, Whole: M> Tile for DmTensorViewMut<'l, D, X, C, S, Whole> {
    type Part<E: M> = DmTensorViewMut<'l, D, X, C, S, E>;
    type Within<E: M, Foot: M + 'static> = m![{ E } #{!} ({ Symbol<SizeOf<Foot>> })];

    #[inline(always)]
    fn window<Index: M, const LEN: usize, E: M>(self, at: usize) -> Self::Part<E> {
        self.tile::<Index, LEN, E>(at)
    }

    #[inline(always)]
    unsafe fn window_as<Names: M, Index: M, const LEN: usize, Part: M, E: M>(
        self,
        at: usize,
    ) -> Self::Part<E> {
        // SAFETY: the caller's.
        unsafe {
            self.reshape::<X, C, S, Names>()
                .tile::<Index, LEN, Part>(at)
                .reshape::<X, C, S, E>()
        }
    }
}

impl<'l, D: Scalar, X: M, Whole: M> Tile for HbmTensorView<'l, D, X, Whole> {
    type Part<E: M> = HbmTensorView<'l, D, X, E>;
    type Within<E: M, Foot: M + 'static> = m![{ E } # ({ Symbol<SizeOf<Foot>> })];

    #[inline(always)]
    fn window<Index: M, const LEN: usize, E: M>(self, at: usize) -> Self::Part<E> {
        self.tile::<Index, LEN, E>(at)
    }

    #[inline(always)]
    unsafe fn window_as<Names: M, Index: M, const LEN: usize, Part: M, E: M>(
        self,
        at: usize,
    ) -> Self::Part<E> {
        // SAFETY: the caller's.
        unsafe {
            self.reshape::<X, Names>()
                .tile::<Index, LEN, Part>(at)
                .reshape::<X, E>()
        }
    }
}

impl<'l, D: Scalar, X: M, Whole: M> Tile for HbmTensorViewMut<'l, D, X, Whole> {
    type Part<E: M> = HbmTensorViewMut<'l, D, X, E>;
    type Within<E: M, Foot: M + 'static> = m![{ E } #{!} ({ Symbol<SizeOf<Foot>> })];

    #[inline(always)]
    fn window<Index: M, const LEN: usize, E: M>(self, at: usize) -> Self::Part<E> {
        self.tile::<Index, LEN, E>(at)
    }

    #[inline(always)]
    unsafe fn window_as<Names: M, Index: M, const LEN: usize, Part: M, E: M>(
        self,
        at: usize,
    ) -> Self::Part<E> {
        // SAFETY: the caller's.
        unsafe {
            self.reshape::<X, Names>()
                .tile::<Index, LEN, Part>(at)
                .reshape::<X, E>()
        }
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

/// Whether [`flatten`] numbers the cells of `E`: each is one that a pass may read.
pub const fn flattens<E: Cells>() -> bool {
    !E::PLACED.has_bottom()
}

/// Whether [`unflatten`] gives the cells of `E`: of values that may all differ, none are copies of
/// one another or zeros.
pub const fn unflattens<E: Cells>() -> bool {
    Placed::of::<m![{ Symbol<Flat<E>> }]>().renames::<false>(E::PLACED)
}

/// The cells of each slice as one axis, for a pass that treats them alike. Padding of any value
/// becomes elements of any value.
#[inline(always)]
pub fn flatten<D: Scalar, P: M, C: M, S: M, E: Cells>(
    view: DmTensorView<'_, D, P, C, S, E>,
) -> DmTensorView<'_, D, P, C, S, m![{ Symbol<Flat<E>> }]> {
    if const { !flattens::<E>() } {
        refuse("padding that may not be read becomes an element");
    }
    // SAFETY: the axis numbers the cells of `E` in their order, and each may be read.
    unsafe { view.reshape() }
}

/// Undoes [`flatten`].
#[inline(always)]
pub fn unflatten<D: Scalar, P: M, C: M, S: M, E: Cells>(
    tensor: DmTensor<D, P, C, S, m![{ Symbol<Flat<E>> }]>,
) -> DmTensor<D, P, C, S, E> {
    if const { !unflattens::<E>() } {
        refuse("elements become copies or zeros, which nothing proves");
    }
    // SAFETY: the axis numbers the cells of `E` in their order, and `E` says no more of them.
    unsafe { tensor.reshape() }
}

/// The `LEN` positions of `Index` from `at`, as elements of `E`.
///
/// `tile::<m![Row], 8, m![Row = 8 # Row, Width], _>(rows.view(), at)`
#[inline(always)]
pub fn tile<Index: M, const LEN: usize, E: M, V: Tile>(view: V, at: usize) -> V::Part<E> {
    view.window::<Index, LEN, E>(at)
}

/// The first elements that `Rest` holds from position `at` of `Index` on, under the names of
/// `Front`. They end within `LEN` positions.
///
/// The view's elements are `Outer`, `Index` and `Rest`, or take those names.
#[inline(always)]
pub fn tile_as<Outer, Index, const LEN: usize, Rest, Front, V>(
    view: V,
    at: usize,
) -> V::Part<m![{ Outer }, { V::Within<Front, m![{ Index }, { Rest }]> }]>
where
    Outer: M,
    Index: M + 'static,
    Rest: M + 'static,
    Front: M,
    V: Tile + Rename<V::Part<m![{ Outer }, { Index }, { Rest }]>>,
{
    if const {
        let part = Index::CONST.concat(Rest::CONST);
        !(<V as Rename<V::Part<m![{ Outer }, { Index }, { Rest }]>>>::RELABELS
            && Front::SIZE <= LEN * Rest::SIZE
            && fronts(Outer::CONST, part, Front::CONST))
    } {
        refuse("the front of a part is not whole elements under new names");
    }
    // SAFETY: the part is whole elements, of which `Front` names the first in their order.
    unsafe {
        view.window_as::<
            m![{ Outer }, { Index }, { Rest }],
            Index,
            LEN,
            m![{ Outer }, { V::Within<m![{ Index } = { LEN }], Index> }, { Rest }],
            m![{ Outer }, { V::Within<Front, m![{ Index }, { Rest }]> }],
        >(at)
    }
}

/// The first elements of each `Inner` that `Rest` holds, under the names of `Front`.
///
/// The view's elements are `Outer`, `Rest` and `Inner`, or take those names.
#[inline(always)]
pub fn front<Outer, Rest, Front, Inner, V>(
    view: V,
) -> V::Part<m![{ Outer }, { V::Within<Front, Rest> }, { Inner }]>
where
    Outer: M,
    Rest: M + 'static,
    Front: M,
    Inner: M,
    V: Tile + Rename<V::Part<m![{ Outer }, { V::Within<Front, Rest> }, { Inner }]>>,
    V: Rename<V::Part<m![{ Outer }, { Rest }, { Inner }]>>,
{
    if const {
        !(<V as Rename<V::Part<m![{ Outer }, { Rest }, { Inner }]>>>::RELABELS
            && Front::SIZE <= Rest::SIZE
            && fronts(Outer::CONST.concat(Inner::CONST), Rest::CONST, Front::CONST))
    } {
        refuse("the front of a view is not whole elements under new names");
    }
    // SAFETY: `Rest` is whole elements, of which `Front` names the first in their order.
    unsafe {
        <V as Rename<V::Part<m![{ Outer }, { V::Within<Front, Rest> }, { Inner }]>>>::rename(view)
    }
}

/// A tensor that every slice holds alike, on slices under any names: no copy depends on one.
#[inline(always)]
pub fn copies<D: Scalar, P: M, C: M, S: M, C2: Named, S2: Named, E: M>(
    tensor: DmTensor<D, P, C, S, E>,
) -> DmTensor<D, P, C2, S2, E> {
    if const {
        let held = P::CONST.concat(C::CONST).concat(S::CONST).concat(E::CONST);
        !(C::SIZE == C2::SIZE
            && S::SIZE == S2::SIZE
            && filled(C::CONST)
            && filled(S::CONST)
            && !C2::AXES.meet(held)
            && !S2::AXES.meet(held))
    } {
        refuse("slices take names that tell their elements apart");
    }
    // SAFETY: each slice keeps its elements, and all of them hold some.
    unsafe { tensor.reshape() }
}

/// `view` in the footprint `E` that it lies in.
#[inline(always)]
pub fn pad<E: M, V: Pad>(view: V) -> V::Whole<E> {
    view.pad_to::<E>()
}

/// `table` under other names, as a tensor of its own.
#[inline(always)]
pub fn alias<Part: Cells, D: MaterializableScalar, X: M, E: Cells>(
    table: &HbmTensor<D, X, E>,
) -> Alias<'_, HbmTensor<D, X, Part>> {
    let part = relabel::<HbmTensorView<_, X, Part>, _>(table.view());
    // SAFETY: the borrow keeps writes out.
    unsafe { Alias::new(part.alias(), table) }
}

/// Whether a tensor of `X` and `E` has a [`head`] of `Head` and `Rest`: its first rows, each of
/// `Rest`, are what `Head` names.
pub const fn has_head<X: M, E: M, Head: M, Rest: M>() -> bool {
    let Some((rows, rest)) = E::CONST.try_split_tail(Rest::SIZE) else {
        return false;
    };
    let Some(rows) = rows.try_prefix(Head::SIZE) else {
        return false;
    };
    renames::<false>(
        X::CONST.concat(rows).concat(rest),
        X::CONST.concat(Head::CONST).concat(Rest::CONST),
    )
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
    if const { !has_head::<X, E, Head, Rest>() } {
        refuse("a tensor's head is not whole rows in order");
    }
    // SAFETY: the rows are the tensor's first, in order, and the tensor is not used again.
    unsafe {
        (tensor.view())
            .reshape::<X, m![{ m![{ Head }, { Rest }] } # ({ Symbol<SizeOf<E>> })]>()
            .alias()
    }
}

/// Whether a table of `X` and `E` has the [`alias_tile`] of `Part` at any position: each one of
/// `Index` is a row of `Rest`, and `Part` names `LEN` of them.
pub const fn has_tile<X: M, E: M, Index: M, const LEN: usize, Rest: M, Part: M>() -> bool {
    let mut i = 0;
    while i < Index::CONST.factors().len() {
        if matches!(
            Index::CONST.factors()[i],
            Factor::Padding { .. } | Factor::Opaque { .. }
        ) {
            return false;
        }
        i += 1;
    }
    let rows = <m![{ Index } = { LEN }]>::CONST;
    renames::<false>(
        X::CONST.concat(E::CONST),
        X::CONST.concat(Index::CONST).concat(Rest::CONST),
    ) && renames::<false>(
        X::CONST.concat(rows).concat(Rest::CONST),
        X::CONST.concat(Part::CONST),
    )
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
    if const { !has_tile::<X, E, Index, LEN, Rest, Part>() } {
        refuse("a table's part is not whole rows in order");
    }
    // SAFETY: the part is one run of the table's rows in order, and the borrow keeps writes out.
    unsafe {
        let part = (table.view())
            .reshape::<X, m![{ Index }, { Rest }]>()
            .tile::<Index, LEN, m![{ Index } = { LEN } # ({ Symbol<SizeOf<Index>> }), { Rest }]>(at)
            .reshape::<X, m![{ Part } # ({ Symbol<SizeOf<E>> })]>()
            .alias();
        Alias::new(part, table)
    }
}
