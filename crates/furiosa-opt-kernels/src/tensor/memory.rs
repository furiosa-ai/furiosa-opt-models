//! Memories of weight trees, and the axis that stacks a tree's layers.
//!
//! - A tree is generic over its memory `X: Memory`; each of its leaves is an
//!   `X::Tensor<D, Chip, Element>` of scalar `D`, chip mapping `Chip` and element mapping `Element`.
//! - [`Dram`] owns every leaf in device memory, and `&X` borrows the leaves of a tree in `X`.
//! - `(Depth<N>, X)` holds `N` layers of a tree as one: each leaf is one tensor of `X` with
//!   [`Depth`] as its outermost axis, and [`Depth::layer`] is one layer of it.
//! - [`Transfer`] visits the leaves of a tree in order: a [`Map`] makes the tree in another memory,
//!   and a [`Patch`] updates it in place.

use std::convert::Infallible;
use std::marker::PhantomData;

pub use furiosa_opt_kernels_macros::Transfer;
use furiosa_opt_std::prelude::{
    AxisName, Broadcast, HbmTensor, Ident, M, MaterializableScalar, Padding, PaddingKind, Pair,
    Resize, Slice, Symbol, m,
};

/// One signed token, position or segment index per row of `Count`.
pub type Ids<Count> = HbmTensor<i32, m![1], m![Count]>;

/// `Count` rows of `Width` features, a copy on each chip of `Chip`.
pub type Rows<D, Count, Width, Chip = m![1]> = HbmTensor<D, Chip, m![Count, Width]>;

/// A memory as a type family: one tensor type for each scalar, chip mapping and element mapping.
pub trait Memory {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>;
}

/// Device memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dram;

impl Memory for Dram {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        HbmTensor<D, Chip, Element>;
}

impl<'a, X: Memory> Memory for &'a X {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        &'a X::Tensor<D, Chip, Element>;
}

/// The layers of a stack, its outermost axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Depth<const N: usize>;

impl<const N: usize> AxisName for Depth<N> {
    const NAME: Ident = Ident::new("Depth");
    const SIZE: usize = N;
}

impl<const N: usize> Depth<N> {
    /// Layer `at` of `stack`, sharing its storage.
    pub fn layer<D: MaterializableScalar, Chip: M, Element: M>(
        stack: &HbmTensor<D, Chip, m![{ Symbol<Depth<N>> }, { Element }]>,
        at: usize,
    ) -> HbmTensor<D, Chip, Element> {
        // SAFETY: parameters are read-only; the selected outer-axis tile retains one layer's order.
        unsafe {
            stack
                .view()
                .tile::<m![{ Symbol<Depth<N>> }], 1, m![
                    { Symbol<Depth<N>> } = 1 # ({ Symbol<Depth<N>> }),
                    { Element }
                ]>(at)
                .alias::<Chip, Element>()
        }
    }
}

/// A stack in `X`: every leaf holds its `N` layers one after another.
impl<const N: usize, X: Memory> Memory for (Depth<N>, X) {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        X::Tensor<D, Chip, m![{ Symbol<Depth<N>> }, { Element }]>;
}

/// What walks a weight tree, told of each node it enters and leaves.
pub trait Visitor {
    type Error;

    /// Enters the child `name`, empty for one that stands for its parent.
    fn enter(&mut self, name: &'static str);

    /// Enters element `index` of an array.
    fn enter_element(&mut self, index: usize);

    /// Leaves the node entered last.
    fn leave(&mut self);
}

/// Makes the leaves of a tree in `New` from those in `Old`.
pub trait Map<'a, Old: Memory, New: Memory>: Visitor {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Old::Tensor<D, Chip, Element>,
    ) -> Result<New::Tensor<D, Chip, Element>, Self::Error>;
}

/// Updates the leaves of a tree in `Old` in place with those in `New`.
pub trait Patch<'a, Old: Memory, New: Memory>: Visitor {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut Old::Tensor<D, Chip, Element>,
        update: &'a New::Tensor<D, Chip, Element>,
    ) -> Result<(), Self::Error>;

    /// The error of an update whose current node holds `update` parts where the tree holds `target`.
    fn mismatch(&mut self, target: usize, update: usize) -> Self::Error;
}

/// Reads the children of a tree, each a `T`.
pub trait Build<T> {
    /// The child `name`, empty for one that stands for its parent; `None` when it is absent.
    fn child(&mut self, name: &'static str) -> Option<T>;
}

/// A weight tree as a type family over its memory, named by its type in [`Dram`].
pub trait Transfer {
    type In<X: Memory>;

    fn map<'a, Old: Memory, New: Memory, V: Map<'a, Old, New>>(
        from: &'a Self::In<Old>,
        visitor: &mut V,
    ) -> Result<Self::In<New>, V::Error>;

    fn patch<'a, Old: Memory, New: Memory, V: Patch<'a, Old, New>>(
        target: &mut Self::In<Old>,
        update: &'a Self::In<New>,
        visitor: &mut V,
    ) -> Result<(), V::Error>;
}

impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> Transfer
    for HbmTensor<D, Chip, Element>
{
    type In<X: Memory> = X::Tensor<D, Chip, Element>;

    fn map<'a, Old: Memory, New: Memory, V: Map<'a, Old, New>>(
        from: &'a Self::In<Old>,
        visitor: &mut V,
    ) -> Result<Self::In<New>, V::Error> {
        visitor.leaf::<D, Chip, Element>(from)
    }

    fn patch<'a, Old: Memory, New: Memory, V: Patch<'a, Old, New>>(
        target: &mut Self::In<Old>,
        update: &'a Self::In<New>,
        visitor: &mut V,
    ) -> Result<(), V::Error> {
        visitor.leaf::<D, Chip, Element>(target, update)
    }
}

impl<T: ?Sized> Transfer for PhantomData<T> {
    type In<X: Memory> = Self;

    fn map<'a, Old: Memory, New: Memory, V: Map<'a, Old, New>>(
        _: &'a Self,
        _: &mut V,
    ) -> Result<Self, V::Error> {
        Ok(PhantomData)
    }

    fn patch<'a, Old: Memory, New: Memory, V: Patch<'a, Old, New>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut V,
    ) -> Result<(), V::Error> {
        Ok(())
    }
}

impl<T: Transfer, const N: usize> Transfer for [T; N] {
    type In<X: Memory> = [T::In<X>; N];

    fn map<'a, Old: Memory, New: Memory, V: Map<'a, Old, New>>(
        from: &'a Self::In<Old>,
        visitor: &mut V,
    ) -> Result<Self::In<New>, V::Error> {
        let items = from.iter().enumerate().map(|(index, item)| {
            visitor.enter_element(index);
            let item = T::map::<Old, New, V>(item, visitor)?;
            visitor.leave();
            Ok(item)
        });
        let items = items.collect::<Result<Vec<_>, V::Error>>()?;
        Ok(items.try_into().ok().expect("one item per element"))
    }

    fn patch<'a, Old: Memory, New: Memory, V: Patch<'a, Old, New>>(
        target: &mut Self::In<Old>,
        update: &'a Self::In<New>,
        visitor: &mut V,
    ) -> Result<(), V::Error> {
        let mut items = target.iter_mut().zip(update).enumerate();
        items.try_for_each(|(index, (target, update))| {
            visitor.enter_element(index);
            T::patch::<Old, New, V>(target, update, visitor)?;
            visitor.leave();
            Ok(())
        })
    }
}

/// An empty update leaves the collection as it is.
impl<T: Transfer> Transfer for Slice<T> {
    type In<X: Memory> = Slice<T::In<X>>;

    fn map<'a, Old: Memory, New: Memory, V: Map<'a, Old, New>>(
        from: &'a Self::In<Old>,
        visitor: &mut V,
    ) -> Result<Self::In<New>, V::Error> {
        let items = from.iter().enumerate().map(|(index, item)| {
            visitor.enter_element(index);
            let item = T::map::<Old, New, V>(item, visitor)?;
            visitor.leave();
            Ok(item)
        });
        items.collect()
    }

    fn patch<'a, Old: Memory, New: Memory, V: Patch<'a, Old, New>>(
        target: &mut Self::In<Old>,
        update: &'a Self::In<New>,
        visitor: &mut V,
    ) -> Result<(), V::Error> {
        if update.is_empty() {
            return Ok(());
        }
        if target.len() != update.len() {
            return Err(visitor.mismatch(target.len(), update.len()));
        }
        let mut items = target.iter_mut().zip(update.iter()).enumerate();
        items.try_for_each(|(index, (target, update))| {
            visitor.enter_element(index);
            T::patch::<Old, New, V>(target, update, visitor)?;
            visitor.leave();
            Ok(())
        })
    }
}

impl<T: Transfer> Transfer for Option<T> {
    type In<X: Memory> = Option<T::In<X>>;

    fn map<'a, Old: Memory, New: Memory, V: Map<'a, Old, New>>(
        from: &'a Self::In<Old>,
        visitor: &mut V,
    ) -> Result<Self::In<New>, V::Error> {
        let item = from.as_ref();
        item.map(|item| T::map::<Old, New, V>(item, visitor))
            .transpose()
    }

    fn patch<'a, Old: Memory, New: Memory, V: Patch<'a, Old, New>>(
        target: &mut Self::In<Old>,
        update: &'a Self::In<New>,
        visitor: &mut V,
    ) -> Result<(), V::Error> {
        match (target, update) {
            (Some(target), Some(update)) => T::patch::<Old, New, V>(target, update, visitor),
            (None, None) => Ok(()),
            (target, update) => Err(visitor.mismatch(target.iter().count(), update.iter().count())),
        }
    }
}

/// Takes one layer, by its index, of every leaf of a stack, sharing the stack's storage.
pub(crate) struct SliceLayer(pub(crate) usize);

impl Visitor for SliceLayer {
    type Error = Infallible;

    fn enter(&mut self, _: &'static str) {}

    fn enter_element(&mut self, _: usize) {}

    fn leave(&mut self) {}
}

impl<'a, const N: usize> Map<'a, (Depth<N>, Dram), Dram> for SliceLayer {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, m![{ Symbol<Depth<N>> }, { Element }]>,
    ) -> Result<HbmTensor<D, Chip, Element>, Infallible> {
        Ok(Depth::<N>::layer(from, self.0))
    }
}

/// Implements [`Transfer`] for tuples, whose elements are visited under their positions.
macro_rules! tuples {
    ($(($($T:ident $at:tt),*))+) => {$(
        impl<$($T: Transfer),*> Transfer for ($($T,)*) {
            type In<X: Memory> = ($($T::In<X>,)*);

            #[allow(unused_variables, clippy::unused_unit)]
            fn map<'a, Old: Memory, New: Memory, Via: Map<'a, Old, New>>(
                from: &'a Self::In<Old>,
                visitor: &mut Via,
            ) -> Result<Self::In<New>, Via::Error> {
                Ok(($({
                    visitor.enter(stringify!($at));
                    let item = $T::map::<Old, New, Via>(&from.$at, visitor)?;
                    visitor.leave();
                    item
                },)*))
            }

            #[allow(unused_variables)]
            fn patch<'a, Old: Memory, New: Memory, Via: Patch<'a, Old, New>>(
                target: &mut Self::In<Old>,
                update: &'a Self::In<New>,
                visitor: &mut Via,
            ) -> Result<(), Via::Error> {
                $(
                    visitor.enter(stringify!($at));
                    $T::patch::<Old, New, Via>(&mut target.$at, &update.$at, visitor)?;
                    visitor.leave();
                )*
                Ok(())
            }
        }
    )+};
}

tuples! {
    ()
    (A 0, B 1)
    (A 0, B 1, C 2)
    (A 0, B 1, C 2, E 3)
    (A 0, B 1, C 2, E 3, F 4)
    (A 0, B 1, C 2, E 3, F 4, G 5)
}
