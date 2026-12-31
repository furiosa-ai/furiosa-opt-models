//! Memories of weight trees, and the axis that stacks a tree's layers.
//!
//! - A tree is generic over its memory `X: Memory`; each of its leaves is an
//!   `X::Tensor<D, Chip, Element>` of scalar `D`, chip mapping `Chip` and element mapping `Element`.
//! - [`Dram`] owns every leaf in device memory, and `&X` borrows the leaves of a tree in `X`.
//! - `(Depth<N>, X)` holds `N` layers of a tree as one: each leaf is one tensor of `X` with
//!   [`Depth`] as its outermost axis, and [`Depth::layer`] is one layer of it.
//! - [`Transfer`] visits the leaves of a tree in order: a [`Visit`] makes the tree in another
//!   memory, and a [`Patch`] updates it in place.

use std::convert::Infallible;
use std::marker::PhantomData;

use super::view::Alias;

pub use furiosa_opt_kernels_macros::Transfer;
use furiosa_opt_std::backend::Runtime;
use furiosa_opt_std::prelude::{
    Access, AxisName, Bind, Broadcast, CurrentBackend, DeviceSend, Error, HbmTensor, Ident, M,
    MaterializableScalar, Padding, PaddingKind, Pair, Resize, Slice, Symbol, m,
};

/// One signed token, position or segment index per row of `Count`, a copy on each chip of `Chip`.
pub type Ids<Count, Chip = m![1]> = HbmTensor<i32, Chip, m![Count]>;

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

/// A part that one variant of a tree lacks. A launch passes it where it is there.
#[derive(Clone, Copy, Debug, Default)]
pub struct Optional<T>(pub Option<T>);

impl<T: DeviceSend> DeviceSend for Optional<T> {
    fn prepare(&self, device: &<CurrentBackend as Runtime>::Device) -> Result<(), Error> {
        self.0.iter().try_for_each(|part| part.prepare(device))
    }

    fn arguments<'a>(&'a self, access: Access, bind: &mut Bind<'a, '_>) -> Result<(), Error> {
        (self.0.iter()).try_for_each(|part| part.arguments(access, bind))
    }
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
    #[inline(always)]
    pub fn layer<D: MaterializableScalar, Chip: M, Element: M>(
        stack: &HbmTensor<D, Chip, m![{ Symbol<Depth<N>> }, { Element }]>,
        at: usize,
    ) -> Alias<'_, HbmTensor<D, Chip, Element>> {
        // SAFETY: the borrow keeps writes out.
        unsafe { Alias::new(Self::share(stack, at), stack) }
    }

    /// [`Self::layer`] of every leaf of a stack of trees.
    #[inline(always)]
    pub(crate) fn tree<T: Transfer>(
        stack: &T::In<(Self, Dram)>,
        at: usize,
    ) -> Alias<'_, T::In<Dram>> {
        let Ok(tree) = T::map::<(Self, Dram), Dram, _>(stack, &mut SliceLayer(at));
        // SAFETY: each leaf is a layer of one in `stack`, whose borrow keeps writes out.
        unsafe { Alias::new(tree, stack) }
    }

    /// # Safety
    ///
    /// Nothing writes the layer through `stack` or the tensor while both live.
    #[inline(always)]
    unsafe fn share<D: MaterializableScalar, Chip: M, Element: M>(
        stack: &HbmTensor<D, Chip, m![{ Symbol<Depth<N>> }, { Element }]>,
        at: usize,
    ) -> HbmTensor<D, Chip, Element> {
        // SAFETY: the tile holds one layer in its order; the caller keeps writes out.
        unsafe {
            (stack.view())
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

/// Makes the leaves of a tree in `New` from those in `Old`.
pub trait Visit<'a, Old: Memory, New: Memory> {
    type Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Old::Tensor<D, Chip, Element>,
    ) -> Result<New::Tensor<D, Chip, Element>, Self::Error>;
}

/// Updates the leaves of a tree in `Old` in place with those in `New`.
pub trait Patch<'a, Old: Memory, New: Memory> {
    type Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut Old::Tensor<D, Chip, Element>,
        update: &'a New::Tensor<D, Chip, Element>,
    ) -> Result<(), Self::Error>;

    /// The error of an update that holds `update` parts where the tree holds `target`.
    fn mismatch(&mut self, target: usize, update: usize) -> Self::Error;
}

/// Reads the children of a tree, each a `T`.
pub trait Child<T> {
    /// The child `name`, empty for one that stands for its parent; `None` when it is absent.
    fn child(&mut self, name: &'static str) -> Option<T>;
}

/// A tree that is built from its children alone, each read by `V` under its field's name.
pub trait Build<V>: Sized {
    /// The tree of its children as `visitor` reads them, each of which it asks for; `None` when it
    /// lacks one.
    fn build(visitor: &mut V) -> Option<Self>;
}

/// A weight tree as a type family over its memory, named by its type in [`Dram`].
pub trait Transfer {
    type In<X: Memory>;

    fn map<'a, Old: Memory, New: Memory, V: Visit<'a, Old, New>>(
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

    fn map<'a, Old: Memory, New: Memory, V: Visit<'a, Old, New>>(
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

    fn map<'a, Old: Memory, New: Memory, V: Visit<'a, Old, New>>(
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

    fn map<'a, Old: Memory, New: Memory, V: Visit<'a, Old, New>>(
        from: &'a Self::In<Old>,
        visitor: &mut V,
    ) -> Result<Self::In<New>, V::Error> {
        let items = from.iter().map(|item| T::map::<Old, New, V>(item, visitor));
        let items = items.collect::<Result<Vec<_>, V::Error>>()?;
        Ok(items.try_into().ok().expect("one item per element"))
    }

    fn patch<'a, Old: Memory, New: Memory, V: Patch<'a, Old, New>>(
        target: &mut Self::In<Old>,
        update: &'a Self::In<New>,
        visitor: &mut V,
    ) -> Result<(), V::Error> {
        let mut items = target.iter_mut().zip(update);
        items.try_for_each(|(target, update)| T::patch::<Old, New, V>(target, update, visitor))
    }
}

/// An empty update leaves the collection as it is.
impl<T: Transfer> Transfer for Slice<T> {
    type In<X: Memory> = Slice<T::In<X>>;

    fn map<'a, Old: Memory, New: Memory, V: Visit<'a, Old, New>>(
        from: &'a Self::In<Old>,
        visitor: &mut V,
    ) -> Result<Self::In<New>, V::Error> {
        let items = from.iter().map(|item| T::map::<Old, New, V>(item, visitor));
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
        let mut items = target.iter_mut().zip(update.iter());
        items.try_for_each(|(target, update)| T::patch::<Old, New, V>(target, update, visitor))
    }
}

impl<T: Transfer> Transfer for Option<T> {
    type In<X: Memory> = Option<T::In<X>>;

    fn map<'a, Old: Memory, New: Memory, V: Visit<'a, Old, New>>(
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

/// Takes one layer, by its index, of every leaf of a stack, for a tree that borrows the stack.
struct SliceLayer(usize);

impl<'a, const N: usize> Visit<'a, (Depth<N>, Dram), Dram> for SliceLayer {
    type Error = Infallible;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, m![{ Symbol<Depth<N>> }, { Element }]>,
    ) -> Result<HbmTensor<D, Chip, Element>, Infallible> {
        // SAFETY: the tree that holds the layer borrows the stack, so nothing writes either.
        Ok(unsafe { Depth::<N>::share(from, self.0) })
    }
}

/// Implements [`Transfer`] for tuples, whose elements are visited in order.
macro_rules! tuples {
    ($(($($T:ident $at:tt),*))+) => {$(
        impl<$($T: Transfer),*> Transfer for ($($T,)*) {
            type In<X: Memory> = ($($T::In<X>,)*);

            #[allow(unused_variables, clippy::unused_unit)]
            fn map<'a, Old: Memory, New: Memory, Via: Visit<'a, Old, New>>(
                from: &'a Self::In<Old>,
                visitor: &mut Via,
            ) -> Result<Self::In<New>, Via::Error> {
                Ok(($($T::map::<Old, New, Via>(&from.$at, visitor)?,)*))
            }

            #[allow(unused_variables)]
            fn patch<'a, Old: Memory, New: Memory, Via: Patch<'a, Old, New>>(
                target: &mut Self::In<Old>,
                update: &'a Self::In<New>,
                visitor: &mut Via,
            ) -> Result<(), Via::Error> {
                $($T::patch::<Old, New, Via>(&mut target.$at, &update.$at, visitor)?;)*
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
