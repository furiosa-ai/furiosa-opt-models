//! [`Load`] of the types that hold no weight of their own: markers, arrays and tuples.

use std::marker::PhantomData;

use furiosa_opt_kernels::tensor::memory::Child;

use super::{Children, Load, Loader};
use crate::Error;

impl<T: ?Sized> Load for PhantomData<T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|_| Ok(PhantomData))
    }
}

impl<T: Load, const N: usize> Load for [T; N] {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let built = (0..N)
                .map(|index| {
                    let segment = index.to_string();
                    children.ask(l.field(&segment, &segment, T::load))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let built = children.node(built.into_iter().collect::<Option<Vec<T>>>())?;
            Ok(built.try_into().ok().expect("one element per index"))
        })
    }
}

/// Implements [`Load`] for tuples, whose elements load under the tuple's own name.
macro_rules! tuples {
    ($(($($T:ident $item:ident),*))+) => {$(
        impl<$($T: Load),*> Load for ($($T,)*) {
            fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
                loader.tree(|_loader| {
                    $(let $item = Child::<$T>::child(_loader, "");)*
                    Some(($($item?,)*))
                })
            }
        }
    )+};
}

tuples! {
    ()
    (A a, B b)
    (A a, B b, C c)
    (A a, B b, C c, D d)
    (A a, B b, C c, D d, E e)
    (A a, B b, C c, D d, E e, F f)
}
