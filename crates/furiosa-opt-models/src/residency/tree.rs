//! Structural traversal of weight trees over [`Memory`].
//!
//! A canonical HBM tree projects its leaves into any memory backend. [`Residency::map`] converts
//! leaves and [`Residency::visit`] reads them in declaration order; arrays keep independent leaves.

use furiosa_opt_kernels::Named;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::{HbmTensor, M, MaterializableScalar};
use std::fmt;
use std::marker::PhantomData;

/// The fields, roles and indices from the root to one node, outermost first.
#[derive(Clone, Copy)]
pub(crate) struct Path<'a> {
    parent: Option<&'a Path<'a>>,
    segment: PathSegment<'a>,
}

/// One step in a [`Path`] from parent to child.
#[derive(Clone, Copy)]
pub(crate) enum PathSegment<'a> {
    Root,
    Field(&'a str),
    Index(usize),
    Role(&'static str),
}

impl<'a> Path<'a> {
    /// The tree itself.
    pub(crate) const ROOT: Path<'static> = Path {
        parent: None,
        segment: PathSegment::Root,
    };

    /// The child in field `name`.
    pub(crate) fn field(&'a self, name: &'a str) -> Self {
        self.child(PathSegment::Field(name))
    }

    /// The child at `index`.
    pub(crate) fn index(&'a self, index: usize) -> Self {
        self.child(PathSegment::Index(index))
    }

    /// The child in role `R`.
    pub(crate) fn role<R>(&'a self) -> Self {
        self.child(PathSegment::Role(std::any::type_name::<R>()))
    }

    fn child(&'a self, segment: PathSegment<'a>) -> Self {
        Self {
            parent: Some(self),
            segment,
        }
    }
}

/// Segments joined by `.`, a role by the last name of its type: `layers.3.attention_norm.weight`.
impl fmt::Display for Path<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(parent) = self.parent {
            write!(formatter, "{parent}")?;
            if parent.parent.is_some() {
                formatter.write_str(".")?;
            }
        }
        match self.segment {
            PathSegment::Root => Ok(()),
            PathSegment::Field(name) => formatter.write_str(name),
            PathSegment::Index(index) => write!(formatter, "{index}"),
            PathSegment::Role(name) => {
                // A role pair such as `(Feedforward, FeedforwardTree)` names its first role.
                let first = name
                    .trim_start_matches('(')
                    .split(',')
                    .next()
                    .unwrap_or(name);
                let last = first.rsplit("::").next().unwrap_or(first);
                last.chars().enumerate().try_for_each(|(at, letter)| {
                    if letter.is_uppercase() && at > 0 {
                        formatter.write_str("_")?;
                    }
                    write!(formatter, "{}", letter.to_ascii_lowercase())
                })
            }
        }
    }
}

/// A canonical weight tree and its projection into memory `X`.
pub(crate) trait Residency {
    /// The canonical tree with each leaf in `X`.
    type In<X: Memory>;

    /// Maps every leaf in tree order, stopping at the first error.
    fn map<'t, From: Memory, To: Memory, L: Leaves<'t, From, To>>(
        tree: &'t Self::In<From>,
        leaves: &mut L,
        path: Path<'_>,
    ) -> Result<Self::In<To>, L::Error>;

    /// Visits every leaf in tree order, stopping at the first error.
    fn visit<X: Memory, V: Visit<X>>(
        tree: &Self::In<X>,
        visitor: &mut V,
        path: Path<'_>,
    ) -> Result<(), V::Error>;
}

/// Converts the leaf storage lent by a tree for `'t`; the mapper owns any sharing policy.
pub(crate) trait Leaves<'t, From: Memory, To: Memory> {
    type Error;

    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        leaf: &'t From::Tensor<D, C, S>,
        path: Path<'_>,
    ) -> Result<To::Tensor<D, C, S>, Self::Error>;
}

/// Reads one backend's leaves without changing the tree.
pub(crate) trait Visit<X: Memory> {
    type Error;

    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        leaf: &X::Tensor<D, C, S>,
        path: Path<'_>,
    ) -> Result<(), Self::Error>;
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Residency for HbmTensor<D, C, S> {
    type In<X: Memory> = X::Tensor<D, C, S>;

    fn map<'t, From: Memory, To: Memory, L: Leaves<'t, From, To>>(
        tree: &'t Self::In<From>,
        leaves: &mut L,
        path: Path<'_>,
    ) -> Result<Self::In<To>, L::Error> {
        leaves.leaf::<D, C, S>(tree, path)
    }

    fn visit<X: Memory, V: Visit<X>>(
        tree: &Self::In<X>,
        visitor: &mut V,
        path: Path<'_>,
    ) -> Result<(), V::Error> {
        visitor.leaf::<D, C, S>(tree, path)
    }
}

impl<T: Residency, const N: usize> Residency for [T; N] {
    type In<X: Memory> = [T::In<X>; N];

    fn map<'t, From: Memory, To: Memory, L: Leaves<'t, From, To>>(
        tree: &'t [T::In<From>; N],
        leaves: &mut L,
        path: Path<'_>,
    ) -> Result<[T::In<To>; N], L::Error> {
        let items = (tree.iter().enumerate())
            .map(|(index, item)| T::map(item, leaves, path.index(index)))
            .collect::<Result<Vec<_>, _>>()?;
        let Ok(items) = items.try_into() else {
            unreachable!("one item maps from each of the N items")
        };
        Ok(items)
    }

    fn visit<X: Memory, V: Visit<X>>(
        tree: &[T::In<X>; N],
        visitor: &mut V,
        path: Path<'_>,
    ) -> Result<(), V::Error> {
        (tree.iter().enumerate())
            .try_for_each(|(index, item)| T::visit(item, visitor, path.index(index)))
    }
}

macro_rules! tuple {
    ($($child:ident $index:tt),*) => {
        impl<$($child: Residency),*> Residency for ($($child,)*) {
            type In<X: Memory> = ($($child::In<X>,)*);

            fn map<'t, From: Memory, To: Memory, L: Leaves<'t, From, To>>(
                tree: &'t Self::In<From>,
                leaves: &mut L,
                path: Path<'_>,
            ) -> Result<Self::In<To>, L::Error> {
                Ok(($($child::map(&tree.$index, leaves, path.index($index))?,)*))
            }

            fn visit<X: Memory, V: Visit<X>>(
                tree: &Self::In<X>,
                visitor: &mut V,
                path: Path<'_>,
            ) -> Result<(), V::Error> {
                $($child::visit(&tree.$index, visitor, path.index($index))?;)*
                Ok(())
            }
        }
    };
}

tuple!(A 0);
tuple!(A 0, B 1);
tuple!(A 0, B 1, C 2);
tuple!(A 0, B 1, C 2, D 3);
tuple!(A 0, B 1, C 2, D 3, E 4);
tuple!(A 0, B 1, C 2, D 3, E 4, F 5);

impl<T: Residency> Residency for Option<T> {
    type In<X: Memory> = Option<T::In<X>>;

    fn map<'t, From: Memory, To: Memory, L: Leaves<'t, From, To>>(
        tree: &'t Option<T::In<From>>,
        leaves: &mut L,
        path: Path<'_>,
    ) -> Result<Option<T::In<To>>, L::Error> {
        (tree.as_ref())
            .map(|child| T::map(child, leaves, path))
            .transpose()
    }

    fn visit<X: Memory, V: Visit<X>>(
        tree: &Option<T::In<X>>,
        visitor: &mut V,
        path: Path<'_>,
    ) -> Result<(), V::Error> {
        (tree.as_ref()).map_or(Ok(()), |child| T::visit(child, visitor, path))
    }
}

macro_rules! weightless {
    ($([$($generics:tt)*] $ty:ty => $value:expr;)*) => {$(
        impl<$($generics)*> Residency for $ty {
            type In<X: Memory> = Self;

            fn map<'t, From: Memory, To: Memory, L: Leaves<'t, From, To>>(
                _: &'t Self,
                _: &mut L,
                _: Path<'_>,
            ) -> Result<Self, L::Error> {
                Ok($value)
            }

            fn visit<X: Memory, V: Visit<X>>(
                _: &Self,
                _: &mut V,
                _: Path<'_>,
            ) -> Result<(), V::Error> {
                Ok(())
            }
        }
    )*};
}

weightless! {
    [] () => ();
    [T: ?Sized] PhantomData<T> => PhantomData;
}

impl<const NAME: &'static str, T: Residency> Residency for Named<NAME, T> {
    type In<X: Memory> = Named<NAME, T::In<X>>;

    fn map<'t, From: Memory, To: Memory, L: Leaves<'t, From, To>>(
        tree: &'t Self::In<From>,
        leaves: &mut L,
        path: Path<'_>,
    ) -> Result<Self::In<To>, L::Error> {
        T::map(&tree.0, leaves, path.field(NAME)).map(Named)
    }

    fn visit<X: Memory, V: Visit<X>>(
        tree: &Self::In<X>,
        visitor: &mut V,
        path: Path<'_>,
    ) -> Result<(), V::Error> {
        T::visit(&tree.0, visitor, path.field(NAME))
    }
}
