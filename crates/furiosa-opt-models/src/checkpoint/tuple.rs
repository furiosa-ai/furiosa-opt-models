//! Structural [`Load`], [`Transfer`], and [`Footprint`] impls for weightless markers,
//! [`Named`], fixed-size arrays, optional subtrees, and tuples up to arity 6.

use furiosa_opt_kernels::tensor::memory::Memory;
use std::marker::PhantomData;

use furiosa_opt_kernels::Named;

use super::{
    Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer, ZipOp,
};

impl Footprint for () {
    const SIZE: usize = 0;
}

impl Load for () {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(()))
    }
}

impl Transfer for () {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(())
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(())
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

impl<T: ?Sized> Footprint for PhantomData<T> {
    const SIZE: usize = 0;
}

impl<T: ?Sized> Load for PhantomData<T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(PhantomData))
    }
}

impl<T: ?Sized> Transfer for PhantomData<T> {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(PhantomData)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(PhantomData)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

impl<const NAME: &'static str, T: Footprint> Footprint for Named<NAME, T> {
    const SIZE: usize = T::SIZE;
}

impl<const NAME: &'static str, T: Load> Load for Named<NAME, T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field(NAME, NAME, T::load).map(Named))
    }
}

impl<const NAME: &'static str, T: Transfer> Transfer for Named<NAME, T> {
    type In<X: Memory> = Named<NAME, T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push(NAME, |p| T::map::<From, To, O>(&from.0, op, p))
            .map(Named)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push(NAME, |p| {
            T::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })
        .map(Named)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push(NAME, |p| {
            T::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })
    }
}

impl<T: Footprint, const N: usize> Footprint for [T; N] {
    const SIZE: usize = N * T::SIZE;
}

impl<T: Load, const N: usize> Load for [T; N] {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let built = (0..N)
                .map(|index| {
                    let segment = index.to_string();
                    let item = if T::IS_LEAF && l.has_layer_slot() {
                        l.at_layer(&segment, T::load)
                    } else {
                        l.field(&segment, &segment, T::load)
                    };
                    children.ask(item)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let built = children.node(built.into_iter().collect::<Option<Vec<T>>>())?;
            Ok(built.try_into().ok().expect("one element per index"))
        })
    }
}

impl<T: Transfer, const N: usize> Transfer for [T; N] {
    type In<X: Memory> = [T::In<X>; N];

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let items = from
            .iter()
            .enumerate()
            .map(|(index, item)| {
                path.push(&index.to_string(), |p| T::map::<From, To, O>(item, op, p))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(items.try_into().ok().expect("one item per element"))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let items = base
            .iter()
            .zip(patch.iter())
            .enumerate()
            .map(|(index, (b, d))| {
                path.push(&index.to_string(), |p| {
                    T::zip::<Base, Patch, Out, O>(b, d, op, p)
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(items.try_into().ok().expect("one item per element"))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        target
            .iter_mut()
            .zip(patch.iter())
            .enumerate()
            .try_for_each(|(index, (t, d))| {
                path.push(&index.to_string(), |p| {
                    T::overwrite::<Target, Patch, O>(t, d, op, p)
                })
            })
    }
}

impl<T: Transfer> Transfer for Option<T> {
    type In<X: Memory> = Option<T::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        from.as_ref()
            .map(|item| T::map::<From, To, O>(item, op, path))
            .transpose()
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        match (base, patch) {
            (Some(b), Some(d)) => T::zip::<Base, Patch, Out, O>(b, d, op, path).map(Some),
            (None, None) => Ok(None),
            _ => panic!("mismatched Option variants in Transfer::zip"),
        }
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        match (target, patch) {
            (Some(t), Some(d)) => T::overwrite::<Target, Patch, O>(t, d, op, path),
            (None, None) => Ok(()),
            _ => panic!("mismatched Option variants in Transfer::overwrite"),
        }
    }
}

impl<A: Footprint, B: Footprint> Footprint for (A, B) {
    const SIZE: usize = A::SIZE + B::SIZE;
}

impl<A: Load, B: Load> Load for (A, B) {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let a = children.ask(l.field("0", "", A::load))?;
            let b = children.ask(l.field("1", "", B::load))?;
            children.node(match (a, b) {
                (Some(a), Some(b)) => Some((a, b)),
                _ => None,
            })
        })
    }
}

impl<A: Transfer, B: Transfer> Transfer for (A, B) {
    type In<X: Memory> = (A::In<X>, B::In<X>);

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let a = path.push("0", |p| A::map::<From, To, O>(&from.0, op, p))?;
        let b = path.push("1", |p| B::map::<From, To, O>(&from.1, op, p))?;
        Ok((a, b))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let a = path.push("0", |p| {
            A::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })?;
        let b = path.push("1", |p| {
            B::zip::<Base, Patch, Out, O>(&base.1, &patch.1, op, p)
        })?;
        Ok((a, b))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            A::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.1, &patch.1, op, p)
        })
    }
}

impl<A: Footprint, B: Footprint, C: Footprint> Footprint for (A, B, C) {
    const SIZE: usize = A::SIZE + B::SIZE + C::SIZE;
}

impl<A: Load, B: Load, C: Load> Load for (A, B, C) {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let a = children.ask(l.field("0", "", A::load))?;
            let b = children.ask(l.field("1", "", B::load))?;
            let c = children.ask(l.field("2", "", C::load))?;
            children.node(match (a, b, c) {
                (Some(a), Some(b), Some(c)) => Some((a, b, c)),
                _ => None,
            })
        })
    }
}

impl<A: Transfer, B: Transfer, C: Transfer> Transfer for (A, B, C) {
    type In<X: Memory> = (A::In<X>, B::In<X>, C::In<X>);

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let a = path.push("0", |p| A::map::<From, To, O>(&from.0, op, p))?;
        let b = path.push("1", |p| B::map::<From, To, O>(&from.1, op, p))?;
        let c = path.push("2", |p| C::map::<From, To, O>(&from.2, op, p))?;
        Ok((a, b, c))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let a = path.push("0", |p| {
            A::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })?;
        let b = path.push("1", |p| {
            B::zip::<Base, Patch, Out, O>(&base.1, &patch.1, op, p)
        })?;
        let c = path.push("2", |p| {
            C::zip::<Base, Patch, Out, O>(&base.2, &patch.2, op, p)
        })?;
        Ok((a, b, c))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            A::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.1, &patch.1, op, p)
        })?;
        path.push("2", |p| {
            C::overwrite::<Target, Patch, O>(&mut target.2, &patch.2, op, p)
        })
    }
}

impl<A: Footprint, B: Footprint, C: Footprint, D: Footprint> Footprint for (A, B, C, D) {
    const SIZE: usize = A::SIZE + B::SIZE + C::SIZE + D::SIZE;
}

impl<A: Load, B: Load, C: Load, D: Load> Load for (A, B, C, D) {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let a = children.ask(l.field("0", "", A::load))?;
            let b = children.ask(l.field("1", "", B::load))?;
            let c = children.ask(l.field("2", "", C::load))?;
            let d = children.ask(l.field("3", "", D::load))?;
            children.node(match (a, b, c, d) {
                (Some(a), Some(b), Some(c), Some(d)) => Some((a, b, c, d)),
                _ => None,
            })
        })
    }
}

impl<A: Transfer, B: Transfer, C: Transfer, D: Transfer> Transfer for (A, B, C, D) {
    type In<X: Memory> = (A::In<X>, B::In<X>, C::In<X>, D::In<X>);

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let a = path.push("0", |p| A::map::<From, To, O>(&from.0, op, p))?;
        let b = path.push("1", |p| B::map::<From, To, O>(&from.1, op, p))?;
        let c = path.push("2", |p| C::map::<From, To, O>(&from.2, op, p))?;
        let d = path.push("3", |p| D::map::<From, To, O>(&from.3, op, p))?;
        Ok((a, b, c, d))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let a = path.push("0", |p| {
            A::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })?;
        let b = path.push("1", |p| {
            B::zip::<Base, Patch, Out, O>(&base.1, &patch.1, op, p)
        })?;
        let c = path.push("2", |p| {
            C::zip::<Base, Patch, Out, O>(&base.2, &patch.2, op, p)
        })?;
        let d = path.push("3", |p| {
            D::zip::<Base, Patch, Out, O>(&base.3, &patch.3, op, p)
        })?;
        Ok((a, b, c, d))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            A::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.1, &patch.1, op, p)
        })?;
        path.push("2", |p| {
            C::overwrite::<Target, Patch, O>(&mut target.2, &patch.2, op, p)
        })?;
        path.push("3", |p| {
            D::overwrite::<Target, Patch, O>(&mut target.3, &patch.3, op, p)
        })
    }
}

impl<A: Footprint, B: Footprint, C: Footprint, D: Footprint, E: Footprint> Footprint
    for (A, B, C, D, E)
{
    const SIZE: usize = A::SIZE + B::SIZE + C::SIZE + D::SIZE + E::SIZE;
}

impl<A: Load, B: Load, C: Load, D: Load, E: Load> Load for (A, B, C, D, E) {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let a = children.ask(l.field("0", "", A::load))?;
            let b = children.ask(l.field("1", "", B::load))?;
            let c = children.ask(l.field("2", "", C::load))?;
            let d = children.ask(l.field("3", "", D::load))?;
            let e = children.ask(l.field("4", "", E::load))?;
            children.node(match (a, b, c, d, e) {
                (Some(a), Some(b), Some(c), Some(d), Some(e)) => Some((a, b, c, d, e)),
                _ => None,
            })
        })
    }
}

impl<A: Transfer, B: Transfer, C: Transfer, D: Transfer, E: Transfer> Transfer for (A, B, C, D, E) {
    type In<X: Memory> = (A::In<X>, B::In<X>, C::In<X>, D::In<X>, E::In<X>);

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let a = path.push("0", |p| A::map::<From, To, O>(&from.0, op, p))?;
        let b = path.push("1", |p| B::map::<From, To, O>(&from.1, op, p))?;
        let c = path.push("2", |p| C::map::<From, To, O>(&from.2, op, p))?;
        let d = path.push("3", |p| D::map::<From, To, O>(&from.3, op, p))?;
        let e = path.push("4", |p| E::map::<From, To, O>(&from.4, op, p))?;
        Ok((a, b, c, d, e))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let a = path.push("0", |p| {
            A::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })?;
        let b = path.push("1", |p| {
            B::zip::<Base, Patch, Out, O>(&base.1, &patch.1, op, p)
        })?;
        let c = path.push("2", |p| {
            C::zip::<Base, Patch, Out, O>(&base.2, &patch.2, op, p)
        })?;
        let d = path.push("3", |p| {
            D::zip::<Base, Patch, Out, O>(&base.3, &patch.3, op, p)
        })?;
        let e = path.push("4", |p| {
            E::zip::<Base, Patch, Out, O>(&base.4, &patch.4, op, p)
        })?;
        Ok((a, b, c, d, e))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            A::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.1, &patch.1, op, p)
        })?;
        path.push("2", |p| {
            C::overwrite::<Target, Patch, O>(&mut target.2, &patch.2, op, p)
        })?;
        path.push("3", |p| {
            D::overwrite::<Target, Patch, O>(&mut target.3, &patch.3, op, p)
        })?;
        path.push("4", |p| {
            E::overwrite::<Target, Patch, O>(&mut target.4, &patch.4, op, p)
        })
    }
}

impl<A: Footprint, B: Footprint, C: Footprint, D: Footprint, E: Footprint, F: Footprint> Footprint
    for (A, B, C, D, E, F)
{
    const SIZE: usize = A::SIZE + B::SIZE + C::SIZE + D::SIZE + E::SIZE + F::SIZE;
}

impl<A: Load, B: Load, C: Load, D: Load, E: Load, F: Load> Load for (A, B, C, D, E, F) {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let a = children.ask(l.field("0", "", A::load))?;
            let b = children.ask(l.field("1", "", B::load))?;
            let c = children.ask(l.field("2", "", C::load))?;
            let d = children.ask(l.field("3", "", D::load))?;
            let e = children.ask(l.field("4", "", E::load))?;
            let f = children.ask(l.field("5", "", F::load))?;
            children.node(match (a, b, c, d, e, f) {
                (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) => Some((a, b, c, d, e, f)),
                _ => None,
            })
        })
    }
}

impl<A: Transfer, B: Transfer, C: Transfer, D: Transfer, E: Transfer, F: Transfer> Transfer
    for (A, B, C, D, E, F)
{
    type In<X: Memory> = (A::In<X>, B::In<X>, C::In<X>, D::In<X>, E::In<X>, F::In<X>);

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let a = path.push("0", |p| A::map::<From, To, O>(&from.0, op, p))?;
        let b = path.push("1", |p| B::map::<From, To, O>(&from.1, op, p))?;
        let c = path.push("2", |p| C::map::<From, To, O>(&from.2, op, p))?;
        let d = path.push("3", |p| D::map::<From, To, O>(&from.3, op, p))?;
        let e = path.push("4", |p| E::map::<From, To, O>(&from.4, op, p))?;
        let f = path.push("5", |p| F::map::<From, To, O>(&from.5, op, p))?;
        Ok((a, b, c, d, e, f))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let a = path.push("0", |p| {
            A::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })?;
        let b = path.push("1", |p| {
            B::zip::<Base, Patch, Out, O>(&base.1, &patch.1, op, p)
        })?;
        let c = path.push("2", |p| {
            C::zip::<Base, Patch, Out, O>(&base.2, &patch.2, op, p)
        })?;
        let d = path.push("3", |p| {
            D::zip::<Base, Patch, Out, O>(&base.3, &patch.3, op, p)
        })?;
        let e = path.push("4", |p| {
            E::zip::<Base, Patch, Out, O>(&base.4, &patch.4, op, p)
        })?;
        let f = path.push("5", |p| {
            F::zip::<Base, Patch, Out, O>(&base.5, &patch.5, op, p)
        })?;
        Ok((a, b, c, d, e, f))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            A::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.1, &patch.1, op, p)
        })?;
        path.push("2", |p| {
            C::overwrite::<Target, Patch, O>(&mut target.2, &patch.2, op, p)
        })?;
        path.push("3", |p| {
            D::overwrite::<Target, Patch, O>(&mut target.3, &patch.3, op, p)
        })?;
        path.push("4", |p| {
            E::overwrite::<Target, Patch, O>(&mut target.4, &patch.4, op, p)
        })?;
        path.push("5", |p| {
            F::overwrite::<Target, Patch, O>(&mut target.5, &patch.5, op, p)
        })
    }
}
