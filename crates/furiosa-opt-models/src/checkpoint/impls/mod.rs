//! Stage-1 [`Load`], Stage-2 [`Transfer`], and [`Footprint`] implementations for kernel trees.
//!
//! - Every implementation is plain Rust with zero macros.
//! - [`HostTarget`], [`PairTarget`], and [`TripleTarget`] adapt single-layer checkpoint parsers
//!   across `Storage`, `Delta`, `Layered<N, Storage>`, and `Layered<N, Delta>` while preserving
//!   per-leaf layout transposition through [`lay_out`].

use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::ops::linear::{Affine, Linear};
use furiosa_opt_kernels::tensor::form::{Weight, rounded::Bf16Rounded};
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_kernels::tensor::scalar::F32;
use furiosa_opt_std::prelude::{
    AxisName, HostBuffer, HostTensor, M, MaterializableScalar, Pair, bf16, m,
};

use super::{
    Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer, ZipOp,
    lay_out,
};
use crate::tensor::Source;

mod decoder;
mod encoder;
pub(crate) mod form;
mod minimax_h3;
mod modules;
mod ops;

/// Lazy host-tensor builder producing scalar `D` in host layout `E`.
pub(super) type HostReader<D, E> =
    Arc<dyn Fn() -> Result<HostTensor<D, E>, LoadError> + Send + Sync>;

/// Wraps an already-computed vector into a reusable [`HostReader`].
pub(super) fn ready_vec<D: MaterializableScalar + Copy + Send + Sync + 'static, E: M + 'static>(
    values: Vec<D>,
) -> HostReader<D, E> {
    Arc::new(move || Ok(HostTensor::from_vec(values.clone())))
}

/// Wraps raw little-endian bytes into a reusable [`HostReader`].
pub(super) fn ready_bytes<D: MaterializableScalar, E: M + 'static>(
    name: String,
    bytes: Vec<u8>,
) -> HostReader<D, E> {
    Arc::new(move || {
        HostTensor::try_from(HostBuffer::from_vec(bytes.clone())).map_err(|error| {
            LoadError::InvalidData {
                name: name.clone(),
                reason: error.to_string(),
            }
        })
    })
}

/// Lazy flat element-vector builder for leaves whose target memory order matches the vector.
pub(super) type RawReader<D> = Arc<dyn Fn() -> Result<Vec<D>, LoadError> + Send + Sync>;

/// Adapts a flat element-vector builder across `Storage`, `Delta`, `Layered<N, Storage>`,
/// `Layered<N, Delta>`, and wrappers without requiring the caller to name private axis types.
pub(super) trait RawTarget<D: MaterializableScalar + Copy + Send + Sync + 'static>:
    Sized
{
    fn from_raw(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<D>, LoadError>,
    ) -> Result<Self, LoadError>;

    /// Builds a derived constant leaf; returns `None` in delta tiers so updates skip it.
    fn from_raw_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<D>, LoadError>,
    ) -> Result<Self, LoadError>;
}

impl<D: MaterializableScalar + Copy + Send + Sync + 'static, C: M + 'static, S: M + 'static>
    RawTarget<D> for Source<D, C, S>
{
    fn from_raw(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<D>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.share_source(|l| {
                let reader = parse(l)?;
                Ok(Source::new(move || Ok(HostTensor::from_vec(reader()?))))
            })
        })
    }

    fn from_raw_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<D>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let reader = build(l)?;
            Ok(Source::new(move || Ok(HostTensor::from_vec(reader()?))))
        })
    }
}

impl<D: MaterializableScalar + Copy + Send + Sync + 'static, C: M + 'static, S: M + 'static>
    RawTarget<D> for Option<Source<D, C, S>>
{
    fn from_raw(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<D>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| l.optional(|l| Source::<D, C, S>::from_raw(l, &mut parse)))
    }

    fn from_raw_const(
        loader: &mut Loader<'_>,
        _: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<D>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(None))
    }
}

impl<
    D: MaterializableScalar + Copy + Send + Sync + 'static,
    C: M + 'static,
    S: M + 'static,
    const N: usize,
> RawTarget<D> for [Source<D, C, S>; N]
{
    fn from_raw(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<D>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let built = (0..N)
                .map(|index| {
                    let segment = index.to_string();
                    let item = if l.has_layer_slot() {
                        l.at_layer(&segment, |l| Source::<D, C, S>::from_raw(l, &mut parse))
                    } else {
                        l.field(&segment, &segment, |l| {
                            Source::<D, C, S>::from_raw(l, &mut parse)
                        })
                    };
                    children.ask(item)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let built = children.node(built.into_iter().collect::<Option<Vec<_>>>())?;
            Ok(built.try_into().ok().expect("one element per layer"))
        })
    }

    fn from_raw_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<D>, LoadError>,
    ) -> Result<Self, LoadError> {
        let source = Source::<D, C, S>::from_raw_const(loader, build)?;
        Ok(std::array::from_fn(|_| source.clone()))
    }
}

impl<
    D: MaterializableScalar + Copy + Send + Sync + 'static,
    C: M + 'static,
    S: M + 'static,
    const N: usize,
> RawTarget<D> for [Option<Source<D, C, S>>; N]
{
    fn from_raw(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<D>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let built = (0..N)
                .map(|index| {
                    let segment = index.to_string();
                    let item = if l.has_layer_slot() {
                        l.at_layer(&segment, |l| {
                            Option::<Source<D, C, S>>::from_raw(l, &mut parse)
                        })
                    } else {
                        l.field(&segment, &segment, |l| {
                            Option::<Source<D, C, S>>::from_raw(l, &mut parse)
                        })
                    };
                    children.ask(item)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let built = children.node(built.into_iter().collect::<Option<Vec<_>>>())?;
            Ok(built.try_into().ok().expect("one element per layer"))
        })
    }

    fn from_raw_const(
        loader: &mut Loader<'_>,
        _: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<D>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(std::array::from_fn(|_| None)))
    }
}

impl<S: M, Chips: M, T: RawTarget<bf16>> RawTarget<bf16> for Weight<S, Chips, T> {
    fn from_raw(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<bf16>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_raw(loader, parse).map(Self::new)
    }

    fn from_raw_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<bf16>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_raw_const(loader, build).map(Self::new)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, T: RawTarget<bf16>> RawTarget<bf16>
    for Linear<In, Out, Chips, T>
{
    fn from_raw(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<bf16>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_raw(loader, parse).map(|weight| Self {
            affine: Affine::new(weight, ()),
            shape: PhantomData,
        })
    }

    fn from_raw_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<bf16>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_raw_const(loader, build).map(|weight| Self {
            affine: Affine::new(weight, ()),
            shape: PhantomData,
        })
    }
}

impl<C: M, S: M, E: M, T: RawTarget<f32>> RawTarget<f32> for Bf16Rounded<C, S, T, E> {
    fn from_raw(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<f32>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_raw(loader, |l| {
            let reader = parse(l)?;
            Ok(Arc::new(move || {
                Ok(reader()?.into_iter().map(form::round_f32).collect())
            }))
        })
        .map(|tensor| Self(tensor, PhantomData))
    }

    fn from_raw_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<f32>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_raw_const(loader, |l| {
            let reader = build(l)?;
            Ok(Arc::new(move || {
                Ok(reader()?.into_iter().map(form::round_f32).collect())
            }))
        })
        .map(|tensor| Self(tensor, PhantomData))
    }
}

impl<const BITS: usize> Footprint for F32<BITS> {
    const SIZE: usize = 0;
}

impl<const BITS: usize> Load for F32<BITS> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl<const BITS: usize> Transfer for F32<BITS> {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self::In<From>,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self::In<Base>,
        _: &'a Self::In<Patch>,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self::In<Target>,
        _: &'a Self::In<Patch>,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

/// Adapts a coupled two-vector parser across `Storage`, `Delta`, `Layered<N, Storage>`, and
/// `Layered<N, Delta>` without requiring the caller to name private axis types.
pub(super) trait RawPairTarget<
    D1: MaterializableScalar + Copy + Send + Sync + 'static,
    D2: MaterializableScalar + Copy + Send + Sync + 'static,
>: Sized
{
    fn from_raw_pair(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<(RawReader<D1>, RawReader<D2>), LoadError>,
    ) -> Result<Self, LoadError>;
}

impl<D1, C1, S1, D2, C2, S2> RawPairTarget<D1, D2> for (Source<D1, C1, S1>, Source<D2, C2, S2>)
where
    D1: MaterializableScalar + Copy + Send + Sync + 'static,
    C1: M + 'static,
    S1: M + 'static,
    D2: MaterializableScalar + Copy + Send + Sync + 'static,
    C2: M + 'static,
    S2: M + 'static,
{
    fn from_raw_pair(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<(RawReader<D1>, RawReader<D2>), LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let (first, second) = parse(l)?;
            Ok((
                Source::new(move || Ok(HostTensor::from_vec(first()?))),
                Source::new(move || Ok(HostTensor::from_vec(second()?))),
            ))
        })
    }
}

impl<D1, C1, S1, D2, C2, S2> RawPairTarget<D1, D2>
    for (Option<Source<D1, C1, S1>>, Option<Source<D2, C2, S2>>)
where
    D1: MaterializableScalar + Copy + Send + Sync + 'static,
    C1: M + 'static,
    S1: M + 'static,
    D2: MaterializableScalar + Copy + Send + Sync + 'static,
    C2: M + 'static,
    S2: M + 'static,
{
    fn from_raw_pair(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<(RawReader<D1>, RawReader<D2>), LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            Ok(
                match l.optional(|l| {
                    <(Source<D1, C1, S1>, Source<D2, C2, S2>)>::from_raw_pair(l, &mut parse)
                })? {
                    Some((first, second)) => (Some(first), Some(second)),
                    None => (None, None),
                },
            )
        })
    }
}

impl<D1, C1, S1, D2, C2, S2, const N: usize> RawPairTarget<D1, D2>
    for ([Source<D1, C1, S1>; N], [Source<D2, C2, S2>; N])
where
    D1: MaterializableScalar + Copy + Send + Sync + 'static,
    C1: M + 'static,
    S1: M + 'static,
    D2: MaterializableScalar + Copy + Send + Sync + 'static,
    C2: M + 'static,
    S2: M + 'static,
{
    fn from_raw_pair(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<(RawReader<D1>, RawReader<D2>), LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let built = (0..N)
                .map(|index| {
                    let segment = index.to_string();
                    let item = if l.has_layer_slot() {
                        l.at_layer(&segment, |l| {
                            <(Source<D1, C1, S1>, Source<D2, C2, S2>)>::from_raw_pair(l, &mut parse)
                        })
                    } else {
                        l.field(&segment, &segment, |l| {
                            <(Source<D1, C1, S1>, Source<D2, C2, S2>)>::from_raw_pair(l, &mut parse)
                        })
                    };
                    children.ask(item)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let built = children.node(built.into_iter().collect::<Option<Vec<_>>>())?;
            let (first, second): (Vec<_>, Vec<_>) = built.into_iter().unzip();
            Ok((
                first.try_into().ok().expect("one first leaf per layer"),
                second.try_into().ok().expect("one second leaf per layer"),
            ))
        })
    }
}

impl<D1, C1, S1, D2, C2, S2, const N: usize> RawPairTarget<D1, D2>
    for (
        [Option<Source<D1, C1, S1>>; N],
        [Option<Source<D2, C2, S2>>; N],
    )
where
    D1: MaterializableScalar + Copy + Send + Sync + 'static,
    C1: M + 'static,
    S1: M + 'static,
    D2: MaterializableScalar + Copy + Send + Sync + 'static,
    C2: M + 'static,
    S2: M + 'static,
{
    fn from_raw_pair(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<(RawReader<D1>, RawReader<D2>), LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let built = (0..N)
                .map(|index| {
                    let segment = index.to_string();
                    let item = if l.has_layer_slot() {
                        l.at_layer(&segment, |l| {
                            <(Option<Source<D1, C1, S1>>, Option<Source<D2, C2, S2>>)>::from_raw_pair(
                                l, &mut parse,
                            )
                        })
                    } else {
                        l.field(&segment, &segment, |l| {
                            <(Option<Source<D1, C1, S1>>, Option<Source<D2, C2, S2>>)>::from_raw_pair(
                                l, &mut parse,
                            )
                        })
                    };
                    children.ask(item)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let built = children.node(built.into_iter().collect::<Option<Vec<_>>>())?;
            let (first, second): (Vec<_>, Vec<_>) = built.into_iter().unzip();
            Ok((
                first.try_into().ok().expect("one first leaf per layer"),
                second.try_into().ok().expect("one second leaf per layer"),
            ))
        })
    }
}

impl<S: M, Chips: M, D2: MaterializableScalar + Copy + Send + Sync + 'static, W, B>
    RawPairTarget<bf16, D2> for (Weight<S, Chips, W>, B)
where
    (W, B): RawPairTarget<bf16, D2>,
{
    fn from_raw_pair(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<(RawReader<bf16>, RawReader<D2>), LoadError>,
    ) -> Result<Self, LoadError> {
        let (weight, bias) = <(W, B)>::from_raw_pair(loader, parse)?;
        Ok((Weight::new(weight), bias))
    }
}

impl<
    In: AxisName,
    Out: AxisName,
    Chips: M,
    D2: MaterializableScalar + Copy + Send + Sync + 'static,
    W,
    B,
> RawPairTarget<bf16, D2> for (Linear<In, Out, Chips, W>, B)
where
    (W, B): RawPairTarget<bf16, D2>,
{
    fn from_raw_pair(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<(RawReader<bf16>, RawReader<D2>), LoadError>,
    ) -> Result<Self, LoadError> {
        let (weight, bias) = <(W, B)>::from_raw_pair(loader, parse)?;
        Ok((
            Linear {
                affine: Affine::new(weight, ()),
                shape: PhantomData,
            },
            bias,
        ))
    }
}

/// Adapts a single-layer [`HostReader`] parser to `Storage`, `Delta`, `Layered<N, Storage>`,
/// `Layered<N, Delta>`, and layout-converting wrappers.
pub(super) trait HostTarget<D: MaterializableScalar, E: M + 'static>: Sized {
    fn from_builder(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<D, E>, LoadError>,
    ) -> Result<Self, LoadError>;

    /// Builds a derived constant leaf; returns `None` in delta tiers so updates skip it.
    fn from_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<D, E>, LoadError>,
    ) -> Result<Self, LoadError>;
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M + 'static> HostTarget<D, E>
    for Source<D, C, S>
{
    fn from_builder(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<D, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.share_source(|l| {
                let reader = parse(l)?;
                Ok(Source::new(move || Ok(lay_out::<D, C, S, E>(reader()?))))
            })
        })
    }

    fn from_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<D, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let reader = build(l)?;
            Ok(Source::new(move || Ok(lay_out::<D, C, S, E>(reader()?))))
        })
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M + 'static> HostTarget<D, E>
    for Option<Source<D, C, S>>
{
    fn from_builder(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<D, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| l.optional(|l| Source::<D, C, S>::from_builder(l, &mut parse)))
    }

    fn from_const(
        loader: &mut Loader<'_>,
        _: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<D, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(None))
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M + 'static, const N: usize>
    HostTarget<D, E> for [Source<D, C, S>; N]
{
    fn from_builder(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<D, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let built = (0..N)
                .map(|index| {
                    let segment = index.to_string();
                    let item = if l.has_layer_slot() {
                        l.at_layer(&segment, |l| Source::<D, C, S>::from_builder(l, &mut parse))
                    } else {
                        l.field(&segment, &segment, |l| {
                            Source::<D, C, S>::from_builder(l, &mut parse)
                        })
                    };
                    children.ask(item)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let built = children.node(built.into_iter().collect::<Option<Vec<_>>>())?;
            Ok(built.try_into().ok().expect("one element per layer"))
        })
    }

    fn from_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<D, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        let source = Source::<D, C, S>::from_const(loader, build)?;
        Ok(std::array::from_fn(|_| source.clone()))
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M + 'static, const N: usize>
    HostTarget<D, E> for [Option<Source<D, C, S>>; N]
{
    fn from_builder(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<D, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let built = (0..N)
                .map(|index| {
                    let segment = index.to_string();
                    let item = if l.has_layer_slot() {
                        l.at_layer(&segment, |l| {
                            Option::<Source<D, C, S>>::from_builder(l, &mut parse)
                        })
                    } else {
                        l.field(&segment, &segment, |l| {
                            Option::<Source<D, C, S>>::from_builder(l, &mut parse)
                        })
                    };
                    children.ask(item)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let built = children.node(built.into_iter().collect::<Option<Vec<_>>>())?;
            Ok(built.try_into().ok().expect("one element per layer"))
        })
    }

    fn from_const(
        loader: &mut Loader<'_>,
        _: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<D, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(std::array::from_fn(|_| None)))
    }
}

impl<S: M, Chips: M, E: M + 'static, T: HostTarget<bf16, E>> HostTarget<bf16, E>
    for Weight<S, Chips, T>
{
    fn from_builder(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<bf16, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_builder(loader, parse).map(Self::new)
    }

    fn from_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<bf16, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_const(loader, build).map(Self::new)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, E: M + 'static, T: HostTarget<bf16, E>>
    HostTarget<bf16, E> for Linear<In, Out, Chips, T>
{
    fn from_builder(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<bf16, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_builder(loader, parse).map(|weight| Self {
            affine: Affine::new(weight, ()),
            shape: PhantomData,
        })
    }

    fn from_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<bf16, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_const(loader, build).map(|weight| Self {
            affine: Affine::new(weight, ()),
            shape: PhantomData,
        })
    }
}

impl<C: M, S: M, E: M, L: M + 'static, T: HostTarget<f32, L>> HostTarget<f32, L>
    for Bf16Rounded<C, S, T, E>
{
    fn from_builder(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<f32, L>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_builder(loader, |l| {
            let reader = parse(l)?;
            Ok(Arc::new(move || Ok(form::round_host(reader()?))))
        })
        .map(|tensor| Self(tensor, PhantomData))
    }

    fn from_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<f32, L>, LoadError>,
    ) -> Result<Self, LoadError> {
        T::from_const(loader, |l| {
            let reader = build(l)?;
            Ok(Arc::new(move || Ok(form::round_host(reader()?))))
        })
        .map(|tensor| Self(tensor, PhantomData))
    }
}

impl<const BITS: usize, E: M + 'static> HostTarget<f32, E> for F32<BITS> {
    fn from_builder(
        loader: &mut Loader<'_>,
        _: impl FnMut(&mut Loader<'_>) -> Result<HostReader<f32, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }

    fn from_const(
        loader: &mut Loader<'_>,
        _: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<f32, E>, LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

/// Adapts a coupled two-leaf parser across `Storage`, `Delta`, `Layered<N, Storage>`, and
/// `Layered<N, Delta>`.
pub(super) trait PairTarget<D1, E1, D2, E2>: Sized
where
    D1: MaterializableScalar,
    E1: M + 'static,
    D2: MaterializableScalar,
    E2: M + 'static,
{
    fn from_pair(
        loader: &mut Loader<'_>,
        parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<(HostReader<D1, E1>, HostReader<D2, E2>), LoadError>,
    ) -> Result<Self, LoadError>;
}

impl<D1, C1, S1, E1, D2, C2, S2, E2> PairTarget<D1, E1, D2, E2>
    for (Source<D1, C1, S1>, Source<D2, C2, S2>)
where
    D1: MaterializableScalar,
    C1: M + 'static,
    S1: M + 'static,
    E1: M + 'static,
    D2: MaterializableScalar,
    C2: M + 'static,
    S2: M + 'static,
    E2: M + 'static,
{
    fn from_pair(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<(HostReader<D1, E1>, HostReader<D2, E2>), LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let (first, second) = parse(l)?;
            Ok((
                Source::new(move || Ok(lay_out::<D1, C1, S1, E1>(first()?))),
                Source::new(move || Ok(lay_out::<D2, C2, S2, E2>(second()?))),
            ))
        })
    }
}

impl<D1, C1, S1, E1, D2, C2, S2, E2> PairTarget<D1, E1, D2, E2>
    for (Option<Source<D1, C1, S1>>, Option<Source<D2, C2, S2>>)
where
    D1: MaterializableScalar,
    C1: M + 'static,
    S1: M + 'static,
    E1: M + 'static,
    D2: MaterializableScalar,
    C2: M + 'static,
    S2: M + 'static,
    E2: M + 'static,
{
    fn from_pair(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<(HostReader<D1, E1>, HostReader<D2, E2>), LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            Ok(
                match l.optional(|l| {
                    <(Source<D1, C1, S1>, Source<D2, C2, S2>)>::from_pair(l, &mut parse)
                })? {
                    Some((first, second)) => (Some(first), Some(second)),
                    None => (None, None),
                },
            )
        })
    }
}

impl<D1, C1, S1, E1, D2, C2, S2, E2, const N: usize> PairTarget<D1, E1, D2, E2>
    for ([Source<D1, C1, S1>; N], [Source<D2, C2, S2>; N])
where
    D1: MaterializableScalar,
    C1: M + 'static,
    S1: M + 'static,
    E1: M + 'static,
    D2: MaterializableScalar,
    C2: M + 'static,
    S2: M + 'static,
    E2: M + 'static,
{
    fn from_pair(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<(HostReader<D1, E1>, HostReader<D2, E2>), LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let built = (0..N)
                .map(|index| {
                    let segment = index.to_string();
                    let item = if l.has_layer_slot() {
                        l.at_layer(&segment, |l| {
                            <(Source<D1, C1, S1>, Source<D2, C2, S2>)>::from_pair(l, &mut parse)
                        })
                    } else {
                        l.field(&segment, &segment, |l| {
                            <(Source<D1, C1, S1>, Source<D2, C2, S2>)>::from_pair(l, &mut parse)
                        })
                    };
                    children.ask(item)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let built = children.node(built.into_iter().collect::<Option<Vec<_>>>())?;
            let (first, second): (Vec<_>, Vec<_>) = built.into_iter().unzip();
            Ok((
                first.try_into().ok().expect("one first leaf per layer"),
                second.try_into().ok().expect("one second leaf per layer"),
            ))
        })
    }
}

impl<D1, C1, S1, E1, D2, C2, S2, E2, const N: usize> PairTarget<D1, E1, D2, E2>
    for (
        [Option<Source<D1, C1, S1>>; N],
        [Option<Source<D2, C2, S2>>; N],
    )
where
    D1: MaterializableScalar,
    C1: M + 'static,
    S1: M + 'static,
    E1: M + 'static,
    D2: MaterializableScalar,
    C2: M + 'static,
    S2: M + 'static,
    E2: M + 'static,
{
    fn from_pair(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<(HostReader<D1, E1>, HostReader<D2, E2>), LoadError>,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let built = (0..N)
                .map(|index| {
                    let segment = index.to_string();
                    let item = if l.has_layer_slot() {
                        l.at_layer(&segment, |l| {
                            <(Option<Source<D1, C1, S1>>, Option<Source<D2, C2, S2>>)>::from_pair(
                                l, &mut parse,
                            )
                        })
                    } else {
                        l.field(&segment, &segment, |l| {
                            <(Option<Source<D1, C1, S1>>, Option<Source<D2, C2, S2>>)>::from_pair(
                                l, &mut parse,
                            )
                        })
                    };
                    children.ask(item)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let built = children.node(built.into_iter().collect::<Option<Vec<_>>>())?;
            let (first, second): (Vec<_>, Vec<_>) = built.into_iter().unzip();
            Ok((
                first.try_into().ok().expect("one first leaf per layer"),
                second.try_into().ok().expect("one second leaf per layer"),
            ))
        })
    }
}

impl<S: M, Chips: M, E1: M + 'static, D2: MaterializableScalar, E2: M + 'static, W, B>
    PairTarget<bf16, E1, D2, E2> for (Weight<S, Chips, W>, B)
where
    (W, B): PairTarget<bf16, E1, D2, E2>,
{
    fn from_pair(
        loader: &mut Loader<'_>,
        parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<(HostReader<bf16, E1>, HostReader<D2, E2>), LoadError>,
    ) -> Result<Self, LoadError> {
        let (weight, bias) = <(W, B)>::from_pair(loader, parse)?;
        Ok((Weight::new(weight), bias))
    }
}

impl<
    In: AxisName,
    Out: AxisName,
    Chips: M,
    E1: M + 'static,
    D2: MaterializableScalar,
    E2: M + 'static,
    W,
    B,
> PairTarget<bf16, E1, D2, E2> for (Linear<In, Out, Chips, W>, B)
where
    (W, B): PairTarget<bf16, E1, D2, E2>,
{
    fn from_pair(
        loader: &mut Loader<'_>,
        parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<(HostReader<bf16, E1>, HostReader<D2, E2>), LoadError>,
    ) -> Result<Self, LoadError> {
        let (weight, bias) = <(W, B)>::from_pair(loader, parse)?;
        Ok((
            Linear {
                affine: Affine::new(weight, ()),
                shape: PhantomData,
            },
            bias,
        ))
    }
}

/// Adapts a coupled three-leaf parser across `Storage`, `Delta`, `Layered<N, Storage>`, and
/// `Layered<N, Delta>`.
pub(super) trait TripleTarget<D1, E1, D2, E2, D3, E3>: Sized
where
    D1: MaterializableScalar,
    E1: M + 'static,
    D2: MaterializableScalar,
    E2: M + 'static,
    D3: MaterializableScalar,
    E3: M + 'static,
{
    fn from_triple(
        loader: &mut Loader<'_>,
        parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<
            (HostReader<D1, E1>, HostReader<D2, E2>, HostReader<D3, E3>),
            LoadError,
        >,
    ) -> Result<Self, LoadError>;
}

impl<D1, C1, S1, E1, D2, C2, S2, E2, D3, C3, S3, E3> TripleTarget<D1, E1, D2, E2, D3, E3>
    for (Source<D1, C1, S1>, Source<D2, C2, S2>, Source<D3, C3, S3>)
where
    D1: MaterializableScalar,
    C1: M + 'static,
    S1: M + 'static,
    E1: M + 'static,
    D2: MaterializableScalar,
    C2: M + 'static,
    S2: M + 'static,
    E2: M + 'static,
    D3: MaterializableScalar,
    C3: M + 'static,
    S3: M + 'static,
    E3: M + 'static,
{
    fn from_triple(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<
            (HostReader<D1, E1>, HostReader<D2, E2>, HostReader<D3, E3>),
            LoadError,
        >,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let (first, second, third) = parse(l)?;
            Ok((
                Source::new(move || Ok(lay_out::<D1, C1, S1, E1>(first()?))),
                Source::new(move || Ok(lay_out::<D2, C2, S2, E2>(second()?))),
                Source::new(move || Ok(lay_out::<D3, C3, S3, E3>(third()?))),
            ))
        })
    }
}

impl<D1, C1, S1, E1, D2, C2, S2, E2, D3, C3, S3, E3> TripleTarget<D1, E1, D2, E2, D3, E3>
    for (
        Option<Source<D1, C1, S1>>,
        Option<Source<D2, C2, S2>>,
        Option<Source<D3, C3, S3>>,
    )
where
    D1: MaterializableScalar,
    C1: M + 'static,
    S1: M + 'static,
    E1: M + 'static,
    D2: MaterializableScalar,
    C2: M + 'static,
    S2: M + 'static,
    E2: M + 'static,
    D3: MaterializableScalar,
    C3: M + 'static,
    S3: M + 'static,
    E3: M + 'static,
{
    fn from_triple(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<
            (HostReader<D1, E1>, HostReader<D2, E2>, HostReader<D3, E3>),
            LoadError,
        >,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            Ok(
                match l.optional(|l| {
                    <(Source<D1, C1, S1>, Source<D2, C2, S2>, Source<D3, C3, S3>)>::from_triple(
                        l, &mut parse,
                    )
                })? {
                    Some((first, second, third)) => (Some(first), Some(second), Some(third)),
                    None => (None, None, None),
                },
            )
        })
    }
}

impl<D1, C1, S1, E1, D2, C2, S2, E2, D3, C3, S3, E3, const N: usize>
    TripleTarget<D1, E1, D2, E2, D3, E3>
    for (
        [Source<D1, C1, S1>; N],
        [Source<D2, C2, S2>; N],
        [Source<D3, C3, S3>; N],
    )
where
    D1: MaterializableScalar,
    C1: M + 'static,
    S1: M + 'static,
    E1: M + 'static,
    D2: MaterializableScalar,
    C2: M + 'static,
    S2: M + 'static,
    E2: M + 'static,
    D3: MaterializableScalar,
    C3: M + 'static,
    S3: M + 'static,
    E3: M + 'static,
{
    fn from_triple(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<
            (HostReader<D1, E1>, HostReader<D2, E2>, HostReader<D3, E3>),
            LoadError,
        >,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let built = (0..N)
                .map(|index| {
                    let segment = index.to_string();
                    let item = if l.has_layer_slot() {
                        l.at_layer(&segment, |l| {
                            <(Source<D1, C1, S1>, Source<D2, C2, S2>, Source<D3, C3, S3>)>::from_triple(
                                l, &mut parse,
                            )
                        })
                    } else {
                        l.field(&segment, &segment, |l| {
                            <(Source<D1, C1, S1>, Source<D2, C2, S2>, Source<D3, C3, S3>)>::from_triple(
                                l, &mut parse,
                            )
                        })
                    };
                    children.ask(item)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let built = children.node(built.into_iter().collect::<Option<Vec<_>>>())?;
            let mut first = Vec::with_capacity(N);
            let mut second = Vec::with_capacity(N);
            let mut third = Vec::with_capacity(N);
            for (a, b, c) in built {
                first.push(a);
                second.push(b);
                third.push(c);
            }
            Ok((
                first.try_into().ok().expect("one first leaf per layer"),
                second.try_into().ok().expect("one second leaf per layer"),
                third.try_into().ok().expect("one third leaf per layer"),
            ))
        })
    }
}

impl<D1, C1, S1, E1, D2, C2, S2, E2, D3, C3, S3, E3, const N: usize>
    TripleTarget<D1, E1, D2, E2, D3, E3>
    for (
        [Option<Source<D1, C1, S1>>; N],
        [Option<Source<D2, C2, S2>>; N],
        [Option<Source<D3, C3, S3>>; N],
    )
where
    D1: MaterializableScalar,
    C1: M + 'static,
    S1: M + 'static,
    E1: M + 'static,
    D2: MaterializableScalar,
    C2: M + 'static,
    S2: M + 'static,
    E2: M + 'static,
    D3: MaterializableScalar,
    C3: M + 'static,
    S3: M + 'static,
    E3: M + 'static,
{
    fn from_triple(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<
            (HostReader<D1, E1>, HostReader<D2, E2>, HostReader<D3, E3>),
            LoadError,
        >,
    ) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let built = (0..N)
                .map(|index| {
                    let segment = index.to_string();
                    let item = if l.has_layer_slot() {
                        l.at_layer(&segment, |l| {
                            <(
                                Option<Source<D1, C1, S1>>,
                                Option<Source<D2, C2, S2>>,
                                Option<Source<D3, C3, S3>>,
                            )>::from_triple(l, &mut parse)
                        })
                    } else {
                        l.field(&segment, &segment, |l| {
                            <(
                                Option<Source<D1, C1, S1>>,
                                Option<Source<D2, C2, S2>>,
                                Option<Source<D3, C3, S3>>,
                            )>::from_triple(l, &mut parse)
                        })
                    };
                    children.ask(item)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let built = children.node(built.into_iter().collect::<Option<Vec<_>>>())?;
            let mut first = Vec::with_capacity(N);
            let mut second = Vec::with_capacity(N);
            let mut third = Vec::with_capacity(N);
            for (a, b, c) in built {
                first.push(a);
                second.push(b);
                third.push(c);
            }
            Ok((
                first.try_into().ok().expect("one first leaf per layer"),
                second.try_into().ok().expect("one second leaf per layer"),
                third.try_into().ok().expect("one third leaf per layer"),
            ))
        })
    }
}
