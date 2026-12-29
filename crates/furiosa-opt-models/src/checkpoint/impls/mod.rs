//! Stage-1 [`Load`](crate::checkpoint::Load) and Stage-2 [`Transfer`](crate::checkpoint::Transfer)
//! implementations for kernel trees.
//!
//! - `parameters!` declares a tree whose children load themselves; `leaves!` pairs with a custom
//!   `Load`.
//! - [`Target`] adapts single-layer checkpoint parsers across `Lazy`, `Delta`,
//!   `Layered<N, Lazy>`, and `Layered<N, Delta>` while preserving per-leaf layout transposition
//!   through [`lay_out`].

use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::ops::functional::linear::{Affine, Linear};
use furiosa_opt_kernels::tensor::Weight;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_kernels::tensor::quant::rounded::Bf16Rounded;
use furiosa_opt_kernels::tensor::scalar::F32;
use furiosa_opt_std::prelude::{AxisName, HostTensor, M, MaterializableScalar, bf16};

use super::{Children, Loader, Reader, lay_out};
use crate::Error;
use crate::tensor::Source;

mod decoder;
mod encoder;
mod gemma4;
mod minimax_h3;
mod modules;
mod muse_glimmer;
mod nemo;
mod ops;
pub(crate) mod quant;

/// Reads a leaf's scalars `D` as a host tensor in layout `E`.
pub(super) type HostReader<D, E> = Reader<HostTensor<D, E>>;

/// Reads a leaf's scalars whose order is already the target tensor's.
pub(super) type RawReader<D> = Reader<Vec<D>>;

/// A reader of `values`, a constant of the leaf's type or config rather than checkpoint weights.
pub(super) fn ready_vec<D: MaterializableScalar + Copy + Send + Sync + 'static, E: M + 'static>(
    values: Vec<D>,
) -> HostReader<D, E> {
    Arc::new(move || Ok(HostTensor::from_vec(values.clone())))
}

/// The values of `read` as a host tensor in layout `E`.
pub(super) fn host_vec<D: MaterializableScalar + 'static, E: M + 'static>(
    read: RawReader<D>,
) -> HostReader<D, E> {
    Arc::new(move || Ok(HostTensor::from_vec(read()?)))
}

/// The values of `read` once for each chip of `C`, as a host tensor in layout `E`.
pub(super) fn replicated<C: M + 'static, D, E: M + 'static>(read: RawReader<D>) -> HostReader<D, E>
where
    D: MaterializableScalar + Copy + 'static,
{
    Arc::new(move || Ok(HostTensor::from_vec(read()?.repeat(C::SIZE))))
}

/// What `read` reads, changed by `change`.
pub(super) fn mapped<T: 'static, U: 'static>(
    read: Reader<T>,
    change: impl Fn(T) -> U + Send + Sync + 'static,
) -> Reader<U> {
    Arc::new(move || read().map(&change))
}

/// A weight-normalized convolution's coefficients of `shape`: each row of `weight_v` scaled to the
/// norm `weight_g` holds for it.
pub(super) fn normed(loader: &mut Loader<'_>, shape: &[usize]) -> Result<RawReader<f64>, Error> {
    let rows = shape[0];
    let mut children = Children::default();
    let magnitude =
        children.ask(loader.field("weight_g", "weight_g", |l| l.floats(&[rows, 1, 1])))?;
    let direction = children.ask(loader.field("weight_v", "weight_v", |l| l.floats(shape)))?;
    let (magnitude, direction) = children.node(magnitude.zip(direction))?;
    Ok(Arc::new(move || {
        let direction = direction()?;
        let normed = direction
            .chunks_exact(direction.len() / rows)
            .zip(magnitude()?)
            .flat_map(|(row, g)| {
                let norm = row
                    .iter()
                    .map(|&v| f64::from(v).powi(2))
                    .sum::<f64>()
                    .sqrt();
                row.iter().map(move |&v| f64::from(g) * f64::from(v) / norm)
            });
        Ok(normed.collect())
    }))
}

fn ready_raw<D: Copy + Send + Sync + 'static>(values: Vec<D>) -> RawReader<D> {
    Arc::new(move || Ok(values.clone()))
}

/// Adapts single-layer checkpoint parsers across `Lazy`, `Delta`, `Layered<N, Lazy>`,
/// `Layered<N, Delta>`, and layout-converting wrappers.
pub(super) trait Target<V>: Sized {
    fn load_with(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error>;

    /// Builds a derived constant leaf; returns `None` in `Delta` memory so updates skip it.
    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error>;
}

pub(super) fn load_raw<D, T>(
    loader: &mut Loader<'_>,
    parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<D>, Error>,
) -> Result<T, Error>
where
    D: MaterializableScalar + Copy + Send + Sync + 'static,
    T: Target<RawReader<D>>,
{
    T::load_with(loader, parse)
}

pub(super) fn load_raw_const<D, T>(
    loader: &mut Loader<'_>,
    build: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<D>, Error>,
) -> Result<T, Error>
where
    D: MaterializableScalar + Copy + Send + Sync + 'static,
    T: Target<RawReader<D>>,
{
    T::load_const(loader, build)
}

pub(super) fn load_raw_pair<D1, D2, T>(
    loader: &mut Loader<'_>,
    parse: impl FnMut(&mut Loader<'_>) -> Result<(RawReader<D1>, RawReader<D2>), Error>,
) -> Result<T, Error>
where
    D1: MaterializableScalar + Copy + Send + Sync + 'static,
    D2: MaterializableScalar + Copy + Send + Sync + 'static,
    T: Target<(RawReader<D1>, RawReader<D2>)>,
{
    T::load_with(loader, parse)
}

pub(super) fn load_host<D, E, T>(
    loader: &mut Loader<'_>,
    parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<D, E>, Error>,
) -> Result<T, Error>
where
    D: MaterializableScalar,
    E: M + 'static,
    T: Target<HostReader<D, E>>,
{
    T::load_with(loader, parse)
}

pub(super) fn load_host_const<D, E, T>(
    loader: &mut Loader<'_>,
    build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<D, E>, Error>,
) -> Result<T, Error>
where
    D: MaterializableScalar,
    E: M + 'static,
    T: Target<HostReader<D, E>>,
{
    T::load_const(loader, build)
}

pub(super) fn load_pair<D1, E1, D2, E2, T>(
    loader: &mut Loader<'_>,
    parse: impl FnMut(&mut Loader<'_>) -> Result<(HostReader<D1, E1>, HostReader<D2, E2>), Error>,
) -> Result<T, Error>
where
    D1: MaterializableScalar,
    E1: M + 'static,
    D2: MaterializableScalar,
    E2: M + 'static,
    T: Target<(HostReader<D1, E1>, HostReader<D2, E2>)>,
{
    T::load_with(loader, parse)
}

pub(super) fn load_triple<D1, E1, D2, E2, D3, E3, T>(
    loader: &mut Loader<'_>,
    parse: impl FnMut(
        &mut Loader<'_>,
    )
        -> Result<(HostReader<D1, E1>, HostReader<D2, E2>, HostReader<D3, E3>), Error>,
) -> Result<T, Error>
where
    D1: MaterializableScalar,
    E1: M + 'static,
    D2: MaterializableScalar,
    E2: M + 'static,
    D3: MaterializableScalar,
    E3: M + 'static,
    T: Target<(HostReader<D1, E1>, HostReader<D2, E2>, HostReader<D3, E3>)>,
{
    T::load_with(loader, parse)
}

fn load_layers<T, const N: usize>(
    loader: &mut Loader<'_>,
    mut load_one: impl FnMut(&mut Loader<'_>) -> Result<T, Error>,
) -> Result<[T; N], Error> {
    loader.strict(|l| {
        let mut children = Children::default();
        let built = (0..N)
            .map(|index| {
                let segment = index.to_string();
                let item = if l.has_layer_slot() {
                    l.at_layer(&segment, |l| load_one(l))
                } else {
                    l.field(&segment, &segment, |l| load_one(l))
                };
                children.ask(item)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let built = children.node(built.into_iter().collect::<Option<Vec<_>>>())?;
        Ok(built.try_into().ok().expect("one element per layer"))
    })
}

fn load_pair_layers<A, B, const N: usize>(
    loader: &mut Loader<'_>,
    load_one: impl FnMut(&mut Loader<'_>) -> Result<(A, B), Error>,
) -> Result<([A; N], [B; N]), Error> {
    let (first, second): (Vec<_>, Vec<_>) =
        load_layers::<_, N>(loader, load_one)?.into_iter().unzip();
    Ok((
        first.try_into().ok().expect("one first leaf per layer"),
        second.try_into().ok().expect("one second leaf per layer"),
    ))
}

fn load_triple_layers<A, B, C, const N: usize>(
    loader: &mut Loader<'_>,
    load_one: impl FnMut(&mut Loader<'_>) -> Result<(A, B, C), Error>,
) -> Result<([A; N], [B; N], [C; N]), Error> {
    let built = load_layers::<_, N>(loader, load_one)?;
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
}

impl<D: MaterializableScalar + Copy + Send + Sync + 'static, C: M + 'static, S: M + 'static>
    Target<RawReader<D>> for Source<D, C, S>
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<D>, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            l.leaf_source(|l| {
                let reader = parse(l)?;
                Ok(Source::new(move || Ok(HostTensor::from_vec(reader()?))))
            })
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<D>, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let reader = build(l)?;
            Ok(Source::new(move || Ok(HostTensor::from_vec(reader()?))))
        })
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M + 'static>
    Target<HostReader<D, E>> for Source<D, C, S>
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<D, E>, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            l.leaf_source(|l| {
                let reader = parse(l)?;
                Ok(Source::new(move || Ok(lay_out::<D, C, S, E>(reader()?))))
            })
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<D, E>, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let reader = build(l)?;
            Ok(Source::new(move || Ok(lay_out::<D, C, S, E>(reader()?))))
        })
    }
}

impl<V, T: Target<V>> Target<V> for Option<T> {
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| l.optional(|l| T::load_with(l, &mut parse)))
    }

    fn load_const(
        loader: &mut Loader<'_>,
        _: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|_| Ok(None))
    }
}

impl<V, T: Target<V> + Clone, const N: usize> Target<V> for [T; N] {
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        load_layers(loader, |l| T::load_with(l, &mut parse))
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        let item = T::load_const(loader, build)?;
        Ok(std::array::from_fn(|_| item.clone()))
    }
}

impl<S: M, Chips: M, T: Target<RawReader<bf16>>> Target<RawReader<bf16>> for Weight<S, Chips, T> {
    fn load_with(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<bf16>, Error>,
    ) -> Result<Self, Error> {
        T::load_with(loader, parse).map(Self::new)
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<bf16>, Error>,
    ) -> Result<Self, Error> {
        T::load_const(loader, build).map(Self::new)
    }
}

impl<S: M, Chips: M, E: M + 'static, T: Target<HostReader<bf16, E>>> Target<HostReader<bf16, E>>
    for Weight<S, Chips, T>
{
    fn load_with(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<bf16, E>, Error>,
    ) -> Result<Self, Error> {
        T::load_with(loader, parse).map(Self::new)
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<bf16, E>, Error>,
    ) -> Result<Self, Error> {
        T::load_const(loader, build).map(Self::new)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, V, T: Target<V>> Target<V>
    for Linear<In, Out, Chips, T>
{
    fn load_with(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        T::load_with(loader, parse).map(|weight| Self {
            affine: Affine::new(weight, ()),
            shape: PhantomData,
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        T::load_const(loader, build).map(|weight| Self {
            affine: Affine::new(weight, ()),
            shape: PhantomData,
        })
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, Space: Memory> Target<RawReader<f32>>
    for Bf16Rounded<C, S, Space, E>
where
    Space::Tensor<f32, C, E>: Target<RawReader<f32>>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<f32>, Error>,
    ) -> Result<Self, Error> {
        load_raw::<f32, Space::Tensor<f32, C, E>>(loader, |l| {
            let reader = parse(l)?;
            Ok(Arc::new(move || {
                Ok(reader()?.into_iter().map(quant::round_f32).collect())
            }))
        })
        .map(Self::new)
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<f32>, Error>,
    ) -> Result<Self, Error> {
        load_raw_const::<f32, Space::Tensor<f32, C, E>>(loader, |l| {
            let reader = build(l)?;
            Ok(Arc::new(move || {
                Ok(reader()?.into_iter().map(quant::round_f32).collect())
            }))
        })
        .map(Self::new)
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, L: M + 'static, Space: Memory>
    Target<HostReader<f32, L>> for Bf16Rounded<C, S, Space, E>
where
    Space::Tensor<f32, C, E>: Target<HostReader<f32, L>>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<f32, L>, Error>,
    ) -> Result<Self, Error> {
        load_host::<f32, L, Space::Tensor<f32, C, E>>(loader, |l| {
            let reader = parse(l)?;
            Ok(Arc::new(move || Ok(quant::round_host(reader()?))))
        })
        .map(Self::new)
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<f32, L>, Error>,
    ) -> Result<Self, Error> {
        load_host_const::<f32, L, Space::Tensor<f32, C, E>>(loader, |l| {
            let reader = build(l)?;
            Ok(Arc::new(move || Ok(quant::round_host(reader()?))))
        })
        .map(Self::new)
    }
}

impl<const BITS: usize, E: M + 'static> Target<HostReader<f32, E>> for F32<BITS> {
    fn load_with(
        loader: &mut Loader<'_>,
        _: impl FnMut(&mut Loader<'_>) -> Result<HostReader<f32, E>, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|_| Ok(Self))
    }

    fn load_const(
        loader: &mut Loader<'_>,
        _: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<f32, E>, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|_| Ok(Self))
    }
}

parameters! {
    [const BITS: usize] F32<BITS> => Self,
}

impl<D1, C1, S1, D2, C2, S2> Target<(RawReader<D1>, RawReader<D2>)>
    for (Source<D1, C1, S1>, Source<D2, C2, S2>)
where
    D1: MaterializableScalar + Copy + Send + Sync + 'static,
    C1: M + 'static,
    S1: M + 'static,
    D2: MaterializableScalar + Copy + Send + Sync + 'static,
    C2: M + 'static,
    S2: M + 'static,
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<(RawReader<D1>, RawReader<D2>), Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let (first, second) = parse(l)?;
            Ok((
                Source::new(move || Ok(HostTensor::from_vec(first()?))),
                Source::new(move || Ok(HostTensor::from_vec(second()?))),
            ))
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<(RawReader<D1>, RawReader<D2>), Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let (first, second) = build(l)?;
            Ok((
                Source::new(move || Ok(HostTensor::from_vec(first()?))),
                Source::new(move || Ok(HostTensor::from_vec(second()?))),
            ))
        })
    }
}

impl<D1, C1, S1, E1, D2, C2, S2, E2> Target<(HostReader<D1, E1>, HostReader<D2, E2>)>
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
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<(HostReader<D1, E1>, HostReader<D2, E2>), Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let (first, second) = parse(l)?;
            Ok((
                Source::new(move || Ok(lay_out::<D1, C1, S1, E1>(first()?))),
                Source::new(move || Ok(lay_out::<D2, C2, S2, E2>(second()?))),
            ))
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<(HostReader<D1, E1>, HostReader<D2, E2>), Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let (first, second) = build(l)?;
            Ok((
                Source::new(move || Ok(lay_out::<D1, C1, S1, E1>(first()?))),
                Source::new(move || Ok(lay_out::<D2, C2, S2, E2>(second()?))),
            ))
        })
    }
}

impl<V, A, B> Target<V> for (Option<A>, Option<B>)
where
    (A, B): Target<V>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            Ok(match l.optional(|l| <(A, B)>::load_with(l, &mut parse))? {
                Some((first, second)) => (Some(first), Some(second)),
                None => (None, None),
            })
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        _: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|_| Ok((None, None)))
    }
}

impl<V, A: Clone, B: Clone, const N: usize> Target<V> for ([A; N], [B; N])
where
    (A, B): Target<V>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        load_pair_layers(loader, |l| <(A, B)>::load_with(l, &mut parse))
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        let (first, second) = <(A, B)>::load_const(loader, build)?;
        Ok((
            std::array::from_fn(|_| first.clone()),
            std::array::from_fn(|_| second.clone()),
        ))
    }
}

impl<S: M, Chips: M, V, W, B> Target<V> for (Weight<S, Chips, W>, B)
where
    (W, B): Target<V>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        let (weight, bias) = <(W, B)>::load_with(loader, parse)?;
        Ok((Weight::new(weight), bias))
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        let (weight, bias) = <(W, B)>::load_const(loader, build)?;
        Ok((Weight::new(weight), bias))
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, V, W, B> Target<V> for (Linear<In, Out, Chips, W>, B)
where
    (W, B): Target<V>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        let (weight, bias) = <(W, B)>::load_with(loader, parse)?;
        Ok((
            Linear {
                affine: Affine::new(weight, ()),
                shape: PhantomData,
            },
            bias,
        ))
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        let (weight, bias) = <(W, B)>::load_const(loader, build)?;
        Ok((
            Linear {
                affine: Affine::new(weight, ()),
                shape: PhantomData,
            },
            bias,
        ))
    }
}

impl<D1, C1, S1, E1, D2, C2, S2, E2, D3, C3, S3, E3>
    Target<(HostReader<D1, E1>, HostReader<D2, E2>, HostReader<D3, E3>)>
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
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(
            &mut Loader<'_>,
        ) -> Result<
            (HostReader<D1, E1>, HostReader<D2, E2>, HostReader<D3, E3>),
            Error,
        >,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let (first, second, third) = parse(l)?;
            Ok((
                Source::new(move || Ok(lay_out::<D1, C1, S1, E1>(first()?))),
                Source::new(move || Ok(lay_out::<D2, C2, S2, E2>(second()?))),
                Source::new(move || Ok(lay_out::<D3, C3, S3, E3>(third()?))),
            ))
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(
            &mut Loader<'_>,
        ) -> Result<
            (HostReader<D1, E1>, HostReader<D2, E2>, HostReader<D3, E3>),
            Error,
        >,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let (first, second, third) = build(l)?;
            Ok((
                Source::new(move || Ok(lay_out::<D1, C1, S1, E1>(first()?))),
                Source::new(move || Ok(lay_out::<D2, C2, S2, E2>(second()?))),
                Source::new(move || Ok(lay_out::<D3, C3, S3, E3>(third()?))),
            ))
        })
    }
}

impl<V, A, B, C> Target<V> for (Option<A>, Option<B>, Option<C>)
where
    (A, B, C): Target<V>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            Ok(
                match l.optional(|l| <(A, B, C)>::load_with(l, &mut parse))? {
                    Some((first, second, third)) => (Some(first), Some(second), Some(third)),
                    None => (None, None, None),
                },
            )
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        _: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|_| Ok((None, None, None)))
    }
}

impl<V, A: Clone, B: Clone, C: Clone, const N: usize> Target<V> for ([A; N], [B; N], [C; N])
where
    (A, B, C): Target<V>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        load_triple_layers(loader, |l| <(A, B, C)>::load_with(l, &mut parse))
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        let (first, second, third) = <(A, B, C)>::load_const(loader, build)?;
        Ok((
            std::array::from_fn(|_| first.clone()),
            std::array::from_fn(|_| second.clone()),
            std::array::from_fn(|_| third.clone()),
        ))
    }
}
