//! [`Load`] implementations for kernel trees.
//!
//! - A tree whose children load themselves is [`Loader::tree`] of its derived `build`, or
//!   [`Loader::rename`] when the checkpoint names some of them otherwise.
//! - A parser reads one layer of a leaf as [`Values`]. [`Target`] runs it for each layer the leaf
//!   holds, in `Storage` and in `Delta`, and lays the values out as the leaf's layer.

use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::models::diffusion::minimax_h3::video::parameters::Bf16Rounded;
use furiosa_opt_kernels::ops::linear::{Affine, Linear};
use furiosa_opt_kernels::tensor::Parameter;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_kernels::tensor::scalar::F32;
use furiosa_opt_std::prelude::{AxisName, HostBuffer, HostTensor, M, MaterializableScalar, bf16};

use super::{Children, Load, Loader, Reader};
use crate::Error;
use crate::checkpoint::transfer::{Source, depth, layer};
use decode::lay_out;

pub(crate) mod decode;
mod models;
mod modules;
mod ops;
pub(crate) mod quantization;

/// Reads a leaf's scalars `D` as a host tensor in layout `E`.
pub(super) type HostReader<D, E> = Reader<HostTensor<D, E>>;

/// Reads a leaf's scalars whose order is already the target tensor's.
pub(super) type RawReader<D> = Reader<Vec<D>>;

/// A reader of `values`, a constant of the leaf's type or config rather than checkpoint weights.
pub(super) fn ready_vec<D: MaterializableScalar + Copy + Send + Sync + 'static, E: M + 'static>(
    values: Vec<D>,
) -> HostReader<D, E> {
    host_vec(ready_raw(values))
}

/// A reader of `values` whose order is already the target tensor's.
pub(super) fn ready_raw<D: Copy + Send + Sync + 'static>(values: Vec<D>) -> RawReader<D> {
    Arc::new(move || Ok(values.clone()))
}

/// `value` as a BF16 high part and the BF16 rest.
pub(super) fn split(value: f32) -> (bf16, bf16) {
    let high = bf16::from_f32(value);
    (high, bf16::from_f32(value - high.to_f32()))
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

/// What a parser reads of one layer of a leaf of `Element` cells on each chip of `Chip`.
pub(super) trait Values<D: MaterializableScalar, Chip: M, Element: M> {
    /// The bytes of the layer as the leaf holds them, every chip's in turn.
    fn image(self) -> Reader<HostBuffer>;
}

impl<D: MaterializableScalar, Chip: M, Element: M> Values<D, Chip, Element> for RawReader<D> {
    fn image(self) -> Reader<HostBuffer> {
        mapped(self, |values: Vec<D>| D::to_buf(&values).into())
    }
}

impl<D: MaterializableScalar, Chip: M, Element: M, E: M + 'static> Values<D, Chip, Element>
    for HostReader<D, E>
{
    fn image(self) -> Reader<HostBuffer> {
        let layout = Chip::to_value().pair(layer::<Element>());
        mapped(self, move |host| lay_out(host, &layout))
    }
}

/// Runs a single-layer checkpoint parser for a leaf of any memory, or a tree that wraps one.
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

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, V: Values<D, C, S>> Target<V>
    for Source<D, C, S>
{
    fn load_with(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            l.leaf_source(|l| {
                let layers = l.layers(depth::<S>(), parse)?;
                Ok(Source::new(
                    layers.into_iter().map(|layer| layer.map(V::image)),
                ))
            })
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let image = build(l)?.image();
            Ok(Source::new(vec![Some(image); depth::<S>().unwrap_or(1)]))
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

impl<S: M, Chips: M, T: Target<RawReader<bf16>>> Target<RawReader<bf16>>
    for Parameter<S, Chips, T>
{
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
    for Parameter<S, Chips, T>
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

impl<C: M + 'static, S: M + 'static, E: M + 'static, X: Memory> Target<RawReader<f32>>
    for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: Target<RawReader<f32>>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<RawReader<f32>, Error>,
    ) -> Result<Self, Error> {
        load_raw::<f32, X::Tensor<f32, C, E>>(loader, |l| {
            let reader = parse(l)?;
            Ok(Arc::new(move || {
                Ok(reader()?.into_iter().map(quantization::round_f32).collect())
            }))
        })
        .map(Self::new)
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<RawReader<f32>, Error>,
    ) -> Result<Self, Error> {
        load_raw_const::<f32, X::Tensor<f32, C, E>>(loader, |l| {
            let reader = build(l)?;
            Ok(Arc::new(move || {
                Ok(reader()?.into_iter().map(quantization::round_f32).collect())
            }))
        })
        .map(Self::new)
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, L: M + 'static, X: Memory>
    Target<HostReader<f32, L>> for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: Target<HostReader<f32, L>>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        mut parse: impl FnMut(&mut Loader<'_>) -> Result<HostReader<f32, L>, Error>,
    ) -> Result<Self, Error> {
        load_host::<f32, L, X::Tensor<f32, C, E>>(loader, |l| {
            let reader = parse(l)?;
            Ok(Arc::new(move || Ok(quantization::round_host(reader()?))))
        })
        .map(Self::new)
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<HostReader<f32, L>, Error>,
    ) -> Result<Self, Error> {
        load_host_const::<f32, L, X::Tensor<f32, C, E>>(loader, |l| {
            let reader = build(l)?;
            Ok(Arc::new(move || Ok(quantization::round_host(reader()?))))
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

impl<const BITS: usize> Load for F32<BITS> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<D1, C1, S1, V1, D2, C2, S2, V2> Target<(V1, V2)> for (Source<D1, C1, S1>, Source<D2, C2, S2>)
where
    D1: MaterializableScalar,
    C1: M + 'static,
    S1: M + 'static,
    V1: Values<D1, C1, S1>,
    D2: MaterializableScalar,
    C2: M + 'static,
    S2: M + 'static,
    V2: Values<D2, C2, S2>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<(V1, V2), Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let layers = l.layers(depth::<S1>(), parse)?.into_iter();
            let (first, second): (Vec<_>, Vec<_>) = layers
                .map(|layer| layer.map(|(a, b)| (a.image(), b.image())).unzip())
                .unzip();
            Ok((Source::new(first), Source::new(second)))
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<(V1, V2), Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let (first, second) = build(l)?;
            let layers = depth::<S1>().unwrap_or(1);
            Ok((
                Source::new(vec![Some(first.image()); layers]),
                Source::new(vec![Some(second.image()); layers]),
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

impl<S: M, Chips: M, V, W, B> Target<V> for (Parameter<S, Chips, W>, B)
where
    (W, B): Target<V>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        let (weight, bias) = <(W, B)>::load_with(loader, parse)?;
        Ok((Parameter::new(weight), bias))
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<Self, Error> {
        let (weight, bias) = <(W, B)>::load_const(loader, build)?;
        Ok((Parameter::new(weight), bias))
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

impl<D1, C1, S1, V1, D2, C2, S2, V2, D3, C3, S3, V3> Target<(V1, V2, V3)>
    for (Source<D1, C1, S1>, Source<D2, C2, S2>, Source<D3, C3, S3>)
where
    D1: MaterializableScalar,
    C1: M + 'static,
    S1: M + 'static,
    V1: Values<D1, C1, S1>,
    D2: MaterializableScalar,
    C2: M + 'static,
    S2: M + 'static,
    V2: Values<D2, C2, S2>,
    D3: MaterializableScalar,
    C3: M + 'static,
    S3: M + 'static,
    V3: Values<D3, C3, S3>,
{
    fn load_with(
        loader: &mut Loader<'_>,
        parse: impl FnMut(&mut Loader<'_>) -> Result<(V1, V2, V3), Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let layers = l.layers(depth::<S1>(), parse)?;
            let (mut first, mut second, mut third) = (Vec::new(), Vec::new(), Vec::new());
            for layer in layers {
                let (a, b, c) = match layer {
                    Some((a, b, c)) => (Some(a.image()), Some(b.image()), Some(c.image())),
                    None => (None, None, None),
                };
                first.push(a);
                second.push(b);
                third.push(c);
            }
            Ok((Source::new(first), Source::new(second), Source::new(third)))
        })
    }

    fn load_const(
        loader: &mut Loader<'_>,
        build: impl FnOnce(&mut Loader<'_>) -> Result<(V1, V2, V3), Error>,
    ) -> Result<Self, Error> {
        loader.strict(|l| {
            let (first, second, third) = build(l)?;
            let layers = depth::<S1>().unwrap_or(1);
            Ok((
                Source::new(vec![Some(first.image()); layers]),
                Source::new(vec![Some(second.image()); layers]),
                Source::new(vec![Some(third.image()); layers]),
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
