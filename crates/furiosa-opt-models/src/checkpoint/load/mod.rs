//! [`Load`] implementations for kernel trees.
//!
//! - A tree whose children load themselves is listed in a `load_tree!`, or is [`Loader::rename`] of
//!   its derived `build` when the checkpoint names some of them otherwise.
//! - A leaf the checkpoint stores in another form is [`Loader::leaf`] of a parser of one layer.
//!   [`Target`] says how the leaf, or a tree that wraps it, takes what the parser reads.

use std::marker::PhantomData;

use furiosa_opt_kernels::models::diffusion::minimax_h3::video::parameters::Bf16Rounded;
use furiosa_opt_kernels::ops::linear::{Affine, Linear};
use furiosa_opt_kernels::tensor::Parameter;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_kernels::tensor::scalar::F32;
use furiosa_opt_std::prelude::{AxisName, HostBuffer, HostTensor, M, MaterializableScalar, bf16};

use super::{Load, Loader, Reader};
use crate::Error;
use crate::checkpoint::transfer::{Source, depth, layer};
use decode::lay_out;

/// Implements [`Load`] for trees that are [`Loader::tree`] of their derived `build`, each followed
/// by the generics its `impl` declares.
macro_rules! load_tree {
    ($($tree:ty $([$($generics:tt)*])?),* $(,)?) => {$(
        impl<$($($generics)*)?> $crate::checkpoint::Load for $tree {
            fn load(loader: &mut $crate::checkpoint::Loader<'_>) -> Result<Self, $crate::Error> {
                loader.tree(Self::build)
            }
        }
    )*};
}

pub(crate) mod decode;
mod models;
mod modules;
mod ops;
pub(crate) mod quantization;

load_tree! {
    F32<BITS> [const BITS: usize],
}

/// Reads a leaf's scalars `D` as a host tensor in layout `E`.
pub(super) type HostReader<D, E> = Reader<HostTensor<D, E>>;

/// Reads a leaf's scalars whose order is already the target tensor's.
pub(super) type RawReader<D> = Reader<Vec<D>>;

impl<D: MaterializableScalar> RawReader<D> {
    fn host<E: M + 'static>(self) -> HostReader<D, E> {
        self.map(HostTensor::from_vec)
    }

    fn replicated<C: M, E: M + 'static>(self) -> HostReader<D, E> {
        self.map(|values| HostTensor::from_vec(values.repeat(C::SIZE)))
    }

    /// The bytes of a layer whose order these values are already in.
    fn bytes(self) -> Reader<HostBuffer> {
        self.map(|values| D::to_buf(&values).into())
    }
}

impl<D: MaterializableScalar, E: M + 'static> HostReader<D, E> {
    /// The bytes of one layer of a leaf of `Element` cells on each chip of `Chip`, in turn.
    fn image<Chip: M, Element: M>(self) -> Reader<HostBuffer> {
        let layout = Chip::to_value().pair(layer::<Element>());
        self.map(move |host| lay_out(host, &layout))
    }
}

/// Where the values of a leaf come from.
#[derive(Clone, Copy)]
enum Origin {
    /// The tensor at the leaf's name, which tied leaves share.
    Stored,
    /// A parse that several leaves take a part of each.
    Part,
    /// No tensor: every layer holds one derived value, and an update holds none.
    Constant,
}

/// The parse of one layer of a leaf, for a [`Target`] to run for each layer it holds.
pub(super) struct Layers<'a, V> {
    parse: Box<dyn FnMut(&mut Loader<'_>) -> Result<V, Error> + 'a>,
    origin: Origin,
}

impl<'a, V: 'static> Layers<'a, V> {
    /// These layers with `change` applied to what each parse returns.
    fn map<U>(self, change: impl Fn(V) -> U + 'a) -> Layers<'a, U> {
        let Self { mut parse, origin } = self;
        Layers {
            parse: Box::new(move |l: &mut Loader<'_>| parse(l).map(&change)),
            origin,
        }
    }

    /// These layers for several leaves, each of which parses again: a parse reads headers alone.
    fn shared(self) -> Self {
        let origin = match self.origin {
            Origin::Stored | Origin::Part => Origin::Part,
            Origin::Constant => Origin::Constant,
        };
        Self { origin, ..self }
    }
}

impl Layers<'_, Reader<HostBuffer>> {
    fn source<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        self,
        loader: &mut Loader<'_>,
    ) -> Result<Source<D, C, S>, Error> {
        let Self { mut parse, origin } = self;
        let depth = depth::<S>();
        match origin {
            Origin::Stored => loader.leaf_source(|l| Ok(Source::new(l.layers(depth, parse)?))),
            Origin::Part => Ok(Source::new(loader.layers(depth, parse)?)),
            Origin::Constant => {
                let image = parse(loader)?;
                Ok(Source::new(vec![Some(image); depth.unwrap_or(1)]))
            }
        }
    }
}

/// A leaf of any memory, or a tree that wraps leaves, that takes layers parsed as `V`.
pub(super) trait Target<V: 'static>: Sized {
    fn fill(loader: &mut Loader<'_>, layers: Layers<'_, V>) -> Result<Self, Error>;
}

impl Loader<'_> {
    /// The leaf at the current name, each of whose layers `parse` reads.
    fn leaf<V: 'static, T: Target<V>>(
        &mut self,
        parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<T, Error> {
        let layers = Layers {
            parse: Box::new(parse),
            origin: Origin::Stored,
        };
        self.strict(|l| T::fill(l, layers))
    }

    /// A leaf the checkpoint does not store, which `build` derives; an update leaves it out.
    fn constant<V: 'static, T: Target<V>>(
        &mut self,
        build: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<T, Error> {
        let layers = Layers {
            parse: Box::new(build),
            origin: Origin::Constant,
        };
        self.strict(|l| T::fill(l, layers))
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Target<RawReader<D>>
    for Source<D, C, S>
{
    fn fill(loader: &mut Loader<'_>, layers: Layers<'_, RawReader<D>>) -> Result<Self, Error> {
        layers.map(|values| values.bytes()).source(loader)
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M + 'static>
    Target<HostReader<D, E>> for Source<D, C, S>
{
    fn fill(loader: &mut Loader<'_>, layers: Layers<'_, HostReader<D, E>>) -> Result<Self, Error> {
        layers.map(|host| host.image::<C, S>()).source(loader)
    }
}

impl<V: 'static, T: Target<V>> Target<V> for Option<T> {
    fn fill(loader: &mut Loader<'_>, layers: Layers<'_, V>) -> Result<Self, Error> {
        match layers.origin {
            Origin::Constant => Ok(None),
            Origin::Stored | Origin::Part => loader.optional(|l| T::fill(l, layers)),
        }
    }
}

impl<V: 'static, W: 'static, A: Target<V>, B: Target<W>> Target<(V, W)> for (A, B) {
    fn fill(loader: &mut Loader<'_>, layers: Layers<'_, (V, W)>) -> Result<Self, Error> {
        let Layers { mut parse, origin } = layers.shared();
        let first = Layers {
            parse: Box::new(|l: &mut Loader<'_>| Ok(parse(l)?.0)),
            origin,
        };
        let first = A::fill(loader, first)?;
        let second = Layers {
            parse: Box::new(|l: &mut Loader<'_>| Ok(parse(l)?.1)),
            origin,
        };
        Ok((first, B::fill(loader, second)?))
    }
}

impl<U: 'static, V: 'static, W: 'static, A: Target<U>, B: Target<V>, C: Target<W>> Target<(U, V, W)>
    for (A, B, C)
{
    fn fill(loader: &mut Loader<'_>, layers: Layers<'_, (U, V, W)>) -> Result<Self, Error> {
        let nested = layers.map(|(first, second, third)| ((first, second), third));
        let ((first, second), third) = <((A, B), C)>::fill(loader, nested)?;
        Ok((first, second, third))
    }
}

impl<S: M, Chips: M, T: Target<RawReader<bf16>>> Target<RawReader<bf16>>
    for Parameter<S, Chips, T>
{
    fn fill(loader: &mut Loader<'_>, layers: Layers<'_, RawReader<bf16>>) -> Result<Self, Error> {
        T::fill(loader, layers).map(Self::new)
    }
}

impl<S: M, Chips: M, E: M + 'static, T: Target<HostReader<bf16, E>>> Target<HostReader<bf16, E>>
    for Parameter<S, Chips, T>
{
    fn fill(
        loader: &mut Loader<'_>,
        layers: Layers<'_, HostReader<bf16, E>>,
    ) -> Result<Self, Error> {
        T::fill(loader, layers).map(Self::new)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, V: 'static, T: Target<V>> Target<V>
    for Linear<In, Out, Chips, T>
{
    fn fill(loader: &mut Loader<'_>, layers: Layers<'_, V>) -> Result<Self, Error> {
        T::fill(loader, layers).map(|weight| Self {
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
    fn fill(loader: &mut Loader<'_>, layers: Layers<'_, RawReader<f32>>) -> Result<Self, Error> {
        let rounded = layers.map(|values| {
            values.map(|values| values.into_iter().map(quantization::round_f32).collect())
        });
        <X::Tensor<f32, C, E> as Target<RawReader<f32>>>::fill(loader, rounded).map(Self::new)
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, L: M + 'static, X: Memory>
    Target<HostReader<f32, L>> for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: Target<HostReader<f32, L>>,
{
    fn fill(
        loader: &mut Loader<'_>,
        layers: Layers<'_, HostReader<f32, L>>,
    ) -> Result<Self, Error> {
        let rounded = layers.map(|host| host.map(quantization::round_host::<L>));
        <X::Tensor<f32, C, E> as Target<HostReader<f32, L>>>::fill(loader, rounded).map(Self::new)
    }
}

impl<const BITS: usize, E: M + 'static> Target<HostReader<f32, E>> for F32<BITS> {
    fn fill(_: &mut Loader<'_>, _: Layers<'_, HostReader<f32, E>>) -> Result<Self, Error> {
        Ok(Self)
    }
}
