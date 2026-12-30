//! [`Load`] implementations for kernel trees.
//!
//! - A tree whose children load themselves is [`AutoLoad`]. One marked `#[transfer(manual)]` is
//!   implemented here, as [`Loader::rename`] of its derived `build` when only names differ.
//! - A leaf the checkpoint stores in another form is [`Loader::leaf`] of a parser of one layer.
//!   [`Target`] says how the leaf, or a tree that wraps it, takes what the parser reads.

use std::marker::PhantomData;

use furiosa_opt_kernels::functional::F32;
use furiosa_opt_kernels::functional::linear::{Affine, Linear};
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::parameters::Bf16Rounded;
use furiosa_opt_kernels::tensor::Parameter;
use furiosa_opt_kernels::tensor::memory::{AutoLoad, Memory};
use furiosa_opt_std::prelude::{AxisName, HostBuffer, HostTensor, M, MaterializableScalar, bf16};

use super::{Load, Loader, Reader};
use crate::Error;
use crate::checkpoint::transfer::{Source, depth, layer};
use decode::lay_out;

pub(crate) mod decode;
mod models;
mod modules;
mod ops;
pub(crate) mod quantization;

impl<T: for<'a> AutoLoad<Loader<'a>>> Load for T {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(T::build)
    }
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

/// What the parse of a leaf returned for each of its layers, `None` for one an update lacks.
pub(super) struct Layers<V> {
    parsed: Vec<Option<V>>,
    /// The tie of the leaf, if fields tied to it share its weight.
    tie: Option<u64>,
}

impl<V> Layers<V> {
    /// These layers with `change` applied to what each parse returned.
    fn map<U>(self, change: impl Fn(V) -> U) -> Layers<U> {
        let parsed = self.parsed.into_iter();
        Layers {
            parsed: parsed.map(|layer| layer.map(&change)).collect(),
            tie: self.tie,
        }
    }
}

/// A leaf of any memory, or a tree that wraps leaves, that takes layers parsed as `V`.
pub(super) trait Target<V>: Sized {
    /// The layers each leaf holds, if it is a stack's.
    fn depth() -> Option<usize>;

    fn fill(layers: Layers<V>) -> Self;
}

impl Loader<'_> {
    /// The leaf at the current name, each of whose layers `parse` reads.
    fn leaf<V, T: Target<V>>(
        &mut self,
        parse: impl FnMut(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<T, Error> {
        self.strict(|l| {
            l.compare()?;
            let parsed = l.layers(T::depth(), parse)?;
            let tie = l.tie();
            Ok(T::fill(Layers { parsed, tie }))
        })
    }

    /// A leaf the checkpoint does not store, which `build` derives; an update leaves it out.
    fn constant<V: Clone, T: Target<V>>(
        &mut self,
        build: impl FnOnce(&mut Loader<'_>) -> Result<V, Error>,
    ) -> Result<T, Error> {
        self.strict(|l| {
            let value = match l.is_optional() {
                true => None,
                false => Some(build(l)?),
            };
            let parsed = vec![value; T::depth().unwrap_or(1)];
            Ok(T::fill(Layers { parsed, tie: None }))
        })
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Target<Reader<HostBuffer>>
    for Source<D, C, S>
{
    fn depth() -> Option<usize> {
        depth::<S>()
    }

    fn fill(layers: Layers<Reader<HostBuffer>>) -> Self {
        Self::new(layers.parsed).tied(layers.tie)
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Target<RawReader<D>>
    for Source<D, C, S>
{
    fn depth() -> Option<usize> {
        depth::<S>()
    }

    fn fill(layers: Layers<RawReader<D>>) -> Self {
        Self::fill(layers.map(|values| values.bytes()))
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M + 'static>
    Target<HostReader<D, E>> for Source<D, C, S>
{
    fn depth() -> Option<usize> {
        depth::<S>()
    }

    fn fill(layers: Layers<HostReader<D, E>>) -> Self {
        Self::fill(layers.map(|host| host.image::<C, S>()))
    }
}

impl<V, T: Target<V>> Target<V> for Option<T> {
    fn depth() -> Option<usize> {
        T::depth()
    }

    fn fill(layers: Layers<V>) -> Self {
        let held = layers.parsed.iter().any(Option::is_some);
        held.then(|| T::fill(layers))
    }
}

/// Leaves that each take a part of one parse, so none of them is tied by its name.
impl<V, W, A: Target<V>, B: Target<W>> Target<(V, W)> for (A, B) {
    fn depth() -> Option<usize> {
        A::depth()
    }

    fn fill(layers: Layers<(V, W)>) -> Self {
        let parts = layers.parsed.into_iter().map(Option::unzip);
        let (first, second) = parts.unzip();
        let first = Layers {
            parsed: first,
            tie: None,
        };
        let second = Layers {
            parsed: second,
            tie: None,
        };
        (A::fill(first), B::fill(second))
    }
}

impl<U, V, W, A: Target<U>, B: Target<V>, C: Target<W>> Target<(U, V, W)> for (A, B, C) {
    fn depth() -> Option<usize> {
        A::depth()
    }

    fn fill(layers: Layers<(U, V, W)>) -> Self {
        let nested = layers.map(|(first, second, third)| ((first, second), third));
        let ((first, second), third) = <((A, B), C)>::fill(nested);
        (first, second, third)
    }
}

impl<S: M, Chips: M, T: Target<RawReader<bf16>>> Target<RawReader<bf16>>
    for Parameter<S, Chips, T>
{
    fn depth() -> Option<usize> {
        T::depth()
    }

    fn fill(layers: Layers<RawReader<bf16>>) -> Self {
        Self::new(T::fill(layers))
    }
}

impl<S: M, Chips: M, E: M + 'static, T: Target<HostReader<bf16, E>>> Target<HostReader<bf16, E>>
    for Parameter<S, Chips, T>
{
    fn depth() -> Option<usize> {
        T::depth()
    }

    fn fill(layers: Layers<HostReader<bf16, E>>) -> Self {
        Self::new(T::fill(layers))
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, V, T: Target<V>> Target<V>
    for Linear<In, Out, Chips, T>
{
    fn depth() -> Option<usize> {
        T::depth()
    }

    fn fill(layers: Layers<V>) -> Self {
        Self {
            affine: Affine::new(T::fill(layers), ()),
            shape: PhantomData,
        }
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, X: Memory> Target<RawReader<f32>>
    for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: Target<RawReader<f32>>,
{
    fn depth() -> Option<usize> {
        <X::Tensor<f32, C, E> as Target<RawReader<f32>>>::depth()
    }

    fn fill(layers: Layers<RawReader<f32>>) -> Self {
        let rounded = layers.map(|values| {
            values.map(|values| values.into_iter().map(quantization::round_f32).collect())
        });
        Self::new(<X::Tensor<f32, C, E> as Target<RawReader<f32>>>::fill(
            rounded,
        ))
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, L: M + 'static, X: Memory>
    Target<HostReader<f32, L>> for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: Target<HostReader<f32, L>>,
{
    fn depth() -> Option<usize> {
        <X::Tensor<f32, C, E> as Target<HostReader<f32, L>>>::depth()
    }

    fn fill(layers: Layers<HostReader<f32, L>>) -> Self {
        let rounded = layers.map(|host| host.map(quantization::round_host::<L>));
        Self::new(<X::Tensor<f32, C, E> as Target<HostReader<f32, L>>>::fill(
            rounded,
        ))
    }
}

impl<const BITS: usize, E: M + 'static> Target<HostReader<f32, E>> for F32<BITS> {
    fn depth() -> Option<usize> {
        None
    }

    fn fill(_: Layers<HostReader<f32, E>>) -> Self {
        Self
    }
}

#[cfg(test)]
mod test {
    use super::Source;
    use furiosa_opt_std::prelude::*;

    /// What a leaf of one layer reads from its checkpoint, every chip's values in turn.
    pub(super) fn values<D: MaterializableScalar, C: M + 'static, E: M + 'static>(
        leaf: &Source<D, C, E>,
    ) -> Vec<D> {
        let [Some(read)] = leaf.layers() else {
            panic!("a full load of one layer reads one image");
        };
        let host: HostTensor<D, m![{ C }, { E }]> = read.read().unwrap().try_into().unwrap();
        host.into_vec()
    }
}
