use std::collections::VecDeque;
use std::sync::Arc;

use furiosa_opt_std::prelude::*;

use crate::load::{Checkpoint, Children, Context, Load, LoadError};
use crate::tensor::memory::residency::{Leaves, Path, Residency, Visit};
use crate::tensor::memory::{Memory, Source};

/// A layer collection owning one backing per parameter kind.
#[derive(DeviceSend)]
pub struct Stacked<L: View<N>, const N: usize> {
    pub storage: L::Storage,
}

/// Construct a layer's parameter views without issuing device work; a trait, as every node of a
/// layer type rebuilds its part of a layer from the layer-major storage in its own shape.
///
/// - A layer of owned leaves is its own view; a layer of borrowed leaves borrows the storage and
///   owns its views, so a call's borrowed tree builds each layer without a temporary to point at.
/// - [`View::stack`] is the inverse of [`View::view`]: the layers a stacking load placed in one
///   backing per leaf, as that storage.
pub trait View<const N: usize>: Sized {
    type Storage;
    /// What [`View::view`] builds: `Self`, or `Self` with owned leaves when its leaves borrow.
    type Layer;
    /// Whether [`View::view`] aliases storage in place rather than copying layer bytes out.
    const IN_PLACE: bool = false;
    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer;
    /// The storage whose layers `layers` are, as a stacking load produced them.
    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError>;
    /// Collects existing contiguous HBM backings in deterministic storage traversal order.
    fn collect_backings(_storage: &Self::Storage, _backings: &mut VecDeque<HbmBuffer>) {}
}

impl<L: View<N>, const N: usize> Stacked<L, N> {
    pub fn layer(&self, layer: usize) -> L::Layer {
        L::view(&self.storage, layer)
    }
}

/// The `N` layers under segments "0".."N-1", each read as one layer is, every leaf filling its
/// layer of one backing; the layers' views then stack into the storage.
impl<'a, L: View<N> + Load<&'a Checkpoint>, const N: usize> Load<&'a Checkpoint> for Stacked<L, N> {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        const { assert!(N > 0, "a stack holds a layer") };
        context.checkpoint(from, |cx| {
            cx.layers(
                |cx| L::load(cx, from),
                |layers, cx| {
                    Ok(Self {
                        storage: L::stack(layers, cx)?,
                    })
                },
            )
        })
    }
}

/// A borrowed stack borrows each backing, as the leaves of its storage borrow theirs.
impl<'a, L: View<N>, B: View<N>, const N: usize> Load<&'a Stacked<B, N>> for Stacked<L, N>
where
    L::Storage: Load<&'a B::Storage>,
{
    fn load(context: &mut Context<'_>, from: &'a Stacked<B, N>) -> Result<Self, LoadError> {
        L::Storage::load(context, &from.storage).map(|storage| Self { storage })
    }
}

/// Persistent replacement on a stacked layer collection: untouched HBM leaves alias their existing
/// contiguous backing zero-copy, while modified leaves repack into a fresh contiguous backing.
impl<'a, 's, L, const N: usize> Load<(&'a Stacked<L, N>, &'s Checkpoint)> for Stacked<L, N>
where
    L: View<N, Layer = L> + for<'l> Load<(&'l L, &'s Checkpoint)>,
    L::Storage: Load<&'a L::Storage>,
{
    fn load(
        context: &mut Context<'_>,
        (old, from): (&'a Stacked<L, N>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        const { assert!(N > 0, "a stack holds a layer") };
        context.checkpoint(from, |cx| {
            if !cx.has_under(from) {
                return L::Storage::load(cx, &old.storage).map(|storage| Self { storage });
            }
            let mut children = Children::default();
            let built = (0..N)
                .map(|layer| {
                    let prior = L::view(&old.storage, layer);
                    let replaced = cx.field("", &layer.to_string(), |cx| {
                        <L as Load<(&L, &'s Checkpoint)>>::load(cx, (&prior, from))
                    });
                    children.ask(replaced)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let layers: [L; N] = children
                .node(built.into_iter().collect::<Option<Vec<L>>>())?
                .try_into()
                .ok()
                .expect("one layer per index");
            let mut backings = VecDeque::new();
            L::collect_backings(&old.storage, &mut backings);
            let storage = cx.replace_stack(backings, |cx| L::stack(layers, cx))?;
            Ok(Self { storage })
        })
    }
}

/// In-place update on a stacked layer collection: HBM layer views write directly into their
/// existing backing slices, while host stacks repack updated layers into storage.
impl<'t, 's, L, const N: usize> Load<(&'t mut Stacked<L, N>, &'s Checkpoint)>
    for &'t mut Stacked<L, N>
where
    L: View<N, Layer = L>,
    for<'u> &'u mut L: Load<(&'u mut L, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut Stacked<L, N>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        const { assert!(N > 0, "a stack holds a layer") };
        context.checkpoint(from, |cx| {
            if !cx.has_under(from) {
                return Ok(());
            }
            let layers = (0..N)
                .map(|layer| {
                    let mut view = L::view(&into.storage, layer);
                    cx.field("", &layer.to_string(), |cx| {
                        <&mut L as Load<(&mut L, &'s Checkpoint)>>::load(cx, (&mut view, from))
                            .map(|_| ())
                    })?;
                    Ok(view)
                })
                .collect::<Result<Vec<_>, LoadError>>()?;
            if !L::IN_PLACE {
                let layers: [L; N] = layers.try_into().ok().expect("one layer per index");
                into.storage = L::stack(layers, cx)?;
            }
            Ok(())
        })?;
        Ok(into)
    }
}

/// In-place copy of stacked storage.
impl<'t, L: View<N>, const N: usize> Load<(&'t mut Stacked<L, N>, Stacked<L, N>)>
    for &'t mut Stacked<L, N>
where
    for<'u> &'u mut L::Storage: Load<(&'u mut L::Storage, L::Storage)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut Stacked<L, N>, Stacked<L, N>),
    ) -> Result<Self, LoadError> {
        <&mut L::Storage as Load<(&mut L::Storage, L::Storage)>>::load(
            context,
            (&mut into.storage, from.storage),
        )?;
        Ok(into)
    }
}

/// Each layer is a view of the stacked parameters, built when it runs.
impl<X, Env, S, L: View<N, Layer: crate::Module<X, Env, S>>, const N: usize>
    super::Collection<X, Env, S> for Stacked<L, N>
{
    type Output = <L::Layer as crate::Module<X, Env, S>>::Output;

    const COUNT: usize = N;

    fn apply(
        &self,
        device: &mut Device,
        env: Env,
        state: S,
        hidden: X,
        index: usize,
    ) -> Self::Output {
        crate::Module::forward(&self.layer(index), device, env, state, hidden)
    }
}

/// How a collection holds its `N` layers `L`: the collection type of the kind; a trait, as a kind
/// marker names its collection type (`Array` an array, `Stack` a [`Stacked`]).
pub trait Kind<L, const N: usize> {
    type Of;
}

/// Each layer holds its own parameters: `[L; N]`.
pub struct Array;

/// The layers are views of layer-major parameters: [`Stacked`].
pub struct Stack;

impl<L, const N: usize> Kind<L, N> for Array {
    type Of = [L; N];
}

impl<L: View<N>, const N: usize> Kind<L, N> for Stack {
    type Of = Stacked<L, N>;
}

/// `N` layers `L` in the collection their kind `K` holds them in. It names the layer and the depth
/// itself, so a model alias generic over its layers' parts keeps the kind a parameter.
#[derive(DeviceSend)]
pub struct Collected<K: Kind<L, N>, L, const N: usize>(pub K::Of);

/// Array collections retain independent layer owners in every memory backend. Stacked HBM
/// backings have a different ownership contract and are not projected through this impl.
impl<L: Residency, const N: usize> Residency for Collected<Array, L, N> {
    type In<X: Memory> = Collected<Array, L::In<X>, N>;

    fn map<'t, From: Memory, To: Memory, P: Leaves<'t, From, To>>(
        tree: &'t Self::In<From>,
        leaves: &mut P,
        path: Path<'_>,
    ) -> Result<Self::In<To>, P::Error> {
        <[L; N] as Residency>::map(&tree.0, leaves, path).map(Collected::<Array, L::In<To>, N>)
    }

    fn visit<X: Memory, V: Visit<X>>(
        tree: &Self::In<X>,
        visitor: &mut V,
        path: Path<'_>,
    ) -> Result<(), V::Error> {
        <[L; N] as Residency>::visit(&tree.0, visitor, path)
    }
}

impl<K: Kind<L, N, Of: Clone>, L, const N: usize> Clone for Collected<K, L, N> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

/// The layers load as their kind's collection does, adding no segment.
impl<'a, K: Kind<L, N, Of: Load<&'a Checkpoint>>, L, const N: usize> Load<&'a Checkpoint>
    for Collected<K, L, N>
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        K::Of::load(context, from).map(Self)
    }
}

/// A borrowed collection borrows as its kind's collection does.
impl<'a, K: Kind<L, N> + Kind<B, N>, L, B, const N: usize> Load<&'a Collected<K, B, N>>
    for Collected<K, L, N>
where
    <K as Kind<L, N>>::Of: Load<&'a <K as Kind<B, N>>::Of>,
{
    fn load(context: &mut Context<'_>, from: &'a Collected<K, B, N>) -> Result<Self, LoadError> {
        <K as Kind<L, N>>::Of::load(context, &from.0).map(Self)
    }
}

/// Persistent replacement delegates to the kind's collection without adding a segment.
impl<'a, 's, K: Kind<L, N>, L, const N: usize> Load<(&'a Collected<K, L, N>, &'s Checkpoint)>
    for Collected<K, L, N>
where
    K::Of: Load<(&'a K::Of, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (old, from): (&'a Collected<K, L, N>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        K::Of::load(context, (&old.0, from)).map(Self)
    }
}

/// In-place update delegates to the kind's collection without adding a segment.
impl<'t, 's, K: Kind<L, N>, L, const N: usize> Load<(&'t mut Collected<K, L, N>, &'s Checkpoint)>
    for &'t mut Collected<K, L, N>
where
    for<'u> &'u mut K::Of: Load<(&'u mut K::Of, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut Collected<K, L, N>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        <&mut K::Of as Load<(&mut K::Of, &'s Checkpoint)>>::load(context, (&mut into.0, from))?;
        Ok(into)
    }
}

/// In-place copy delegates to the kind's collection.
impl<'t, K: Kind<L, N>, L, const N: usize> Load<(&'t mut Collected<K, L, N>, Collected<K, L, N>)>
    for &'t mut Collected<K, L, N>
where
    for<'u> &'u mut K::Of: Load<(&'u mut K::Of, K::Of)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut Collected<K, L, N>, Collected<K, L, N>),
    ) -> Result<Self, LoadError> {
        <&mut K::Of as Load<(&mut K::Of, K::Of)>>::load(context, (&mut into.0, from.0))?;
        Ok(into)
    }
}

/// The layers apply as their kind's collection applies them.
impl<X, Env, S, K, L, const N: usize> super::Collection<X, Env, S> for Collected<K, L, N>
where
    K: Kind<L, N, Of: super::Collection<X, Env, S>>,
{
    type Output = <K::Of as super::Collection<X, Env, S>>::Output;

    const COUNT: usize = <K::Of as super::Collection<X, Env, S>>::COUNT;

    fn apply(
        &self,
        device: &mut Device,
        env: Env,
        state: S,
        hidden: X,
        index: usize,
    ) -> Self::Output {
        self.0.apply(device, env, state, hidden, index)
    }
}

/// Outermost axis of a layer-major parameter tensor.
#[derive(Debug, Clone)]
pub struct Depth<const N: usize>;

impl<const N: usize> AxisName for Depth<N> {
    const NAME: Ident = Ident::new("Layers");
    const SIZE: usize = N;
}

pub type Tensor<D, C, S, const N: usize> = HbmTensor<D, C, m![{ Symbol<Depth<N>> }, { S }]>;

impl<D: MaterializableScalar, C: M, S: M, const N: usize> View<N> for HbmTensor<D, C, S> {
    type Storage = Tensor<D, C, S, N>;
    type Layer = Self;
    const IN_PLACE: bool = true;

    fn view(storage: &Self::Storage, layer: usize) -> Self {
        // SAFETY: parameters are read-only; the selected outer-axis tile retains one layer's order.
        unsafe {
            storage
                .view()
                .tile::<m![{ Symbol<Depth<N>> }], 1,
                    m![{ Symbol<Depth<N>> } = 1 # ({ Symbol<Depth<N>> }), { S }]>(layer)
                .alias::<C, S>()
        }
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        Ok(
            Tensor::try_from(context.stack_layers::<D, C, S, N>(layers)?)
                .expect("a stacking load places every layer of a leaf in one backing"),
        )
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        // SAFETY: parameters are read-only; the alias retains a handle to the full stacked backing.
        let aliased = unsafe { storage.view().alias::<C, m![{ Symbol<Depth<N>> }, { S }]>() };
        backings.push_back(aliased.into_buffer());
    }
}

/// A borrowed leaf borrows its backing and owns each layer's view of it.
impl<'a, D: MaterializableScalar, C: M, S: M, const N: usize> View<N> for &'a HbmTensor<D, C, S> {
    type Storage = &'a Tensor<D, C, S, N>;
    type Layer = HbmTensor<D, C, S>;
    const IN_PLACE: bool = true;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        <HbmTensor<D, C, S> as View<N>>::view(storage, layer)
    }

    fn stack(_: [Self; N], _: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        unreachable!("a borrowed leaf borrows a loaded tree; no checkpoint load stacks it")
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        <HbmTensor<D, C, S> as View<N>>::collect_backings(storage, backings);
    }
}

/// Host storage holding every chip's `N` layers contiguously, matching [`Tensor`]'s HBM layout.
pub type HostStacked<D, C, S, const N: usize> =
    Arc<HostTensor<D, m![{ C }, { m![{ Symbol<Depth<N>> }, { S }] }]>>;

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> View<N>
    for Arc<HostTensor<D, m![{ C }, { S }]>>
{
    type Storage = HostStacked<D, C, S, N>;
    type Layer = Self;

    fn view(storage: &Self::Storage, layer: usize) -> Self {
        assert!(
            layer < N,
            "layer index {layer} out of bounds for stack of {N}"
        );
        let bytes = D::size_in_bytes_from_length(S::SIZE);
        let source = (**storage).clone().into_buffer();
        let mut slice = HostBuffer::zero(C::SIZE * bytes);
        for chip in 0..C::SIZE {
            let src = (chip * N + layer) * bytes;
            let dst = chip * bytes;
            slice[dst..dst + bytes].copy_from_slice(&source[src..src + bytes]);
        }
        Arc::new(HostTensor::try_from(slice).expect("layer host buffer matches layer layout"))
    }

    fn stack(layers: [Self; N], _: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        let bytes = D::size_in_bytes_from_length(S::SIZE);
        let mut stacked = HostBuffer::zero(C::SIZE * N * bytes);
        for (layer, tensor) in layers.into_iter().enumerate() {
            let source = Arc::unwrap_or_clone(tensor).into_buffer();
            for chip in 0..C::SIZE {
                let src = chip * bytes;
                let dst = (chip * N + layer) * bytes;
                stacked[dst..dst + bytes].copy_from_slice(&source[src..src + bytes]);
            }
        }
        Ok(Arc::new(
            HostTensor::try_from(stacked).expect("stacked host buffer matches stacked layout"),
        ))
    }
}

/// A borrowed host leaf borrows its stacked backing and views each layer from it.
impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> View<N>
    for &'a Arc<HostTensor<D, m![{ C }, { S }]>>
{
    type Storage = &'a HostStacked<D, C, S, N>;
    type Layer = Arc<HostTensor<D, m![{ C }, { S }]>>;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        <Arc<HostTensor<D, m![{ C }, { S }]>> as View<N>>::view(storage, layer)
    }

    fn stack(_: [Self; N], _: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        unreachable!("a borrowed leaf borrows a loaded tree; no checkpoint load stacks it")
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> View<N>
    for Source<D, C, S>
{
    type Storage = [Source<D, C, S>; N];
    type Layer = Self;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        storage[layer].clone()
    }

    fn stack(layers: [Self; N], _: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        Ok(layers)
    }
}

impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> View<N>
    for &'a Source<D, C, S>
{
    type Storage = &'a [Source<D, C, S>; N];
    type Layer = Source<D, C, S>;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        storage[layer].clone()
    }

    fn stack(_: [Self; N], _: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        unreachable!("a borrowed leaf borrows a loaded tree; no checkpoint load stacks it")
    }
}

impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>
    Load<&'a [Source<D, C, S>; N]> for HostStacked<D, C, S, N>
{
    fn load(context: &mut Context<'_>, from: &'a [Source<D, C, S>; N]) -> Result<Self, LoadError> {
        let layers = from
            .iter()
            .map(|source| source.read().map(Arc::new))
            .collect::<Result<Vec<_>, _>>()?;
        let layers: [Arc<HostTensor<D, m![{ C }, { S }]>>; N] =
            layers.try_into().ok().expect("one host tensor per layer");
        <Arc<HostTensor<D, m![{ C }, { S }]>> as View<N>>::stack(layers, context)
    }
}

impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>
    Load<&'a [Source<D, C, S>; N]> for Tensor<D, C, S, N>
{
    fn load(context: &mut Context<'_>, from: &'a [Source<D, C, S>; N]) -> Result<Self, LoadError> {
        let mut iter = from.iter();
        context.layers(
            |cx| {
                let layer = iter.next().expect("one source per layer");
                HbmTensor::<D, C, S>::load(cx, layer)
            },
            <HbmTensor<D, C, S> as View<N>>::stack,
        )
    }
}

mod view;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::Named;
    use crate::modules::generic::{Collection, Layers};
    use crate::modules::language::Backbone;
    use crate::ops::attention::geometry::Hidden;
    use crate::ops::linear::Linear;
    use crate::ops::normalization::tests::random;
    use crate::ops::normalization::{RmsNorm, RowMajor, Spread};
    use crate::ops::swiglu::{GateUp, Intermediate, Mlp};
    use crate::tensor::form::Weight;
    use crate::tensor::memory::{Hbm, Host, Memory};
    use crate::tensor::{
        axis::Sixteen,
        parallel::{Chip, Shard},
    };
    use crate::tests::DEVICE;
    use crate::{Module, Rolled};
    use furiosa_opt_std::runtime::launch;
    use safetensors::Dtype;
    use std::marker::PhantomData;

    type Features = Hidden<1024>;
    type Plane = Spread<Features, Sixteen>;
    type Launch = HbmTensor<bf16, Chip, RowMajor<Features, Sixteen>>;

    /// A layer: a norm, its gain viewed from the stacked gains in a stack.
    #[derive(DeviceSend)]
    struct Layer(RmsNorm<Features>);

    impl<const N: usize> View<N> for Layer {
        type Storage = <RmsNorm<Features> as View<N>>::Storage;
        type Layer = Self;
        const IN_PLACE: bool = <RmsNorm<Features> as View<N>>::IN_PLACE;

        fn view(storage: &Self::Storage, layer: usize) -> Self {
            Self(<RmsNorm<Features> as View<N>>::view(storage, layer))
        }

        fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
            <RmsNorm<Features> as View<N>>::stack(layers.map(|Layer(norm)| norm), context)
        }

        fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
            <RmsNorm<Features> as View<N>>::collect_backings(storage, backings);
        }
    }

    impl<Env: Copy> Module<Plane, Env, &mut ()> for Layer {
        type Output = Plane;

        fn forward(&self, device: &mut Device, env: Env, state: &mut (), rows: Plane) -> Plane {
            self.0.forward(device, env, state, &rows)
        }
    }

    // # Loading a stack

    axes![F = 32];
    type I = Intermediate<32>;

    /// A leaf on host holding the bytes it read; a stack's storage holds its layers' bytes in
    /// layer order.
    #[derive(Debug, PartialEq)]
    struct Leaf<D, C, S>(Vec<u8>, PhantomData<fn() -> (D, C, S)>);

    impl<D, C, S> Clone for Leaf<D, C, S> {
        fn clone(&self) -> Self {
            Leaf(self.0.clone(), PhantomData)
        }
    }

    /// The memory whose leaves are [`Leaf`]s.
    struct Bytes;

    impl Memory for Bytes {
        type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Leaf<D, C, S>;
    }

    impl<'a, D: 'static, C: 'static, S: 'static> Load<&'a Checkpoint> for Leaf<D, C, S> {
        fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
            let read = |cx: &mut Context<'_>| {
                let name = cx.name();
                cx.read(&name);
                let view = from.get(&name).ok_or(LoadError::Missing(vec![name]))?;
                Ok(Leaf(view.data().to_vec(), PhantomData))
            };
            context.checkpoint(from, |cx| {
                cx.leaf(from, read, |_, leaf| Ok((leaf.clone(), leaf)))
            })
        }
    }

    impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, L: M + 'static>
        Load<HostTensor<D, m![{ C }, { L }]>> for Leaf<D, C, S>
    {
        fn load(
            _: &mut Context<'_>,
            host: HostTensor<D, m![{ C }, { L }]>,
        ) -> Result<Self, LoadError> {
            Ok(Leaf(D::to_buf(&host.into_vec()), PhantomData))
        }
    }

    impl<'f, D: MaterializableScalar, C: M + 'static, S: M + 'static, L: M + 'static>
        Load<&'f (dyn Fn() -> Result<HostTensor<D, m![{ C }, { L }]>, LoadError> + 'f)>
        for Leaf<D, C, S>
    {
        fn load(
            context: &mut Context<'_>,
            build: &'f (dyn Fn() -> Result<HostTensor<D, m![{ C }, { L }]>, LoadError> + 'f),
        ) -> Result<Self, LoadError> {
            Self::load(context, build()?)
        }
    }

    impl<'a, D, C, S> Load<&'a Leaf<D, C, S>> for &'a Leaf<D, C, S> {
        fn load(_: &mut Context<'_>, from: &'a Leaf<D, C, S>) -> Result<Self, LoadError> {
            Ok(from)
        }
    }

    impl<D, C, S, const N: usize> View<N> for Leaf<D, C, S> {
        type Storage = Self;
        type Layer = Self;

        fn view(storage: &Self, layer: usize) -> Self {
            let bytes = storage.0.len() / N;
            Leaf(storage.0[layer * bytes..][..bytes].to_vec(), PhantomData)
        }

        fn stack(layers: [Self; N], _: &mut Context<'_>) -> Result<Self, LoadError> {
            Ok(Leaf(
                layers.into_iter().flat_map(|layer| layer.0).collect(),
                PhantomData,
            ))
        }
    }

    impl<'a, D, C, S, const N: usize> View<N> for &'a Leaf<D, C, S> {
        type Storage = &'a Leaf<D, C, S>;
        type Layer = Leaf<D, C, S>;

        fn view(storage: &Self::Storage, layer: usize) -> Leaf<D, C, S> {
            <Leaf<D, C, S> as View<N>>::view(storage, layer)
        }

        fn stack(_: [Self; N], _: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
            unreachable!("a borrowed leaf is not loaded from a checkpoint")
        }
    }

    type Matrix<X, O, In> = <X as Memory>::Tensor<bf16, m![1], m![O, In]>;

    /// A layer: a norm's gain and a gated MLP, named as a checkpoint's decoder layer.
    type LayerOf<X> = (
        Named<"input_layernorm", <X as Memory>::Tensor<bf16, m![1], m![F]>>,
        Named<
            "mlp",
            Mlp<
                F,
                I,
                Linear<F, GateUp<I>, m![1], Matrix<X, GateUp<I>, F>>,
                Linear<I, F, m![1], Matrix<X, F, I>>,
            >,
        >,
    );

    type Model<X> = Backbone<
        Named<"embed_tokens", <X as Memory>::Tensor<bf16, m![1], m![F]>>,
        Layers<Collected<Stack, LayerOf<X>, 2>, Rolled>,
    >;

    /// BF16 bytes of `count` elements valued `value` plus a run of 0 to 6.
    fn values(count: usize, value: f32) -> Vec<u8> {
        (0..count)
            .flat_map(|index| half::bf16::from_f32(value + (index % 7) as f32).to_le_bytes())
            .collect()
    }

    /// The tensors of a two-layer model, layer `l`'s values starting at `10 * (l + 1)`.
    fn tensors() -> Vec<(String, Vec<usize>, Vec<u8>)> {
        let layer = |l: usize| {
            let at = 10.0 * (l + 1) as f32;
            let (f, i) = (F::SIZE, I::SIZE);
            [
                ("input_layernorm", vec![f], values(f, at)),
                ("mlp.gate_proj.weight", vec![i, f], values(i * f, at + 1.0)),
                ("mlp.up_proj.weight", vec![i, f], values(i * f, at + 2.0)),
                ("mlp.down_proj.weight", vec![f, i], values(f * i, at + 3.0)),
            ]
            .map(|(name, shape, data)| (format!("layers.{l}.{name}"), shape, data))
        };
        let embedding = (
            "embed_tokens".to_string(),
            vec![F::SIZE],
            values(F::SIZE, 0.0),
        );
        [vec![embedding], layer(0).to_vec(), layer(1).to_vec()].concat()
    }

    fn checkpoint(tensors: &[(String, Vec<usize>, Vec<u8>)]) -> Checkpoint {
        let mut checkpoint = Checkpoint::default();
        for (name, shape, data) in tensors {
            checkpoint
                .insert(name, Dtype::BF16, shape, data.clone())
                .unwrap();
        }
        checkpoint
    }

    /// The norm and the packed gate/up of `layer`.
    fn parts(layer: &<LayerOf<Bytes> as View<2>>::Layer) -> (Vec<u8>, Vec<u8>) {
        let (norm, mlp) = layer;
        (norm.0.0.clone(), mlp.0.parts().0.affine.weight.0.clone())
    }

    /// Each layer view contains the checkpoint values stored under that layer's index.
    #[test]
    fn loads_indexed_layers() {
        let tensors = tensors();
        let model = Model::<Bytes>::load(&mut Context::new(None), &checkpoint(&tensors)).unwrap();
        let stack = &model.body.layers.0;
        let stored = |name: &str| tensors.iter().find(|(n, ..)| n == name).unwrap().2.clone();
        for l in 0..2 {
            let (norm, gate_up) = parts(&stack.layer(l));
            assert_eq!(norm, stored(&format!("layers.{l}.input_layernorm")));
            let gate = stored(&format!("layers.{l}.mlp.gate_proj.weight"));
            let up = stored(&format!("layers.{l}.mlp.up_proj.weight"));
            assert_eq!(gate_up, [gate, up].concat(), "layer {l}");
        }
        assert_ne!(parts(&stack.layer(0)), parts(&stack.layer(1)));
    }

    /// A stack fails with every absent name of every layer, and with a name past its last layer.
    #[test]
    fn stack_reads_strictly() {
        let mut tensors = tensors();
        tensors.retain(|(name, ..)| {
            !["layers.0.mlp.up_proj.weight", "layers.1.input_layernorm"].contains(&name.as_str())
        });
        match Model::<Bytes>::load(&mut Context::new(None), &checkpoint(&tensors)).err() {
            Some(LoadError::Missing(names)) => assert_eq!(
                names,
                ["layers.0.mlp.up_proj.weight", "layers.1.input_layernorm"]
            ),
            other => panic!("{other:?} is not `Missing`"),
        }
        let mut tensors = self::tensors();
        let extra = (
            "layers.2.input_layernorm".into(),
            vec![F::SIZE],
            values(F::SIZE, 0.0),
        );
        tensors.push(extra);
        match Model::<Bytes>::load(&mut Context::new(None), &checkpoint(&tensors)).err() {
            Some(LoadError::Unexpected(names)) => {
                assert_eq!(names, ["layers.2.input_layernorm"])
            }
            other => panic!("{other:?} is not `Unexpected`"),
        }
    }

    /// Borrowed layer views expose the same values as owned layer views.
    #[test]
    fn borrows_layer_values() {
        let model = Model::<Bytes>::load(&mut Context::new(None), &checkpoint(&tensors())).unwrap();
        let borrowed: Model<&Bytes> = Load::load(&mut Context::new(None), &model).unwrap();
        let (owned, stack) = (&model.body.layers.0, &borrowed.body.layers.0);
        for l in 0..2 {
            assert_eq!(parts(&stack.layer(l)), parts(&owned.layer(l)));
        }
    }

    /// The bytes of each HBM leaf of `layer`: its norm, packed gate/up and down weights.
    async fn read(layer: <LayerOf<Hbm> as View<2>>::Layer, device: &mut Device) -> [Vec<u8>; 3] {
        let (norm, mlp) = layer;
        let (gate_up, down) = mlp.0.into_parts();
        let norm = norm.0.to_host::<m![F]>(&mut device.pdma).await.unwrap();
        let gate_up = gate_up
            .tensor()
            .to_host::<m![{ Symbol<GateUp<I>> }, F]>(&mut device.pdma);
        let gate_up = gate_up.await.unwrap();
        let down = down
            .tensor()
            .to_host::<m![F, I]>(&mut device.pdma)
            .await
            .unwrap();
        [norm.into_vec(), gate_up.into_vec(), down.into_vec()].map(|v| bf16::to_buf(&v))
    }

    /// Owned and borrowed HBM layer views both preserve the checkpoint values.
    #[tokio::test(flavor = "current_thread")]
    async fn loads_layer_values() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let tensors = tensors();
        let model: Model<Hbm> = checkpoint(&tensors).load(&mut device).unwrap();
        let borrowed: Model<&Hbm> = Load::load(&mut Context::new(None), &model).unwrap();
        let stored = |name: &str| tensors.iter().find(|(n, ..)| n == name).unwrap().2.clone();
        for l in 0..2 {
            let at = |name: &str| stored(&format!("layers.{l}.{name}"));
            let gate_up = [at("mlp.gate_proj.weight"), at("mlp.up_proj.weight")].concat();
            let want = [at("input_layernorm"), gate_up, at("mlp.down_proj.weight")];
            assert_eq!(
                read(model.body.layers.0.layer(l), &mut device).await,
                want,
                "{l}"
            );
            let view = borrowed.body.layers.0.layer(l);
            assert_eq!(read(view, &mut device).await, want, "borrowed {l}");
        }
    }

    type ShardedLayer<X> = (
        Named<"split", <X as Memory>::Tensor<bf16, m![F / 16], m![F % 16]>>,
        Named<"copies", <X as Memory>::Tensor<bf16, m![{ Symbol<Shard<2>> }], m![F]>>,
    );

    /// A stacked host tree loads from a checkpoint without a device, views each layer across chips,
    /// and round-trips byte-for-byte through HBM.
    #[tokio::test(flavor = "current_thread")]
    async fn host_stack_loads_and_round_trips_through_hbm() {
        let model = Model::<Host>::load(&mut Context::new(None), &checkpoint(&tensors())).unwrap();
        let layer_bytes = |layer: <LayerOf<Host> as View<2>>::Layer| {
            let (norm, mlp) = layer;
            let (gate_up, _) = mlp.0.into_parts();
            (
                (*norm.0).clone().into_buffer().to_vec(),
                (*gate_up.affine.weight).clone().into_buffer().to_vec(),
            )
        };
        assert_ne!(
            layer_bytes(model.body.layers.0.layer(0)),
            layer_bytes(model.body.layers.0.layer(1)),
        );

        let entries = [
            ("0.split".to_string(), vec![F::SIZE], values(F::SIZE, 10.0)),
            ("0.copies".to_string(), vec![F::SIZE], values(F::SIZE, 20.0)),
            ("1.split".to_string(), vec![F::SIZE], values(F::SIZE, 30.0)),
            ("1.copies".to_string(), vec![F::SIZE], values(F::SIZE, 40.0)),
        ];
        let staged: Stacked<ShardedLayer<Host>, 2> =
            Stacked::load(&mut Context::new(None), &checkpoint(&entries)).unwrap();
        let borrowed: Stacked<ShardedLayer<&Host>, 2> =
            Load::load(&mut Context::new(None), &staged).unwrap();
        for l in 0..2 {
            let split_want = entries[2 * l].2.as_slice();
            let copy_want = [&entries[2 * l + 1].2[..], &entries[2 * l + 1].2[..]].concat();
            let (split, copies) = staged.layer(l);
            assert_eq!(&*(*split.0).clone().into_buffer(), split_want, "split {l}");
            assert_eq!(
                &*(*copies.0).clone().into_buffer(),
                copy_want.as_slice(),
                "copies {l}",
            );
            let (lent_split, lent_copies) = borrowed.layer(l);
            assert_eq!(&*(*lent_split.0).clone().into_buffer(), split_want);
            assert_eq!(
                &*(*lent_copies.0).clone().into_buffer(),
                copy_want.as_slice(),
            );
        }

        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 2, pes: 8 });
        let on_hbm: Stacked<ShardedLayer<Hbm>, 2> =
            Load::load(&mut Context::new(&mut device), &staged).unwrap();
        for l in 0..2 {
            let (hbm_split, hbm_copies) = on_hbm.layer(l);
            let got_split = hbm_split
                .0
                .to_host::<m![{ m![F / 16] }, { m![F % 16] }]>(&mut device.pdma)
                .await
                .unwrap()
                .into_buffer();
            let got_copies = hbm_copies
                .0
                .to_host::<m![{ m![{ Symbol<Shard<2>> }] }, { m![F] }]>(&mut device.pdma)
                .await
                .unwrap()
                .into_buffer();
            let (host_split, host_copies) = staged.layer(l);
            assert_eq!(
                &*got_split,
                &*(*host_split.0).clone().into_buffer(),
                "hbm split {l}",
            );
            assert_eq!(
                &*got_copies,
                &*(*host_copies.0).clone().into_buffer(),
                "hbm copies {l}",
            );
        }

        let round_trip: Stacked<ShardedLayer<Host>, 2> =
            Load::load(&mut Context::new(&mut device), &on_hbm).unwrap();
        assert_eq!(
            &*(*round_trip.storage.0).clone().into_buffer(),
            &*(*staged.storage.0).clone().into_buffer(),
        );
        assert_eq!(
            &*(*round_trip.storage.1).clone().into_buffer(),
            &*(*staged.storage.1).clone().into_buffer(),
        );
        for l in 0..2 {
            let (got_split, got_copies) = round_trip.layer(l);
            let (want_split, want_copies) = staged.layer(l);
            assert_eq!(
                &*(*got_split.0).clone().into_buffer(),
                &*(*want_split.0).clone().into_buffer(),
            );
            assert_eq!(
                &*(*got_copies.0).clone().into_buffer(),
                &*(*want_copies.0).clone().into_buffer(),
            );
        }
    }

    #[device(chip = 1)]
    fn rolled<C>(device: &mut Device, layers: &Layers<C, Rolled>, input: &Launch) -> Launch
    where
        C: DeviceSend + for<'s> Collection<Plane, (), &'s mut (), Output = Plane>,
    {
        let rows: Plane = input.to_dm(&mut device.tdma);
        let rows = layers.forward(&mut *device, (), &mut [(); 2], rows);
        rows.to_hbm(&mut device.tdma)
    }

    async fn tensor<S: M>(
        device: &mut Device,
        count: usize,
        seed: u64,
    ) -> HbmTensor<bf16, Chip, S> {
        let values = random(count, seed);
        HostTensor::<bf16, S>::from_vec(values)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    async fn array(device: &mut Device) -> [Layer; 2] {
        let first = tensor(device, Features::SIZE, 1).await;
        let second = tensor(device, Features::SIZE, 2).await;
        [first, second].map(|gain| Layer(RmsNorm::new(Weight::new(gain))))
    }

    async fn stack(device: &mut Device) -> Stacked<Layer, 2> {
        Stacked {
            storage: tensor(device, 2 * Features::SIZE, 3).await,
        }
    }

    async fn rows(output: Launch, device: &mut Device) -> Vec<u16> {
        let rows = output.to_host::<RowMajor<Features, Sixteen>>(&mut device.pdma);
        rows.await
            .unwrap()
            .into_vec()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    }

    /// A collection in its kind's newtype is launched and applied as the bare collection: a rolled
    /// loop over two layers computes the same rows from either.
    #[tokio::test(flavor = "current_thread")]
    async fn collected_layers_compute_what_bare_ones_do() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(rolled.topology());
        let input: Launch = tensor(&mut device, Sixteen::SIZE * Features::SIZE, 4).await;
        let layers = Layers {
            layers: array(&mut device).await,
            kind: Rolled,
        };
        let bare = launch(rolled, (&mut device, &layers, &input))
            .await
            .unwrap();
        let layers = Collected::<Array, _, 2>(array(&mut device).await);
        let layers = Layers {
            layers,
            kind: Rolled,
        };
        let collected = launch(rolled, (&mut device, &layers, &input))
            .await
            .unwrap();
        let want = rows(bare, &mut device).await;
        assert_eq!(want, rows(collected, &mut device).await, "rolled array");

        let layers = Layers {
            layers: stack(&mut device).await,
            kind: Rolled,
        };
        let bare = launch(rolled, (&mut device, &layers, &input))
            .await
            .unwrap();
        let layers = Collected::<Stack, _, 2>(stack(&mut device).await);
        let layers = Layers {
            layers,
            kind: Rolled,
        };
        let collected = launch(rolled, (&mut device, &layers, &input))
            .await
            .unwrap();
        let want = rows(bare, &mut device).await;
        assert_eq!(want, rows(collected, &mut device).await, "rolled stack");

        assert!(want.iter().any(|&bits| bits != 0));
    }
}

#[cfg(test)]
mod residency_tests {
    use super::{Array, Collected};
    use crate::Layers;
    use crate::load::{Checkpoint, Context, Load, LoadError, Named};
    use crate::modules::residual::Residual;
    use crate::ops::linear::Linear;
    use crate::ops::normalization::{EPSILON, RmsNorm};
    use crate::ops::pointwise::add::Add;
    use crate::tensor::form::Weight;
    use crate::tensor::form::grouped::{Grouped, Layout};
    use crate::tensor::memory::residency::{Leaves, Path, Residency, Visit};
    use crate::tensor::memory::{Hbm, Memory};
    use crate::tensor::parallel::Shard;
    use furiosa_opt_std::prelude::*;
    use safetensors::Dtype;
    use std::{convert::Infallible, marker::PhantomData, sync::Arc};

    #[derive(Load, Residency)]
    #[residency(children(A, B))]
    struct Pair<A, B>(A, B);

    axes![Width = 128, Wide = 512];
    type Chips = m![{ Symbol<Shard<4>> }];
    type Gain<X> = Weight<m![Width], Chips, <X as Memory>::Tensor<bf16, Chips, m![Width]>>;
    type Norm<X> = RmsNorm<Width, EPSILON, Chips, Gain<X>>;
    type Projection<I, O, X> =
        Linear<I, O, Chips, Grouped<I, O, Chips, <X as Memory>::Tensor<bf16, Chips, Layout<I, O>>>>;
    type Up<X> = Projection<Width, Wide, X>;
    type Down<X> = Projection<Wide, Width, X>;
    type Block<X> =
        Residual<Named<"norm", Norm<X>>, Pair<Named<"up", Up<X>>, Named<"down", Down<X>>>, Add>;
    type Network<X> = Pair<Named<"input", Norm<X>>, Layers<Collected<Array, Block<X>, 2>>>;

    #[derive(Load, Residency)]
    #[residency(memory(X))]
    struct Tree<X: Memory> {
        body: Network<X>,
        #[load(tied = "body.0.up")]
        tied: Up<X>,
    }

    /// Test storage retains the public loader's host result; it performs no layout conversion.
    struct Host;
    struct Leaf<D, C, S> {
        bytes: Arc<HostBuffer>,
        form: PhantomData<(D, C, S)>,
    }

    impl Memory for Host {
        type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Leaf<D, C, S>;
    }

    impl<D, C, S> Clone for Leaf<D, C, S> {
        fn clone(&self) -> Self {
            Self {
                bytes: self.bytes.clone(),
                form: PhantomData,
            }
        }
    }

    impl<D, C, S> Leaf<D, C, S> {
        fn split(_: &Context<'_>, leaf: Self) -> Result<(Self, Self), LoadError> {
            Ok((leaf.clone(), leaf))
        }
    }

    impl<'a, D: MaterializableScalar, C: M + 'static, S: M + 'static> Load<&'a Checkpoint>
        for Leaf<D, C, S>
    {
        fn load(cx: &mut Context<'_>, source: &'a Checkpoint) -> Result<Self, LoadError> {
            cx.checkpoint(source, |cx| {
                cx.leaf(
                    source,
                    |cx| {
                        let host = source.host::<D, S, m![{ C }, { S }]>(cx)?;
                        Ok(Self {
                            bytes: Arc::new(host.into_buffer()),
                            form: PhantomData,
                        })
                    },
                    Self::split,
                )
            })
        }
    }

    impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M> Load<HostTensor<D, E>>
        for Leaf<D, C, S>
    {
        fn load(cx: &mut Context<'_>, host: HostTensor<D, E>) -> Result<Self, LoadError> {
            cx.share(
                |_| {
                    Ok(Self {
                        bytes: Arc::new(host.into_buffer()),
                        form: PhantomData,
                    })
                },
                Self::split,
            )
        }
    }

    struct Share;
    impl<'t> Leaves<'t, Host, Host> for Share {
        type Error = Infallible;

        fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
            &mut self,
            leaf: &'t Leaf<D, C, S>,
            _: Path<'_>,
        ) -> Result<Leaf<D, C, S>, Infallible> {
            Ok(leaf.clone())
        }
    }

    struct Borrow;
    impl<'t> Leaves<'t, Host, &'t Host> for Borrow {
        type Error = Infallible;

        fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
            &mut self,
            leaf: &'t Leaf<D, C, S>,
            _: Path<'_>,
        ) -> Result<&'t Leaf<D, C, S>, Infallible> {
            Ok(leaf)
        }
    }

    struct Seen {
        path: String,
        leaf: usize,
        bytes: Arc<HostBuffer>,
    }

    #[derive(Default)]
    struct Observe(Vec<Seen>);

    impl Observe {
        fn record<D, C, S>(&mut self, leaf: &Leaf<D, C, S>, path: Path<'_>) {
            self.0.push(Seen {
                path: path.to_string(),
                leaf: std::ptr::from_ref(leaf).addr(),
                bytes: leaf.bytes.clone(),
            });
        }
    }

    impl Visit<Host> for Observe {
        type Error = Infallible;

        fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
            &mut self,
            leaf: &Leaf<D, C, S>,
            path: Path<'_>,
        ) -> Result<(), Infallible> {
            self.record(leaf, path);
            Ok(())
        }
    }

    impl<'a> Visit<&'a Host> for Observe {
        type Error = Infallible;

        fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
            &mut self,
            leaf: &&'a Leaf<D, C, S>,
            path: Path<'_>,
        ) -> Result<(), Infallible> {
            self.record(*leaf, path);
            Ok(())
        }
    }

    /// Loads real numerical modules, traverses and shares their array-backed tree, and lends
    /// that tree without an HBM allocation.
    #[test]
    fn actual_array_layers_load_map_and_borrow_with_strict_ties() {
        let mut source = Checkpoint::default();
        let norm = bf16::from_f32(1.25)
            .to_bits()
            .to_le_bytes()
            .repeat(Width::SIZE);
        source
            .insert(
                "body.input.weight",
                Dtype::BF16,
                &[Width::SIZE],
                norm.clone(),
            )
            .unwrap();
        for layer in 0..2 {
            source
                .insert(
                    &format!("body.{layer}.norm.weight"),
                    Dtype::BF16,
                    &[Width::SIZE],
                    norm.clone(),
                )
                .unwrap();
            for (name, shape) in [
                ("up", [Wide::SIZE, Width::SIZE]),
                ("down", [Width::SIZE, Wide::SIZE]),
            ] {
                let bytes = (0..shape.iter().product())
                    .flat_map(|i: usize| {
                        bf16::from_f32((i % 47) as f32 / 32.0 - 0.5)
                            .to_bits()
                            .to_le_bytes()
                    })
                    .collect();
                source
                    .insert(
                        &format!("body.{layer}.{name}.weight"),
                        Dtype::BF16,
                        &shape,
                        bytes,
                    )
                    .unwrap();
            }
        }
        let load = |source: &Checkpoint| Tree::<Host>::load(&mut Context::new(None), source);
        let tree = load(&source).unwrap();
        let mut before = Observe::default();
        Tree::<Hbm>::visit(&tree, &mut before, Path::ROOT).unwrap();
        assert_eq!(
            before
                .0
                .iter()
                .map(|seen| seen.path.as_str())
                .collect::<Vec<_>>(),
            [
                "body.0.input.weight.tensor",
                "body.1.layers.0.0.norm.weight.tensor",
                "body.1.layers.0.1.0.up.affine.weight",
                "body.1.layers.0.1.1.down.affine.weight",
                "body.1.layers.1.0.norm.weight.tensor",
                "body.1.layers.1.1.0.up.affine.weight",
                "body.1.layers.1.1.1.down.affine.weight",
                "tied.affine.weight",
            ]
        );
        assert!(Arc::ptr_eq(&before.0[2].bytes, &before.0[7].bytes));
        for (first, second) in before.0[1..4].iter().zip(&before.0[4..7]) {
            assert!(
                !Arc::ptr_eq(&first.bytes, &second.bytes),
                "layers own independent copies"
            );
            assert_eq!(&**first.bytes, &**second.bytes);
        }

        let shared: Tree<Host> = Tree::<Hbm>::map(&tree, &mut Share, Path::ROOT).unwrap();
        let mut owned = Observe::default();
        Tree::<Hbm>::visit(&shared, &mut owned, Path::ROOT).unwrap();
        for (first, second) in before.0.iter().zip(&owned.0) {
            assert_eq!(first.path, second.path);
            assert!(Arc::ptr_eq(&first.bytes, &second.bytes));
        }
        drop(tree);
        let borrowed: Tree<&Host> = Tree::<Hbm>::map(&shared, &mut Borrow, Path::ROOT).unwrap();
        let mut lent = Observe::default();
        Tree::<Hbm>::visit(&borrowed, &mut lent, Path::ROOT).unwrap();
        for (first, second) in owned.0.iter().zip(&lent.0) {
            assert_eq!(first.path, second.path);
            assert_eq!(
                first.leaf, second.leaf,
                "borrowed leaves point into the owning tree"
            );
            assert!(Arc::ptr_eq(&first.bytes, &second.bytes));
        }

        let mut invalid = source.read();
        invalid.remove("body.1.down.weight");
        assert!(
            matches!(load(&invalid).err(), Some(LoadError::Missing(names)) if names == ["body.1.down.weight"])
        );
        let mut invalid = source.read();
        invalid
            .insert("extra", Dtype::BF16, &[1], vec![0; 2])
            .unwrap();
        assert!(
            matches!(load(&invalid).err(), Some(LoadError::Unexpected(names)) if names == ["extra"])
        );

        let stored = source.get("body.0.up.weight").unwrap().data().to_vec();
        source
            .insert(
                "tied.weight",
                Dtype::BF16,
                &[Wide::SIZE, Width::SIZE],
                stored.clone(),
            )
            .unwrap();
        let matching = load(&source).expect("a matching stored copy is a valid tie");
        let mut seen = Observe::default();
        Tree::<Hbm>::visit(&matching, &mut seen, Path::ROOT).unwrap();
        assert!(Arc::ptr_eq(&seen.0[2].bytes, &seen.0[7].bytes));
        source.remove("tied.weight");
        let mut conflicting = stored;
        conflicting[0] ^= 1;
        source
            .insert(
                "tied.weight",
                Dtype::BF16,
                &[Wide::SIZE, Width::SIZE],
                conflicting,
            )
            .unwrap();
        assert!(
            matches!(load(&source).err(), Some(LoadError::InvalidData { name, reason })
            if name == "tied.weight" && reason == "tied copy differs from body.0.up.weight")
        );
    }
}
