use super::View;
use crate::load::{Context, LoadError, Named};
use crate::modules::{attention, residual::Residual, transformer::PreNorm};
use crate::ops::attention::Attention;
use crate::ops::attention::full::{self, head::Replicated};
use crate::ops::index::{gather::Gather, scatter::Scatter};
use crate::ops::linear::{Affine, Linear};
use crate::ops::normalization::RmsNorm;
use crate::ops::pointwise::add::Add;
use crate::ops::rotary::{self, SplitHalf, group::Table};
use crate::ops::swiglu::{Down, Mlp};
use crate::tensor::form::fp8;
use crate::tensor::form::{BlockScaled, Weight};
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use std::collections::VecDeque;
use std::marker::PhantomData;

impl<A: View<N>, B: View<N>, const N: usize> View<N> for (A, B) {
    type Storage = (A::Storage, B::Storage);
    type Layer = (A::Layer, B::Layer);
    const IN_PLACE: bool = A::IN_PLACE && B::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        (A::view(&storage.0, layer), B::view(&storage.1, layer))
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        let (a, b) = unzip(layers);
        Ok((A::stack(a, context)?, B::stack(b, context)?))
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        A::collect_backings(&storage.0, backings);
        B::collect_backings(&storage.1, backings);
    }
}

impl<
    In: AxisName,
    Out: AxisName,
    E: Scalar,
    S: Scalar,
    B: M,
    C: View<N>,
    Chips: M,
    W: View<N>,
    T: View<N>,
    const N: usize,
> View<N> for BlockScaled<In, Out, E, S, B, C, Chips, W, T>
{
    type Storage = <(W, (T, C)) as View<N>>::Storage;
    type Layer = BlockScaled<In, Out, E, S, B, C::Layer, Chips, W::Layer, T::Layer>;
    const IN_PLACE: bool = <(W, (T, C)) as View<N>>::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        let (weight, (scale, contract)) = <(W, (T, C)) as View<N>>::view(storage, layer);
        BlockScaled::new(weight, scale, contract)
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        <(W, (T, C)) as View<N>>::stack(
            layers.map(|layer| (layer.weight, (layer.weight_scale, layer.contract))),
            context,
        )
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        <(W, (T, C)) as View<N>>::collect_backings(storage, backings);
    }
}

impl<In, Out, W: View<N>, S: View<N>, Format, const N: usize> View<N>
    for fp8::Rows<In, Out, W, S, Format>
{
    type Storage = (W::Storage, S::Storage);
    type Layer = fp8::Rows<In, Out, W::Layer, S::Layer, Format>;
    const IN_PLACE: bool = W::IN_PLACE && S::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        fp8::Rows::new(W::view(&storage.0, layer), S::view(&storage.1, layer))
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        let (w, s) = unzip(layers.map(|layer| (layer.0, layer.1)));
        Ok((W::stack(w, context)?, S::stack(s, context)?))
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        W::collect_backings(&storage.0, backings);
        S::collect_backings(&storage.1, backings);
    }
}

impl<const N: usize> View<N> for fp8::Cancelled {
    type Storage = ();
    type Layer = Self;
    const IN_PLACE: bool = true;

    fn view(_: &(), _: usize) -> Self {
        Self
    }

    fn stack(_: [Self; N], _: &mut Context<'_>) -> Result<(), LoadError> {
        Ok(())
    }
}

/// A part with no parameters, such as a key projection's absent head scales.
impl<const N: usize> View<N> for () {
    type Storage = ();
    type Layer = ();
    const IN_PLACE: bool = true;

    fn view(_: &(), _: usize) -> Self {}

    fn stack(_: [Self; N], _: &mut Context<'_>) -> Result<(), LoadError> {
        Ok(())
    }
}

impl<const NAME: &'static str, A: View<N>, const N: usize> View<N> for Named<NAME, A> {
    type Storage = A::Storage;
    type Layer = Named<NAME, A::Layer>;
    const IN_PLACE: bool = A::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        Named(A::view(storage, layer))
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        A::stack(layers.map(|Named(a)| a), context)
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        A::collect_backings(storage, backings);
    }
}

impl<Attention: View<N>, FeedForward: View<N>, Norm: View<N>, Add: View<N>, const N: usize> View<N>
    for PreNorm<Attention, FeedForward, Norm, Add>
{
    type Storage = (
        (Norm::Storage, Attention::Storage, Add::Storage),
        (Norm::Storage, FeedForward::Storage, Add::Storage),
    );
    type Layer = PreNorm<Attention::Layer, FeedForward::Layer, Norm::Layer, Add::Layer>;
    const IN_PLACE: bool =
        Attention::IN_PLACE && FeedForward::IN_PLACE && Norm::IN_PLACE && Add::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        let ((input_layernorm, self_attn, attention_add), (post_attention_layernorm, mlp, mlp_add)) =
            storage;
        PreNorm {
            input_layernorm: Norm::view(input_layernorm, layer),
            self_attn: Attention::view(self_attn, layer),
            attention_add: Add::view(attention_add, layer),
            post_attention_layernorm: Norm::view(post_attention_layernorm, layer),
            mlp: FeedForward::view(mlp, layer),
            mlp_add: Add::view(mlp_add, layer),
        }
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        let (attention, feedforward) = unzip(layers.map(|layer| {
            (
                (layer.input_layernorm, layer.self_attn, layer.attention_add),
                (layer.post_attention_layernorm, layer.mlp, layer.mlp_add),
            )
        }));
        let (in_norm, self_attn, attn_add) = unzip3(attention);
        let (post_norm, mlp, mlp_add) = unzip3(feedforward);
        Ok((
            (
                Norm::stack(in_norm, context)?,
                Attention::stack(self_attn, context)?,
                Add::stack(attn_add, context)?,
            ),
            (
                Norm::stack(post_norm, context)?,
                FeedForward::stack(mlp, context)?,
                Add::stack(mlp_add, context)?,
            ),
        ))
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        let ((input_layernorm, self_attn, attention_add), (post_attention_layernorm, mlp, mlp_add)) =
            storage;
        Norm::collect_backings(input_layernorm, backings);
        Attention::collect_backings(self_attn, backings);
        Add::collect_backings(attention_add, backings);
        Norm::collect_backings(post_attention_layernorm, backings);
        FeedForward::collect_backings(mlp, backings);
        Add::collect_backings(mlp_add, backings);
    }
}

impl<Norm: View<N>, Branch: View<N>, Add: View<N>, const N: usize> View<N>
    for Residual<Norm, Branch, Add>
{
    type Storage = (Norm::Storage, Branch::Storage, Add::Storage);
    type Layer = Residual<Norm::Layer, Branch::Layer, Add::Layer>;
    const IN_PLACE: bool = Norm::IN_PLACE && Branch::IN_PLACE && Add::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        Residual(
            Norm::view(&storage.0, layer),
            Branch::view(&storage.1, layer),
            Add::view(&storage.2, layer),
        )
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        let (a, b, c) = unzip3(layers.map(|Residual(a, b, c)| (a, b, c)));
        Ok((
            Norm::stack(a, context)?,
            Branch::stack(b, context)?,
            Add::stack(c, context)?,
        ))
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        Norm::collect_backings(&storage.0, backings);
        Branch::collect_backings(&storage.1, backings);
        Add::collect_backings(&storage.2, backings);
    }
}

impl<Projection: View<N>, QueryNorm: View<N>, KeyNorm: View<N>, const N: usize> View<N>
    for attention::NormalizedQkv<Projection, QueryNorm, KeyNorm>
{
    type Storage = (Projection::Storage, QueryNorm::Storage, KeyNorm::Storage);
    type Layer = attention::NormalizedQkv<Projection::Layer, QueryNorm::Layer, KeyNorm::Layer>;
    const IN_PLACE: bool = Projection::IN_PLACE && QueryNorm::IN_PLACE && KeyNorm::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        attention::NormalizedQkv {
            projection: Projection::view(&storage.0, layer),
            query_norm: QueryNorm::view(&storage.1, layer),
            key_norm: KeyNorm::view(&storage.2, layer),
        }
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        let (p, q, k) = unzip3(layers.map(|layer| {
            let attention::NormalizedQkv {
                projection,
                query_norm,
                key_norm,
            } = layer;
            (projection, query_norm, key_norm)
        }));
        Ok((
            Projection::stack(p, context)?,
            QueryNorm::stack(q, context)?,
            KeyNorm::stack(k, context)?,
        ))
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        Projection::collect_backings(&storage.0, backings);
        QueryNorm::collect_backings(&storage.1, backings);
        KeyNorm::collect_backings(&storage.2, backings);
    }
}

impl<Projection: View<N>, Position: View<N>, const N: usize> View<N>
    for attention::Positioned<Projection, Position>
{
    type Storage = (Projection::Storage, Position::Storage);
    type Layer = attention::Positioned<Projection::Layer, Position::Layer>;
    const IN_PLACE: bool = Projection::IN_PLACE && Position::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        attention::Positioned {
            projection: Projection::view(&storage.0, layer),
            positions: Position::view(&storage.1, layer),
        }
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        let (p, r) = unzip(layers.map(|layer| (layer.projection, layer.positions)));
        Ok((Projection::stack(p, context)?, Position::stack(r, context)?))
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        Projection::collect_backings(&storage.0, backings);
        Position::collect_backings(&storage.1, backings);
    }
}

impl<Write: View<N>, Read: View<N>, const N: usize> View<N> for attention::KeyValue<Write, Read> {
    type Storage = (Write::Storage, Read::Storage);
    type Layer = attention::KeyValue<Write::Layer, Read::Layer>;
    const IN_PLACE: bool = Write::IN_PLACE && Read::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        attention::KeyValue {
            write: Write::view(&storage.0, layer),
            read: Read::view(&storage.1, layer),
        }
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        let (w, r) = unzip(layers.map(|layer| (layer.write, layer.read)));
        Ok((Write::stack(w, context)?, Read::stack(r, context)?))
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        Write::collect_backings(&storage.0, backings);
        Read::collect_backings(&storage.1, backings);
    }
}

impl<Q: View<N>, C: View<N>, A: View<N>, O: View<N>, const N: usize> View<N>
    for attention::Attention<Q, C, A, O>
{
    type Storage = (Q::Storage, C::Storage, A::Storage, O::Storage);
    type Layer = attention::Attention<Q::Layer, C::Layer, A::Layer, O::Layer>;
    const IN_PLACE: bool = Q::IN_PLACE && C::IN_PLACE && A::IN_PLACE && O::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        attention::Attention {
            qkv: Q::view(&storage.0, layer),
            cache: C::view(&storage.1, layer),
            attend: A::view(&storage.2, layer),
            output: O::view(&storage.3, layer),
        }
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        let (q, c, a, o) =
            unzip4(layers.map(|layer| (layer.qkv, layer.cache, layer.attend, layer.output)));
        Ok((
            Q::stack(q, context)?,
            C::stack(c, context)?,
            A::stack(a, context)?,
            O::stack(o, context)?,
        ))
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        Q::collect_backings(&storage.0, backings);
        C::collect_backings(&storage.1, backings);
        A::collect_backings(&storage.2, backings);
        O::collect_backings(&storage.3, backings);
    }
}

impl<Matrix: View<N>, const N: usize> View<N> for Affine<Matrix, ()> {
    type Storage = Matrix::Storage;
    type Layer = Affine<Matrix::Layer, ()>;
    const IN_PLACE: bool = Matrix::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        Affine::new(Matrix::view(storage, layer), ())
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        Matrix::stack(layers.map(|layer| layer.weight), context)
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        Matrix::collect_backings(storage, backings);
    }
}

impl<Q: View<N>, K: View<N>, V: View<N>, const N: usize> View<N>
    for attention::Projection<Q, K, V>
{
    type Storage = (Q::Storage, K::Storage, V::Storage);
    type Layer = attention::Projection<Q::Layer, K::Layer, V::Layer>;
    const IN_PLACE: bool = Q::IN_PLACE && K::IN_PLACE && V::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        attention::Projection {
            query: Q::view(&storage.0, layer),
            key: K::view(&storage.1, layer),
            value: V::view(&storage.2, layer),
        }
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        let (q, k, v) = unzip3(layers.map(|layer| (layer.query, layer.key, layer.value)));
        Ok((
            Q::stack(q, context)?,
            K::stack(k, context)?,
            V::stack(v, context)?,
        ))
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        Q::collect_backings(&storage.0, backings);
        K::collect_backings(&storage.1, backings);
        V::collect_backings(&storage.2, backings);
    }
}

impl<W: M, C: M, T: View<N>, const N: usize> View<N> for Weight<W, C, T> {
    type Storage = T::Storage;
    type Layer = Weight<W, C, T::Layer>;
    const IN_PLACE: bool = T::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        Weight::new(T::view(storage, layer))
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        T::stack(layers.map(Weight::into_tensor), context)
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        T::collect_backings(storage, backings);
    }
}

impl<Width: AxisName, Chips: M, const E: usize, Parameter: View<N>, const N: usize> View<N>
    for RmsNorm<Width, E, Chips, Parameter>
{
    type Storage = Parameter::Storage;
    type Layer = RmsNorm<Width, E, Chips, Parameter::Layer>;
    const IN_PLACE: bool = Parameter::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        RmsNorm::new(Parameter::view(storage, layer))
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        Parameter::stack(layers.map(RmsNorm::into_weight), context)
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        Parameter::collect_backings(storage, backings);
    }
}

impl<H: AxisName, T: View<N>, const E: usize, const N: usize> View<N>
    for full::HeadNorm<H, Chip, Weight<Replicated<H>, Chip, T>, F32<E>>
{
    type Storage = T::Storage;
    type Layer = full::HeadNorm<H, Chip, Weight<Replicated<H>, Chip, T::Layer>, F32<E>>;
    const IN_PLACE: bool = T::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        full::HeadNorm {
            weight: Weight::<Replicated<H>, Chip, T>::view(storage, layer),
            epsilon: F32,
            head: PhantomData,
        }
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        Weight::<Replicated<H>, Chip, T>::stack(layers.map(|norm| norm.weight), context)
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        T::collect_backings(storage, backings);
    }
}

impl<H: AxisName, I: AxisName, F: View<N>, D: View<N>, const N: usize> View<N> for Mlp<H, I, F, D>
where
    Down<I>: AxisName,
{
    type Storage = (F::Storage, D::Storage);
    type Layer = Mlp<H, I, F::Layer, D::Layer>;
    const IN_PLACE: bool = F::IN_PLACE && D::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        Mlp::new(F::view(&storage.0, layer), D::view(&storage.1, layer))
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        let (f, d) = unzip(layers.map(Mlp::into_parts));
        Ok((F::stack(f, context)?, D::stack(d, context)?))
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        F::collect_backings(&storage.0, backings);
        D::collect_backings(&storage.1, backings);
    }
}

impl<In: AxisName, Out: AxisName, C: M, T: View<N>, const N: usize> View<N>
    for Linear<In, Out, C, T>
{
    type Storage = T::Storage;
    type Layer = Linear<In, Out, C, T::Layer>;
    const IN_PLACE: bool = T::IN_PLACE;

    fn view(storage: &Self::Storage, layer: usize) -> Self::Layer {
        Linear::new(Weight::new(T::view(storage, layer)))
    }

    fn stack(layers: [Self; N], context: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        T::stack(layers.map(|linear| linear.affine.weight), context)
    }

    fn collect_backings(storage: &Self::Storage, backings: &mut VecDeque<HbmBuffer>) {
        T::collect_backings(storage, backings);
    }
}

impl<'s, Buckets: AxisName, Head: AxisName, const N: usize> View<N>
    for SplitHalf<Head, &'s Table<Buckets, rotary::Row<Head>>>
{
    type Storage = &'s Table<Buckets, rotary::Row<Head>>;
    type Layer = Self;
    const IN_PLACE: bool = true;

    fn view(storage: &Self::Storage, _: usize) -> Self {
        Self {
            frequency: *storage,
            head: PhantomData,
        }
    }

    fn stack(layers: [Self; N], _: &mut Context<'_>) -> Result<Self::Storage, LoadError> {
        let first = layers.into_iter().next().expect("a stack holds a layer");
        Ok(first.frequency)
    }
}

impl<const N: usize> View<N> for Add {
    type Storage = ();
    type Layer = Self;
    const IN_PLACE: bool = true;

    fn view(_: &(), _: usize) -> Self {
        Add
    }

    fn stack(_: [Self; N], _: &mut Context<'_>) -> Result<(), LoadError> {
        Ok(())
    }
}

impl<const N: usize> View<N> for Scatter {
    type Storage = ();
    type Layer = Self;
    const IN_PLACE: bool = true;

    fn view(_: &(), _: usize) -> Self {
        Scatter
    }

    fn stack(_: [Self; N], _: &mut Context<'_>) -> Result<(), LoadError> {
        Ok(())
    }
}

impl<const N: usize> View<N> for Gather {
    type Storage = ();
    type Layer = Self;
    const IN_PLACE: bool = true;

    fn view(_: &(), _: usize) -> Self {
        Gather
    }

    fn stack(_: [Self; N], _: &mut Context<'_>) -> Result<(), LoadError> {
        Ok(())
    }
}

impl<H: AxisName, G: AxisName, W: AxisName, const S: usize, const N: usize> View<N>
    for Attention<PhantomData<(H, G, W)>, F32<S>>
{
    type Storage = ();
    type Layer = Self;
    const IN_PLACE: bool = true;

    fn view(_: &(), _: usize) -> Self {
        Self {
            heads: PhantomData,
            scale: F32,
        }
    }

    fn stack(_: [Self; N], _: &mut Context<'_>) -> Result<(), LoadError> {
        Ok(())
    }
}

/// Two parts of each of `N` layers, as two arrays of the layers.
fn unzip<A, B, const N: usize>(layers: [(A, B); N]) -> ([A; N], [B; N]) {
    let (a, b): (Vec<A>, Vec<B>) = Vec::from(layers).into_iter().unzip();
    let (Ok(a), Ok(b)) = (a.try_into(), b.try_into()) else {
        unreachable!("one part per layer")
    };
    (a, b)
}

/// Three parts of each of `N` layers, as three arrays of the layers.
fn unzip3<A, B, C, const N: usize>(layers: [(A, B, C); N]) -> ([A; N], [B; N], [C; N]) {
    let (ab, c) = unzip(layers.map(|(a, b, c)| ((a, b), c)));
    let (a, b) = unzip(ab);
    (a, b, c)
}

/// Four parts of each of `N` layers, as four arrays of the layers.
fn unzip4<A, B, C, D, const N: usize>(
    layers: [(A, B, C, D); N],
) -> ([A; N], [B; N], [C; N], [D; N]) {
    let (ab, cd) = unzip(layers.map(|(a, b, c, d)| ((a, b), (c, d))));
    let ((a, b), (c, d)) = (unzip(ab), unzip(cd));
    (a, b, c, d)
}
