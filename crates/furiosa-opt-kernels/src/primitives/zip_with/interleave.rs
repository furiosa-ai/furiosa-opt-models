//! How two streams of data memory share a pass, and the functions of a pair of them.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::Way::{Way4, Way8};
use furiosa_opt_std::prelude::stage::{Commitable, Narrow, Tag, Zipped};
use furiosa_opt_std::prelude::*;

use super::ZipWith;
use crate::primitives::hardware::ve::{Eight, Function, Interleaved, Packets, Quarter};

/// How two streams share a pass: `Inner` packets of the one, then as many of the other, `Outer`
/// times. Each change of stream costs the engine a wait, so longer runs are faster while a run of
/// the registers they read fits its 32-line cache. A packet has `WIDTH` values: 8, or 16 of BF16
/// that lie together.
///
/// The streams are two tensors, which the pass begins [`Interleaved`], or under [`Unzip`] the halves
/// of one.
///
/// `ZipWith::<Dst, Interleave<Outer, Inner>>::with(|pair, held| pair.mul(held, ()).zip_add())`
pub struct Interleave<
    Outer,
    Inner = m![1],
    const WIDTH: usize = 8,
    Axis = Term,
    Of = Interleaved<Term>,
>(PhantomData<fn() -> (Outer, Inner, Axis, Of)>);

/// How the halves of one tensor share a pass: `Inner` packets of the first half of `Axis`, then as
/// many of the second, `Outer` times.
///
/// `ZipWith::<Dst, Unzip<Half, Outer, Inner>>::eights(|pair| pair.narrow().zip_add().widen())`
///
/// With the route of a switch after it in the call, the tensor comes to the slices of the destination
/// `Inner` pairs of packets at a time.
pub type Unzip<Axis, Outer, Inner = m![1], const WIDTH: usize = 8> =
    Interleave<Outer, Inner, WIDTH, Axis, ()>;

/// The two tensors of a pass that reads them in turn.
#[derive(Debug, Clone)]
pub struct Term;

impl AxisName for Term {
    const NAME: Ident = Ident::new("Term");
    const SIZE: usize = 2;
}

/// The packets of the two streams as a fetch reads them, `Axis` telling them apart.
pub(super) type Reads<Axis, Outer, Inner, Elem, const WIDTH: usize> = Packets<
    m![{ Outer }, Axis, { Inner }, { Elem } % { WIDTH } / 8],
    m![{ Elem } % 8],
    m![{ Elem } % 8],
    m![{ Outer }, Axis, { Inner }],
    m![{ Elem } % { WIDTH }],
>;

/// The packets that each of the two streams has: `WIDTH` values of `Elem` lie together.
pub(super) type Rounds<Outer, Inner, Elem, const WIDTH: usize> =
    m![{ Outer }, { Inner }, { Elem } % { WIDTH } / 8];

impl<
    const T: Tu,
    Out: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Elem: M,
    Outer: M,
    Inner: M,
    const WIDTH: usize,
    Axis,
    Of,
> ZipWith<DmTensor<Out, X, C, S, Elem>, Interleave<Outer, Inner, WIDTH, Axis, Of>, T>
{
    pub const fn on<F, Stage>(
        f: F,
    ) -> ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Of>,
        T,
        Function<F, (Axis, ()), PhantomData<Narrow>>,
    >
    where
        F: for<'l> Fn(
            VectorTensorPair<
                'l,
                T,
                f32,
                Narrow,
                X,
                C,
                S,
                m![{ Rounds<Outer, Inner, Elem, WIDTH> }, { Elem } % 8 / 4],
                m![{ Elem } % 8 % 4],
                { Way4 },
            >,
        ) -> Quarter<
            'l,
            T,
            Stage,
            X,
            C,
            S,
            Rounds<Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            Fresh,
            Zipped,
        >,
        Stage: stage::Stage,
    {
        ZipWith(Function::new(PhantomData, f), PhantomData)
    }

    /// [`on`](Self::on), with operands beside the two streams.
    pub const fn with<Held, F, Stage>(
        f: F,
    ) -> ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Of>,
        T,
        Function<F, (Axis, ((),)), PhantomData<Narrow>>,
    >
    where
        F: for<'l> Fn(
            VectorTensorPair<
                'l,
                T,
                f32,
                Narrow,
                X,
                C,
                S,
                m![{ Rounds<Outer, Inner, Elem, WIDTH> }, { Elem } % 8 / 4],
                m![{ Elem } % 8 % 4],
                { Way4 },
            >,
            Held,
        ) -> Quarter<
            'l,
            T,
            Stage,
            X,
            C,
            S,
            Rounds<Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            Fresh,
            Zipped,
        >,
        Stage: stage::Stage,
    {
        ZipWith(Function::new(PhantomData, f), PhantomData)
    }

    /// `f` of two FP32 streams in packets of eight.
    pub const fn eights<D: VeScalar, F, Stage, Stashed, Context>(
        f: F,
    ) -> ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Of>,
        T,
        Function<F, (Axis, ()), TagMode<f32>>,
    >
    where
        F: for<'l> Fn(
            VectorTensorPair<
                'l,
                T,
                f32,
                Tag,
                X,
                C,
                S,
                Rounds<Outer, Inner, Elem, WIDTH>,
                m![{ Elem } % 8],
                { Way8 },
            >,
        ) -> Eight<
            'l,
            T,
            Stage,
            X,
            C,
            S,
            Rounds<Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            D,
            Stashed,
            Context,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
        Context: Commitable,
    {
        ZipWith(Function::new(TagMode::Zero, f), PhantomData)
    }

    /// `f` of two I32 streams in packets of eight.
    pub const fn words<D: VeScalar, F, Stage, Stashed, Context>(
        f: F,
    ) -> ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Of>,
        T,
        Function<F, (Axis, ()), TagMode<i32>>,
    >
    where
        F: for<'l> Fn(
            VectorTensorPair<
                'l,
                T,
                i32,
                Tag,
                X,
                C,
                S,
                Rounds<Outer, Inner, Elem, WIDTH>,
                m![{ Elem } % 8],
                { Way8 },
            >,
        ) -> Eight<
            'l,
            T,
            Stage,
            X,
            C,
            S,
            Rounds<Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            D,
            Stashed,
            Context,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
        Context: Commitable,
    {
        ZipWith(Function::new(TagMode::Zero, f), PhantomData)
    }
}
