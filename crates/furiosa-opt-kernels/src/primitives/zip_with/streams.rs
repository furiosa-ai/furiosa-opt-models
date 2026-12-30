//! Two streams of data memory in one pass: two tensors, or the halves of one, which stay in their
//! slice or take the switch.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::Commitable;
use furiosa_opt_std::prelude::*;

use super::ZipWith;
use crate::primitives::Command;
use crate::primitives::hardware::ve::{
    Alone, Both, Call, Eight, Eights, Fours, Halves, Joined, Packets, Quarters, Rounds, Split,
    Stages, Twice, VeOutput, run,
};

/// How two streams share a pass: `Inner` packets of the one, then as many of the other, `Outer`
/// times. Each change of stream costs the engine a wait, so longer runs are faster while a run of
/// the registers they read fits its 32-line cache. A packet has `WIDTH` values: 8, or 16 of BF16
/// that lie together.
///
/// The streams are two tensors, or under [`Unzip`] the halves of one.
///
/// `ZipWith::<Dst, Interleave<Outer, Inner>>::on(|pair, held| pair.mul(held, ()).zip_add())`
pub struct Interleave<Outer, Inner = m![1], const WIDTH: usize = 8, Axis = Term, Of = Between>(
    PhantomData<fn() -> (Outer, Inner, Axis, Of)>,
);

/// How the halves of one tensor share a pass: `Inner` packets of the first half of `Axis`, then as
/// many of the second, `Outer` times.
///
/// `ZipWith::<Dst, Unzip<Half, Outer, Inner>>::eights(|pair, ()| pair.narrow().zip_add().widen())`
pub type Unzip<Axis, Outer, Inner = m![1], const WIDTH: usize = 8> =
    Interleave<Outer, Inner, WIDTH, Axis, ()>;

/// Two tensors, which the pass begins with `Axis` between them. Twice the same one, under an axis
/// that `Outer` names, reads its halves once for each of two outputs, as a rotation does.
pub struct Between<Axis = Term>(PhantomData<Axis>);

/// The two tensors of a pass that reads them in turn.
#[derive(Debug, Clone)]
pub struct Term;

impl AxisName for Term {
    const NAME: Ident = Ident::new("Term");
    const SIZE: usize = 2;
}

/// The packets of the two streams as a fetch reads them, `Axis` telling them apart.
type Reads<Axis, Outer, Inner, Elem, const WIDTH: usize> = Packets<
    m![{ Outer }, Axis, { Inner }, { Elem } % { WIDTH } / 8],
    m![{ Elem } % 8],
    m![{ Elem } % 8],
    m![{ Outer }, Axis, { Inner }],
    m![{ Elem } % { WIDTH }],
>;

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
    pub const fn on<Held, F, Stage>(
        f: F,
    ) -> ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Of>,
        T,
        Fours<F, Halves<Axis>>,
    >
    where
        F: for<'l> Fn(
            Split<'l, T, X, C, S, Quarters<Outer, Inner, Elem, WIDTH>, Elem>,
            Held,
        )
            -> Joined<'l, T, Stage, X, C, S, Quarters<Outer, Inner, Elem, WIDTH>, Elem>,
        Stage: stage::Stage,
    {
        ZipWith(Fours(f, PhantomData), PhantomData)
    }

    /// `f` of two FP32 streams in packets of eight.
    pub const fn eights<Held, D: VeScalar, F, Stage, Stashed, Context>(
        f: F,
    ) -> ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Of>,
        T,
        Eights<F, Halves<Axis>, f32>,
    >
    where
        F: for<'l> Fn(
            Both<'l, T, X, C, S, Rounds<Outer, Inner, Elem, WIDTH>, m![{ Elem } % 8], f32>,
            Held,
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
        ZipWith(Eights::new(None, f), PhantomData)
    }

    /// `f` of two I32 streams in packets of eight.
    pub const fn words<Held, D: VeScalar, F, Stage, Stashed, Context>(
        f: F,
    ) -> ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Of>,
        T,
        Eights<F, Halves<Axis>, i32>,
    >
    where
        F: for<'l> Fn(
            Both<'l, T, X, C, S, Rounds<Outer, Inner, Elem, WIDTH>, m![{ Elem } % 8], i32>,
            Held,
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
        ZipWith(Eights::new(None, f), PhantomData)
    }
}

impl<
    'a,
    'b,
    By: AxisName,
    Held,
    const T: Tu,
    Args,
    K,
    R,
    In,
    Out,
    X,
    C,
    S,
    Source,
    Elem,
    Axis,
    Outer,
    Inner,
    F,
    const WIDTH: usize,
> Command<Args>
    for ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Between<By>>,
        T,
        F,
    >
where
    Device: AsMut<TuContext<T>>,
    Args: Call<
            Twice,
            Inputs = (
                DmTensorView<'a, In, X, C, S, Source>,
                DmTensorView<'b, In, X, C, S, Source>,
                Held,
            ),
            Sink = K,
        >,
    K: VeOutput<Elem> + CommitTarget<Out, X, C, S, <K as VeOutput<Elem>>::Element, Output = R>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Outer: M,
    Inner: M,
    F: Stages<
            T,
            X,
            C,
            S,
            m![{ Outer }, Axis, { Inner }, { Elem } % { WIDTH } / 8],
            m![{ Elem } % 8],
            S,
            Rounds<Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            Out::Lane,
            Held,
        >,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let ((first, second, held), sink) = args.split();
        let begun = device
            .tu::<T>()
            .begin_interleaved::<By, _, _, _, _, _>(first, second);
        run::<
            T,
            Reads<Axis, Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            _,
            Elem,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(begun, (&self.0, held), sink)
    }
}

impl<
    'a,
    const T: Tu,
    Args,
    K,
    R,
    In,
    Out,
    X,
    C,
    S,
    Source,
    Elem,
    Axis,
    Outer,
    Inner,
    F,
    const WIDTH: usize,
> Command<Args>
    for ZipWith<DmTensor<Out, X, C, S, Elem>, Interleave<Outer, Inner, WIDTH, Axis, ()>, T, F>
where
    Device: AsMut<TuContext<T>>,
    Args: Call<Alone, Inputs = DmTensorView<'a, In, X, C, S, Source>, Sink = K>,
    K: VeOutput<Elem> + CommitTarget<Out, X, C, S, <K as VeOutput<Elem>>::Element, Output = R>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Outer: M,
    Inner: M,
    F: Stages<
            T,
            X,
            C,
            S,
            m![{ Outer }, Axis, { Inner }, { Elem } % { WIDTH } / 8],
            m![{ Elem } % 8],
            S,
            Rounds<Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            Out::Lane,
            (),
        >,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let (source, sink) = args.split();
        let begun = device.tu::<T>().begin(source);
        run::<
            T,
            Reads<Axis, Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            _,
            Elem,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(begun, (&self.0, ()), sink)
    }
}
