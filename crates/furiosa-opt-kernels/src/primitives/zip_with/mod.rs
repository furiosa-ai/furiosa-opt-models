//! [`zip_with`]: a stream beside operands in registers, here, or two streams of data memory, in
//! `pair` and `halves`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{Narrow, Tag};
use furiosa_opt_std::prelude::*;

use super::Command;
use super::hardware::ve::{
    Function, Lays, Order, Own, OwnEight, OwnQuarter, Packets, Sink, Stages,
};
pub use interleave::{Interleave, Term, Unzip};

mod halves;
mod interleave;
mod pair;

/// A pass of `UNIT` that ends in `Dst`, and the function that it computes of the values of two
/// tensors.
pub struct ZipWith<Dst, Order = (), const UNIT: Tu = { Tu::Main }, F = ()>(
    F,
    PhantomData<fn() -> (Dst, Order)>,
);

impl<const T: Tu, Out: MaterializableScalar, X: M, C: M, S: M, Elem: M>
    ZipWith<DmTensor<Out, X, C, S, Elem>, (), T>
{
    pub const fn on<Held, F, Stage, Stashed>(
        f: F,
    ) -> ZipWith<DmTensor<Out, X, C, S, Elem>, Own<Elem>, T, Function<F, ((),), PhantomData<Narrow>>>
    where
        F: for<'l> Fn(
            OwnQuarter<'l, T, Narrow, X, C, S, Elem>,
            Held,
        ) -> OwnQuarter<'l, T, Stage, X, C, S, Elem, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(Function::new(PhantomData, f), PhantomData)
    }

    /// As [`on`](Self::on), over packets of eight, which the stage function tags first.
    pub const fn eights<Held, F, Stage, Stashed>(
        f: F,
    ) -> ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Packets<m![{ Elem } / 8], m![{ Elem } % 8]>,
        T,
        Function<F, ((),), ()>,
    >
    where
        F: for<'l> Fn(
            VectorInitTensor<'l, T, f32, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8]>,
            Held,
        ) -> OwnEight<'l, T, Stage, X, C, S, Elem, f32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(Function::new((), f), PhantomData)
    }

    /// `f` of an I32 stream, eight lanes wide.
    pub const fn words<Held, D: VeScalar, F, Stage, Stashed>(
        f: F,
    ) -> ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Packets<m![{ Elem } / 8], m![{ Elem } % 8]>,
        T,
        Function<F, ((),), TagMode<i32>>,
    >
    where
        F: for<'l> Fn(
            OwnEight<'l, T, Tag, X, C, S, Elem, i32>,
            Held,
        ) -> OwnEight<'l, T, Stage, X, C, S, Elem, D, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(Function::new(TagMode::Zero, f), PhantomData)
    }
}

/// The operands alone make a tensor of their own.
impl<'a, const T: Tu, In, Out, X, C, S, Source, Elem, Held, O, F, Opening>
    Command<(DmTensorView<'a, In, X, C, S, Source>, Held)>
    for ZipWith<DmTensor<Out, X, C, S, Elem>, O, T, Function<F, ((),), Opening>>
where
    Self: Command<(DmTensorView<'a, In, X, C, S, Source>, Held, ())>,
    In: MaterializableScalar,
    Out: Scalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
{
    type Output = <Self as Command<(DmTensorView<'a, In, X, C, S, Source>, Held, ())>>::Output;

    fn execute(
        self,
        device: &mut Device,
        (source, held): (DmTensorView<'a, In, X, C, S, Source>, Held),
    ) -> Self::Output {
        self.execute(device, (source, held, ()))
    }
}

impl<'a, const T: Tu, K, R, As, In, Out, X, C, S, Source, Elem, Held, O, F, Opening>
    Command<(DmTensorView<'a, In, X, C, S, Source>, Held, K)>
    for ZipWith<DmTensor<Out, X, C, S, Elem>, O, T, Function<F, ((),), Opening>>
where
    Device: AsMut<TuContext<T>>,
    K: Sink<Out, X, C, S, Elem, Output = R>,
    As: VeScalar,
    In: MaterializableScalar,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    O: Order<
            In,
            (),
            T,
            Kept: Lays<Out, <O as Order<In, (), T>>::Packet>,
            Element: FetchCast<As>,
            Position: CanApplyFetchCast,
        >,
    Function<F, ((),), Opening>:
        Stages<T, X, C, S, O::Time, O::Packet, S, O::Time, O::Packet, Out::Lane, Held, As = As>,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, held, sink): (DmTensorView<'a, In, X, C, S, Source>, Held, K),
    ) -> R {
        let begun = device.tu::<T>().begin(source);
        self.0
            .run::<O, O::Kept, Elem, _, _, _, _, _>(begun, held, sink)
    }
}

/// A function of the values of two tensors at the same place, in the pass that `pass` names. The
/// second tensor, or several, lies in registers; under [`Interleave`] two tensors stream from data
/// memory.
///
/// `zip_with(device, ZipWith::<Dst>::on(|x, held| x.mul(held)), (source.view(), &held))`
///
/// `args` is the operands, then the part of a tensor that takes the result, if it is not a tensor of
/// its own: `(source, held, place)`, or `(first, second, place)` under [`Interleave`], whose function
/// takes the pair alone. The operands that [`with`](ZipWith::with) lays beside it come before the
/// place.
pub fn zip_with<Dst, Order, const UNIT: Tu, F, Args>(
    device: &mut Device,
    pass: ZipWith<Dst, Order, UNIT, F>,
    args: Args,
) -> <ZipWith<Dst, Order, UNIT, F> as Command<Args>>::Output
where
    ZipWith<Dst, Order, UNIT, F>: Command<Args>,
{
    pass.execute(device, args)
}

/// The smaller of each two FP32 values.
pub(crate) fn least<'l, const T: Tu, From, X: M, C: M, S: M, Time: M, Packet: M>(
    pair: VectorTensorPair<'l, T, f32, From, X, C, S, Time, Packet, { stage::Way::Way8 }>,
) -> VectorClipTensor<
    'l,
    T,
    f32,
    X,
    C,
    S,
    Time,
    Packet,
    Fresh,
    { stage::VeOrder::IntraFirst },
    stage::Zipped,
    { stage::Way::Way8 },
>
where
    From: stage::Stage + stage::CanTransitionTo<stage::Clip>,
{
    pair.vector_clip_zip(ClipBinaryOpF32::Min)
}
