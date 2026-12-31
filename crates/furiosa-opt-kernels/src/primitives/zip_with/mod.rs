//! [`zip_with`]: a stream beside operands in registers, here, or two streams of data memory, in
//! `streams`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{Narrow, Tag};
use furiosa_opt_std::prelude::*;

use super::Command;
use super::hardware::ve::{
    Beside, Call, Eight, Eights, Fetched, Fours, Lays, Order, Own, Packets, Plain, Quarter, Rounds,
    Stages, Twice, Untagged, run,
};
use crate::primitives::hardware::ve::Sink;
pub use streams::{Between, Interleave, Term, Unzip};

mod streams;

/// What a slice receives from the switch.
pub(crate) struct Switched;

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
    ) -> ZipWith<DmTensor<Out, X, C, S, Elem>, Own<Elem>, T, Fours<F, Beside>>
    where
        F: for<'l> Fn(
            Quarter<'l, T, Narrow, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8]>,
            Held,
        ) -> Quarter<
            'l,
            T,
            Stage,
            X,
            C,
            S,
            m![{ Elem } / 8],
            m![{ Elem } % 8],
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(Fours::new(PhantomData, f), PhantomData)
    }

    /// As [`on`](Self::on), over packets of eight, which the stage function tags first.
    pub const fn eights<Held, F, Stage, Stashed>(
        f: F,
    ) -> ZipWith<DmTensor<Out, X, C, S, Elem>, Plain<Elem>, T, Untagged<F>>
    where
        F: for<'l> Fn(
            Fetched<'l, T, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8]>,
            Held,
        ) -> Eight<
            'l,
            T,
            Stage,
            X,
            C,
            S,
            m![{ Elem } / 8],
            m![{ Elem } % 8],
            f32,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(Untagged::new((), f), PhantomData)
    }

    /// `f` of an I32 stream, eight lanes wide.
    pub const fn words<Held, D: VeScalar, F, Stage, Stashed>(
        f: F,
    ) -> ZipWith<DmTensor<Out, X, C, S, Elem>, Plain<Elem>, T, Eights<F, Beside, i32>>
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8], i32>,
            Held,
        ) -> Eight<
            'l,
            T,
            Stage,
            X,
            C,
            S,
            m![{ Elem } / 8],
            m![{ Elem } % 8],
            D,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(Eights::new(None, f), PhantomData)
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
    Held,
    Time,
    Packet,
    Kept,
    Wide,
    Fetch,
    F,
> Command<Args>
    for ZipWith<DmTensor<Out, X, C, S, Elem>, Packets<Time, Packet, Kept, Wide, Fetch>, T, F>
where
    Device: AsMut<TuContext<T>>,
    Args: Call<Beside, Inputs = (DmTensorView<'a, In, X, C, S, Source>, Held), Sink = K>,
    K: Sink<Out, X, C, S, Elem, Output = R>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: Lays<Out, Packet>,
    Packets<Time, Packet, Kept, Wide, Fetch>: Order<In, Time = Time, Packet = Packet>,
    F: Stages<T, X, C, S, Time, Packet, S, Time, Packet, Out::Lane, Held>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let ((input, held), sink) = args.split();
        let begun = device.tu::<T>().begin(input);
        run::<
            T,
            Packets<Time, Packet, Kept, Wide, Fetch>,
            Kept,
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
    To,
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
        DmTensor<Out, X, C, To, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Switched>,
        T,
        F,
    >
where
    Device: AsMut<TuContext<T>>,
    Args:
        Call<Twice, Inputs = (DmTensorView<'a, In, X, C, S, Source>, SwitchConfig, Held), Sink = K>,
    K: Sink<Out, X, C, To, Elem, Output = R>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Outer: M,
    Inner: M,
    F: Stages<
            T,
            X,
            C,
            To,
            m![{ Outer }, { Inner }, Axis, { Elem } % { WIDTH } / 8],
            m![{ Elem } % 8],
            To,
            Rounds<Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            Out::Lane,
            Held,
        >,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let ((source, route, held), sink) = args.split();
        let stream = device
            .tu::<T>()
            .begin(source)
            .fetch::<m![{ Outer }, { Inner }], m![{ Elem } % { WIDTH }]>()
            .fetch_cast::<F::As>()
            .switch::<To, m![{ Outer }, { Inner }, Axis]>(route)
            .collect::<m![{ Outer }, { Inner }, Axis, { Elem } % { WIDTH } / 8], m![{ Elem } % 8]>()
            .vector_init();
        let joined = self.0.run(stream, held);
        joined.trim_as::<Out, m![{ Elem } % 8]>().commit_to(sink)
    }
}

/// A function of the values of two tensors at the same place, in the pass that `pass` names. The
/// second tensor, or several, lies in registers; under [`Interleave`] two tensors stream from data
/// memory.
///
/// `zip_with(device, ZipWith::<Dst>::on(|x, held| x.mul(held)), (source.view(), &held))`
///
/// `args` is the operands, then the part of a tensor that takes the result, if it is not a tensor of
/// its own.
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
