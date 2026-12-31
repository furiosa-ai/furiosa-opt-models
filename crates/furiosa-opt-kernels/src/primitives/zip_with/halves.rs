//! The passes over the halves of one tensor, which stay in their slice or take the switch.

use furiosa_opt_std::prelude::*;

use super::ZipWith;
use super::interleave::{Interleave, Reads, Rounds};
use crate::primitives::Command;
use crate::primitives::hardware::ve::{Function, Sink, Stages};

impl<
    'a,
    const T: Tu,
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
    const WIDTH: usize,
    F,
    Opening,
> Command<DmTensorView<'a, In, X, C, S, Source>>
    for ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, ()>,
        T,
        Function<F, (Axis, ()), Opening>,
    >
where
    Self: Command<(DmTensorView<'a, In, X, C, S, Source>, ()), Output = R>,
    In: MaterializableScalar,
    Out: Scalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
{
    type Output = R;

    fn execute(self, device: &mut Device, source: DmTensorView<'a, In, X, C, S, Source>) -> R {
        self.execute(device, (source, ()))
    }
}

impl<
    'a,
    const T: Tu,
    K,
    R,
    As,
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
    Opening,
    const WIDTH: usize,
> Command<(DmTensorView<'a, In, X, C, S, Source>, K)>
    for ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, ()>,
        T,
        Function<F, (Axis, ()), Opening>,
    >
where
    Device: AsMut<TuContext<T>>,
    K: Sink<Out, X, C, S, Elem, Output = R>,
    As: VeScalar,
    In: MaterializableScalar + FetchCast<As>,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Outer: M,
    Inner: M,
    Function<F, (Axis, ()), Opening>: Stages<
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
            As = As,
        >,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, sink): (DmTensorView<'a, In, X, C, S, Source>, K),
    ) -> R {
        let begun = device.tu::<T>().begin(source);
        self.0
            .run::<Reads<Axis, Outer, Inner, Elem, WIDTH>, m![{ Elem } % 8], Elem, _, _, _, _, _>(
                begun,
                (),
                sink,
            )
    }
}

/// The halves of what the slices `To` receive from the switch.
impl<
    'a,
    To,
    Held,
    const T: Tu,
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
> Command<(DmTensorView<'a, In, X, C, S, Source>, SwitchConfig, Held, K)>
    for ZipWith<DmTensor<Out, X, C, To, Elem>, Interleave<Outer, Inner, WIDTH, Axis, ()>, T, F>
where
    Device: AsMut<TuContext<T>>,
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

    fn execute(
        self,
        device: &mut Device,
        (source, route, held, sink): (DmTensorView<'a, In, X, C, S, Source>, SwitchConfig, Held, K),
    ) -> R {
        let stream = device
            .tu::<T>()
            .begin(source)
            .fetch::<m![{ Outer }, { Inner }], m![{ Elem } % { WIDTH }]>()
            .fetch_cast::<F::As>()
            .switch::<To, m![{ Outer }, { Inner }, Axis]>(route)
            .collect::<m![{ Outer }, { Inner }, Axis, { Elem } % { WIDTH } / 8], m![{ Elem } % 8]>()
            .vector_init();
        sink.commit(
            self.0
                .apply(stream, held)
                .trim_as::<Out, m![{ Elem } % 8]>(),
        )
    }
}
