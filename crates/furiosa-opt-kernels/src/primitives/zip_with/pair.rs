//! The passes over two tensors of data memory, read in turn.

use furiosa_opt_std::prelude::*;

use super::ZipWith;
use super::interleave::{Interleave, Reads, Rounds};
use crate::primitives::Command;
use crate::primitives::hardware::ve::{Function, Interleaved, Sink, Stages};

/// Two tensors alone make one of their own, as they do with operands beside them.
impl<
    'a,
    'b,
    By,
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
>
    Command<(
        DmTensorView<'a, In, X, C, S, Source>,
        DmTensorView<'b, In, X, C, S, Source>,
    )>
    for ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Interleaved<By>>,
        T,
        Function<F, (Axis, ()), Opening>,
    >
where
    Self: Command<
            (
                DmTensorView<'a, In, X, C, S, Source>,
                DmTensorView<'b, In, X, C, S, Source>,
                (),
                (),
            ),
            Output = R,
        >,
    In: MaterializableScalar,
    Out: Scalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (first, second): (
            DmTensorView<'a, In, X, C, S, Source>,
            DmTensorView<'b, In, X, C, S, Source>,
        ),
    ) -> R {
        self.execute(device, (first, second, (), ()))
    }
}

impl<
    'a,
    'b,
    By,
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
    K,
>
    Command<(
        DmTensorView<'a, In, X, C, S, Source>,
        DmTensorView<'b, In, X, C, S, Source>,
        K,
    )>
    for ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Interleaved<By>>,
        T,
        Function<F, (Axis, ()), Opening>,
    >
where
    Self: Command<
            (
                DmTensorView<'a, In, X, C, S, Source>,
                DmTensorView<'b, In, X, C, S, Source>,
                (),
                K,
            ),
            Output = R,
        >,
    In: MaterializableScalar,
    Out: Scalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (first, second, sink): (
            DmTensorView<'a, In, X, C, S, Source>,
            DmTensorView<'b, In, X, C, S, Source>,
            K,
        ),
    ) -> R {
        self.execute(device, (first, second, (), sink))
    }
}

impl<
    'a,
    'b,
    By,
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
    Held,
>
    Command<(
        DmTensorView<'a, In, X, C, S, Source>,
        DmTensorView<'b, In, X, C, S, Source>,
        Held,
    )>
    for ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Interleaved<By>>,
        T,
        Function<F, (Axis, ((),)), Opening>,
    >
where
    Self: Command<
            (
                DmTensorView<'a, In, X, C, S, Source>,
                DmTensorView<'b, In, X, C, S, Source>,
                Held,
                (),
            ),
            Output = R,
        >,
    In: MaterializableScalar,
    Out: Scalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (first, second, held): (
            DmTensorView<'a, In, X, C, S, Source>,
            DmTensorView<'b, In, X, C, S, Source>,
            Held,
        ),
    ) -> R {
        self.execute(device, (first, second, held, ()))
    }
}

impl<
    'a,
    'b,
    By: AxisName,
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
>
    Command<(
        DmTensorView<'a, In, X, C, S, Source>,
        DmTensorView<'b, In, X, C, S, Source>,
        Held,
        K,
    )>
    for ZipWith<
        DmTensor<Out, X, C, S, Elem>,
        Interleave<Outer, Inner, WIDTH, Axis, Interleaved<By>>,
        T,
        F,
    >
where
    Device: AsMut<TuContext<T>>,
    K: Sink<Out, X, C, S, Elem, Output = R>,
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

    fn execute(
        self,
        device: &mut Device,
        (first, second, held, sink): (
            DmTensorView<'a, In, X, C, S, Source>,
            DmTensorView<'b, In, X, C, S, Source>,
            Held,
            K,
        ),
    ) -> R {
        let begun = device
            .tu::<T>()
            .begin_interleaved::<By, _, _, _, _, _>(first, second);
        self.0
            .run::<Reads<Axis, Outer, Inner, Elem, WIDTH>, m![{ Elem } % 8], Elem, _, _, _, _, _>(
                begun, held, sink,
            )
    }
}
