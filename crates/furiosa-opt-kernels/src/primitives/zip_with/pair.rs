//! The passes over two tensors of data memory, read in turn.

use furiosa_opt_std::prelude::*;

use super::ZipWith;
use super::interleave::{Interleave, Reads, Rounds};
use crate::primitives::Command;
use crate::primitives::hardware::ve::{Function, Interleaved, Sink, Stages};

/// Two tensors alone make one of their own, as they do with operands beside them.
impl<By, const T: Tu, R, Dst, Axis, Outer, Inner, const WIDTH: usize, F, Opening, A, B>
    Command<(A, B)>
    for ZipWith<
        Dst,
        Interleave<Outer, Inner, WIDTH, Axis, Interleaved<By>>,
        T,
        Function<F, (Axis, ()), Opening>,
    >
where
    Self: Command<(A, B, (), ()), Output = R>,
{
    type Output = R;

    fn execute(self, device: &mut Device, (first, second): (A, B)) -> R {
        self.execute(device, (first, second, (), ()))
    }
}

impl<By, const T: Tu, R, Dst, Axis, Outer, Inner, const WIDTH: usize, F, Opening, A, B, K>
    Command<(A, B, K)>
    for ZipWith<
        Dst,
        Interleave<Outer, Inner, WIDTH, Axis, Interleaved<By>>,
        T,
        Function<F, (Axis, ()), Opening>,
    >
where
    Self: Command<(A, B, (), K), Output = R>,
{
    type Output = R;

    fn execute(self, device: &mut Device, (first, second, sink): (A, B, K)) -> R {
        self.execute(device, (first, second, (), sink))
    }
}

impl<By, const T: Tu, R, Dst, Axis, Outer, Inner, const WIDTH: usize, F, Opening, A, B, Held>
    Command<(A, B, Held)>
    for ZipWith<
        Dst,
        Interleave<Outer, Inner, WIDTH, Axis, Interleaved<By>>,
        T,
        Function<F, (Axis, ((),)), Opening>,
    >
where
    Self: Command<(A, B, Held, ()), Output = R>,
{
    type Output = R;

    fn execute(self, device: &mut Device, (first, second, held): (A, B, Held)) -> R {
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
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Outer: M,
    Inner: M,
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
