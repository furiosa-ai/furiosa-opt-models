//! How the streamed operand of a [`Nest`](super::Nest) contraction reaches `Main`: directly,
//! interleaved from two tensors, or through the switch.

use furiosa_opt_std::prelude::*;

use super::Contract;
use super::packets::Nest;
use crate::primitives::Command;
use crate::primitives::hardware::engine::{Prefix, Transport};
use crate::primitives::hardware::ve::{Interleaved, Lays, Order, Sink};

/// The streamed operand, the registers, and where the sums go: `()` for a tensor of their own.
impl<
    'a,
    'b,
    In: MaterializableScalar,
    D,
    K,
    R,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Lane: M,
    Register: M,
    Elem: M,
    O,
    Steps: Order<f32>,
    Added: Order<f32>,
    Sums,
    F,
    Depth: M,
    P,
    Rows: M,
>
    Command<(
        DmTensorView<'a, In, X, C, S, Source>,
        &'b TrfTensor<D, X, C, S, Lane, Register>,
        K,
    )>
    for Contract<
        DmTensor<Out, X, C, To, Elem>,
        { Transport::Direct(Tu::Main) },
        Nest<O, Steps, Added, Sums>,
        (F, LaneMode, Option<Prefix<Depth>>),
    >
where
    D: Scalar + ContractionWeight<O::Element> + Cast<f32>,
    O: Order<In, Element: ContractionCast<Output = f32> + Cast<f32>>,
    K: Sink<Out, X, C, To, Elem, Output = R>,
    Sums: Order<f32, Kept: Lays<Out, <Sums as Order<f32>>::Packet>>,
    F: for<'l> Fn(
        ContractTensor<'l, { Tu::Main }, f32, X, C, S, Sums::Time, Sums::Packet>,
    ) -> TuTensor<'l, { Tu::Main }, P, Out::Lane, X, C, To, Rows, Sums::Packet>,
    P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (input, held, sink): (
            DmTensorView<'a, In, X, C, S, Source>,
            &'b TrfTensor<D, X, C, S, Lane, Register>,
            K,
        ),
    ) -> R {
        let stream = O::fetch(device.main.begin(input)).collect::<O::Time, O::Packet>();
        self.finish(stream, held, sink)
    }
}

/// Two tensors read interleaved along `Axis`.
impl<
    'a,
    'b,
    In: MaterializableScalar,
    D,
    K,
    R,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Lane: M,
    Register: M,
    Elem: M,
    O,
    Steps: Order<f32>,
    Added: Order<f32>,
    Sums,
    F,
    Depth: M,
    P,
    Rows: M,
    Axis: AxisName,
>
    Command<(
        (
            DmTensorView<'a, In, X, C, S, Source>,
            DmTensorView<'a, In, X, C, S, Source>,
        ),
        &'b TrfTensor<D, X, C, S, Lane, Register>,
        K,
    )>
    for Contract<
        DmTensor<Out, X, C, To, Elem>,
        { Transport::Direct(Tu::Main) },
        Nest<Interleaved<Axis, O>, Steps, Added, Sums>,
        (F, LaneMode, Option<Prefix<Depth>>),
    >
where
    D: Scalar + ContractionWeight<O::Element> + Cast<f32>,
    O: Order<In, Element: ContractionCast<Output = f32> + Cast<f32>>,
    K: Sink<Out, X, C, To, Elem, Output = R>,
    Sums: Order<f32, Kept: Lays<Out, <Sums as Order<f32>>::Packet>>,
    F: for<'l> Fn(
        ContractTensor<'l, { Tu::Main }, f32, X, C, S, Sums::Time, Sums::Packet>,
    ) -> TuTensor<'l, { Tu::Main }, P, Out::Lane, X, C, To, Rows, Sums::Packet>,
    P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (input, held, sink): (
            (
                DmTensorView<'a, In, X, C, S, Source>,
                DmTensorView<'a, In, X, C, S, Source>,
            ),
            &'b TrfTensor<D, X, C, S, Lane, Register>,
            K,
        ),
    ) -> R {
        let begun = device
            .main
            .begin_interleaved::<Axis, _, _, _, _, _>(input.0, input.1);
        let stream = O::fetch(begun).collect::<O::Time, O::Packet>();
        self.finish(stream, held, sink)
    }
}

/// A tensor with its route through the switch, which its packets leave on slices `S`.
impl<
    'a,
    'b,
    In: MaterializableScalar,
    D,
    K,
    R,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Lane: M,
    Register: M,
    Elem: M,
    O,
    Steps: Order<f32>,
    Added: Order<f32>,
    Sums,
    F,
    Depth: M,
    P,
    Rows: M,
    From: M,
>
    Command<(
        (DmTensorView<'a, In, X, C, From, Source>, SwitchConfig),
        &'b TrfTensor<D, X, C, S, Lane, Register>,
        K,
    )>
    for Contract<
        DmTensor<Out, X, C, To, Elem>,
        { Transport::Switch(Tu::Main) },
        Nest<O, Steps, Added, Sums>,
        (F, LaneMode, Option<Prefix<Depth>>),
    >
where
    D: Scalar + ContractionWeight<O::Element> + Cast<f32>,
    O: Order<In, Element: ContractionCast<Output = f32> + Cast<f32>>,
    K: Sink<Out, X, C, To, Elem, Output = R>,
    Sums: Order<f32, Kept: Lays<Out, <Sums as Order<f32>>::Packet>>,
    F: for<'l> Fn(
        ContractTensor<'l, { Tu::Main }, f32, X, C, S, Sums::Time, Sums::Packet>,
    ) -> TuTensor<'l, { Tu::Main }, P, Out::Lane, X, C, To, Rows, Sums::Packet>,
    P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (input, held, sink): (
            (DmTensorView<'a, In, X, C, From, Source>, SwitchConfig),
            &'b TrfTensor<D, X, C, S, Lane, Register>,
            K,
        ),
    ) -> R {
        let stream = O::fetch(device.main.begin(input.0))
            .switch::<S, O::Switched>(input.1)
            .collect::<O::Time, O::Packet>();
        self.finish(stream, held, sink)
    }
}
