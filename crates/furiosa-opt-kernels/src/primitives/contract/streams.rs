//! How the streamed operand of a [`Nest`](super::Nest) contraction reaches `Main`: directly,
//! interleaved from two tensors, or through the switch.

use furiosa_opt_std::prelude::*;

use crate::primitives::hardware::engine::Transport;
use crate::primitives::hardware::ve::{Interleaved, Order};

/// The streamed operand under `BY`: a tensor, two read interleaved, or one with its route through
/// the switch, which its packets leave on slices `S`.
pub(super) trait Streams<'a, const BY: Transport, Stream, X: M, C: M, S: M> {
    type Element: ContractionCast<Output = f32> + Cast<f32> + MaterializableScalar;
    type Time: M;
    type Packet: M;

    fn stream<'l>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> CollectTensor<'l, { Tu::Main }, Self::Element, X, C, S, Self::Time, Self::Packet>
    where
        'a: 'l;
}

impl<'a, D, X: M, C: M, S: M, Source: M, O> Streams<'a, { Transport::Direct(Tu::Main) }, O, X, C, S>
    for DmTensorView<'a, D, X, C, S, Source>
where
    D: MaterializableScalar,
    O: Order<D, Element: ContractionCast<Output = f32> + Cast<f32>>,
{
    type Element = O::Element;
    type Time = O::Time;
    type Packet = O::Packet;

    fn stream<'l>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> CollectTensor<'l, { Tu::Main }, O::Element, X, C, S, O::Time, O::Packet>
    where
        'a: 'l,
    {
        O::fetch(main.begin(self)).collect()
    }
}

impl<'a, D, X: M, C: M, S: M, Source: M, O, Axis: AxisName>
    Streams<'a, { Transport::Direct(Tu::Main) }, Interleaved<Axis, O>, X, C, S>
    for (
        DmTensorView<'a, D, X, C, S, Source>,
        DmTensorView<'a, D, X, C, S, Source>,
    )
where
    D: MaterializableScalar,
    O: Order<D, Element: ContractionCast<Output = f32> + Cast<f32>>,
{
    type Element = O::Element;
    type Time = O::Time;
    type Packet = O::Packet;

    fn stream<'l>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> CollectTensor<'l, { Tu::Main }, O::Element, X, C, S, O::Time, O::Packet>
    where
        'a: 'l,
    {
        O::fetch(main.begin_interleaved::<Axis, _, _, _, _, _>(self.0, self.1)).collect()
    }
}

impl<'a, D, X: M, C: M, S: M, Source: M, O, From: M>
    Streams<'a, { Transport::Switch(Tu::Main) }, O, X, C, S>
    for (DmTensorView<'a, D, X, C, From, Source>, SwitchConfig)
where
    D: MaterializableScalar,
    O: Order<D, Element: ContractionCast<Output = f32> + Cast<f32>>,
{
    type Element = O::Element;
    type Time = O::Time;
    type Packet = O::Packet;

    fn stream<'l>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> CollectTensor<'l, { Tu::Main }, O::Element, X, C, S, O::Time, O::Packet>
    where
        'a: 'l,
    {
        O::fetch(main.begin(self.0))
            .switch::<S, O::Switched>(self.1)
            .collect()
    }
}
