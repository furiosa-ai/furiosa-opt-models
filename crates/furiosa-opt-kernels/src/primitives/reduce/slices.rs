//! Reductions over slices, before any stage within one: [`Slices`] and [`Across`].

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::VeOrder::InterFirst;
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, InterSliceReduce, IntraSliceReduce, IntraSliceStage, Narrow, Tag,
};
use furiosa_opt_std::prelude::*;

use super::intra::Left;
use super::{Monoid, Reduce};
use crate::primitives::Command;
use crate::primitives::hardware::engine::unit;
use crate::primitives::hardware::ve::{
    Alone, Call, Eight, Four, Lays, Order, Packets, Past8, Reduced, Sink, Span, Stages, Stored,
    Value, read, run,
};

/// An axis held a value a slice, read in `Order`: the slices that the destination does not tell
/// apart combine theirs. A destination of registers holds `Rows` packets.
pub struct Slices<Order, Rows = ()>(PhantomData<fn() -> (Order, Rows)>);

/// Axis `Over`, held over several slices, whose rows `Owner` go to a slice each. The slices combine
/// first, a packet to the next owner of the rows each: one whose packets all came in a row would
/// hold the others up in its float stage.
pub struct Across<Owner, Over>(PhantomData<fn() -> (Owner, Over)>);

/// The slices combined, then mapped by `F`, or as they are under `()`. `Of` is how many combine:
/// all that the destination does not tell apart, or a [`Span`].
#[derive(Clone, Copy, Debug)]
pub struct Combine<const BY: Monoid, F, Of = ()>(F, Of);

/// The slices mapped by `F`, then combined.
#[derive(Clone, Copy, Debug)]
pub struct Before<const BY: Monoid, F>(F);

/// The stage functions of a reduction of `D` over rows of several slices, before and after it.
#[derive(Clone, Copy, Debug)]
pub struct Rowwise<F, G>(F, G);

impl<const BY: Monoid, const T: Tu, Dst, Time: M, Packet: M, Kept, Wide, Fetch, Rows>
    Reduce<BY, Dst, Slices<Packets<Time, Packet, Kept, Wide, Fetch>, Rows>, T>
{
    /// Combines the slices' values as they are.
    pub const fn new()
    -> Reduce<BY, Dst, Slices<Packets<Time, Packet, Kept, Wide, Fetch>, Rows>, T, Combine<BY, ()>>
    {
        Reduce(Combine((), ()), PhantomData)
    }

    /// Combines `f` of the slices' values.
    pub const fn on<X: M, C: M, S: M, F, Stage, Stashed>(
        f: F,
    ) -> Reduce<BY, Dst, Slices<Packets<Time, Packet, Kept, Wide, Fetch>, Rows>, T, Before<BY, F>>
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Packet>,
        ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Reduce(Before(f), PhantomData)
    }

    /// Combines the slices' values, then maps the result by `f`.
    pub const fn after<X: M, C: M, S: M, F, Stage, Stashed>(
        f: F,
    ) -> Reduce<BY, Dst, Slices<Packets<Time, Packet, Kept, Wide, Fetch>, Rows>, T, Combine<BY, F>>
    where
        F: for<'l> Fn(
            Whole<'l, T, Tag, X, C, S, Time, Packet, Fresh>,
        ) -> Whole<'l, T, Stage, X, C, S, Time, Packet, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Reduce(Combine(f, ()), PhantomData)
    }
}

impl<const BY: Monoid, const T: Tu, Dst, Over, F> Reduce<BY, Dst, Over, T, Combine<BY, F>> {
    /// Combines the slices of each run of `span`, and not all.
    pub fn within(self, span: Span) -> Reduce<BY, Dst, Over, T, Combine<BY, F, Span>> {
        Reduce(Combine(self.0.0, span), PhantomData)
    }
}

/// What the slices combined to.
type Whole<'l, const T: Tu, Stage, X, C, S, Time, Packet, Stashed> =
    Past8<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed, { InterFirst }>;

impl<const BY: Monoid, const T: Tu, X: M, C: M, S: M, To: M, Time: M, Packet: M, D: Reduced>
    Stages<T, X, C, S, Time, Packet, To, Time, Packet, D, ()> for Combine<BY, (), ()>
{
    type As = D;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, D, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, D, X, C, To, Time, Packet> {
        D::first::<BY, _, _, _, _, _, _, _, _>(stream)
            .0
            .vector_final()
    }
}

impl<const BY: Monoid, const T: Tu, X: M, C: M, S: M, To: M, Time: M, Packet: M, F, Stage, Stashed>
    Stages<T, X, C, S, Time, Packet, To, Time, Packet, f32, ()> for Combine<BY, F, ()>
where
    F: for<'l> Fn(
        Whole<'l, T, Tag, X, C, To, Time, Packet, Fresh>,
    ) -> Whole<'l, T, Stage, X, C, To, Time, Packet, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type As = f32;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, To, Time, Packet> {
        let whole: Past8<'_, _, _, _, _, To, Time, _, _, _, _> =
            f32::first::<BY, _, _, _, _, _, _, _, _>(stream);
        (self.0)(whole.plain()).0.vector_final()
    }
}

impl<const BY: Monoid, const T: Tu, X: M, C: M, S: M, Time: M, Packet: M>
    Stages<T, X, C, S, Time, Packet, S, Time, Packet, f32, ()> for Combine<BY, (), Span>
{
    type As = f32;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, Time, Packet> {
        Value(stream).reduce_span::<BY>(self.1).0.vector_final()
    }
}

impl<const BY: Monoid, const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, F, Stage, Stashed>
    Stages<T, X, C, S, Time, Packet, S, Time, Packet, f32, ()> for Combine<BY, F, Span>
where
    F: for<'l> Fn(
        Whole<'l, T, Tag, X, C, S, Time, Packet, Fresh>,
    ) -> Whole<'l, T, Stage, X, C, S, Time, Packet, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type As = f32;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, Time, Packet> {
        let whole: Past8<'_, _, _, _, _, S, Time, _, _, _, _> =
            Value(stream).reduce_span::<BY>(self.1);
        (self.0)(whole.plain()).0.vector_final()
    }
}

impl<
    const BY: Monoid,
    const T: Tu,
    X: M,
    C: M,
    S: M,
    To: M,
    Time: M,
    Packet: M,
    Rows: M,
    F,
    Stage,
    Stashed,
> Stages<T, X, C, S, Time, Packet, To, Rows, Packet, f32, ()> for Before<BY, F>
where
    F: for<'l> Fn(
        Eight<'l, T, Tag, X, C, S, Time, Packet>,
    ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed>,
    Stage: IntraSliceStage + CanTransitionTo<InterSliceReduce>,
    Stashed: StashState,
{
    type As = f32;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, To, Rows, Packet> {
        (self.0)(Value(stream.vector_intra_slice_tag(TagMode::Zero)))
            .reduce_slices::<BY, To, Rows>()
            .0
            .vector_final()
    }
}

impl<'a, const T: Tu, const BY: Monoid, Args, K, R, In, Out, X, C, S, To, Source, Elem, O, F>
    Command<Args> for Reduce<BY, DmTensor<Out, X, C, To, Elem>, Slices<O>, T, F>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, In, X, C, S, Source>, Sink = K>,
    K: Sink<Out, X, C, To, Elem, Output = R>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: Stored,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Elem: M,
    O: Order<In, Kept: Lays<Out, <O as Order<In>>::Packet>>,
    F: Stages<T, X, C, S, O::Time, O::Packet, To, O::Time, O::Packet, Out::Lane, ()>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let (input, sink) = args.split();
        let begun = unit::<T>(device).begin(input);
        run::<T, O, O::Kept, _, Elem, _, _, _, _, _, _, _, _, _, _, _, _>(
            begun,
            (&self.0, ()),
            sink,
        )
    }
}

impl<'a, const BY: Monoid, In, X, C, S, To, Source, Elem, O, Rows, F>
    Command<DmTensorView<'a, In, X, C, S, Source>>
    for Reduce<BY, VrfTensor<f32, X, C, To, Elem>, Slices<O, Rows>, { Tu::Main }, F>
where
    In: MaterializableScalar + FetchCast<F::As>,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Elem: M,
    O: Order<In>,
    Rows: M,
    F: Stages<{ Tu::Main }, X, C, S, O::Time, O::Packet, To, Rows, O::Packet, f32, ()>,
{
    type Output = VrfTensor<f32, X, C, To, Elem>;

    fn execute(
        self,
        device: &mut Device,
        input: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        let stream = read::<_, O, _, _, _, _, _, _, _>(device.main.begin(input));
        self.0.run(stream, ()).to_vrf(&mut device.sub)
    }
}

/// [`Across`]'s stream of `Row` rows, four lanes wide.
type Rows<'l, const T: Tu, Stage, X, C, S, Row, Over, Stashed> =
    Four<'l, T, Stage, X, C, S, m![{ Row }, Over / 4], m![Over % 4], f32, Stashed, { InterFirst }>;

/// The value of each row that [`Across`] leaves, in the first of eight lanes.
type Totals<'l, const T: Tu, Stage, X, C, S, Row, Stashed> =
    Past8<'l, T, Stage, X, C, S, Row, m![1 # 8], f32, Stashed, { InterFirst }>;

impl<const BY: Monoid, const T: Tu, X: M, C: M, S: M, Row: M, Owner: M, Over: AxisName>
    Reduce<BY, DmTensor<f32, X, C, S, Row>, Across<Owner, Over>, T>
{
    /// Reduces `f` of what the slices combined to, and maps each row's value by `g`.
    pub const fn on<F, G, First, Last, Stashed>(
        f: F,
        g: G,
    ) -> Reduce<BY, DmTensor<f32, X, C, S, Row>, Across<Owner, Over>, T, Rowwise<F, G>>
    where
        F: for<'l> Fn(
            Rows<'l, T, Narrow, X, C, S, Row, Over, Fresh>,
        ) -> Rows<'l, T, First, X, C, S, Row, Over, Stashed>,
        G: for<'l> Fn(
            Left<'l, T, X, C, S, Row, m![1 # 8], f32, Stashed, { InterFirst }>,
        ) -> Totals<'l, T, Last, X, C, S, Row, Stashed>,
        First: stage::Stage,
        Last: stage::Stage,
        Stashed: StashState,
    {
        Reduce(Rowwise(f, g), PhantomData)
    }
}

impl<
    'a,
    const BY: Monoid,
    const T: Tu,
    X: M,
    C: M,
    S: M,
    To: M,
    Owner: M,
    Row: M,
    Over: AxisName,
    F,
    G,
    First,
    Last,
    Stashed,
> Command<DmTensorView<'a, f32, X, C, S, m![{ Owner }, { Row }, Over]>>
    for Reduce<BY, DmTensor<f32, X, C, To, Row>, Across<Owner, Over>, T, Rowwise<F, G>>
where
    F: for<'l> Fn(
        Rows<'l, T, Narrow, X, C, To, Row, Over, Fresh>,
    ) -> Rows<'l, T, First, X, C, To, Row, Over, Stashed>,
    G: for<'l> Fn(
        Left<'l, T, X, C, To, Row, m![1 # 8], f32, Stashed, { InterFirst }>,
    ) -> Totals<'l, T, Last, X, C, To, Row, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    Stashed: StashState,
{
    type Output = DmTensor<f32, X, C, To, Row>;

    fn execute(
        self,
        device: &mut Device,
        input: DmTensorView<'a, f32, X, C, S, m![{ Owner }, { Row }, Over]>,
    ) -> Self::Output {
        let stream = unit::<T>(device)
            .begin(input)
            .fetch::<m![{ Row }, Over / 8, { Owner }], m![Over % 8]>()
            .collect::<m![{ Row }, Over / 8, { Owner }], m![Over % 8]>()
            .vector_init();
        let whole: Past8<'_, _, _, _, _, To, m![{ Row }, Over / 8], _, _, _, _> =
            f32::first::<BY, _, _, _, _, _, _, _, _>(stream);
        let mapped = (self.0.0)(Value(whole.plain().0.vector_narrow_split()));
        let rows = f32::within::<BY, _, _, _, _, _, _, _, _, _, Over, Row, _>(mapped);
        (self.0.1)(rows)
            .0
            .vector_final()
            .transpose::<m![{ Row } / 2], m![{ Row } % 2 # 8]>()
            .commit_trim::<m![{ Row } % 2]>()
            .commit()
    }
}
