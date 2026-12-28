use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{Commitable, Narrow, Tag, Way::Way8, Widen, Zipped};
use furiosa_opt_std::prelude::*;

use super::float::Stored;
use super::method::TensorUnit;
use super::pass::{
    Alone, Beside, Call, Eight, Eights, Fetching, Fours, Own, Plain, Quarter, Routed, Sink, Stages,
    Twice, Untagged, run,
};
use super::stream::Bare;
use super::{Float, Lanes, Pairs};
use crate::Module;

/// A function of the values of two tensors at the same place, in one pass of `Unit` that ends in
/// `Dst`. The second tensor, or several, lies in registers; under `Order = Interleave<..>` two
/// tensors stream from data memory.
///
/// `ZipWith::<Dst>::on(Main, |x, held| x.mul(held))`
pub struct ZipWith<Dst, Order = (), Unit = (), F = ()>(Unit, F, PhantomData<fn() -> (Dst, Order)>);

/// How two streams share a pass: `Inner` packets of the one, then as many of the other, `Outer`
/// times. Each change of stream costs the engine a wait, so longer runs are faster while a run of
/// the registers they read fits its 32-line cache. A packet has `WIDTH` values: 8, or 16 of BF16
/// that lie together.
///
/// `ZipWith::<Dst, Interleave<Outer, Inner>>::on(Main, |pair, held| pair.mul(held, ()).zip_add())`
pub struct Interleave<Outer, Inner = m![1], const WIDTH: usize = 8>(PhantomData<(Outer, Inner)>);

/// How the halves of one tensor share a pass: `Inner` packets of the first half of `Axis`, then as
/// many of the second, `Outer` times. With `Copied`, an axis of `Outer`, the pass reads the tensor
/// once for each of its two values, as a rotation does for its two outputs.
///
/// `ZipWith::<Dst, Unzip<Half, Outer, Inner>>::eights(Main, |pair| pair.narrow().zip_add().widen())`
pub struct Unzip<Axis, Outer, Inner = m![1], const WIDTH: usize = 8, Copied = ()>(
    PhantomData<(Axis, Outer, Inner, Copied)>,
);

/// The two tensors of a pass that reads them in turn.
#[derive(Debug, Clone)]
pub(crate) struct Term;

impl AxisName for Term {
    const NAME: Ident = Ident::new("Term");
    const SIZE: usize = 2;
}

/// The packets of the elements `Elem` that each stream of an order has: `(Order, Elem)`.
pub trait Rounds {
    type Time: M;
    type Packet: M;
}

impl<Outer: M, Inner: M, Elem: M, const WIDTH: usize> Rounds
    for (Interleave<Outer, Inner, WIDTH>, Elem)
{
    type Time = m![{ Outer }, { Inner }, { Elem } % { WIDTH } / 8];
    type Packet = m![{ Elem } % 8];
}

impl<Axis, Outer: M, Inner: M, Elem: M, const WIDTH: usize, Copied> Rounds
    for (Unzip<Axis, Outer, Inner, WIDTH, Copied>, Elem)
{
    type Time = m![{ Outer }, { Inner }, { Elem } % { WIDTH } / 8];
    type Packet = m![{ Elem } % 8];
}

impl<R, Unit: TensorUnit, Elem> Rounds for (Routed<R, Unit>, Elem)
where
    (R, Elem): Rounds,
{
    type Time = <(R, Elem) as Rounds>::Time;
    type Packet = <(R, Elem) as Rounds>::Packet;
}

/// The two streams before any stage.
type Halves<'l, const T: Tu, Chip, Cluster, Slice, R, As> = Pairs<
    'l,
    T,
    Tag,
    Chip,
    Cluster,
    Slice,
    <R as Rounds>::Time,
    <R as Rounds>::Packet,
    As,
    { Way8 },
>;

/// A function that joins eight lanes of two streams.
pub trait Joining<
    const T: Tu,
    Chip: M,
    Cluster: M,
    Slice: M,
    R: Rounds,
    As,
    D,
    Held,
    Stage,
    Stashed,
    Context,
>:
    for<'l> Fn(
    Halves<'l, T, Chip, Cluster, Slice, R, As>,
    Held,
) -> Eight<'l, T, Stage, Chip, Cluster, Slice, R::Time, R::Packet, D, Stashed, Context> where
    As: VeScalar,
    D: VeScalar,
    Stage: stage::Stage,
    Stashed: StashState,
    Context: Commitable,
{
}

impl<const T: Tu, Chip: M, Cluster: M, Slice: M, R: Rounds, As, D, Held, Stage, Stashed, Context, F>
    Joining<T, Chip, Cluster, Slice, R, As, D, Held, Stage, Stashed, Context> for F
where
    As: VeScalar,
    D: VeScalar,
    Stage: stage::Stage,
    Stashed: StashState,
    Context: Commitable,
    F: for<'l> Fn(
        Halves<'l, T, Chip, Cluster, Slice, R, As>,
        Held,
    ) -> Eight<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        R::Time,
        R::Packet,
        D,
        Stashed,
        Context,
    >,
{
}

/// What a pass does between the packets `R` of two streams of `As` and the stream of `D` it commits.
pub(crate) trait Joins<const T: Tu, Chip: M, Cluster: M, Slice: M, R: Rounds, D: VeScalar, Held> {
    type As: VeScalar;

    fn join<'l>(
        &self,
        pair: Halves<'l, T, Chip, Cluster, Slice, R, Self::As>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, D, Chip, Cluster, Slice, R::Time, R::Packet>;
}

impl<
    const T: Tu,
    Chip: M,
    Cluster: M,
    Slice: M,
    Outer: M,
    Inner: M,
    Elem: M,
    const WIDTH: usize,
    Held,
    F,
    Stage,
> Joins<T, Chip, Cluster, Slice, (Interleave<Outer, Inner, WIDTH>, Elem), f32, Held>
    for Fours<F, Beside>
where
    F: for<'l> Fn(
        Pairs<
            'l,
            T,
            Narrow,
            Chip,
            Cluster,
            Slice,
            m![{ Outer }, { Inner }, { Elem } % { WIDTH } / 4],
            m![{ Elem } % 4],
        >,
        Held,
    ) -> Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        m![{ Outer }, { Inner }, { Elem } % { WIDTH } / 4],
        m![{ Elem } % 4],
        f32,
        Fresh,
        Zipped,
    >,
    Stage: stage::Stage + stage::CanTransitionTo<Widen>,
{
    type As = f32;

    fn join<'l>(
        &self,
        pair: Halves<'l, T, Chip, Cluster, Slice, (Interleave<Outer, Inner, WIDTH>, Elem), f32>,
        held: Held,
    ) -> VectorFinalTensor<
        'l,
        T,
        f32,
        Chip,
        Cluster,
        Slice,
        m![{ Outer }, { Inner }, { Elem } % { WIDTH } / 8],
        m![{ Elem } % 8],
    > {
        (self.0)(Pairs(pair.0.vector_narrow_split()), held)
            .0
            .vector_widen_concat()
            .vector_final()
    }
}

impl<const T: Tu, Chip: M, Cluster: M, Slice: M, R: Rounds, D, As, Held, F, Stage, Stashed, Context>
    Joins<T, Chip, Cluster, Slice, R, D, Held> for Eights<F, Beside, As>
where
    D: VeScalar,
    As: VeScalar,
    F: for<'l> Fn(
        Halves<'l, T, Chip, Cluster, Slice, R, As>,
        Held,
    ) -> Eight<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        R::Time,
        R::Packet,
        D,
        Stashed,
        Context,
    >,
    Stage: stage::Stage,
    Stashed: StashState,
    Context: Commitable,
{
    type As = As;

    fn join<'l>(
        &self,
        pair: Halves<'l, T, Chip, Cluster, Slice, R, As>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, D, Chip, Cluster, Slice, R::Time, R::Packet> {
        (self.f)(pair, held).0.vector_final()
    }
}

impl<Out: Float, Chip: M, Cluster: M, Slice: M, Elem: M>
    ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>>
{
    pub const fn on<const T: Tu, Held, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Own<Elem>, Unit, Fours<F, Beside>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Quarter<'l, T, Narrow, Chip, Cluster, Slice, Elem>,
            Held,
        ) -> Quarter<'l, T, Stage, Chip, Cluster, Slice, Elem, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(unit, Fours(f, PhantomData), PhantomData)
    }

    /// As [`on`](Self::on), over packets of eight, which the stage function tags first.
    pub const fn eights<const T: Tu, Held, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Plain<Elem>, Unit, Untagged<F>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Bare<'l, T, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>,
            Held,
        ) -> Eight<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            m![{ Elem } / 8],
            m![{ Elem } % 8],
            f32,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(unit, Untagged(f), PhantomData)
    }
}

impl<Chip: M, Cluster: M, Slice: M, Elem: M> ZipWith<DmTensor<i32, Chip, Cluster, Slice, Elem>> {
    pub const fn on<const T: Tu, Held, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> ZipWith<DmTensor<i32, Chip, Cluster, Slice, Elem>, Plain<Elem>, Unit, Eights<F, Beside, i32>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Eight<'l, T, Tag, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8], i32>,
            Held,
        ) -> Eight<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            m![{ Elem } / 8],
            m![{ Elem } % 8],
            i32,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(unit, Eights::new(None, f), PhantomData)
    }

    /// As [`on`](Self::on), each value of the stream tagged by the four `comparisons` it passes, for
    /// [`select`](Lanes::select) and guarded operands.
    pub const fn tagged<const T: Tu, Held, Unit, F, Stage, Stashed>(
        unit: Unit,
        comparisons: [Cmp<i32>; 4],
        f: F,
    ) -> ZipWith<DmTensor<i32, Chip, Cluster, Slice, Elem>, Plain<Elem>, Unit, Eights<F, Beside, i32>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Eight<'l, T, Tag, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8], i32>,
            Held,
        ) -> Eight<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            m![{ Elem } / 8],
            m![{ Elem } % 8],
            i32,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(unit, Eights::new(Some(comparisons), f), PhantomData)
    }
}

impl<'a, const T: Tu, Args, S, In, Out, Chip, Cluster, Slice, Source, Elem, Held, O, Unit, F>
    Module<Args> for ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, O, Unit, F>
where
    Args:
        Call<Beside, Inputs = (DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Held), Sink = S>,
    S: Sink<T, Out, Chip, Cluster, Slice, Elem>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O: Fetching<In>,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: Stages<T, Chip, Cluster, Slice, O, Out::Lane, Held>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let ((input, held), sink) = args.split();
        run::<T, O, _, _, _, _, _, _, _, _, Elem, _>(
            Unit::context(device),
            &self.1,
            input,
            held,
            sink,
        )
    }
}

impl<Out: Float, Chip: M, Cluster: M, Slice: M, Elem: M, Outer: M, Inner: M, const WIDTH: usize>
    ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner, WIDTH>>
{
    pub const fn on<const T: Tu, Held, Unit, F, Stage>(
        unit: Unit,
        f: F,
    ) -> ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Interleave<Outer, Inner, WIDTH>,
        Unit,
        Fours<F, Beside>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Pairs<
                'l,
                T,
                Narrow,
                Chip,
                Cluster,
                Slice,
                m![{ Outer }, { Inner }, { Elem } % { WIDTH } / 4],
                m![{ Elem } % 4],
            >,
            Held,
        ) -> Lanes<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            m![{ Outer }, { Inner }, { Elem } % { WIDTH } / 4],
            m![{ Elem } % 4],
            f32,
            Fresh,
            Zipped,
        >,
        Stage: stage::Stage,
    {
        ZipWith(unit, Fours(f, PhantomData), PhantomData)
    }
}

/// Two streams in packets of eight, of [`Interleave`] or [`Unzip`].
impl<Out: Stored, Chip: M, Cluster: M, Slice: M, Elem: M, R>
    ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, R>
where
    (R, Elem): Rounds,
{
    /// `f` of two FP32 streams.
    pub const fn eights<const T: Tu, Held, Unit, F, Stage, Stashed, Context>(
        unit: Unit,
        f: F,
    ) -> ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, R, Unit, Eights<F, Beside, f32>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: Joining<
                T,
                Chip,
                Cluster,
                Slice,
                (R, Elem),
                f32,
                Out::Lane,
                Held,
                Stage,
                Stashed,
                Context,
            >,
        Stage: stage::Stage,
        Stashed: StashState,
        Context: Commitable,
    {
        ZipWith(unit, Eights::new(None, f), PhantomData)
    }

    /// `f` of two I32 streams.
    pub const fn words<const T: Tu, Held, Unit, F, Stage, Stashed, Context>(
        unit: Unit,
        f: F,
    ) -> ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, R, Unit, Eights<F, Beside, i32>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: Joining<
                T,
                Chip,
                Cluster,
                Slice,
                (R, Elem),
                i32,
                Out::Lane,
                Held,
                Stage,
                Stashed,
                Context,
            >,
        Stage: stage::Stage,
        Stashed: StashState,
        Context: Commitable,
    {
        ZipWith(unit, Eights::new(None, f), PhantomData)
    }
}

impl<
    'a,
    'b,
    const T: Tu,
    Args,
    S,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Outer,
    Inner,
    Held,
    Unit,
    F,
    const WIDTH: usize,
> Module<Args>
    for ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner, WIDTH>, Unit, F>
where
    Args: Call<
            Twice,
            Inputs = (
                DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
                DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
                Held,
            ),
            Sink = S,
        >,
    S: Sink<T, Out, Chip, Cluster, Slice, Elem>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Outer: M,
    Inner: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: Joins<T, Chip, Cluster, Slice, (Interleave<Outer, Inner, WIDTH>, Elem), Out::Lane, Held>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let ((first, second, held), sink) = args.split();
        let begun = Unit::context(device).begin_interleaved::<Term, _, _, _, _, _>(first, second);
        join::<
            T,
            Interleave<Outer, Inner, WIDTH>,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            Term,
            Outer,
            Inner,
            Elem,
            _,
            WIDTH,
        >(begun, &self.1, held, sink)
    }
}

impl<
    'a,
    const T: Tu,
    Args,
    S,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Axis,
    Outer,
    Inner,
    Unit,
    F,
    const WIDTH: usize,
> Module<Args>
    for ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Unzip<Axis, Outer, Inner, WIDTH>,
        Unit,
        F,
    >
where
    Args: Call<Alone, Inputs = DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Sink = S>,
    S: Sink<T, Out, Chip, Cluster, Slice, Elem>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Outer: M,
    Inner: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: Joins<T, Chip, Cluster, Slice, (Unzip<Axis, Outer, Inner, WIDTH>, Elem), Out::Lane, ()>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (source, sink) = args.split();
        let begun = Unit::context(device).begin(source);
        join::<
            T,
            Unzip<Axis, Outer, Inner, WIDTH>,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            Axis,
            Outer,
            Inner,
            Elem,
            _,
            WIDTH,
        >(begun, &self.1, (), sink)
    }
}

impl<
    'a,
    const T: Tu,
    Args,
    S,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Axis,
    Outer,
    Inner,
    Copied,
    Unit,
    F,
    const WIDTH: usize,
> Module<Args>
    for ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Unzip<Axis, Outer, Inner, WIDTH, Symbol<Copied>>,
        Unit,
        F,
    >
where
    Args: Call<Alone, Inputs = DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Sink = S>,
    S: Sink<T, Out, Chip, Cluster, Slice, Elem>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Outer: M,
    Inner: M,
    Copied: AxisName,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: Joins<
            T,
            Chip,
            Cluster,
            Slice,
            (Unzip<Axis, Outer, Inner, WIDTH, Symbol<Copied>>, Elem),
            Out::Lane,
            (),
        >,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (source, sink) = args.split();
        let begun = Unit::context(device)
            .begin_interleaved::<Copied, _, _, _, _, _>(source.clone(), source);
        join::<
            T,
            Unzip<Axis, Outer, Inner, WIDTH, Symbol<Copied>>,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            Axis,
            Outer,
            Inner,
            Elem,
            _,
            WIDTH,
        >(begun, &self.1, (), sink)
    }
}

impl<
    'a,
    const T: Tu,
    Args,
    S,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    Axis,
    Outer,
    Inner,
    Held,
    Unit,
    F,
    const WIDTH: usize,
> Module<Args>
    for ZipWith<
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Routed<Unzip<Axis, Outer, Inner, WIDTH>, Unit>,
        Unit,
        F,
    >
where
    Args: Call<
            Twice,
            Inputs = (
                DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
                SwitchConfig,
                Held,
            ),
            Sink = S,
        >,
    S: Sink<T, Out, Chip, Cluster, To, Elem>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Outer: M,
    Inner: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: Joins<T, Chip, Cluster, To, (Unzip<Axis, Outer, Inner, WIDTH>, Elem), Out::Lane, Held>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let ((source, route, held), sink) = args.split();
        let pair = Pairs(
            Unit::context(device)
                .begin(source)
                .fetch::<m![{ Outer }, { Inner }], m![{ Elem } % { WIDTH }]>()
                .fetch_cast::<F::As>()
                .switch::<To, m![{ Outer }, { Inner }, Axis]>(route)
                .collect::<
                    m![{ Outer }, { Inner }, Axis, { Elem } % { WIDTH } / 8],
                    <(Unzip<Axis, Outer, Inner, WIDTH>, Elem) as Rounds>::Packet,
                >()
                .vector_init()
                .vector_intra_slice_unzip::<
                    Axis,
                    <(Unzip<Axis, Outer, Inner, WIDTH>, Elem) as Rounds>::Time,
                >(),
        );
        sink.store(Out::trim::<
            _,
            _,
            _,
            _,
            _,
            _,
            <(Unzip<Axis, Outer, Inner, WIDTH>, Elem) as Rounds>::Packet,
        >(self.1.join(pair, held)))
    }
}

/// The pass that `f` runs over two streams told apart by `Axis`, from where it begins to `sink`.
fn join<
    const T: Tu,
    R,
    F,
    S,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    Begun,
    Source,
    Axis,
    Outer,
    Inner,
    Elem,
    Held,
    const WIDTH: usize,
>(
    begun: BeginTensor<'_, T, In, Chip, Cluster, Slice, Begun, Source>,
    f: &F,
    held: Held,
    sink: S,
) -> S::Output
where
    (R, Elem): Rounds,
    F: Joins<T, Chip, Cluster, Slice, (R, Elem), Out::Lane, Held>,
    S: Sink<T, Out, Chip, Cluster, Slice, Elem>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    Begun: M,
    Source: M,
    Axis: AxisName,
    Outer: M,
    Inner: M,
    Elem: M,
{
    let pair = Pairs(
        begun
            .fetch::<m![{ Outer }, Axis, { Inner }], m![{ Elem } % { WIDTH }]>()
            .fetch_cast::<F::As>()
            .collect::<m![{ Outer }, Axis, { Inner }, { Elem } % { WIDTH } / 8], <(R, Elem) as Rounds>::Packet>()
            .vector_init()
            .vector_intra_slice_unzip::<Axis, <(R, Elem) as Rounds>::Time>(),
    );
    sink.store(Out::trim::<_, _, _, _, _, _, <(R, Elem) as Rounds>::Packet>(f.join(pair, held)))
}
