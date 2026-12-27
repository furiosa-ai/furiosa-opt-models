//! Passes that name the order of their packets: [`Map`] and [`Contramap`] over [`Packets`].

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::Way::Way8;
use furiosa_opt_std::prelude::stage::{Standalone, Tag, VeOrder::IntraFirst};
use furiosa_opt_std::prelude::*;

use super::{Contramap, Fetched, Float, Lanes, Map, Prefix};
use crate::Module;
use crate::ops::primitives::method::{Main, Sub, TensorUnit, TransferMethod, sealed};
use crate::tensor::mapping::Packet as Flit;

/// The order in which a pass reads a tensor, where it is not that of its destination's elements:
/// `Time` packets of eight values `Packet`.
///
/// - The destination stores `Kept` of a packet. The rest is padding.
/// - A fetch of another width than a packet has its own `FetchTime` packets of `Fetch`.
///
/// Operands that a slice holds for several rows are faster read once for all of them, and rows
/// that a packet of eight does not fill are padded. A stage function sees the eight lanes, so
/// arithmetic in FP32 takes [`narrow`](Lanes::narrow) and [`widen`](Lanes::widen):
///
/// `Map::<Dst, Packets<m![Width / 8, Row], m![Width % 8]>>::on(Main, |x| x.narrow().mul(&gain).widen())`
pub struct Packets<Time, Packet, Kept = Packet, FetchTime = Time, Fetch = Packet>(
    PhantomData<fn() -> (Time, Packet, Kept, FetchTime, Fetch)>,
);

/// The elements `Elem` in their own order, fetched as wide as values of `D` allow.
pub type InOrder<D, Elem> = Packets<
    m![{ Elem } / 8],
    m![{ Elem } % 8],
    m![{ Elem } % 8],
    m![{ Elem } / ({ Symbol<Fetched<D, Elem>> })],
    m![{ Elem } % ({ Symbol<Fetched<D, Elem>> })],
>;

/// A [`Contramap`]'s method: through `Unit`, in the packets of `Order`.
pub struct Ordered<Order, Unit: TensorUnit = Main>(PhantomData<fn() -> (Order, Unit)>);

impl<Order, Unit: TensorUnit> Clone for Ordered<Order, Unit> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Order, Unit: TensorUnit> Copy for Ordered<Order, Unit> {}

impl<Order, Unit: TensorUnit> Default for Ordered<Order, Unit> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<Order, Unit: TensorUnit> sealed::Sealed for Ordered<Order, Unit> {}
impl<Order, Unit: TensorUnit> TransferMethod for Ordered<Order, Unit> {}

/// The stage function of a pass that only converts its values.
pub struct Cast;

/// The comparisons that tag every value of a stream of `D`, if it takes any.
pub(super) type Tags<D> = Option<[Cmp<D>; 4]>;

/// A stream of packets as the pass reads them.
pub(super) type Read<'l, const T: Tu, Chip, Cluster, Slice, Time, Packet, D> = Lanes<
    'l,
    T,
    Tag,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    D,
    Fresh,
    Standalone,
    { IntraFirst },
    { Way8 },
>;

/// The same stream past the stages of a pass.
pub(super) type Written<'l, const T: Tu, Stage, Chip, Cluster, Slice, Time, Packet, D, Stashed> =
    Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        D,
        Stashed,
        Standalone,
        { IntraFirst },
        { Way8 },
    >;

pub(super) fn read<
    'l,
    const T: Tu,
    In: MaterializableScalar + FetchCast<D>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Time: M,
    Packet: M,
    FetchTime: M,
    Fetch: M,
>(
    unit: &'l mut TuContext<T>,
    input: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
    tags: Tags<D>,
) -> Read<'l, T, Chip, Cluster, Slice, Time, Packet, D> {
    Lanes(
        unit.begin(input)
            .fetch::<FetchTime, Fetch>()
            .fetch_cast::<D>()
            .collect::<Time, Packet>()
            .vector_init()
            .vector_intra_slice_tag(match tags {
                Some(comparisons) => TagMode::Comparison(comparisons),
                None => TagMode::Zero,
            }),
    )
}

impl<
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
> Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, Packets<Time, Packet, Kept, FetchTime, Fetch>>
{
    /// `f` of the FP32 stream.
    pub const fn on<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,

        f: F,
    ) -> Map<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Unit,
        (Tags<f32>, F),
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Read<'l, T, Chip, Cluster, Slice, Time, Packet, f32>,
        )
            -> Written<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, f32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, (None, f), PhantomData)
    }

    /// `f` of an I32 source, which it turns into an FP32 stream.
    pub const fn words<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,

        f: F,
    ) -> Map<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Unit,
        (Tags<i32>, F),
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Read<'l, T, Chip, Cluster, Slice, Time, Packet, i32>,
        )
            -> Written<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, f32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, (None, f), PhantomData)
    }

    /// As [`on`](Self::on), each value tagged by the four `comparisons` it passes, for
    /// [`select`](Lanes::select) and guarded operands.
    pub const fn tagged<const T: Tu, In: VeScalar, Unit, F, Stage, Stashed>(
        unit: Unit,
        comparisons: [Cmp<In>; 4],
        f: F,
    ) -> Map<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Unit,
        (Tags<In>, F),
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Read<'l, T, Chip, Cluster, Slice, Time, Packet, In>,
        )
            -> Written<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, f32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, (Some(comparisons), f), PhantomData)
    }
}

impl<Out: MaterializableScalar, Chip: M, Cluster: M, Slice: M, Elem: M, Order>
    Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, Order>
{
    /// Each value rounded to the destination's type, past no other stage.
    pub const fn cast<Unit: TensorUnit>(
        unit: Unit,
    ) -> Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, Order, Unit, Cast> {
        Map(unit, Cast, PhantomData)
    }
}

impl<Chip: M, Cluster: M, Slice: M, Elem: M, Time: M, Packet: M, Kept: M, FetchTime: M, Fetch: M>
    Map<DmTensor<i32, Chip, Cluster, Slice, Elem>, Packets<Time, Packet, Kept, FetchTime, Fetch>>
{
    /// `f` of the I32 stream.
    pub const fn on<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,

        f: F,
    ) -> Map<
        DmTensor<i32, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Unit,
        (Tags<i32>, F),
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Read<'l, T, Chip, Cluster, Slice, Time, Packet, i32>,
        )
            -> Written<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, i32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, (None, f), PhantomData)
    }

    /// `f` of an FP32 stream of the source, which it turns into an I32 one.
    pub const fn floats<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,

        f: F,
    ) -> Map<
        DmTensor<i32, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Unit,
        (Tags<f32>, F),
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Read<'l, T, Chip, Cluster, Slice, Time, Packet, f32>,
        )
            -> Written<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, i32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, (None, f), PhantomData)
    }

    /// As [`on`](Self::on), each value tagged by the four `comparisons` it passes, for
    /// [`select`](Lanes::select) and guarded operands.
    pub const fn tagged<const T: Tu, In: VeScalar, Unit, F, Stage, Stashed>(
        unit: Unit,
        comparisons: [Cmp<In>; 4],
        f: F,
    ) -> Map<
        DmTensor<i32, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Unit,
        (Tags<In>, F),
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Read<'l, T, Chip, Cluster, Slice, Time, Packet, In>,
        )
            -> Written<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, i32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, (Some(comparisons), f), PhantomData)
    }
}

/// The passes that fill registers.
impl<Chip: M, Cluster: M, Slice: M, Elem: M, Time: M, Packet: M, Kept: M, FetchTime: M, Fetch: M>
    Map<VrfTensor<f32, Chip, Cluster, Slice, Elem>, Packets<Time, Packet, Kept, FetchTime, Fetch>>
{
    /// `f` of the FP32 stream.
    pub const fn on<F, Stage, Stashed>(
        unit: Sub,

        f: F,
    ) -> Map<
        VrfTensor<f32, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Sub,
        (Tags<f32>, F),
    >
    where
        F: for<'l> Fn(
            Read<'l, { Tu::Sub }, Chip, Cluster, Slice, Time, Packet, f32>,
        ) -> Written<
            'l,
            { Tu::Sub },
            Stage,
            Chip,
            Cluster,
            Slice,
            Time,
            Packet,
            f32,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, (None, f), PhantomData)
    }

    /// `f` of an I32 source, which it turns into an FP32 stream.
    pub const fn words<F, Stage, Stashed>(
        unit: Sub,

        f: F,
    ) -> Map<
        VrfTensor<f32, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Sub,
        (Tags<i32>, F),
    >
    where
        F: for<'l> Fn(
            Read<'l, { Tu::Sub }, Chip, Cluster, Slice, Time, Packet, i32>,
        ) -> Written<
            'l,
            { Tu::Sub },
            Stage,
            Chip,
            Cluster,
            Slice,
            Time,
            Packet,
            f32,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, (None, f), PhantomData)
    }

    /// As [`on`](Self::on), in a pass of `Main` that hands its result to the registers of `Sub`.
    pub const fn from_main<F, Stage, Stashed>(
        f: F,
    ) -> Map<
        VrfTensor<f32, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Main,
        F,
    >
    where
        F: for<'l> Fn(
            Read<'l, { Tu::Main }, Chip, Cluster, Slice, Time, Packet, f32>,
        ) -> Written<
            'l,
            { Tu::Main },
            Stage,
            Chip,
            Cluster,
            Slice,
            Time,
            Packet,
            f32,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Main, f, PhantomData)
    }
}

impl<
    'a,
    'b,
    const T: Tu,
    In,
    As,
    Out,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    Unit,
    F,
    Stage,
    Stashed,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Elem>,
    )>
    for Map<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Unit,
        (Tags<As>, F),
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Written<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, f32, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        let (tags, f) = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        Out::trim::<_, _, _, _, _, _, _, Kept>(f(input).0.vector_final()).commit_view(place);
    }
}

/// The first `Row`s of the order, a number known at run time. The others keep their values.
impl<
    'a,
    'b,
    const T: Tu,
    In,
    As,
    Out,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    Unit,
    F,
    Stage,
    Stashed,
    Row,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Elem>,
        Prefix<Row>,
    )>
    for Map<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Unit,
        (Tags<As>, F),
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Written<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, f32, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
    Row: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place, rows): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Elem>,
            Prefix<Row>,
        ),
    ) -> Self::Output {
        let (tags, f) = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        Out::trim::<_, _, _, _, _, _, _, Kept>(f(input).0.vector_final())
            .commit_prefix::<Row, _, _>(place, rows.0);
    }
}

impl<
    'a,
    'b,
    const T: Tu,
    In,
    As,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    Unit,
    F,
    Stage,
    Stashed,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, i32, Chip, Cluster, Slice, Elem>,
    )>
    for Map<
        DmTensor<i32, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Unit,
        (Tags<As>, F),
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Written<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, i32, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, i32, Chip, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        let (tags, f) = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        f(input)
            .0
            .vector_final()
            .commit_trim::<Kept>()
            .commit_view(place);
    }
}

impl<
    'a,
    In,
    As,
    V,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    F,
    Stage,
    Stashed,
> Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Map<
        VrfTensor<V, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Sub,
        (Tags<As>, F),
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    F: for<'l> Fn(
        Read<'l, { Tu::Sub }, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Written<
        'l,
        { Tu::Sub },
        Stage,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        V,
        Stashed,
    >,
    Stage: stage::Stage,
    Stashed: StashState,
    V: VeScalar,
{
    type Output = VrfTensor<V, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let (tags, f) = &self.1;
        let input =
            read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(Sub::context(device), input, *tags);
        f(input).0.vector_final().to_vrf()
    }
}

impl<
    'a,
    In,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    F,
    Stage,
    Stashed,
> Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Map<
        VrfTensor<f32, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Main,
        F,
    >
where
    In: MaterializableScalar + FetchCast<f32>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    F: for<'l> Fn(
        Read<'l, { Tu::Main }, Chip, Cluster, Slice, Time, Packet, f32>,
    ) -> Written<
        'l,
        { Tu::Main },
        Stage,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        f32,
        Stashed,
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Output = VrfTensor<f32, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let input =
            read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(&mut device.main, input, None);
        (self.1)(input).0.vector_final().to_vrf(&mut device.sub)
    }
}

/// Into a tensor of its own.
impl<'a, In, Out, Chip, Cluster, Slice, Source, Elem, Time, Packet, Kept, FetchTime, Fetch, Unit, F>
    Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Map<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Unit,
        F,
    >
where
    In: MaterializableScalar,
    Out: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    for<'b> Self: Module<
            (
                DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
                DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Elem>,
            ),
            Output = (),
        >,
{
    type Output = DmTensor<Out, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let mut output = DmTensor::new();
        self.forward(device, (input, output.view_mut()));
        output
    }
}

impl<
    'a,
    'b,
    const T: Tu,
    In,
    Out,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    Unit,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Elem>,
    )>
    for Map<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        Unit,
        Cast,
    >
where
    In: MaterializableScalar + FetchCast<f32>,
    Out: MaterializableScalar,
    f32: CastEngineCast<Out>,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        Unit::context(device)
            .begin(input)
            .fetch::<FetchTime, Fetch>()
            .fetch_cast::<f32>()
            .collect::<Time, Packet>()
            .cast::<Out, m![{ Packet } # ({ Symbol<Flit<Out>> })]>()
            .commit_trim::<Kept>()
            .commit_view(place);
    }
}

/// Values can widen on their way, as they do into registers.
impl<
    'a,
    'b,
    const T: Tu,
    D: MaterializableScalar + FetchCast<V>,
    V: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    Unit,
>
    Module<(
        DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, V, Chip, Cluster, Slice, Elem>,
    )>
    for Contramap<
        DmTensor<V, Chip, Cluster, Slice, Elem>,
        Ordered<Packets<Time, Packet, Kept, FetchTime, Fetch>, Unit>,
    >
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (source, place): (
            DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, V, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        Unit::context(device)
            .begin(source)
            .fetch::<FetchTime, Fetch>()
            .fetch_cast::<V>()
            .collect::<Time, Packet>()
            .commit_trim::<Kept>()
            .commit_view(place);
    }
}

impl<
    'a,
    const T: Tu,
    D: MaterializableScalar + FetchCast<V>,
    V: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    Unit,
> Module<DmTensorView<'a, D, Chip, Cluster, Slice, Source>>
    for Contramap<
        DmTensor<V, Chip, Cluster, Slice, Elem>,
        Ordered<Packets<Time, Packet, Kept, FetchTime, Fetch>, Unit>,
    >
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<V, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let mut output = DmTensor::new();
        self.forward(device, (source, output.view_mut()));
        output
    }
}

impl<
    'a,
    D: MaterializableScalar + FetchCast<V>,
    V: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
> Module<DmTensorView<'a, D, Chip, Cluster, Slice, Source>>
    for Contramap<
        VrfTensor<V, Chip, Cluster, Slice, Elem>,
        Ordered<Packets<Time, Packet, Kept, FetchTime, Fetch>, Sub>,
    >
{
    type Output = VrfTensor<V, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<FetchTime, Fetch>()
            .fetch_cast::<V>()
            .collect::<Time, Packet>()
            .to_vrf()
    }
}

impl<
    'a,
    D: MaterializableScalar,
    Lane: M,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
> Module<DmTensorView<'a, D, Chip, Cluster, Slice, Source>>
    for Contramap<
        TrfTensor<D, Chip, Cluster, Slice, Lane, Elem>,
        Ordered<Packets<Time, Packet, Kept, FetchTime, Fetch>, Sub>,
    >
{
    type Output = TrfTensor<D, Chip, Cluster, Slice, Lane, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<FetchTime, Fetch>()
            .collect::<Time, Packet>()
            .to_trf()
    }
}

/// Through the switch on a `route` that the caller names, where the mappings do not decide it. The
/// packets of a fetch leave the switch as `Time`.
impl<
    'a,
    'b,
    const T: Tu,
    D: MaterializableScalar,
    To: M,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    Unit,
>
    Module<(
        DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
        SwitchConfig,
        DmTensorViewMut<'b, D, Chip, Cluster, To, Elem>,
    )>
    for Contramap<
        DmTensor<D, Chip, Cluster, To, Elem>,
        Ordered<Packets<Time, Packet, Kept, FetchTime, Fetch>, Unit>,
    >
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (source, route, place): (
            DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
            SwitchConfig,
            DmTensorViewMut<'b, D, Chip, Cluster, To, Elem>,
        ),
    ) {
        Unit::context(device)
            .begin(source)
            .fetch::<FetchTime, Fetch>()
            .switch::<To, Time>(route)
            .collect::<Time, Packet>()
            .commit_trim::<Kept>()
            .commit_view(place);
    }
}

/// Into a tensor of its own.
impl<
    'a,
    const T: Tu,
    D: MaterializableScalar,
    To: M,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    Unit,
>
    Module<(
        DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
        SwitchConfig,
    )>
    for Contramap<
        DmTensor<D, Chip, Cluster, To, Elem>,
        Ordered<Packets<Time, Packet, Kept, FetchTime, Fetch>, Unit>,
    >
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<D, Chip, Cluster, To, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (source, route): (
            DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
            SwitchConfig,
        ),
    ) -> Self::Output {
        let mut output = DmTensor::new();
        self.forward(device, (source, route, output.view_mut()));
        output
    }
}

/// Fills contraction registers through the switch on a `route` that the caller names.
impl<
    'a,
    D: MaterializableScalar,
    To: M,
    Lane: M,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
>
    Module<(
        DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
        SwitchConfig,
    )>
    for Contramap<
        TrfTensor<D, Chip, Cluster, To, Lane, Elem>,
        Ordered<Packets<Time, Packet, Kept, FetchTime, Fetch>, Sub>,
    >
{
    type Output = TrfTensor<D, Chip, Cluster, To, Lane, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (source, route): (
            DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
            SwitchConfig,
        ),
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<FetchTime, Fetch>()
            .switch::<To, Time>(route)
            .collect::<Time, Packet>()
            .to_trf()
    }
}

/// Fills the first `Row`s of contraction registers, a number known at run time.
impl<
    'a,
    D: MaterializableScalar,
    Lane: M,
    Row: M,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
>
    Module<(
        DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
        Prefix<Row>,
    )>
    for Contramap<
        TrfTensor<D, Chip, Cluster, Slice, Lane, Elem>,
        Ordered<Packets<Time, Packet, Kept, FetchTime, Fetch>, Sub>,
    >
{
    type Output = TrfTensor<D, Chip, Cluster, Slice, Lane, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (source, rows): (
            DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
            Prefix<Row>,
        ),
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<FetchTime, Fetch>()
            .collect::<Time, Packet>()
            .to_trf_prefix::<Row, _, _>(rows.0)
    }
}
