use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{Narrow, Tag, VeOrder::IntraFirst, Way::Way8, Widen, Zipped};
use furiosa_opt_std::prelude::*;

use super::{Float, Lanes, Pairs, Prefix, Tags, Words, lanes, words};
use crate::Module;
use crate::ops::primitives::method::TensorUnit;
use crate::tensor::map::ConstMapping;

/// A function of the values of two tensors at the same place, in one pass of `Unit` that ends in
/// `Dst`. The second tensor, or several, lies in registers; under `Order = Interleave<..>` two
/// tensors stream from data memory.
///
/// `ZipWith::<Dst>::on(Main, |x, held| x.mul(held))`
pub struct ZipWith<Dst, Order = (), Unit = (), F = ()>(
    pub(super) Unit,
    pub(super) F,
    pub(super) PhantomData<fn() -> (Dst, Order)>,
);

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

/// A stage function that takes and returns packets of eight, of a source it reads as `As`.
pub struct OfEights<F, As = f32>(F, PhantomData<As>);

type Time4<Outer, Inner, Elem, const WIDTH: usize = 8> =
    m![{ Outer }, { Inner }, { Elem } % { WIDTH } / 4];
type Time8<Outer, Inner, Elem, const WIDTH: usize> =
    m![{ Outer }, { Inner }, { Elem } % { WIDTH } / 8];

/// The two streams, before any stage.
type Eights<'l, const T: Tu, Chip, Cluster, Slice, Time, Elem, As> =
    Pairs<'l, T, Tag, Chip, Cluster, Slice, Time, m![{ Elem } % 8], As, { Way8 }>;

/// The two tensors of a pass that reads them in turn.
#[derive(Debug, Clone)]
pub(crate) struct Term;

impl AxisName for Term {
    const NAME: Ident = Ident::new("Term");
    const SIZE: usize = 2;
}

impl<Out: Float, Chip: M, Cluster: M, Slice: M, Elem: ConstMapping>
    ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>>
{
    pub const fn on<const T: Tu, Held, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, (), Unit, F>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Lanes<'l, T, Narrow, Chip, Cluster, Slice, m![{ Elem } / 4], m![{ Elem } % 4]>,
            Held,
        ) -> Lanes<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            m![{ Elem } / 4],
            m![{ Elem } % 4],
            f32,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(unit, f, PhantomData)
    }
}

impl<'a, const T: Tu, In, Out, Chip, Cluster, Slice, Source, Elem, Held, Unit, F, Stage, Stashed>
    Module<(DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Held)>
    for ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, (), Unit, F>
where
    In: Float,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: ConstMapping,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Lanes<'l, T, Narrow, Chip, Cluster, Slice, m![{ Elem } / 4], m![{ Elem } % 4]>,
        Held,
    ) -> Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        m![{ Elem } / 4],
        m![{ Elem } % 4],
        f32,
        Stashed,
    >,
    Stage: stage::Stage + stage::CanTransitionTo<Widen>,
    Stashed: StashState,
{
    type Output = DmTensor<Out, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (input, held): (DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Held),
    ) -> Self::Output {
        let input = lanes::<_, _, _, _, _, _, Elem>(Unit::context(device), input);
        Out::commit(
            (self.1)(input, held)
                .0
                .vector_widen_concat::<m![{ Elem } / 8], m![{ Elem } % 8]>()
                .vector_final(),
        )
    }
}

/// Into a part of a tensor, whose elements `Place` are those of `Dst`.
impl<
    'a,
    'b,
    const T: Tu,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Held,
    Place,
    Unit,
    F,
    Stage,
    Stashed,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        Held,
        DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Place>,
    )> for ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, (), Unit, F>
where
    In: Float,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: ConstMapping,
    Place: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Lanes<'l, T, Narrow, Chip, Cluster, Slice, m![{ Elem } / 4], m![{ Elem } % 4]>,
        Held,
    ) -> Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        m![{ Elem } / 4],
        m![{ Elem } % 4],
        f32,
        Stashed,
    >,
    Stage: stage::Stage + stage::CanTransitionTo<Widen>,
    Stashed: StashState,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, held, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            Held,
            DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Place>,
        ),
    ) {
        let input = lanes::<_, _, _, _, _, _, Elem>(Unit::context(device), input);
        let stream = (self.1)(input, held)
            .0
            .vector_widen_concat::<m![{ Elem } / 8], m![{ Elem } % 8]>()
            .vector_final();
        Out::commit_view(stream, place);
    }
}

impl<Chip: M, Cluster: M, Slice: M, Elem: M> ZipWith<DmTensor<i32, Chip, Cluster, Slice, Elem>> {
    pub const fn on<const T: Tu, Held, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> ZipWith<DmTensor<i32, Chip, Cluster, Slice, Elem>, (), Unit, (Tags, F)>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Words<'l, T, Tag, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>,
            Held,
        ) -> Words<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            m![{ Elem } / 8],
            m![{ Elem } % 8],
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(unit, (None, f), PhantomData)
    }

    /// As [`on`](Self::on), each value of the stream tagged by the four `comparisons` it passes, for
    /// [`select`](Words::select) and guarded operands.
    pub const fn tagged<const T: Tu, Held, Unit, F, Stage, Stashed>(
        unit: Unit,
        comparisons: [Cmp<i32>; 4],
        f: F,
    ) -> ZipWith<DmTensor<i32, Chip, Cluster, Slice, Elem>, (), Unit, (Tags, F)>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Words<'l, T, Tag, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>,
            Held,
        ) -> Words<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            m![{ Elem } / 8],
            m![{ Elem } % 8],
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        ZipWith(unit, (Some(comparisons), f), PhantomData)
    }
}

impl<'a, const T: Tu, Chip, Cluster, Slice, Source, Elem, Held, Unit, F, Stage, Stashed>
    Module<(DmTensorView<'a, i32, Chip, Cluster, Slice, Source>, Held)>
    for ZipWith<DmTensor<i32, Chip, Cluster, Slice, Elem>, (), Unit, (Tags, F)>
where
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Words<'l, T, Tag, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>,
        Held,
    ) -> Words<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        m![{ Elem } / 8],
        m![{ Elem } % 8],
        Stashed,
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Output = DmTensor<i32, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (input, held): (DmTensorView<'a, i32, Chip, Cluster, Slice, Source>, Held),
    ) -> Self::Output {
        let (tags, f) = &self.1;
        let input = words::<_, _, _, _, _, Elem>(Unit::context(device), input, *tags);
        f(input, held)
            .0
            .vector_final()
            .commit_trim::<m![{ Elem } % 8]>()
            .commit()
    }
}

impl<
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Elem: ConstMapping,
    Outer: M,
    Inner: M,
    const WIDTH: usize,
> ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner, WIDTH>>
{
    pub const fn on<const T: Tu, Held, Unit, F, Stage>(
        unit: Unit,
        f: F,
    ) -> ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner, WIDTH>, Unit, F>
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
                Time4<Outer, Inner, Elem, WIDTH>,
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
            Time4<Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 4],
            f32,
            Fresh,
            Zipped,
        >,
        Stage: stage::Stage,
    {
        ZipWith(unit, f, PhantomData)
    }
}

impl<
    'a,
    'b,
    const T: Tu,
    const WIDTH: usize,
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
    Stage,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
        Held,
    )>
    for ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner, WIDTH>, Unit, F>
where
    In: Float,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: ConstMapping,
    Outer: M,
    Inner: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Pairs<
            'l,
            T,
            Narrow,
            Chip,
            Cluster,
            Slice,
            Time4<Outer, Inner, Elem, WIDTH>,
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
        Time4<Outer, Inner, Elem, WIDTH>,
        m![{ Elem } % 4],
        f32,
        Fresh,
        Zipped,
    >,
    Stage: stage::Stage + stage::CanTransitionTo<Widen>,
{
    type Output = DmTensor<Out, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (first, second, held): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
            Held,
        ),
    ) -> Self::Output {
        let pair = pairs::<_, _, _, _, _, _, Outer, Inner, Elem, WIDTH>(
            Unit::context(device),
            first,
            second,
        );
        Out::commit(
            (self.1)(pair, held)
                .0
                .vector_widen_concat::<Time8<Outer, Inner, Elem, WIDTH>, m![{ Elem } % 8]>()
                .vector_final(),
        )
    }
}

/// Into a part of a tensor, whose elements `Place` are those of `Dst`.
impl<
    'a,
    'b,
    'c,
    const T: Tu,
    const WIDTH: usize,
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
    Place,
    Unit,
    F,
    Stage,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
        Held,
        DmTensorViewMut<'c, Out, Chip, Cluster, Slice, Place>,
    )>
    for ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner, WIDTH>, Unit, F>
where
    In: Float,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: ConstMapping,
    Outer: M,
    Inner: M,
    Place: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Pairs<
            'l,
            T,
            Narrow,
            Chip,
            Cluster,
            Slice,
            Time4<Outer, Inner, Elem, WIDTH>,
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
        Time4<Outer, Inner, Elem, WIDTH>,
        m![{ Elem } % 4],
        f32,
        Fresh,
        Zipped,
    >,
    Stage: stage::Stage + stage::CanTransitionTo<Widen>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (first, second, held, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
            Held,
            DmTensorViewMut<'c, Out, Chip, Cluster, Slice, Place>,
        ),
    ) {
        let pair = pairs::<_, _, _, _, _, _, Outer, Inner, Elem, WIDTH>(
            Unit::context(device),
            first,
            second,
        );
        let stream = (self.1)(pair, held)
            .0
            .vector_widen_concat::<Time8<Outer, Inner, Elem, WIDTH>, m![{ Elem } % 8]>()
            .vector_final();
        Out::commit_view(stream, place);
    }
}

impl<Chip: M, Cluster: M, Slice: M, Elem: M, Outer: M, Inner: M>
    ZipWith<DmTensor<i32, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner>>
{
    pub const fn on<const T: Tu, Held, Unit, F, Stage>(
        unit: Unit,
        f: F,
    ) -> ZipWith<DmTensor<i32, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner>, Unit, F>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Pairs<
                'l,
                T,
                Tag,
                Chip,
                Cluster,
                Slice,
                m![{ Outer }, { Inner }],
                m![{ Elem } % 8],
                i32,
                { Way8 },
            >,
            Held,
        ) -> Words<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            m![{ Outer }, { Inner }],
            m![{ Elem } % 8],
            Fresh,
            Zipped,
        >,
        Stage: stage::Stage,
    {
        ZipWith(unit, f, PhantomData)
    }
}

impl<'a, 'b, const T: Tu, Chip, Cluster, Slice, Source, Elem, Outer, Inner, Held, Unit, F, Stage>
    Module<(
        DmTensorView<'a, i32, Chip, Cluster, Slice, Source>,
        DmTensorView<'b, i32, Chip, Cluster, Slice, Source>,
        Held,
    )> for ZipWith<DmTensor<i32, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner>, Unit, F>
where
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Outer: M,
    Inner: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Pairs<
            'l,
            T,
            Tag,
            Chip,
            Cluster,
            Slice,
            m![{ Outer }, { Inner }],
            m![{ Elem } % 8],
            i32,
            { Way8 },
        >,
        Held,
    ) -> Words<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        m![{ Outer }, { Inner }],
        m![{ Elem } % 8],
        Fresh,
        Zipped,
    >,
    Stage: stage::Stage,
{
    type Output = DmTensor<i32, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (first, second, held): (
            DmTensorView<'a, i32, Chip, Cluster, Slice, Source>,
            DmTensorView<'b, i32, Chip, Cluster, Slice, Source>,
            Held,
        ),
    ) -> Self::Output {
        let pair = Pairs(
            Unit::context(device)
                .begin_interleaved::<Term, _, _, _, _, _>(first, second)
                .fetch::<m![{ Outer }, Term, { Inner }], m![{ Elem } % 8]>()
                .collect::<m![{ Outer }, Term, { Inner }], m![{ Elem } % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Term, m![{ Outer }, { Inner }]>(),
        );
        (self.1)(pair, held)
            .0
            .vector_final()
            .commit_trim::<m![{ Elem } % 8]>()
            .commit()
    }
}

fn pairs<
    'l,
    const T: Tu,
    In: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Outer: M,
    Inner: M,
    Elem: ConstMapping,
    const WIDTH: usize,
>(
    unit: &'l mut TuContext<T>,
    first: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
    second: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
) -> Pairs<'l, T, Narrow, Chip, Cluster, Slice, Time4<Outer, Inner, Elem, WIDTH>, m![{ Elem } % 4]>
{
    Pairs(
        interleaved::<_, _, f32, _, _, _, _, Outer, Inner, Elem, WIDTH>(unit, first, second)
            .0
            .vector_narrow_split(),
    )
}

fn interleaved<
    'l,
    const T: Tu,
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Outer: M,
    Inner: M,
    Elem: M,
    const WIDTH: usize,
>(
    unit: &'l mut TuContext<T>,
    first: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
    second: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
) -> Eights<'l, T, Chip, Cluster, Slice, Time8<Outer, Inner, Elem, WIDTH>, Elem, As> {
    Pairs(
        unit.begin_interleaved::<Term, _, _, _, _, _>(first, second)
            .fetch::<m![{ Outer }, Term, { Inner }], m![{ Elem } % { WIDTH }]>()
            .fetch_cast::<As>()
            .collect::<m![{ Outer }, Term, { Inner }, { Elem } % { WIDTH } / 8], m![{ Elem } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, Time8<Outer, Inner, Elem, WIDTH>>(),
    )
}

impl<Out: Float, Chip: M, Cluster: M, Slice: M, Elem: M, Outer: M, Inner: M, const WIDTH: usize>
    ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner, WIDTH>>
{
    /// As [`on`](Self::on), over packets of eight.
    pub const fn eights<const T: Tu, Held, Unit, F, Stage, Stashed, Context>(
        unit: Unit,
        f: F,
    ) -> ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Interleave<Outer, Inner, WIDTH>,
        Unit,
        OfEights<F, f32>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Eights<'l, T, Chip, Cluster, Slice, Time8<Outer, Inner, Elem, WIDTH>, Elem, f32>,
            Held,
        ) -> Lanes<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            Time8<Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            f32,
            Stashed,
            Context,
            { IntraFirst },
            { Way8 },
        >,
        Stage: stage::Stage,
        Stashed: StashState,
        Context: stage::Commitable,
    {
        ZipWith(unit, OfEights(f, PhantomData), PhantomData)
    }

    /// `f` of an I32 source, in packets of eight, which it joins in an FP32 stream.
    pub const fn words<const T: Tu, Held, Unit, F, Stage, Stashed, Context>(
        unit: Unit,
        f: F,
    ) -> ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Interleave<Outer, Inner, WIDTH>,
        Unit,
        OfEights<F, i32>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Eights<'l, T, Chip, Cluster, Slice, Time8<Outer, Inner, Elem, WIDTH>, Elem, i32>,
            Held,
        ) -> Lanes<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            Time8<Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            f32,
            Stashed,
            Context,
            { IntraFirst },
            { Way8 },
        >,
        Stage: stage::Stage,
        Stashed: StashState,
        Context: stage::Commitable,
    {
        ZipWith(unit, OfEights(f, PhantomData), PhantomData)
    }
}

impl<
    'a,
    'b,
    'p,
    const T: Tu,
    const WIDTH: usize,
    In,
    As,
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
    Stage,
    Stashed,
    Context,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
        Held,
        DmTensorViewMut<'p, Out, Chip, Cluster, Slice, Elem>,
    )>
    for ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Interleave<Outer, Inner, WIDTH>,
        Unit,
        OfEights<F, As>,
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
    Outer: M,
    Inner: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Eights<'l, T, Chip, Cluster, Slice, Time8<Outer, Inner, Elem, WIDTH>, Elem, As>,
        Held,
    ) -> Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        Time8<Outer, Inner, Elem, WIDTH>,
        m![{ Elem } % 8],
        f32,
        Stashed,
        Context,
        { IntraFirst },
        { Way8 },
    >,
    Stage: stage::Stage,
    Stashed: StashState,
    Context: stage::Commitable,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (first, second, held, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
            Held,
            DmTensorViewMut<'p, Out, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        let pair = interleaved::<_, _, _, _, _, _, _, Outer, Inner, Elem, WIDTH>(
            Unit::context(device),
            first,
            second,
        );
        let stream = (self.1.0)(pair, held).0.vector_final();
        Out::trim::<_, _, _, _, _, _, _, m![{ Elem } % 8]>(stream).commit_view(place);
    }
}

/// The first `Row`s of `Outer`, a number known at run time. The others keep their values.
/// The place names its slices and elements itself, as a tile of a larger tensor does.
impl<
    'a,
    'b,
    'p,
    const T: Tu,
    const WIDTH: usize,
    In,
    As,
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
    Stage,
    Stashed,
    Context,
    Row,
    To,
    Place,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
        Held,
        DmTensorViewMut<'p, Out, Chip, Cluster, To, Place>,
        Prefix<Row>,
    )>
    for ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Interleave<Outer, Inner, WIDTH>,
        Unit,
        OfEights<F, As>,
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
    Outer: M,
    Inner: M,
    Row: M,
    To: M,
    Place: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Eights<'l, T, Chip, Cluster, Slice, Time8<Outer, Inner, Elem, WIDTH>, Elem, As>,
        Held,
    ) -> Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        Time8<Outer, Inner, Elem, WIDTH>,
        m![{ Elem } % 8],
        f32,
        Stashed,
        Context,
        { IntraFirst },
        { Way8 },
    >,
    Stage: stage::Stage,
    Stashed: StashState,
    Context: stage::Commitable,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (first, second, held, place, rows): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
            Held,
            DmTensorViewMut<'p, Out, Chip, Cluster, To, Place>,
            Prefix<Row>,
        ),
    ) {
        let pair = interleaved::<_, _, _, _, _, _, _, Outer, Inner, Elem, WIDTH>(
            Unit::context(device),
            first,
            second,
        );
        let stream = (self.1.0)(pair, held).0.vector_final();
        Out::trim::<_, _, _, _, _, _, _, m![{ Elem } % 8]>(stream)
            .commit_prefix::<Row, _, _>(place, rows.0);
    }
}

impl<
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Elem: M,
    Axis,
    Outer: M,
    Inner: M,
    const WIDTH: usize,
    Copied,
> ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Unzip<Axis, Outer, Inner, WIDTH, Copied>>
{
    /// `f` of the two FP32 streams, in packets of eight.
    pub const fn eights<const T: Tu, Unit, F, Stage, Stashed, Context>(
        unit: Unit,
        f: F,
    ) -> ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Unzip<Axis, Outer, Inner, WIDTH, Copied>,
        Unit,
        OfEights<F, f32>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Eights<'l, T, Chip, Cluster, Slice, Time8<Outer, Inner, Elem, WIDTH>, Elem, f32>,
        ) -> Lanes<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            Time8<Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            f32,
            Stashed,
            Context,
            { IntraFirst },
            { Way8 },
        >,
        Stage: stage::Stage,
        Stashed: StashState,
        Context: stage::Commitable,
    {
        ZipWith(unit, OfEights(f, PhantomData), PhantomData)
    }

    /// `f` of an I32 source, in packets of eight, which it joins in an FP32 stream.
    pub const fn words<const T: Tu, Unit, F, Stage, Stashed, Context>(
        unit: Unit,
        f: F,
    ) -> ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Unzip<Axis, Outer, Inner, WIDTH, Copied>,
        Unit,
        OfEights<F, i32>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Eights<'l, T, Chip, Cluster, Slice, Time8<Outer, Inner, Elem, WIDTH>, Elem, i32>,
        ) -> Lanes<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            Time8<Outer, Inner, Elem, WIDTH>,
            m![{ Elem } % 8],
            f32,
            Stashed,
            Context,
            { IntraFirst },
            { Way8 },
        >,
        Stage: stage::Stage,
        Stashed: StashState,
        Context: stage::Commitable,
    {
        ZipWith(unit, OfEights(f, PhantomData), PhantomData)
    }
}

impl<
    'a,
    'p,
    const T: Tu,
    const WIDTH: usize,
    In,
    As,
    Out,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Outer,
    Inner,
    Axis,
    Unit,
    F,
    Stage,
    Stashed,
    Context,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'p, Out, Chip, Cluster, Slice, Elem>,
    )>
    for ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Unzip<Axis, Outer, Inner, WIDTH>,
        Unit,
        OfEights<F, As>,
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
    Outer: M,
    Inner: M,
    Axis: AxisName,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Eights<'l, T, Chip, Cluster, Slice, Time8<Outer, Inner, Elem, WIDTH>, Elem, As>,
    ) -> Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        Time8<Outer, Inner, Elem, WIDTH>,
        m![{ Elem } % 8],
        f32,
        Stashed,
        Context,
        { IntraFirst },
        { Way8 },
    >,
    Stage: stage::Stage,
    Stashed: StashState,
    Context: stage::Commitable,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (source, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'p, Out, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        let pair = Pairs(
            Unit::context(device)
                .begin(source)
                .fetch::<m![{ Outer }, Axis, { Inner }], m![{ Elem } % { WIDTH }]>()
                .fetch_cast::<As>()
                .collect::<m![{ Outer }, Axis, { Inner }, { Elem } % { WIDTH } / 8], m![{ Elem } % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Axis, Time8<Outer, Inner, Elem, WIDTH>>(),
        );
        let stream = (self.1.0)(pair).0.vector_final();
        Out::trim::<_, _, _, _, _, _, _, m![{ Elem } % 8]>(stream).commit_view(place);
    }
}

impl<
    'a,
    'p,
    const T: Tu,
    const WIDTH: usize,
    In,
    As,
    Out,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Outer,
    Inner,
    Axis,
    Copied,
    Unit,
    F,
    Stage,
    Stashed,
    Context,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'p, Out, Chip, Cluster, Slice, Elem>,
    )>
    for ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Unzip<Axis, Outer, Inner, WIDTH, Symbol<Copied>>,
        Unit,
        OfEights<F, As>,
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
    Outer: M,
    Inner: M,
    Axis: AxisName,
    Copied: AxisName,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Eights<'l, T, Chip, Cluster, Slice, Time8<Outer, Inner, Elem, WIDTH>, Elem, As>,
    ) -> Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        Time8<Outer, Inner, Elem, WIDTH>,
        m![{ Elem } % 8],
        f32,
        Stashed,
        Context,
        { IntraFirst },
        { Way8 },
    >,
    Stage: stage::Stage,
    Stashed: StashState,
    Context: stage::Commitable,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (source, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'p, Out, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        let pair = Pairs(
            Unit::context(device)
                .begin_interleaved::<Copied, _, _, _, _, _>(source.clone(), source)
                .fetch::<m![{ Outer }, Axis, { Inner }], m![{ Elem } % { WIDTH }]>()
                .fetch_cast::<As>()
                .collect::<m![{ Outer }, Axis, { Inner }, { Elem } % { WIDTH } / 8], m![{ Elem } % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Axis, Time8<Outer, Inner, Elem, WIDTH>>(),
        );
        let stream = (self.1.0)(pair).0.vector_final();
        Out::trim::<_, _, _, _, _, _, _, m![{ Elem } % 8]>(stream).commit_view(place);
    }
}

/// Into a tensor of its own.
impl<
    'a,
    'b,
    const WIDTH: usize,
    In,
    As,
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
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
        Held,
    )>
    for ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Interleave<Outer, Inner, WIDTH>,
        Unit,
        OfEights<F, As>,
    >
where
    In: MaterializableScalar,
    Out: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    for<'p> Self: Module<
            (
                DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
                DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
                Held,
                DmTensorViewMut<'p, Out, Chip, Cluster, Slice, Elem>,
            ),
            Output = (),
        >,
{
    type Output = DmTensor<Out, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (first, second, held): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
            Held,
        ),
    ) -> Self::Output {
        let mut output = DmTensor::new();
        self.forward(device, (first, second, held, output.view_mut()));
        output
    }
}

/// Into a tensor of its own.
impl<
    'a,
    const WIDTH: usize,
    In,
    As,
    Out,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Outer,
    Inner,
    Axis,
    Copied,
    Unit,
    F,
> Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Unzip<Axis, Outer, Inner, WIDTH, Copied>,
        Unit,
        OfEights<F, As>,
    >
where
    In: MaterializableScalar,
    Out: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    for<'p> Self: Module<
            (
                DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
                DmTensorViewMut<'p, Out, Chip, Cluster, Slice, Elem>,
            ),
            Output = (),
        >,
{
    type Output = DmTensor<Out, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let mut output = DmTensor::new();
        self.forward(device, (source, output.view_mut()));
        output
    }
}

impl<
    'a,
    'b,
    'p,
    const T: Tu,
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
    Stage,
>
    Module<(
        DmTensorView<'a, i32, Chip, Cluster, Slice, Source>,
        DmTensorView<'b, i32, Chip, Cluster, Slice, Source>,
        Held,
        DmTensorViewMut<'p, i32, Chip, Cluster, Slice, Elem>,
    )> for ZipWith<DmTensor<i32, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner>, Unit, F>
where
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Outer: M,
    Inner: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Pairs<
            'l,
            T,
            Tag,
            Chip,
            Cluster,
            Slice,
            m![{ Outer }, { Inner }],
            m![{ Elem } % 8],
            i32,
            { Way8 },
        >,
        Held,
    ) -> Words<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        m![{ Outer }, { Inner }],
        m![{ Elem } % 8],
        Fresh,
        Zipped,
    >,
    Stage: stage::Stage,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (first, second, held, place): (
            DmTensorView<'a, i32, Chip, Cluster, Slice, Source>,
            DmTensorView<'b, i32, Chip, Cluster, Slice, Source>,
            Held,
            DmTensorViewMut<'p, i32, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        let pair = Pairs(
            Unit::context(device)
                .begin_interleaved::<Term, _, _, _, _, _>(first, second)
                .fetch::<m![{ Outer }, Term, { Inner }], m![{ Elem } % 8]>()
                .collect::<m![{ Outer }, Term, { Inner }], m![{ Elem } % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Term, m![{ Outer }, { Inner }]>(),
        );
        (self.1)(pair, held)
            .0
            .vector_final()
            .commit_trim::<m![{ Elem } % 8]>()
            .commit_view(place);
    }
}
