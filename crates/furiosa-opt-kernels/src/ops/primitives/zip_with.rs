use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{Narrow, Tag, Way::Way8, Widen, Zipped};
use furiosa_opt_std::prelude::*;

use super::{Float, Lanes, Pairs, Tags, Words, lanes, words};
use crate::Module;
use crate::ops::method::TensorUnit;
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
/// the registers they read fits its 32-line cache.
///
/// `ZipWith::<Dst, Interleave<Outer, Inner>>::on(Main, |pair, held| pair.mul(held, ()).zip_add())`
pub struct Interleave<Outer, Inner = m![1]>(PhantomData<(Outer, Inner)>);

type Time4<Outer, Inner, Elem> = m![{ Outer }, { Inner }, { Elem } % 8 / 4];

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

impl<Out: Float, Chip: M, Cluster: M, Slice: M, Elem: ConstMapping, Outer: M, Inner: M>
    ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner>>
{
    pub const fn on<const T: Tu, Held, Unit, F, Stage>(
        unit: Unit,
        f: F,
    ) -> ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner>, Unit, F>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Pairs<'l, T, Narrow, Chip, Cluster, Slice, Time4<Outer, Inner, Elem>, m![{ Elem } % 4]>,
            Held,
        ) -> Lanes<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            Time4<Outer, Inner, Elem>,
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
    )> for ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner>, Unit, F>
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
        Pairs<'l, T, Narrow, Chip, Cluster, Slice, Time4<Outer, Inner, Elem>, m![{ Elem } % 4]>,
        Held,
    ) -> Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        Time4<Outer, Inner, Elem>,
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
        let pair =
            pairs::<_, _, _, _, _, _, Outer, Inner, Elem>(Unit::context(device), first, second);
        Out::commit(
            (self.1)(pair, held)
                .0
                .vector_widen_concat::<m![{ Outer }, { Inner }], m![{ Elem } % 8]>()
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
    )> for ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner>, Unit, F>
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
        Pairs<'l, T, Narrow, Chip, Cluster, Slice, Time4<Outer, Inner, Elem>, m![{ Elem } % 4]>,
        Held,
    ) -> Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        Time4<Outer, Inner, Elem>,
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
        let pair =
            pairs::<_, _, _, _, _, _, Outer, Inner, Elem>(Unit::context(device), first, second);
        let stream = (self.1)(pair, held)
            .0
            .vector_widen_concat::<m![{ Outer }, { Inner }], m![{ Elem } % 8]>()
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
>(
    unit: &'l mut TuContext<T>,
    first: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
    second: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
) -> Pairs<'l, T, Narrow, Chip, Cluster, Slice, Time4<Outer, Inner, Elem>, m![{ Elem } % 4]> {
    Pairs(
        unit.begin_interleaved::<Term, _, _, _, _, _>(first, second)
            .fetch::<m![{ Outer }, Term, { Inner }], m![{ Elem } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Outer }, Term, { Inner }], m![{ Elem } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![{ Outer }, { Inner }]>()
            .vector_narrow_split::<Time4<Outer, Inner, Elem>, m![{ Elem } % 4]>(),
    )
}
