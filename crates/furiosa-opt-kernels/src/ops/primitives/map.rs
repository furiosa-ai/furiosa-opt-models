use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{Narrow, Tag, Widen};
use furiosa_opt_std::prelude::*;

use super::{Float, Lanes, Tags, Words, lanes, words};
use crate::Module;
use crate::ops::primitives::method::{Sub, TensorUnit};
use crate::tensor::map::ConstMapping;

/// A function of every value of a tensor, in one pass of `Unit` that ends in `Dst`. An I32
/// destination maps an I32 tensor, and any other an FP32 stream of its input.
///
/// `Map::<Dst>::on(Sub, |x| x.rsqrt())`
///
/// It reads the source in the order of `Dst`'s elements, or in the [`Packets`](super::Packets) of
/// `Order`.
pub struct Map<Dst, Order = (), Unit = (), F = ()>(
    pub(super) Unit,
    pub(super) F,
    pub(super) PhantomData<fn() -> (Dst, Order)>,
);

impl<Out: Float, Chip: M, Cluster: M, Slice: M, Elem: ConstMapping>
    Map<DmTensor<Out, Chip, Cluster, Slice, Elem>>
{
    pub const fn on<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, (), Unit, F>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Lanes<'l, T, Narrow, Chip, Cluster, Slice, m![{ Elem } / 4], m![{ Elem } % 4]>,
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
        Map(unit, f, PhantomData)
    }
}

impl<'a, const T: Tu, In, Out, Chip, Cluster, Slice, Source, Elem, Unit, F, Stage, Stashed>
    Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, (), Unit, F>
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
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let input = lanes::<_, _, _, _, _, _, Elem>(Unit::context(device), input);
        Out::commit(
            (self.1)(input)
                .0
                .vector_widen_concat::<m![{ Elem } / 8], m![{ Elem } % 8]>()
                .vector_final(),
        )
    }
}

/// The pass that fills registers.
impl<Chip: M, Cluster: M, Slice: M, Elem: ConstMapping>
    Map<VrfTensor<f32, Chip, Cluster, Slice, Elem>>
{
    pub const fn on<F, Stage, Stashed>(
        unit: Sub,
        f: F,
    ) -> Map<VrfTensor<f32, Chip, Cluster, Slice, Elem>, (), Sub, F>
    where
        F: for<'l> Fn(
            Lanes<'l, { Tu::Sub }, Narrow, Chip, Cluster, Slice, m![{ Elem } / 4], m![{ Elem } % 4]>,
        ) -> Lanes<
            'l,
            { Tu::Sub },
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
        Map(unit, f, PhantomData)
    }
}

impl<'a, In, Chip, Cluster, Slice, Source, Elem, F, Stage, Stashed>
    Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Map<VrfTensor<f32, Chip, Cluster, Slice, Elem>, (), Sub, F>
where
    In: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: ConstMapping,
    F: for<'l> Fn(
        Lanes<'l, { Tu::Sub }, Narrow, Chip, Cluster, Slice, m![{ Elem } / 4], m![{ Elem } % 4]>,
    ) -> Lanes<
        'l,
        { Tu::Sub },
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
    type Output = VrfTensor<f32, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let input = lanes::<_, _, _, _, _, _, Elem>(Sub::context(device), input);
        (self.1)(input)
            .0
            .vector_widen_concat::<m![{ Elem } / 8], m![{ Elem } % 8]>()
            .vector_final()
            .to_vrf()
    }
}

impl<Chip: M, Cluster: M, Slice: M, Elem: M> Map<DmTensor<i32, Chip, Cluster, Slice, Elem>> {
    pub const fn on<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Map<DmTensor<i32, Chip, Cluster, Slice, Elem>, (), Unit, (Tags, F)>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Words<'l, T, Tag, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>,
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
        Map(unit, (None, f), PhantomData)
    }

    /// As [`on`](Self::on), each value tagged by the four `comparisons` it passes, for
    /// [`select`](Words::select) and guarded operands.
    pub const fn tagged<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        comparisons: [Cmp<i32>; 4],
        f: F,
    ) -> Map<DmTensor<i32, Chip, Cluster, Slice, Elem>, (), Unit, (Tags, F)>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Words<'l, T, Tag, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>,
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
        Map(unit, (Some(comparisons), f), PhantomData)
    }
}

impl<'a, const T: Tu, Chip, Cluster, Slice, Source, Elem, Unit, F, Stage, Stashed>
    Module<DmTensorView<'a, i32, Chip, Cluster, Slice, Source>>
    for Map<DmTensor<i32, Chip, Cluster, Slice, Elem>, (), Unit, (Tags, F)>
where
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Words<'l, T, Tag, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>,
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
        input: DmTensorView<'a, i32, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let (tags, f) = &self.1;
        let input = words::<_, _, _, _, _, Elem>(Unit::context(device), input, *tags);
        f(input)
            .0
            .vector_final()
            .commit_trim::<m![{ Elem } % 8]>()
            .commit()
    }
}
