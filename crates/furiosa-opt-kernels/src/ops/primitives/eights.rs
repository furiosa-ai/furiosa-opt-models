//! The stages of a pass that take packets of eight: tags and bits before the arithmetic, which is
//! four lanes wide, and bounds after it.
//!
//! `ZipWith::<Dst>::eights(Main, |x, (seen, top)| x.tagged(seen).narrow().sub(top).exp().widen())`

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::VeOrder;
use furiosa_opt_std::prelude::stage::Way::{Way4, Way8};
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, Clip, Fxp, Logic, Narrow, Standalone, Tag, VeOrder::IntraFirst, Widen, Zipped,
};
use furiosa_opt_std::prelude::*;

use super::zip_with::Term;
use super::{Float, Interleave, Lanes, Map, Pairs, Tags, Words, ZipWith, words};
use crate::Module;
use crate::ops::method::{Main, TensorUnit};
use crate::tensor::mapping::Packet;

/// `Time` packets of eight FP32 values, before the pass tags them.
pub struct Eights<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>(
    VectorInitTensor<'l, T, f32, Chip, Cluster, Slice, Time, Packet>,
);

/// FP32 [`Lanes`] eight wide.
pub type Wide<'l, const T: Tu, Stage, Chip, Cluster, Slice, Time, Packet, Stashed = Fresh> = Lanes<
    'l,
    T,
    Stage,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    f32,
    Stashed,
    Standalone,
    { IntraFirst },
    { Way8 },
>;

impl<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    Eights<'l, T, Chip, Cluster, Slice, Time, Packet>
{
    /// The stream under no tag.
    pub fn plain(self) -> Wide<'l, T, Tag, Chip, Cluster, Slice, Time, Packet> {
        Lanes(self.0.vector_intra_slice_tag(TagMode::Zero))
    }

    /// Each value tagged by the four `comparisons` it passes, for guarded operands.
    pub fn compared(
        self,
        comparisons: [Cmp<f32>; 4],
    ) -> Wide<'l, T, Tag, Chip, Cluster, Slice, Time, Packet> {
        Lanes(
            self.0
                .vector_intra_slice_tag(TagMode::Comparison(comparisons)),
        )
    }

    /// Each value under the tag that `tags` holds at its place.
    pub fn tagged<Element: M>(
        self,
        tags: &VrfTensor<i4, Chip, Cluster, Slice, Element>,
    ) -> Wide<'l, T, Tag, Chip, Cluster, Slice, Time, Packet> {
        Lanes(self.0.vector_tagged(tags))
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
> Wide<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Stashed>
{
    /// The bits of every value, for the I32 operators.
    pub fn bits(self) -> Words<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Stashed> {
        Lanes(self.0.vector_reinterpret())
    }

    pub fn and<Operand>(
        self,
        operand: Operand,
    ) -> Wide<'l, T, Logic, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Stage: CanTransitionTo<Logic>,
        Operand: IntoBranchedOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, f32, { Way8 }>,
    {
        Lanes(self.0.vector_logic(LogicBinaryOpF32::BitAnd, operand))
    }

    /// The packets in halves, as the arithmetic takes them.
    pub fn narrow(
        self,
    ) -> Lanes<
        'l,
        T,
        Narrow,
        Chip,
        Cluster,
        Slice,
        m![{ Time }, { Packet } / 4],
        m![{ Packet } % 4],
        f32,
        Stashed,
    >
    where
        Stage: CanTransitionTo<Narrow>,
    {
        Lanes(self.0.vector_narrow_split())
    }

    /// The first four of every packet, where the others are padding.
    pub fn first(
        self,
    ) -> Lanes<'l, T, Narrow, Chip, Cluster, Slice, Time, m![{ Packet } % 4], f32, Stashed>
    where
        Stage: CanTransitionTo<Narrow>,
    {
        Lanes(self.0.vector_narrow_trim())
    }

    /// The greater of every value and `operand`.
    pub fn max<Operand>(
        self,
        operand: Operand,
    ) -> Wide<'l, T, Clip, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Stage: CanTransitionTo<Clip>,
        Operand: IntoBranchedOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, f32, { Way8 }>,
    {
        Lanes(self.0.vector_clip(ClipBinaryOpF32::Max, operand))
    }

    /// The lesser of every value and `operand`.
    pub fn min<Operand>(
        self,
        operand: Operand,
    ) -> Wide<'l, T, Clip, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Stage: CanTransitionTo<Clip>,
        Operand: IntoBranchedOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, f32, { Way8 }>,
    {
        Lanes(self.0.vector_clip(ClipBinaryOpF32::Min, operand))
    }

    /// A sum after the arithmetic, whose own adder may be taken.
    pub fn plus<Operand>(
        self,
        operand: Operand,
    ) -> Wide<'l, T, Clip, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Stage: CanTransitionTo<Clip>,
        Operand: IntoBranchedOperand<f32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, f32, { Way8 }>,
    {
        Lanes(self.0.vector_clip(ClipBinaryOpF32::Add, operand))
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
    const ORDER: VeOrder,
>
    Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        m![{ Time }, { Packet } / 4],
        m![{ Packet } % 4],
        f32,
        Stashed,
        Standalone,
        ORDER,
        { Way4 },
    >
{
    /// Undoes [`narrow`](Wide::narrow).
    #[allow(clippy::type_complexity)]
    pub fn widen(
        self,
    ) -> Lanes<
        'l,
        T,
        Widen,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        f32,
        Stashed,
        Standalone,
        ORDER,
        { Way8 },
    > {
        Lanes(self.0.vector_widen_concat())
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
    const ORDER: VeOrder,
>
    Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        Time,
        m![{ Packet } % 4],
        f32,
        Stashed,
        Standalone,
        ORDER,
        { Way4 },
    >
{
    /// Undoes [`first`](Wide::first).
    #[allow(clippy::type_complexity)]
    pub fn pad(
        self,
    ) -> Lanes<
        'l,
        T,
        Widen,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        f32,
        Stashed,
        Standalone,
        ORDER,
        { Way8 },
    > {
        Lanes(self.0.vector_widen_pad())
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
> Words<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Stashed>
{
    /// The values that the bits spell.
    pub fn floats(self) -> Wide<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, Stashed> {
        Lanes(self.0.vector_reinterpret())
    }

    /// A sum that stops at the ends of I32.
    pub fn add_sat<Operand>(
        self,
        operand: Operand,
    ) -> Words<'l, T, Fxp, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Stage: CanTransitionTo<Fxp>,
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::AddFxpSat, operand))
    }

    /// A difference that stops at the ends of I32.
    pub fn sub_sat<Operand>(
        self,
        operand: Operand,
    ) -> Words<'l, T, Fxp, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Stage: CanTransitionTo<Fxp>,
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Lanes(self.0.vector_fxp(FxpBinaryOp::SubFxpSat, operand))
    }

    pub fn max<Operand>(
        self,
        operand: Operand,
    ) -> Words<'l, T, Clip, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Stage: CanTransitionTo<Clip>,
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Lanes(self.0.vector_clip(ClipBinaryOpI32::Max, operand))
    }

    pub fn min<Operand>(
        self,
        operand: Operand,
    ) -> Words<'l, T, Clip, Chip, Cluster, Slice, Time, Packet, Operand::Next>
    where
        Stage: CanTransitionTo<Clip>,
        Operand: IntoBranchedOperand<i32, VeTensorShape<Chip, Cluster, Slice, Time, Packet>>
            + StashTransition<Stashed, i32, { Way8 }>,
    {
        Lanes(self.0.vector_clip(ClipBinaryOpI32::Min, operand))
    }
}

/// A stage function that takes and returns packets of eight.
pub struct OfEights<F>(F);

impl<Out: Float, Chip: M, Cluster: M, Slice: M, Elem: M>
    ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>>
{
    /// As [`on`](Self::on), over packets of eight, which the stage function tags first.
    pub const fn eights<const T: Tu, Held, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, (), Unit, OfEights<F>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Eights<'l, T, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>,
            Held,
        ) -> Wide<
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
        ZipWith(unit, OfEights(f), PhantomData)
    }
}

impl<'a, const T: Tu, In, Out, Chip, Cluster, Slice, Source, Elem, Held, Unit, F, Stage, Stashed>
    Module<(DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Held)>
    for ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, (), Unit, OfEights<F>>
where
    In: MaterializableScalar + FetchCast<f32>,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Eights<'l, T, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>,
        Held,
    ) -> Wide<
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
    type Output = DmTensor<Out, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (input, held): (DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Held),
    ) -> Self::Output {
        let input = eights::<_, _, _, _, _, _, Elem>(Unit::context(device), input);
        Out::commit((self.1.0)(input, held).0.vector_final())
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
    )> for ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, (), Unit, OfEights<F>>
where
    In: MaterializableScalar + FetchCast<f32>,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Place: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Eights<'l, T, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>,
        Held,
    ) -> Wide<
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
        let input = eights::<_, _, _, _, _, _, Elem>(Unit::context(device), input);
        Out::commit_view((self.1.0)(input, held).0.vector_final(), place);
    }
}

/// Two FP32 streams of one pass, eight lanes wide.
type WidePairs<'l, const T: Tu, Chip, Cluster, Slice, Time, Packet> =
    Pairs<'l, T, Tag, Chip, Cluster, Slice, Time, Packet, f32, { Way8 }>;

/// The one stream that two of a [`WidePairs`] join in.
type WideJoined<'l, const T: Tu, Stage, Chip, Cluster, Slice, Time, Packet> = Lanes<
    'l,
    T,
    Stage,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    f32,
    Fresh,
    Zipped,
    { IntraFirst },
    { Way8 },
>;

impl<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    WidePairs<'l, T, Chip, Cluster, Slice, Time, Packet>
{
    /// A sum on the eight lanes past the arithmetic, in half the time of
    /// [`zip_add`](Pairs::zip_add).
    pub fn zip_plus(self) -> WideJoined<'l, T, Clip, Chip, Cluster, Slice, Time, Packet> {
        Lanes(self.0.vector_clip_zip(ClipBinaryOpF32::Add))
    }

    pub fn zip_and(self) -> WideJoined<'l, T, Logic, Chip, Cluster, Slice, Time, Packet> {
        Lanes(self.0.vector_logic_zip(LogicBinaryOpF32::BitAnd))
    }

    pub fn zip_or(self) -> WideJoined<'l, T, Logic, Chip, Cluster, Slice, Time, Packet> {
        Lanes(self.0.vector_logic_zip(LogicBinaryOpF32::BitOr))
    }
}

impl<Out: Float, Chip: M, Cluster: M, Slice: M, Elem: M, Outer: M, Inner: M>
    ZipWith<DmTensor<Out, Chip, Cluster, Slice, Elem>, Interleave<Outer, Inner>>
{
    /// As [`on`](Self::on), over packets of eight.
    pub const fn eights<const T: Tu, Unit, F, Stage>(
        unit: Unit,
        f: F,
    ) -> ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Interleave<Outer, Inner>,
        Unit,
        OfEights<F>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            WidePairs<'l, T, Chip, Cluster, Slice, m![{ Outer }, { Inner }], m![{ Elem } % 8]>,
        ) -> WideJoined<
            'l,
            T,
            Stage,
            Chip,
            Cluster,
            Slice,
            m![{ Outer }, { Inner }],
            m![{ Elem } % 8],
        >,
        Stage: stage::Stage,
    {
        ZipWith(unit, OfEights(f), PhantomData)
    }
}

impl<'a, 'b, const T: Tu, In, Out, Chip, Cluster, Slice, Source, Elem, Outer, Inner, Unit, F, Stage>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
    )>
    for ZipWith<
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Interleave<Outer, Inner>,
        Unit,
        OfEights<F>,
    >
where
    In: MaterializableScalar + FetchCast<f32>,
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
        WidePairs<'l, T, Chip, Cluster, Slice, m![{ Outer }, { Inner }], m![{ Elem } % 8]>,
    ) -> WideJoined<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        m![{ Outer }, { Inner }],
        m![{ Elem } % 8],
    >,
    Stage: stage::Stage,
{
    type Output = DmTensor<Out, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (first, second): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorView<'b, In, Chip, Cluster, Slice, Source>,
        ),
    ) -> Self::Output {
        let pair = Pairs(
            Unit::context(device)
                .begin_interleaved::<Term, _, _, _, _, _>(first, second)
                .fetch::<m![{ Outer }, Term, { Inner }], m![{ Elem } % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Outer }, Term, { Inner }], m![{ Elem } % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Term, m![{ Outer }, { Inner }]>(),
        );
        Out::commit((self.1.0)(pair).0.vector_final())
    }
}

/// What a tag register holds of every value: the comparisons it passes.
pub struct Compared<D: VeScalar>([Cmp<D>; 4]);

impl<Chip: M, Cluster: M, Slice: M, Elem: M> Map<VrfTensor<i4, Chip, Cluster, Slice, Elem>> {
    /// The tags of every value under four `comparisons`, for [`Eights::tagged`], in a pass of `Main`.
    pub const fn tags<D: VeScalar>(
        comparisons: [Cmp<D>; 4],
    ) -> Map<VrfTensor<i4, Chip, Cluster, Slice, Elem>, Main, Compared<D>> {
        Map(Main, Compared(comparisons), PhantomData)
    }
}

impl<'a, In, D, Chip, Cluster, Slice, Source, Elem>
    Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Map<VrfTensor<i4, Chip, Cluster, Slice, Elem>, Main, Compared<D>>
where
    In: MaterializableScalar + FetchCast<D>,
    D: VeScalar + Copy,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
{
    type Output = VrfTensor<i4, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        device
            .main
            .begin(input)
            .fetch::<m![{ Elem } / 8], m![{ Elem } % 8]>()
            .fetch_cast::<D>()
            .collect::<m![{ Elem } / 8], m![{ Elem } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison(self.1.0))
            .vector_log(&mut device.sub)
    }
}

/// Into a part of a tensor, whose elements `Place` are those of `Dst`.
impl<'a, 'b, const T: Tu, Chip, Cluster, Slice, Source, Elem, Held, Place, Unit, F, Stage, Stashed>
    Module<(
        DmTensorView<'a, i32, Chip, Cluster, Slice, Source>,
        Held,
        DmTensorViewMut<'b, i32, Chip, Cluster, Slice, Place>,
    )> for ZipWith<DmTensor<i32, Chip, Cluster, Slice, Elem>, (), Unit, (Tags, F)>
where
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Place: M,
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
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, held, place): (
            DmTensorView<'a, i32, Chip, Cluster, Slice, Source>,
            Held,
            DmTensorViewMut<'b, i32, Chip, Cluster, Slice, Place>,
        ),
    ) {
        let (tags, f) = &self.1;
        let input = words::<_, _, _, _, _, Elem>(Unit::context(device), input, *tags);
        f(input, held)
            .0
            .vector_final()
            .commit_trim::<m![{ Elem } % 8]>()
            .commit_view(place);
    }
}

/// The conversion of every value to a destination's scalar, past the vector engine.
pub struct Cast;

impl<Out: Scalar, Chip: M, Cluster: M, Slice: M, Elem: M>
    Map<DmTensor<Out, Chip, Cluster, Slice, Elem>>
{
    /// Every value rounded to `Out`, by way of FP32.
    pub const fn cast(unit: Main) -> Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, Main, Cast> {
        Map(unit, Cast, PhantomData)
    }
}

impl<'a, In, Out, Chip, Cluster, Slice, Source, Elem>
    Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, Main, Cast>
where
    In: MaterializableScalar + FetchCast<f32>,
    Out: MaterializableScalar,
    f32: CastEngineCast<Out>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
{
    type Output = DmTensor<Out, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        cast::<In, Out, _, _, _, _, Elem>(device, input).commit()
    }
}

/// Into a part of a tensor, whose elements `Place` are those of `Dst`.
impl<'a, 'b, In, Out, Chip, Cluster, Slice, Source, Elem, Place>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Place>,
    )> for Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, Main, Cast>
where
    In: MaterializableScalar + FetchCast<f32>,
    Out: MaterializableScalar,
    f32: CastEngineCast<Out>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Place: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Place>,
        ),
    ) {
        cast::<In, Out, _, _, _, _, Elem>(device, input).commit_view(place);
    }
}

#[allow(clippy::type_complexity)]
fn cast<
    'l,
    In: MaterializableScalar + FetchCast<f32>,
    Out: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
>(
    device: &'l mut Device,
    input: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>
where
    f32: CastEngineCast<Out>,
{
    device
        .main
        .begin(input)
        .fetch::<m![{ Elem } / 8], m![{ Elem } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Elem } / 8], m![{ Elem } % 8]>()
        .cast::<Out, m![{ Elem } % 8 # ({ Symbol<Packet<Out>> })]>()
        .commit_trim::<m![{ Elem } % 8]>()
}

fn eights<
    'l,
    const T: Tu,
    In: MaterializableScalar + FetchCast<f32>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
>(
    unit: &'l mut TuContext<T>,
    input: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
) -> Eights<'l, T, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]> {
    Eights(
        unit.begin(input)
            .fetch::<m![{ Elem } / 8], m![{ Elem } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Elem } / 8], m![{ Elem } % 8]>()
            .vector_init(),
    )
}
