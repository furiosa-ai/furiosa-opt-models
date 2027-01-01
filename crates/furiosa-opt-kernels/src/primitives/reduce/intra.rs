//! Reductions within a slice: [`Along`], [`Down`] and [`DownFirst`].

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{IntraSliceReduce, Tag};
use furiosa_opt_std::prelude::*;

use super::Reduce;
use crate::primitives::Command;
use crate::primitives::hardware::ve::{Eight, Four, Lays, Order, Packets, Sink, Stages};

/// Axis `Axis` reduced to one value for each of `Rows`, the lanes of a packet too.
///
/// - The destination stores `Kept` of the eight places a row has, or lays the rows as
///   [`Dense`](crate::primitives::order::Dense) or
///   [`Turned`](crate::primitives::order::Turned).
/// - With `ALL_SLICES`, the slices that the destination does not tell apart then combine theirs, so
///   all of them hold the result.
///
/// Its stage functions are `f` before the reduction and `g` after it.
pub type Along<Axis, Order, Rows, Kept = m![1 # 8], const ALL_SLICES: bool = false> =
    Within<Axis, Order, Rows, Rows, m![1 # 8], Kept, ALL_SLICES>;

/// Axis `Axis` reduced in every lane by itself, into `Rows` packets of `Packet`.
pub type Down<Axis, Order, Rows, Packet, const ALL_SLICES: bool = false> =
    Within<Axis, Order, m![{ Rows }, { Packet } / 4], Rows, Packet, Packet, ALL_SLICES>;

/// [`Down`] over packets whose last four lanes are padding, which its stage functions drop and add.
pub type DownFirst<Axis, Order, Rows, Packet, const ALL_SLICES: bool = false> =
    Within<Axis, Order, Rows, Rows, Packet, Packet, ALL_SLICES>;

/// `Axis`, read in `Order`, reduced to `Left` packets of four lanes, which the last stages make
/// `Rows` packets of `Packet`, laid as `Kept`.
pub struct Within<Axis, Order, Left, Rows, Packet, Kept, const ALL_SLICES: bool>(
    PhantomData<fn() -> (Axis, Order, Left, Rows, Packet, Kept)>,
);

impl<
    const BY: ReduceOp,
    const T: Tu,
    Dst,
    Axis,
    Time: M,
    Lanes: M,
    Laid,
    Wide,
    Fetch,
    Mid: M,
    Rows: M,
    Packet: M,
    Kept,
    const ALL_SLICES: bool,
>
    Reduce<
        BY,
        Dst,
        Within<Axis, Packets<Time, Lanes, Laid, Wide, Fetch>, Mid, Rows, Packet, Kept, ALL_SLICES>,
        T,
    >
{
    /// Reduces an FP32 stream of the source.
    pub const fn on<X: M, C: M, S: M, F, G, D, Lane, First, Last, Part, Few, Stashed>(
        f: F,
        g: G,
    ) -> Reduce<
        BY,
        Dst,
        Within<Axis, Packets<Time, Lanes, Laid, Wide, Fetch>, Mid, Rows, Packet, Kept, ALL_SLICES>,
        T,
        (TagMode<f32>, F, G),
    >
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Lanes, f32>,
        ) -> Four<'l, T, First, X, C, S, Part, Few, D, Stashed>,
        G: for<'l> Fn(
            Four<'l, T, IntraSliceReduce, X, C, S, Mid, m![{ Packet } % 4], D, Stashed>,
        ) -> Eight<'l, T, Last, X, C, S, Rows, Packet, Lane, Stashed>,
        D: VeScalar,
        Lane: VeScalar,
        First: stage::Stage,
        Last: stage::Stage,
        Part: M,
        Few: M,
        Stashed: StashState,
    {
        Reduce((TagMode::Zero, f, g), PhantomData)
    }

    /// Reduces an I32 stream of the source.
    pub const fn words<X: M, C: M, S: M, F, G, D, Lane, First, Last, Part, Few, Stashed>(
        f: F,
        g: G,
    ) -> Reduce<
        BY,
        Dst,
        Within<Axis, Packets<Time, Lanes, Laid, Wide, Fetch>, Mid, Rows, Packet, Kept, ALL_SLICES>,
        T,
        (TagMode<i32>, F, G),
    >
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Lanes, i32>,
        ) -> Four<'l, T, First, X, C, S, Part, Few, D, Stashed>,
        G: for<'l> Fn(
            Four<'l, T, IntraSliceReduce, X, C, S, Mid, m![{ Packet } % 4], D, Stashed>,
        ) -> Eight<'l, T, Last, X, C, S, Rows, Packet, Lane, Stashed>,
        D: VeScalar,
        Lane: VeScalar,
        First: stage::Stage,
        Last: stage::Stage,
        Part: M,
        Few: M,
        Stashed: StashState,
    {
        Reduce((TagMode::Zero, f, g), PhantomData)
    }

    /// Reduces an FP32 stream that `f` tags itself, as by a register of tags.
    pub const fn untagged<X: M, C: M, S: M, F, G, D, Lane, First, Last, Part, Few, Stashed>(
        f: F,
        g: G,
    ) -> Reduce<
        BY,
        Dst,
        Within<Axis, Packets<Time, Lanes, Laid, Wide, Fetch>, Mid, Rows, Packet, Kept, ALL_SLICES>,
        T,
        ((), F, G),
    >
    where
        F: for<'l> Fn(
            VectorInitTensor<'l, T, f32, X, C, S, Time, Lanes>,
        ) -> Four<'l, T, First, X, C, S, Part, Few, D, Stashed>,
        G: for<'l> Fn(
            Four<'l, T, IntraSliceReduce, X, C, S, Mid, m![{ Packet } % 4], D, Stashed>,
        ) -> Eight<'l, T, Last, X, C, S, Rows, Packet, Lane, Stashed>,
        D: VeScalar,
        Lane: VeScalar,
        First: stage::Stage,
        Last: stage::Stage,
        Part: M,
        Few: M,
        Stashed: StashState,
    {
        Reduce(((), f, g), PhantomData)
    }
}

impl<
    'a,
    const T: Tu,
    const BY: ReduceOp,
    K,
    R,
    As,
    In,
    Out,
    X,
    C,
    S,
    To,
    Source,
    Elem,
    O,
    Axis,
    Mid,
    Rows,
    Packet,
    Kept,
    const ALL_SLICES: bool,
    F,
> Command<(DmTensorView<'a, In, X, C, S, Source>, K)>
    for Reduce<
        BY,
        DmTensor<Out, X, C, To, Elem>,
        Within<Axis, O, Mid, Rows, Packet, Kept, ALL_SLICES>,
        T,
        F,
    >
where
    Self: Stages<T, X, C, S, O::Time, O::Packet, To, Rows, Packet, Out::Lane, (), As = As>,
    Device: AsMut<TuContext<T>>,
    K: Sink<Out, X, C, To, Elem, Output = R>,
    As: VeScalar,
    In: MaterializableScalar,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Elem: M,
    O: Order<In, (), T, Element: FetchCast<As>, Position: CanApplyFetchCast>,
    Rows: M,
    Packet: M,
    Kept: Lays<Out, Packet>,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, sink): (DmTensorView<'a, In, X, C, S, Source>, K),
    ) -> R {
        let begun = device.tu::<T>().begin(source);
        self.run::<O, Kept, Elem, _, _, _, _, _>(begun, (), sink)
    }
}

impl<
    'a,
    const BY: ReduceOp,
    As,
    In,
    Out,
    X,
    C,
    S,
    To,
    Source,
    Elem,
    O,
    Axis,
    Mid,
    Rows,
    Packet,
    Kept,
    const ALL_SLICES: bool,
    F,
> Command<DmTensorView<'a, In, X, C, S, Source>>
    for Reduce<
        BY,
        VrfTensor<Out, X, C, To, Elem>,
        Within<Axis, O, Mid, Rows, Packet, Kept, ALL_SLICES>,
        { Tu::Main },
        F,
    >
where
    Self: Stages<{ Tu::Main }, X, C, S, O::Time, O::Packet, To, Rows, Packet, Out, (), As = As>,
    As: VeScalar,
    In: MaterializableScalar,
    Out: VeScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Elem: M,
    O: Order<In, Element: FetchCast<As>, Position: CanApplyFetchCast>,
    Rows: M,
    Packet: M,
{
    type Output = VrfTensor<Out, X, C, To, Elem>;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        let stream = O::read(device.main.begin(source));
        self.apply(stream, ()).to_vrf(&mut device.sub)
    }
}
