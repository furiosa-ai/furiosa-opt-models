use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Float;
use super::{Lanes, lanes};
use crate::Module;
use crate::tensor::map::ConstMapping;

/// `f` of the values of two tensors at the same place, in one command that ends in `Dst`. The second
/// tensor, or several, lies in registers; under `Order = Turns<..>` it streams from data memory.
pub struct ZipWith<F, Dst, Unit, Order = ()>(Unit, F, PhantomData<fn() -> (Dst, Order)>);

/// How two streams take turns: `Inner` packets of the one, then as many of the other, `Outer` times.
pub struct Turns<Outer, Inner = m![1]>(PhantomData<(Outer, Inner)>);

/// The two streams of a [`Turns`] pass, a packet of each at a time.
type Pairs<'l, const T: Tu, P, X, C, S, Time, Packet> =
    VectorTensorPair<'l, T, f32, P, X, C, S, Time, Packet, { stage::Way::Way4 }>;
type Time4<O, I, E> = m![{ O }, { I }, { E } % 8 / 4];

/// The two terms of an add whose stream reads them interleaved.
#[derive(Debug, Clone)]
pub(crate) struct Term;

impl AxisName for Term {
    const NAME: Ident = Ident::new("Term");
    const SIZE: usize = 2;
}

impl<D: Scalar, X: M, C: M, S: M, E: ConstMapping, Unit, F>
    ZipWith<F, DmTensor<D, X, C, S, E>, Unit>
{
    pub const fn new<const T: Tu, Held, P, H>(unit: Unit, f: F) -> Self
    where
        Unit: Fn(&mut Device) -> &mut TuContext<T>,
        F: for<'l> Fn(
            Lanes<'l, T, stage::Narrow, X, C, S, m![{ E } / 4], m![{ E } % 4]>,
            Held,
        ) -> Lanes<'l, T, P, X, C, S, m![{ E } / 4], m![{ E } % 4], H>,
        P: stage::Stage,
        H: StashState,
    {
        Self(unit, f, PhantomData)
    }
}

impl<'a, const T: Tu, A, D, X, C, S, Source, E, Held, Unit, F, P, H>
    Module<(DmTensorView<'a, A, X, C, S, Source>, Held)>
    for ZipWith<F, DmTensor<D, X, C, S, E>, Unit>
where
    A: Float,
    D: Float,
    X: M,
    C: M,
    S: M,
    Source: M,
    E: ConstMapping,
    Unit: Fn(&mut Device) -> &mut TuContext<T>,
    F: for<'l> Fn(
        Lanes<'l, T, stage::Narrow, X, C, S, m![{ E } / 4], m![{ E } % 4]>,
        Held,
    ) -> Lanes<'l, T, P, X, C, S, m![{ E } / 4], m![{ E } % 4], H>,
    P: stage::Stage + stage::CanTransitionTo<stage::Widen>,
    H: StashState,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (input, held): (DmTensorView<'a, A, X, C, S, Source>, Held),
    ) -> Self::Output {
        D::commit(
            (self.1)(lanes::<_, _, _, _, _, _, E>((self.0)(device), input), held)
                .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
                .vector_final(),
        )
    }
}

/// Into a part of a tensor, whose elements `Place` are those of `Dst`.
impl<'a, 'b, const T: Tu, A, D, X, C, S, Source, E, Held, Place, Unit, F, P, H>
    Module<(
        DmTensorView<'a, A, X, C, S, Source>,
        Held,
        DmTensorViewMut<'b, D, X, C, S, Place>,
    )> for ZipWith<F, DmTensor<D, X, C, S, E>, Unit>
where
    A: Float,
    D: Float,
    X: M,
    C: M,
    S: M,
    Source: M,
    E: ConstMapping,
    Place: M,
    Unit: Fn(&mut Device) -> &mut TuContext<T>,
    F: for<'l> Fn(
        Lanes<'l, T, stage::Narrow, X, C, S, m![{ E } / 4], m![{ E } % 4]>,
        Held,
    ) -> Lanes<'l, T, P, X, C, S, m![{ E } / 4], m![{ E } % 4], H>,
    P: stage::Stage + stage::CanTransitionTo<stage::Widen>,
    H: StashState,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, held, place): (
            DmTensorView<'a, A, X, C, S, Source>,
            Held,
            DmTensorViewMut<'b, D, X, C, S, Place>,
        ),
    ) {
        let stream = (self.1)(lanes::<_, _, _, _, _, _, E>((self.0)(device), input), held)
            .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_final();
        D::commit_view(stream, place);
    }
}

impl<D: Scalar, X: M, C: M, S: M, E: ConstMapping, Outer: M, Inner: M, Unit, F>
    ZipWith<F, DmTensor<D, X, C, S, E>, Unit, Turns<Outer, Inner>>
{
    pub const fn new<const T: Tu, Held, P>(unit: Unit, f: F) -> Self
    where
        Unit: Fn(&mut Device) -> &mut TuContext<T>,
        F: for<'l> Fn(
            Pairs<'l, T, stage::Narrow, X, C, S, Time4<Outer, Inner, E>, m![{ E } % 4]>,
            Held,
        ) -> Lanes<
            'l,
            T,
            P,
            X,
            C,
            S,
            Time4<Outer, Inner, E>,
            m![{ E } % 4],
            Fresh,
            stage::Zipped,
        >,
        P: stage::Stage,
    {
        Self(unit, f, PhantomData)
    }
}

impl<'a, 'b, const T: Tu, A, D, X, C, S, Source, E, Outer, Inner, Held, Unit, F, P>
    Module<(
        DmTensorView<'a, A, X, C, S, Source>,
        DmTensorView<'b, A, X, C, S, Source>,
        Held,
    )> for ZipWith<F, DmTensor<D, X, C, S, E>, Unit, Turns<Outer, Inner>>
where
    A: Float,
    D: Float,
    X: M,
    C: M,
    S: M,
    Source: M,
    E: ConstMapping,
    Outer: M,
    Inner: M,
    Unit: Fn(&mut Device) -> &mut TuContext<T>,
    F: for<'l> Fn(
        Pairs<'l, T, stage::Narrow, X, C, S, Time4<Outer, Inner, E>, m![{ E } % 4]>,
        Held,
    ) -> Lanes<
        'l,
        T,
        P,
        X,
        C,
        S,
        Time4<Outer, Inner, E>,
        m![{ E } % 4],
        Fresh,
        stage::Zipped,
    >,
    P: stage::Stage + stage::CanTransitionTo<stage::Widen>,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right, held): (
            DmTensorView<'a, A, X, C, S, Source>,
            DmTensorView<'b, A, X, C, S, Source>,
            Held,
        ),
    ) -> Self::Output {
        D::commit(
            (self.1)(
                pairs::<_, _, _, _, _, _, Outer, Inner, E>((self.0)(device), left, right),
                held,
            )
            .vector_widen_concat::<m![{ Outer }, { Inner }], m![{ E } % 8]>()
            .vector_final(),
        )
    }
}

/// Into a part of a tensor, whose elements `Place` are those of `Dst`.
impl<'a, 'b, 'c, const T: Tu, A, D, X, C, S, Source, E, Outer, Inner, Held, Place, Unit, F, P>
    Module<(
        DmTensorView<'a, A, X, C, S, Source>,
        DmTensorView<'b, A, X, C, S, Source>,
        Held,
        DmTensorViewMut<'c, D, X, C, S, Place>,
    )> for ZipWith<F, DmTensor<D, X, C, S, E>, Unit, Turns<Outer, Inner>>
where
    A: Float,
    D: Float,
    X: M,
    C: M,
    S: M,
    Source: M,
    E: ConstMapping,
    Outer: M,
    Inner: M,
    Place: M,
    Unit: Fn(&mut Device) -> &mut TuContext<T>,
    F: for<'l> Fn(
        Pairs<'l, T, stage::Narrow, X, C, S, Time4<Outer, Inner, E>, m![{ E } % 4]>,
        Held,
    ) -> Lanes<
        'l,
        T,
        P,
        X,
        C,
        S,
        Time4<Outer, Inner, E>,
        m![{ E } % 4],
        Fresh,
        stage::Zipped,
    >,
    P: stage::Stage + stage::CanTransitionTo<stage::Widen>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (left, right, held, place): (
            DmTensorView<'a, A, X, C, S, Source>,
            DmTensorView<'b, A, X, C, S, Source>,
            Held,
            DmTensorViewMut<'c, D, X, C, S, Place>,
        ),
    ) {
        let stream = (self.1)(
            pairs::<_, _, _, _, _, _, Outer, Inner, E>((self.0)(device), left, right),
            held,
        )
        .vector_widen_concat::<m![{ Outer }, { Inner }], m![{ E } % 8]>()
        .vector_final();
        D::commit_view(stream, place);
    }
}

fn pairs<
    'l,
    const T: Tu,
    A: Float,
    X: M,
    C: M,
    S: M,
    Source: M,
    Outer: M,
    Inner: M,
    E: ConstMapping,
>(
    unit: &'l mut TuContext<T>,
    left: DmTensorView<'l, A, X, C, S, Source>,
    right: DmTensorView<'l, A, X, C, S, Source>,
) -> Pairs<'l, T, stage::Narrow, X, C, S, Time4<Outer, Inner, E>, m![{ E } % 4]> {
    unit.begin_interleaved::<Term, _, _, _, _, _>(left, right)
        .fetch::<m![{ Outer }, Term, { Inner }], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, Term, { Inner }], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ Outer }, { Inner }]>()
        .vector_narrow_split::<Time4<Outer, Inner, E>, m![{ E } % 4]>()
}
