use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Lanes, lanes};
use crate::Module;
use crate::ops::pointwise::Float;
use crate::tensor::map::ConstMapping;

/// `f` of every value of a tensor, in one command that ends in `Dst`.
pub struct Map<F, Dst, Unit>(Unit, F, PhantomData<fn() -> Dst>);

impl<D: Scalar, X: M, C: M, S: M, E: ConstMapping, Unit, F> Map<F, DmTensor<D, X, C, S, E>, Unit> {
    pub const fn new<const T: Tu, P, H>(unit: Unit, f: F) -> Self
    where
        Unit: Fn(&mut Device) -> &mut TuContext<T>,
        F: for<'l> Fn(
            Lanes<'l, T, stage::Narrow, X, C, S, m![{ E } / 4], m![{ E } % 4]>,
        ) -> Lanes<'l, T, P, X, C, S, m![{ E } / 4], m![{ E } % 4], H>,
        P: stage::Stage,
        H: StashState,
    {
        Self(unit, f, PhantomData)
    }
}

impl<'a, const T: Tu, A, D, X, C, S, Source, E, Unit, F, P, H>
    Module<DmTensorView<'a, A, X, C, S, Source>> for Map<F, DmTensor<D, X, C, S, E>, Unit>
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
    ) -> Lanes<'l, T, P, X, C, S, m![{ E } / 4], m![{ E } % 4], H>,
    P: stage::Stage + stage::CanTransitionTo<stage::Widen>,
    H: StashState,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, A, X, C, S, Source>,
    ) -> Self::Output {
        D::commit(
            (self.1)(lanes::<_, _, _, _, _, _, E>((self.0)(device), input))
                .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
                .vector_final(),
        )
    }
}

impl<X: M, C: M, S: M, E: ConstMapping, Unit, F> Map<F, VrfTensor<f32, X, C, S, E>, Unit> {
    pub const fn new<P, H>(unit: Unit, f: F) -> Self
    where
        Unit: Fn(&mut Device) -> &mut TuContext<{ Tu::Sub }>,
        F: for<'l> Fn(
            Lanes<'l, { Tu::Sub }, stage::Narrow, X, C, S, m![{ E } / 4], m![{ E } % 4]>,
        )
            -> Lanes<'l, { Tu::Sub }, P, X, C, S, m![{ E } / 4], m![{ E } % 4], H>,
        P: stage::Stage,
        H: StashState,
    {
        Self(unit, f, PhantomData)
    }
}

impl<'a, A, X, C, S, Source, E, Unit, F, P, H> Module<DmTensorView<'a, A, X, C, S, Source>>
    for Map<F, VrfTensor<f32, X, C, S, E>, Unit>
where
    A: Float,
    X: M,
    C: M,
    S: M,
    Source: M,
    E: ConstMapping,
    Unit: Fn(&mut Device) -> &mut TuContext<{ Tu::Sub }>,
    F: for<'l> Fn(
        Lanes<'l, { Tu::Sub }, stage::Narrow, X, C, S, m![{ E } / 4], m![{ E } % 4]>,
    ) -> Lanes<'l, { Tu::Sub }, P, X, C, S, m![{ E } / 4], m![{ E } % 4], H>,
    P: stage::Stage + stage::CanTransitionTo<stage::Widen>,
    H: StashState,
{
    type Output = VrfTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, A, X, C, S, Source>,
    ) -> Self::Output {
        (self.1)(lanes::<_, _, _, _, _, _, E>((self.0)(device), input))
            .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_final()
            .to_vrf()
    }
}
