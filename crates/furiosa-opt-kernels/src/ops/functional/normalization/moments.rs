//! Atomic normalization moments (`SquareSum`) and inverse root (`InvNorm`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::functional::activation::elementwise::Flat;
use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{Along, Dense, Everywhere, Fold, Map, Monoid, Packets, Slices};
use crate::tensor::map::ConstMapping;

/// Each of `Lead`'s parts `K` of an axis.
type Parts<Lead, K> = Packets<m![{ Lead }, { K } / 8], m![{ K } % 8]>;

/// Sum of squares over axis `A` in FP32 without dividing by width or adding epsilon.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SquareSum<A, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (A, Dst, Exec)>);

impl<A, Dst, Exec> SquareSum<A, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// `1 / sqrt(sum / DIVISOR + EPS)` in FP32 with positive compile-time `DIVISOR` and `EPS` FP32 bits.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct InvNorm<const DIVISOR: usize, const EPS: usize, Dst, Exec = Direct<Main>>(
    PhantomData<fn() -> (Dst, Exec)>,
);

impl<const DIVISOR: usize, const EPS: usize, Dst, Exec> InvNorm<DIVISOR, EPS, Dst, Exec> {
    pub const fn new() -> Self {
        const {
            assert!(DIVISOR > 0, "InvNorm requires a positive divisor");
        }
        Self(PhantomData)
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M> Module<&'a DmTensor<bf16, X, C, S, Symbol<A>>>
    for SquareSum<A, DmTensor<f32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<bf16, X, C, S, Symbol<A>>,
    ) -> Self::Output {
        const { assert!(A::SIZE > 0 && A::SIZE.is_multiple_of(8)) };
        Fold::<{ Monoid::Sum }, Self::Output, Along<A, Packets<m![A / 8], m![A % 8]>, m![1]>>::on(
            Main,
            |x| x.narrow().square(),
            |sum| sum.pad(),
        )
        .forward(device, input.view())
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M, Lead: M>
    Module<&'a DmTensor<bf16, X, C, S, Pair<Lead, Symbol<A>>>>
    for SquareSum<A, DmTensor<f32, X, C, S, m![{ Lead }, 1 # 8]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<bf16, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        const { assert!(A::SIZE > 0 && A::SIZE.is_multiple_of(8)) };
        Fold::<{ Monoid::Sum }, Self::Output, Along<A, Parts<Lead, Symbol<A>>, Lead>>::on(
            Main,
            |x| x.narrow().square(),
            |sum| sum.pad(),
        )
        .forward(device, input.view())
    }
}

impl<'a, A: AxisName, P: Count, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, Lead: M>
    Module<&'a DmTensor<bf16, X, C, SrcS, Pair<Lead, Modulo<Symbol<A>, P>>>>
    for SquareSum<A, DmTensor<f32, X, C, DstS, m![{ Lead }, 1 # 8]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, DstS, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<bf16, X, C, SrcS, Pair<Lead, Modulo<Symbol<A>, P>>>,
    ) -> Self::Output {
        const { assert!(P::SIZE > 0 && P::SIZE.is_multiple_of(8)) };
        type Order<Lead, A, P> = Parts<Lead, Modulo<Symbol<A>, P>>;
        if const { SrcS::MAP.eq(DstS::MAP) } {
            let sums = Fold::<
                { Monoid::Sum },
                DmTensor<f32, X, C, SrcS, m![{ Lead }, 1 # 8]>,
                Along<A, Order<Lead, A, P>, Lead>,
            >::on(Main, |x| x.narrow().square(), |sum| sum.pad())
            .forward(device, input.view());
            // SAFETY: SrcS and DstS are verified identical above.
            unsafe { sums.reshape() }
        } else {
            Fold::<
                { Monoid::Sum },
                Self::Output,
                Along<A, Order<Lead, A, P>, Lead, m![1 # 8], Everywhere>,
            >::on(Main, |x| x.narrow().square(), |sum| sum.pad())
            .forward(device, input.view())
        }
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M, Lead: M>
    Module<&'a DmTensor<bf16, X, C, S, Pair<Lead, Symbol<A>>>>
    for SquareSum<A, DmTensor<f32, X, C, S, Lead>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<bf16, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        const {
            assert!(A::SIZE > 0 && A::SIZE.is_multiple_of(8));
            assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(8));
        }
        Fold::<{ Monoid::Sum }, Self::Output, Along<A, Parts<Lead, Symbol<A>>, Lead, Dense>>::on(
            Main,
            |x| x.narrow().square(),
            |sum| sum.pad(),
        )
        .forward(device, input.view())
    }
}

impl<'a, A: AxisName, P: Count, X: M, C: M, S: M, Lead: M>
    Module<&'a DmTensor<bf16, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>>
    for SquareSum<A, DmTensor<f32, X, C, S, Lead>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<bf16, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>,
    ) -> Self::Output {
        const {
            assert!(P::SIZE > 0 && P::SIZE.is_multiple_of(8));
            assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(8));
        }
        Fold::<
            { Monoid::Sum },
            Self::Output,
            Along<A, Parts<Lead, Modulo<Symbol<A>, P>>, Lead, Dense>,
        >::on(Main, |x| x.narrow().square(), |sum| sum.pad())
        .forward(device, input.view())
    }
}

impl<'a, const DIVISOR: usize, const EPS: usize, X: M, C: M, S: M, E: M + 'static>
    Module<&'a DmTensor<f32, X, C, S, E>>
    for InvNorm<DIVISOR, EPS, DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<f32, X, C, S, E>) -> Self::Output {
        const {
            assert!(DIVISOR > 0, "InvNorm requires a positive divisor");
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        type FlatE<E> = m![{ Symbol<Flat<E>> }];
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let flat = unsafe { input.view().reshape::<X, C, S, FlatE<E>>() };
        let inv_div = const { 1.0_f32 / (DIVISOR as f32) };
        let eps = const { f32::from_bits(EPS as u32) };
        let out =
            Map::<DmTensor<f32, X, C, S, FlatE<E>>>::on(Main, |x| x.mul(inv_div).add(eps).rsqrt())
                .forward(device, flat);
        // SAFETY: inverse of the local flattening above.
        unsafe { out.reshape() }
    }
}

impl<
    'a,
    'b,
    const DIVISOR: usize,
    const EPS: usize,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    E: M + 'static,
    V: M,
>
    Module<(
        &'a DmTensor<f32, X, C, SrcS, E>,
        &'b VrfTensor<f32, X, C, SrcS, V>,
    )> for InvNorm<DIVISOR, EPS, DmTensor<f32, X, C, DstS, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, DstS, E>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale): (
            &'a DmTensor<f32, X, C, SrcS, E>,
            &'b VrfTensor<f32, X, C, SrcS, V>,
        ),
    ) -> Self::Output {
        const {
            assert!(DIVISOR > 0, "InvNorm requires a positive divisor");
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        type FlatE<E> = m![{ Symbol<Flat<E>> }];
        // SAFETY: flattening preserves slice ownership and removes tail padding.
        let flat = unsafe { input.view().reshape::<X, C, SrcS, FlatE<E>>() };
        let inv_div = const { 1.0_f32 / (DIVISOR as f32) };
        let eps = const { f32::from_bits(EPS as u32) };
        type Eights<E> = Packets<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>;
        let out: DmTensor<f32, X, C, DstS, FlatE<E>> = if const { SrcS::MAP.eq(DstS::MAP) } {
            let same = Map::<DmTensor<f32, X, C, SrcS, FlatE<E>>, Eights<E>>::on(Main, |x| {
                x.narrow().mul(inv_div).add(eps).sqrt().rdiv(scale).widen()
            })
            .forward(device, flat);
            // SAFETY: SrcS and DstS are verified identical above.
            unsafe { same.reshape() }
        } else {
            Fold::<{ Monoid::Sum }, DmTensor<f32, X, C, DstS, FlatE<E>>, Slices<Eights<E>>>::on(
                Main,
                |x| x.narrow().mul(inv_div).add(eps).sqrt().rdiv(scale).widen(),
            )
            .forward(device, flat)
        };
        // SAFETY: inverse of the local flattening above.
        unsafe { out.reshape() }
    }
}
