//! Atomic MoE combine leaf supporting DM `TDMA` `chip_shuffle`, `PDMA`/`Noop`, and `Begin`/`Finish`.

use core::marker::PhantomData;

use furiosa_opt_core::Begin;
use furiosa_opt_std::prelude::*;

use crate::ops::{collective::AllReduce, pointwise::add::Add};
use crate::schedule::algebra::{Context, Method, Quant, Transfer};
use crate::tensor::{parallel::Parallel, parallel::Shard, scalar::Value};
use crate::{Module, Op};

type ChipMap<const N: usize> = m![{ Symbol<Shard<N>> }];
type Dm<C, Cl, Sl, E> = DmTensor<bf16, C, Cl, Sl, E>;
type Dm2<Cl, Sl, E> = Dm<ChipMap<2>, Cl, Sl, E>;
type Hbm<C, R, H> = HbmTensor<bf16, C, m![R, H]>;
type HbmN<const N: usize, R, H> = Hbm<ChipMap<N>, R, H>;

const fn check_finish(ctx: Context, tr: Transfer) {
    assert!(matches!(ctx, Context::Main | Context::Sub) && matches!(tr, Transfer::Noop));
}

/// Typestate handle produced by [`ExpertCombine`] `Begin` and consumed by `Finish`.
#[derive(DeviceSend)]
pub struct InFlightCombine<T> {
    pub peer: T,
}

/// Atomic MoE combine leaf dispatching `Tdma` `chip_shuffle`, `Pdma`, `Noop`, and `Begin`/`Finish`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend)]
pub struct ExpertCombine<P>(PhantomData<P>);

impl<P> ExpertCombine<P> {
    /// Creates a zero-sized expert combine leaf for parallelism `P`.
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<P, I> !Op<I> for ExpertCombine<P> {}

impl<Cl: M, Sl: M, E: M + 'static, const C: Context, const T: Transfer, const Q: Quant>
    Module<Dm<m![1], Cl, Sl, E>, Method<C, T, Q>, &mut ()> for ExpertCombine<Parallel<1>>
{
    type Output = Dm<m![1], Cl, Sl, E>;
    fn forward(
        &self,
        _: &mut Device,
        _: Method<C, T, Q>,
        _: &mut (),
        x: Self::Output,
    ) -> Self::Output {
        const { assert!(matches!(T, Transfer::Noop)) }
        x
    }
}

impl<R: AxisName, H: AxisName, const C: Context, const T: Transfer, const Q: Quant>
    Module<Hbm<m![1], R, H>, Method<C, T, Q>, &mut ()> for ExpertCombine<Parallel<1>>
{
    type Output = Hbm<m![1], R, H>;
    fn forward(
        &self,
        _: &mut Device,
        _: Method<C, T, Q>,
        _: &mut (),
        x: Self::Output,
    ) -> Self::Output {
        const { assert!(matches!(T, Transfer::Noop)) }
        x
    }
}

impl<'a, 'b, Cl: M, Sl: M, E: M + 'static, const C: Context, const T: Transfer, const Q: Quant>
    Module<(&'a Dm<m![1], Cl, Sl, E>, &'b Dm<m![1], Cl, Sl, E>), Method<C, T, Q>, &mut ()>
    for ExpertCombine<Parallel<1>>
{
    type Output = Dm<m![1], Cl, Sl, E>;
    fn forward(
        &self,
        d: &mut Device,
        _: Method<C, T, Q>,
        _: &mut (),
        pair: (&'a Self::Output, &'b Self::Output),
    ) -> Self::Output {
        const { check_finish(C, T) }
        Module::forward(&Add, d, Method::<C, { Transfer::Noop }, Q>, &mut (), pair)
    }
}

impl<X, const C: Context, const T: Transfer, const Q: Quant>
    Module<(&X, InFlightCombine<X>), Method<C, T, Q>, &mut ()> for ExpertCombine<Parallel<2>>
where
    Add: for<'a, 's> Module<(&'a X, &'a X), Method<C, { Transfer::Noop }, Q>, &'s mut (), Output = X>,
{
    type Output = X;
    fn forward(
        &self,
        d: &mut Device,
        _: Method<C, T, Q>,
        _: &mut (),
        (l, inf): (&X, InFlightCombine<X>),
    ) -> X {
        const { check_finish(C, T) }
        Module::forward(
            &Add,
            d,
            Method::<C, { Transfer::Noop }, Q>,
            &mut (),
            (l, &inf.peer),
        )
    }
}

impl<X, const C: Context, const T: Transfer, const Q: Quant>
    Module<(&X, InFlightCombine<X>, &X), Method<C, T, Q>, &mut ()> for ExpertCombine<Parallel<2>>
where
    Add: for<'a, 's> Module<(&'a X, &'a X), Method<C, { Transfer::Noop }, Q>, &'s mut (), Output = X>,
{
    type Output = X;
    fn forward(
        &self,
        d: &mut Device,
        m: Method<C, T, Q>,
        s: &mut (),
        (l, inf, sh): (&X, InFlightCombine<X>, &X),
    ) -> X {
        let sum = self.forward(d, m, &mut *s, (l, inf));
        Module::forward(&Add, d, Method::<C, { Transfer::Noop }, Q>, s, (&sum, sh))
    }
}

impl<Cl: M, Sl: M, E: M + 'static, const C: Context, const T: Transfer, const Q: Quant>
    Module<Begin<&Dm2<Cl, Sl, E>>, Method<C, T, Q>, &mut ()> for ExpertCombine<Parallel<2>>
{
    type Output = ((), InFlightCombine<Dm2<Cl, Sl, E>>);
    fn forward(
        &self,
        d: &mut Device,
        _: Method<C, T, Q>,
        _: &mut (),
        Begin(local): Begin<&Dm2<Cl, Sl, E>>,
    ) -> Self::Output {
        const { assert!(matches!(C, Context::Tdma | Context::Main) && matches!(T, Transfer::Tdma)) }
        let peer = local.chip_shuffle([1, 0]).to_dm::<E>(&mut d.tdma);
        ((), InFlightCombine { peer })
    }
}

impl<Cl: M, Sl: M, E: M + 'static, const C: Context, const T: Transfer, const Q: Quant>
    Module<&Dm2<Cl, Sl, E>, Method<C, T, Q>, &mut ()> for ExpertCombine<Parallel<2>>
{
    type Output = Dm2<Cl, Sl, E>;
    fn forward(
        &self,
        d: &mut Device,
        _: Method<C, T, Q>,
        _: &mut (),
        local: &Self::Output,
    ) -> Self::Output {
        let ((), inf) = self.forward(d, Method::<{ Context::Tdma }, T, Q>, &mut (), Begin(local));
        self.forward(
            d,
            Method::<{ Context::Main }, { Transfer::Noop }, Q>,
            &mut (),
            (local, inf),
        )
    }
}

impl<R: AxisName, H: AxisName, const C: Context, const T: Transfer, const Q: Quant>
    Module<Begin<&HbmN<2, R, H>>, Method<C, T, Q>, &mut ()> for ExpertCombine<Parallel<2>>
{
    type Output = ((), InFlightCombine<HbmN<2, R, H>>);
    fn forward(
        &self,
        d: &mut Device,
        _: Method<C, T, Q>,
        _: &mut (),
        Begin(local): Begin<&HbmN<2, R, H>>,
    ) -> Self::Output {
        const {
            assert!(matches!(C, Context::Tdma | Context::Pdma | Context::Main));
            assert!(matches!(T, Transfer::Tdma | Transfer::Pdma));
        }
        let peer = if const { matches!(T, Transfer::Pdma) } {
            local.hbm_chip_shuffle::<2, { Dma::Pcie }>(&mut d.pdma, &[1, 0])
        } else {
            local.hbm_chip_shuffle::<2, { Dma::Tensor }>(&mut d.tdma, &[1, 0])
        };
        ((), InFlightCombine { peer })
    }
}

impl<R: AxisName, H: AxisName, const N: usize, const C: Context, const T: Transfer, const Q: Quant>
    Module<HbmN<N, R, H>, Method<C, T, Q>, &mut ()> for ExpertCombine<Parallel<N>>
{
    type Output = HbmN<N, R, H>;
    fn forward(
        &self,
        d: &mut Device,
        m: Method<C, T, Q>,
        s: &mut (),
        x: Self::Output,
    ) -> Self::Output {
        const { assert!(matches!(T, Transfer::Tdma | Transfer::Pdma)) }
        AllReduce::<Parallel<N>>::default().forward(d, m, s, x)
    }
}

impl<R: AxisName, H: AxisName, const N: usize, const C: Context, const T: Transfer, const Q: Quant>
    Module<(HbmN<N, R, H>, &Value<ChipMap<N>>), Method<C, T, Q>, &mut ()>
    for ExpertCombine<Parallel<N>>
{
    type Output = HbmN<N, R, H>;
    fn forward(
        &self,
        d: &mut Device,
        m: Method<C, T, Q>,
        s: &mut (),
        x: (Self::Output, &Value<ChipMap<N>>),
    ) -> Self::Output {
        const { assert!(matches!(T, Transfer::Tdma | Transfer::Pdma)) }
        AllReduce::<Parallel<N>>::default().forward(d, m, s, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use core::{future::IntoFuture, pin::pin, task};

    axes![Sl = 64, Width = 16];

    fn ready<F: IntoFuture>(fut: F) -> F::Output {
        match pin!(fut.into_future()).poll(&mut task::Context::from_waker(task::Waker::noop())) {
            task::Poll::Ready(v) => v,
            task::Poll::Pending => panic!("CPU transfer must complete immediately"),
        }
    }

    /// 2-chip DM `ExpertCombine` splits `Begin` (`TDMA chip_shuffle`) and `Finish` (`Add`) bit-exact.
    #[test]
    fn combine_tdma_begin() {
        type Tile = Dm2<m![1 # 2], m![Sl], m![Width]>;
        let _lease = DEVICE.blocking_lock();
        let d = &mut crate::tests::open(Topology { chips: 2, pes: 8 });
        let n = Sl::SIZE * Width::SIZE;
        let c0: Vec<bf16> = (0..n)
            .map(|i| bf16::from_f32((i % 17) as f32 * 0.5))
            .collect();
        let c1: Vec<bf16> = (0..n)
            .map(|i| bf16::from_f32((i % 13) as f32 * 0.25 + 1.0))
            .collect();
        let flat = [c0.as_slice(), c1.as_slice()].concat();
        let hbm: HbmN<2, Sl, Width> = ready(
            HostTensor::<bf16, m![{ ChipMap<2> }, Sl, Width]>::from_vec(flat).to_hbm(&mut d.pdma),
        )
        .unwrap();
        let dm: Tile = hbm.to_dm(&mut d.tdma);
        let combine = ExpertCombine::<Parallel<2>>::new();
        let m_begin = Method::<{ Context::Tdma }, { Transfer::Tdma }, { Quant::Inherit }>;
        let m_finish = Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
        let ((), inf) = combine.forward(d, m_begin, &mut (), Begin(&dm));
        let sum = combine.forward(d, m_finish, &mut (), (&dm, inf));
        let got = ready(
            sum.to_hbm::<m![Sl, Width]>(&mut d.tdma)
                .to_host::<m![{ ChipMap<2> }, Sl, Width]>(&mut d.pdma),
        )
        .unwrap()
        .into_vec();
        for i in 0..n {
            let expected = bf16::from_f32(c0[i].to_f32() + c1[i].to_f32());
            assert_eq!(got[i].to_bits(), expected.to_bits(), "chip0[{i}]");
            assert_eq!(got[n + i].to_bits(), expected.to_bits(), "chip1[{i}]");
        }
    }
}
