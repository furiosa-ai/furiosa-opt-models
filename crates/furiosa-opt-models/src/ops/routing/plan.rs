//! Separable [`RoutePlan`] leaf parameterized by [`Method`] and elidable on small live batches.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Compaction, RouteDispatch, Routes};
use crate::load::Load;
use crate::ops::linear::grouped_moe::is_direct_small;
use crate::schedule::algebra::{Context, Method, Quant, Transfer};
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;
use crate::{Module, Op};

const fn check_plan(context: Context, transfer: Transfer, quant: Quant) {
    assert!(matches!(context, Context::Sub | Context::Main));
    assert!(matches!(
        transfer,
        Transfer::Noop | Transfer::Switch | Transfer::Tdma
    ));
    assert!(matches!(quant, Quant::Bf16 | Quant::Inherit));
}

/// Separable wave-compaction planner controlled by [`Method`] and elidable on small live batches.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Dispatch))]
pub struct RoutePlan<
    LocalExperts: AxisName,
    Chips: M = Chip,
    const PACK_SLOTS: bool = true,
    Dispatch = RouteDispatch<LocalExperts, Chips, PACK_SLOTS>,
> {
    #[load(rename = "")]
    pub dispatch: Dispatch,
    _shape: PhantomData<fn() -> (LocalExperts, Chips)>,
}

impl<LocalExperts: AxisName, Chips: M, const PACK_SLOTS: bool, Dispatch>
    RoutePlan<LocalExperts, Chips, PACK_SLOTS, Dispatch>
{
    /// Wraps a [`RouteDispatch`] primitive as a standalone scheduler-addressable leaf.
    pub const fn new(dispatch: Dispatch) -> Self {
        Self {
            dispatch,
            _shape: PhantomData,
        }
    }

    /// Returns whether `live_rows` bypasses wave compaction on the direct small-batch path.
    pub const fn elides(live_rows: u16) -> bool {
        is_direct_small(live_rows)
    }
}

impl<LocalExperts: AxisName, Chips: M, const PACK_SLOTS: bool, Dispatch, I> !Op<I>
    for RoutePlan<LocalExperts, Chips, PACK_SLOTS, Dispatch>
{
}

impl<
    E: AxisName,
    R: AxisName,
    K: AxisName,
    C: M,
    const PACK: bool,
    D,
    const CTX: Context,
    const TR: Transfer,
    const Q: Quant,
> Module<(&Routes<R, K, C>, &Value<C>), Method<CTX, TR, Q>, &mut ()> for RoutePlan<E, C, PACK, D>
where
    D: for<'a, 's> Module<
            (&'a Routes<R, K, C>, &'a Value<C>),
            Method<CTX, TR, Q>,
            &'s mut (),
            Output = Compaction<E, R, K, C>,
        >,
{
    type Output = Compaction<E, R, K, C>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CTX, TR, Q>,
        state: &mut (),
        input: (&Routes<R, K, C>, &Value<C>),
    ) -> Self::Output {
        const { check_plan(CTX, TR, Q) }
        self.dispatch.forward(device, method, state, input)
    }
}

impl<
    E: AxisName,
    R: AxisName,
    K: AxisName,
    C: M,
    const PACK: bool,
    D,
    const CTX: Context,
    const TR: Transfer,
    const Q: Quant,
> Module<&Routes<R, K, C>, Method<CTX, TR, Q>, &mut ()> for RoutePlan<E, C, PACK, D>
where
    D: for<'a, 's> Module<
            &'a Routes<R, K, C>,
            Method<CTX, TR, Q>,
            &'s mut (),
            Output = Compaction<E, R, K, C>,
        >,
{
    type Output = Compaction<E, R, K, C>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CTX, TR, Q>,
        state: &mut (),
        routes: &Routes<R, K, C>,
    ) -> Self::Output {
        const { check_plan(CTX, TR, Q) }
        self.dispatch.forward(device, method, state, routes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::linear::grouped_moe::DIRECT_SMALL_MAX_ROWS;
    use crate::ops::routing::SoftmaxTopKRouter;

    axes![Rows = 8, Hidden = 16, Experts = 8, TopK = 2, Sl = 64];

    /// `RoutePlan::elides` matches the direct small-batch threshold (`<= 8` live rows).
    #[test]
    fn elides_direct_rows() {
        assert!(!RoutePlan::<Experts>::elides(0));
        assert!(RoutePlan::<Experts>::elides(1));
        assert!(RoutePlan::<Experts>::elides(DIRECT_SMALL_MAX_ROWS));
        assert!(!RoutePlan::<Experts>::elides(DIRECT_SMALL_MAX_ROWS + 1));
    }

    /// `RoutePlan` and DM/HBM `SoftmaxTopKRouter` expose `Context::Sub` and `Context::Main` `Module`s.
    #[test]
    fn method_bounds_compile() {
        type DmIn = DmTensor<bf16, m![1], m![1 # 2], m![Sl], m![Rows, Hidden]>;
        type Router = SoftmaxTopKRouter<Experts, TopK, Hidden, m![1]>;
        let _sub_dm: fn(&Router, &mut Device, &DmIn) -> Routes<Rows, TopK, m![1]> = |r, d, x| {
            Module::forward(
                r,
                d,
                Method::<{ Context::Sub }, { Transfer::Noop }, { Quant::Bf16 }>,
                &mut (),
                x,
            )
        };
        let _main_live: fn(
            &Router,
            &mut Device,
            (&HbmTensor<bf16, m![1], m![Rows, Hidden]>, &Value<m![1]>),
        ) -> Routes<Rows, TopK, m![1]> = |r, d, x| {
            Module::forward(
                r,
                d,
                Method::<{ Context::Main }, { Transfer::Tdma }, { Quant::Bf16 }>,
                &mut (),
                x,
            )
        };
        let _plan_sub: fn(
            &RoutePlan<Experts, m![1]>,
            &mut Device,
            (&Routes<Rows, TopK, m![1]>, &Value<m![1]>),
        ) -> Compaction<Experts, Rows, TopK, m![1]> = |p, d, x| {
            Module::forward(
                p,
                d,
                Method::<{ Context::Sub }, { Transfer::Noop }, { Quant::Inherit }>,
                &mut (),
                x,
            )
        };
        check_plan(Context::Sub, Transfer::Noop, Quant::Inherit);
        check_plan(Context::Main, Transfer::Switch, Quant::Bf16);
    }
}
