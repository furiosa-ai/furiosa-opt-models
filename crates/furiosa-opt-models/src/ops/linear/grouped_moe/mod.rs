//! Bucket-free grouped mixture-of-experts combinator over [`Module`], [`Mapping`], and [`Method`].

pub use cluster_nvfp4::{
    ActRows8, ClusterNvfp4SwiGlu, CsDnTable, CsGuTable, DispatchPlan, EpSlotCombine,
    LayeredCsDnTable, LayeredCsGuTable, PackedNvfp4Experts, PipeState, SlotTable,
    run_cluster_nvfp4_layer,
};
pub use cluster_nvfp4_e8::{
    ActRows8E8, ClusterE8, CsDn, CsGu, DispatchPlanE8, GateUpF8, LayeredDnE8, LayeredGuE8,
    SlotTableBf16, SlotTableFp8,
};
pub use leaves::{ExpertCombine, GroupedExpertFfn, InFlightCombine};
pub use stacked::{
    StackedFp8, StackedSwiGlu, pack_down_fp8, pack_down_scales, pack_gate_up_fp8,
    pack_gate_up_scales,
};
pub use stacked_blocked::{
    DownBlockedPackets, DownScaleBlockLayout, GuBlockedPackets, GuScaleBlockLayout,
    pack_blocked_down_fp8, pack_blocked_down_scales, pack_blocked_gate_up_fp8,
    pack_blocked_gate_up_scales,
};
pub use swiglu::{ExpertBatched, ExpertProj, GroupedSwiGlu};
pub use tp2_nvfp4::{
    DispatchPlanE4, FlatGroupE4, FlatLayersE4, LayerGroupsE4, LayeredTp2Nvfp4, PairActFp8,
    PairSlotTableBf16, TP2_EXPERT_BYTES, fold_eighth_e4m3, pack_tp2_expert, run_tp2_layer,
    snake_e4_slot,
};

use crate::Module;
use crate::load::Load;
use crate::schedule::algebra::{Context, Mapping, Transfer};
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub mod cluster_nvfp4;
pub mod cluster_nvfp4_e8;
pub mod combine;
mod compact_c0;
pub mod leaves;
pub mod stacked;
pub mod stacked_blocked;
pub mod swiglu;
pub mod tp2_nvfp4;

/// Row threshold at or below which direct DM group-2 execution beats histogram compaction.
pub const DIRECT_SMALL_MAX_ROWS: u16 = 8;

/// Five-level DM hardware placement for grouped MoE expert tiles across `Chips`.
pub struct MoeGroupMap<Rows, Width, Chips = m![1]>(PhantomData<(Rows, Width, Chips)>);

impl<Rows: AxisName, Width: AxisName, Chips: M> Mapping for MoeGroupMap<Rows, Width, Chips> {
    type Sequence = m![Rows];
    type Chip = Chips;
    type Cluster = m![2];
    type Slice = m![256];
    type InSlice = m![Width / 256];
}

const _: () = {
    assert!(!is_direct_small(0));
    assert!(is_direct_small(1));
    assert!(is_direct_small(DIRECT_SMALL_MAX_ROWS));
    assert!(!is_direct_small(DIRECT_SMALL_MAX_ROWS + 1));
    assert!(expert_group(DIRECT_SMALL_MAX_ROWS) == 2);
    assert!(expert_group(DIRECT_SMALL_MAX_ROWS + 1) == 8);
    assert!(matches!(context(), Context::Main));
    assert!(matches!(exchange_transfer(1), Transfer::Noop));
    assert!(matches!(exchange_transfer(4), Transfer::Pdma));
};

/// Sparse-expert combinator composing routing, local experts, and an optional shared branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(Router, Routed, Shared))]
pub struct GroupedMoe<const LOCAL_EXPERTS: usize, const TOP_K: usize, Router, Routed, Shared = ()> {
    pub router: Router,
    pub routed: Routed,
    pub shared: Shared,
}

impl<const LOCAL_EXPERTS: usize, const TOP_K: usize, Router, Routed, Shared>
    GroupedMoe<LOCAL_EXPERTS, TOP_K, Router, Routed, Shared>
{
    /// Combines `router`, `routed`, and `shared` into a grouped MoE block.
    pub const fn new(router: Router, routed: Routed, shared: Shared) -> Self {
        Self {
            router,
            routed,
            shared,
        }
    }
}

/// A composition, not an op.
impl<X, const LOCAL_EXPERTS: usize, const TOP_K: usize, Router, Routed, Shared> !crate::Op<X>
    for GroupedMoe<LOCAL_EXPERTS, TOP_K, Router, Routed, Shared>
{
}

impl<
    X,
    R,
    Y,
    Z,
    S,
    const LOCAL_EXPERTS: usize,
    const TOP_K: usize,
    Router,
    Routed,
    Shared,
    Env: Copy,
> Module<X, Env, S> for GroupedMoe<LOCAL_EXPERTS, TOP_K, Router, Routed, Shared>
where
    Router: for<'d, 'x> Module<&'x X, Env, &'d mut (), Output = R>,
    Routed: for<'x, 'r> Module<(&'x X, &'r R), Env, S, Output = Y>,
    Shared: for<'d, 'x> Module<&'x X, Env, &'d mut (), Output = Z>,
{
    type Output = (Y, Z);

    fn forward(&self, device: &mut Device, env: Env, state: S, input: X) -> (Y, Z) {
        const {
            assert!(LOCAL_EXPERTS > 0 && TOP_K > 0);
        }
        let route = self.router.forward(&mut *device, env, &mut (), &input);
        let routed = self
            .routed
            .forward(&mut *device, env, state, (&input, &route));
        let shared = self.shared.forward(device, env, &mut (), &input);
        (routed, shared)
    }
}

impl<X, R, Y, S, const LOCAL_EXPERTS: usize, const TOP_K: usize, Router, Routed, Env: Copy>
    Module<X, Env, S> for GroupedMoe<LOCAL_EXPERTS, TOP_K, Router, Routed, ()>
where
    Router: for<'d, 'x> Module<&'x X, Env, &'d mut (), Output = R>,
    Routed: for<'x, 'r> Module<(&'x X, &'r R), Env, S, Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, env: Env, state: S, input: X) -> Y {
        const {
            assert!(LOCAL_EXPERTS > 0 && TOP_K > 0);
        }
        let route = self.router.forward(&mut *device, env, &mut (), &input);
        self.routed.forward(device, env, state, (&input, &route))
    }
}

/// Wrapper forwarding `(input, residual)` through a [`GroupedMoe`] whose routed leaf fuses `+ residual`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(M))]
pub struct WithResidual<M>(#[load(rename = "")] pub M);

impl<X, A, R, Y, S, const LOCAL_EXPERTS: usize, const TOP_K: usize, Router, Routed, Env: Copy>
    Module<(X, A), Env, S> for WithResidual<GroupedMoe<LOCAL_EXPERTS, TOP_K, Router, Routed, ()>>
where
    Router: for<'d, 'x> Module<&'x X, Env, &'d mut (), Output = R>,
    Routed: for<'x, 'r> Module<(&'x X, &'r R, A), Env, S, Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, env: Env, state: S, (input, residual): (X, A)) -> Y {
        const {
            assert!(LOCAL_EXPERTS > 0 && TOP_K > 0);
        }
        let route = self.0.router.forward(&mut *device, env, &mut (), &input);
        self.0
            .routed
            .forward(device, env, state, (&input, &route, residual))
    }
}

impl<X, L, A, R, Y, S, const LOCAL_EXPERTS: usize, const TOP_K: usize, Router, Routed, Env: Copy>
    Module<(X, L, A), Env, S> for WithResidual<GroupedMoe<LOCAL_EXPERTS, TOP_K, Router, Routed, ()>>
where
    Router: for<'d> Module<L, Env, &'d mut (), Output = R>,
    Routed: for<'x, 'r> Module<(&'x X, &'r R, A), Env, S, Output = Y>,
{
    type Output = Y;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        state: S,
        (input, logits, residual): (X, L, A),
    ) -> Y {
        const {
            assert!(LOCAL_EXPERTS > 0 && TOP_K > 0);
        }
        let route = self.0.router.forward(&mut *device, env, &mut (), logits);
        self.0
            .routed
            .forward(device, env, state, (&input, &route, residual))
    }
}

/// Returns whether `live_rows` uses the direct DM small-batch path rather than histogram compaction.
pub const fn is_direct_small(live_rows: u16) -> bool {
    live_rows > 0 && live_rows <= DIRECT_SMALL_MAX_ROWS
}

/// Returns the hardware expert group size for `live_rows`.
pub const fn expert_group(live_rows: u16) -> u8 {
    if is_direct_small(live_rows) { 2 } else { 8 }
}

/// Execution context for grouped MoE expert contractions.
pub const fn context() -> Context {
    Context::Main
}

/// Returns the boundary transfer required to exchange routed activations across `chips`.
pub const fn exchange_transfer(chips: u8) -> Transfer {
    if chips > 1 {
        Transfer::Pdma
    } else {
        Transfer::Noop
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::algebra::{Method, Quant, fits_sram, is_legal_convert};
    use crate::tests::DEVICE;
    use std::cell::RefCell;

    axes![Rows = 64, Hidden = 2048];

    struct DummyRouter(i32);

    impl Module<&i32, &RefCell<Vec<&'static str>>, &mut ()> for DummyRouter {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<&'static str>>,
            _: &mut (),
            input: &i32,
        ) -> i32 {
            trace.borrow_mut().push("router");
            input + self.0
        }
    }

    impl<const CTX: Context, const TR: Transfer, const Q: Quant>
        Module<&i32, Method<CTX, TR, Q>, &mut ()> for DummyRouter
    {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: Method<CTX, TR, Q>, _: &mut (), input: &i32) -> i32 {
            input + self.0
        }
    }

    struct DummyRouted(i32);

    impl Module<(&i32, &i32), &RefCell<Vec<&'static str>>, &mut i32> for DummyRouted {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<&'static str>>,
            state: &mut i32,
            (input, route): (&i32, &i32),
        ) -> i32 {
            trace.borrow_mut().push("routed");
            *state += *route;
            input * self.0 + route
        }
    }

    impl<const CTX: Context, const TR: Transfer, const Q: Quant>
        Module<(&i32, &i32), Method<CTX, TR, Q>, &mut ()> for DummyRouted
    {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            _: Method<CTX, TR, Q>,
            _: &mut (),
            (input, route): (&i32, &i32),
        ) -> i32 {
            input * self.0 + route
        }
    }

    struct DummyShared(i32);

    impl Module<&i32, &RefCell<Vec<&'static str>>, &mut ()> for DummyShared {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<&'static str>>,
            _: &mut (),
            input: &i32,
        ) -> i32 {
            trace.borrow_mut().push("shared");
            input + self.0
        }
    }

    /// `MoeGroupMap` satisfies hardware legality and PDMA cross-chip conversion rules.
    #[test]
    fn mapping_and_exchange_transfer_contract() {
        type Single = MoeGroupMap<Rows, Hidden, m![1]>;
        type Tp4 = MoeGroupMap<Rows, Hidden, m![4]>;
        assert!(fits_sram::<bf16, Single>());
        assert!(fits_sram::<bf16, Tp4>());
        assert!(is_legal_convert::<Single, Single>(exchange_transfer(1)));
        assert!(is_legal_convert::<Single, Tp4>(exchange_transfer(4)));
        assert!(!is_legal_convert::<Single, Tp4>(Transfer::Tdma));
        assert_eq!(context(), Context::Main);
    }

    /// `GroupedMoe` runs `router -> routed(state) -> shared` in order and accepts `Method` env.
    #[test]
    fn executes_router_routed_shared_and_method_env() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });

        let trace = RefCell::new(Vec::new());
        let mut state = 10;
        let with_shared =
            GroupedMoe::<8, 2, _, _, _>::new(DummyRouter(3), DummyRouted(2), DummyShared(5));
        let (routed, shared) = with_shared.forward(device, &trace, &mut state, 7);
        assert_eq!((routed, shared), (24, 12));
        assert_eq!(state, 20);
        assert_eq!(*trace.borrow(), ["router", "routed", "shared"]);

        let moe = GroupedMoe::<8, 2, _, _>::new(DummyRouter(3), DummyRouted(2), ());
        let out = moe.forward(
            device,
            Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>,
            &mut (),
            7,
        );
        assert_eq!(out, 24);
    }
}
