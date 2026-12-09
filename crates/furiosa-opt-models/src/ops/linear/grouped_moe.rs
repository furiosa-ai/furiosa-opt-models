//! Bucket-free grouped mixture-of-experts combinator parameterized by schedule algebra.

use crate::Module;
use crate::load::Load;
use crate::schedule::algebra::{
    Engine, Mapping, MemoryLevel, Method, Quantization, SequenceMapping, Transfer, is_legal_convert,
};
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Row threshold at or below which direct DM group-2 execution beats histogram compaction.
pub const DIRECT_SMALL_MAX_ROWS: u16 = 8;

const _: () = {
    assert!(!is_direct_small(0));
    assert!(is_direct_small(1));
    assert!(is_direct_small(DIRECT_SMALL_MAX_ROWS));
    assert!(!is_direct_small(DIRECT_SMALL_MAX_ROWS + 1));
    assert!(expert_group(DIRECT_SMALL_MAX_ROWS) == 2);
    assert!(expert_group(DIRECT_SMALL_MAX_ROWS + 1) == 8);
    assert!(mapping(1, 1).is_legal());
    assert!(mapping(DIRECT_SMALL_MAX_ROWS, 1).is_legal());
    assert!(mapping(DIRECT_SMALL_MAX_ROWS + 1, 4).is_legal());
    assert!(!mapping(DIRECT_SMALL_MAX_ROWS, 0).is_legal());
    assert!(matches!(method(Quantization::Bf16).engine, Engine::Main));
    assert!(matches!(exchange_transfer(1), Transfer::Noop));
    assert!(matches!(exchange_transfer(4), Transfer::Pdma));
    assert!(is_legal_convert(
        mapping(8, 1),
        mapping(8, 1),
        exchange_transfer(1)
    ));
    assert!(is_legal_convert(
        mapping(64, 1),
        mapping(64, 4),
        exchange_transfer(4)
    ));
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

/// Returns whether `live_rows` uses the direct DM small-batch path rather than histogram compaction.
pub const fn is_direct_small(live_rows: u16) -> bool {
    live_rows > 0 && live_rows <= DIRECT_SMALL_MAX_ROWS
}

/// Returns the hardware expert group size for `live_rows`.
pub const fn expert_group(live_rows: u16) -> u8 {
    if is_direct_small(live_rows) { 2 } else { 8 }
}

/// Returns the DM hardware mapping for `live_rows` across `chips`.
pub const fn mapping(live_rows: u16, chips: u8) -> Mapping {
    let (sequence, sram_pages) = if is_direct_small(live_rows) {
        let tile_rows = if live_rows > 1 { live_rows } else { 1 };
        (
            SequenceMapping {
                tile_rows,
                depth: 1,
            },
            6,
        )
    } else {
        (
            SequenceMapping {
                tile_rows: 256,
                depth: 2,
            },
            10,
        )
    };
    Mapping {
        memory: MemoryLevel::Dm,
        chip: chips,
        cluster: Mapping::MAX_CLUSTER,
        pe: Mapping::MAX_PE,
        slice_factor: Mapping::MAX_SLICE_FACTOR,
        sequence,
        sram_pages,
    }
}

/// Returns the main-engine execution method for `quantization`.
pub const fn method(quantization: Quantization) -> Method {
    Method {
        engine: Engine::Main,
        quantization,
    }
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
    use crate::schedule::algebra::is_legal_convert;
    use crate::schedule::bridge::Scheduled;
    use crate::schedule::tagless::{Eval, Schedule, Trace, TraceStmt};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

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

    struct DummyRouted;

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
            *state += 1;
            input * route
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

    struct StatelessRouter;

    impl Module<&i32, (), &mut ()> for StatelessRouter {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: (), _: &mut (), input: &i32) -> i32 {
            *input + 1
        }
    }

    struct StatelessRouted;

    impl Module<(&i32, &i32), (), &mut ()> for StatelessRouted {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: (), _: &mut (), (input, route): (&i32, &i32)) -> i32 {
            input * route
        }
    }

    /// Small-row threshold switches between direct group-2 and compacted group-8 schedules.
    #[test]
    fn small_batch_dispatch_boundary_and_expert_group() {
        assert_eq!(DIRECT_SMALL_MAX_ROWS, 8);
        assert!(!is_direct_small(0));
        for rows in 1..=DIRECT_SMALL_MAX_ROWS {
            assert!(is_direct_small(rows));
            assert_eq!(expert_group(rows), 2);
        }
        for rows in [9, 16, 64, 256, 1024] {
            assert!(!is_direct_small(rows));
            assert_eq!(expert_group(rows), 8);
        }
    }

    /// Mapping and exchange transfer reflect direct vs compacted DM geometry and multi-chip PDMA.
    #[test]
    fn mapping_method_and_exchange_transfer_contract() {
        let small = mapping(4, 1);
        assert!(small.is_legal());
        assert_eq!(small.memory, MemoryLevel::Dm);
        assert_eq!(small.chip, 1);
        assert_eq!(small.cluster, 2);
        assert_eq!(small.pe, 4);
        assert_eq!(small.slice_factor, 64);
        assert_eq!(
            small.sequence,
            SequenceMapping {
                tile_rows: 4,
                depth: 1
            }
        );
        assert_eq!(small.sram_pages, 6);

        let edge = mapping(8, 2);
        assert!(edge.is_legal());
        assert_eq!(
            edge.sequence,
            SequenceMapping {
                tile_rows: 8,
                depth: 1
            }
        );
        assert_eq!(edge.sram_pages, 6);

        let compact = mapping(9, 4);
        assert!(compact.is_legal());
        assert_eq!(compact.memory, MemoryLevel::Dm);
        assert_eq!(compact.chip, 4);
        assert_eq!(
            compact.sequence,
            SequenceMapping {
                tile_rows: 256,
                depth: 2,
            }
        );
        assert_eq!(compact.sram_pages, 10);

        let zero_rows = mapping(0, 1);
        assert!(zero_rows.is_legal());
        assert_eq!(zero_rows.sequence.tile_rows, 256);
        assert!(!mapping(4, 0).is_legal());

        for quantization in Quantization::ALL {
            assert_eq!(
                method(quantization),
                Method {
                    engine: Engine::Main,
                    quantization,
                }
            );
        }

        assert_eq!(exchange_transfer(0), Transfer::Noop);
        assert_eq!(exchange_transfer(1), Transfer::Noop);
        assert_eq!(exchange_transfer(2), Transfer::Pdma);
        assert_eq!(exchange_transfer(4), Transfer::Pdma);
        assert!(is_legal_convert(
            mapping(64, 1),
            mapping(64, 4),
            exchange_transfer(4)
        ));
    }

    /// `GroupedMoe` evaluates router, routed experts with caller state, and optional shared branch.
    #[test]
    fn module_composes_router_routed_and_shared_in_order() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let mut calls = 0;

        let with_shared =
            GroupedMoe::<32, 4, _, _, _>::new(DummyRouter(2), DummyRouted, DummyShared(10));
        let (routed, shared) = with_shared.forward(device, trace, &mut calls, 5);
        assert_eq!(routed, 35);
        assert_eq!(shared, 15);
        assert_eq!(calls, 1);
        assert_eq!(*trace.borrow(), ["router", "routed", "shared"]);

        trace.borrow_mut().clear();
        let routed_only = GroupedMoe::<32, 4, _, _, ()>::new(DummyRouter(1), DummyRouted, ());
        let out = routed_only.forward(device, trace, &mut calls, 6);
        assert_eq!(out, 42);
        assert_eq!(calls, 2);
        assert_eq!(*trace.borrow(), ["router", "routed"]);
    }

    /// `GroupedMoe` plugs directly into `Scheduled` for both `Eval` and `Trace`.
    #[test]
    fn grouped_moe_works_with_scheduled_bridge() {
        const MOE_MAPPING: Mapping = mapping(64, 4);
        const EXEC: Method = method(Quantization::Fp8);

        let step =
            Scheduled::<_, "grouped_moe", MOE_MAPPING, EXEC>::new(
                GroupedMoe::<16, 2, _, _, ()>::new(StatelessRouter, StatelessRouted, ()),
            );

        let mut trace = Trace::new("moe_step");
        let x = trace.param::<i32>("x", MOE_MAPPING);
        let y = trace.run(&step, x);
        trace.finish(y);
        assert_eq!(
            trace.block().stmts,
            vec![TraceStmt::Run {
                bind: "v0".into(),
                op: "grouped_moe".into(),
                args: vec!["x".into()],
                mapping: MOE_MAPPING,
                method: EXEC,
            }]
        );

        let _lease = DEVICE.blocking_lock();
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let mut eval = Eval::new(&mut device);
        assert_eq!(eval.run(&step, 4), 20);
    }
}
