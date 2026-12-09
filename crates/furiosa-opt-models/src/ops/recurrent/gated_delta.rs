//! Chunkwise WY gated-delta recurrence combinator parameterized by schedule algebra.

use crate::Module;
use crate::load::Load;
use crate::schedule::algebra::{
    Engine, Mapping, MemoryLevel, Method, Quantization, SequenceMapping,
};
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Default chunk length in rows for chunkwise WY recurrence execution.
pub const CHUNK_SIZE: u16 = 32;

const _: () = {
    assert!(mapping(0, 1).is_legal());
    assert!(mapping(1, 1).is_legal());
    assert!(mapping(CHUNK_SIZE, 1).is_legal());
    assert!(mapping(256, 4).is_legal());
    assert!(!mapping(CHUNK_SIZE, 0).is_legal());
    assert!(mapping(0, 1).sequence.tile_rows == 1);
    assert!(mapping(CHUNK_SIZE, 1).sequence.tile_rows == CHUNK_SIZE);
    assert!(mapping(256, 1).sequence.tile_rows == CHUNK_SIZE);
    assert!(GatedDelta::<4, 16, 128, 4, (), (), ()>::head_pad() == 16);
    assert!(GatedDelta::<4, 32, 128, 4, (), (), ()>::head_pad() == 32);
    assert!(GatedDelta::<4, 16, 128, 4, (), (), ()>::fast_tiles32());
    assert!(!GatedDelta::<0, 16, 128, 4, (), (), ()>::fast_tiles32());
    assert!(!GatedDelta::<4, 6, 128, 4, (), (), ()>::fast_tiles32());
    assert!(matches!(
        method(Engine::Main, Quantization::Bf16).engine,
        Engine::Main
    ));
    assert!(matches!(
        method(Engine::Sub, Quantization::Fp8).engine,
        Engine::Sub
    ));
};

/// Linear-time gated-delta recurrence composing `front`, `recurrence`, and `out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(Front, Recurrence, Out))]
pub struct GatedDelta<
    const KEY_HEADS: usize,
    const VAL_HEADS: usize,
    const HEAD_DIM: usize,
    const TAPS: usize,
    Front,
    Recurrence,
    Out,
> {
    pub front: Front,
    pub recurrence: Recurrence,
    pub out: Out,
}

impl<
    const KEY_HEADS: usize,
    const VAL_HEADS: usize,
    const HEAD_DIM: usize,
    const TAPS: usize,
    Front,
    Recurrence,
    Out,
> GatedDelta<KEY_HEADS, VAL_HEADS, HEAD_DIM, TAPS, Front, Recurrence, Out>
{
    /// Combines `front`, `recurrence`, and `out` into a gated-delta mixer.
    pub const fn new(front: Front, recurrence: Recurrence, out: Out) -> Self {
        Self {
            front,
            recurrence,
            out,
        }
    }

    /// Returns the padded value-head width used by chunkwise DM recurrence tiles.
    pub const fn head_pad() -> usize {
        if VAL_HEADS <= 16 { 16 } else { 32 }
    }

    /// Returns whether the head geometry satisfies the 32-tile fast recurrence path.
    pub const fn fast_tiles32() -> bool {
        VAL_HEADS.is_multiple_of(4) && KEY_HEADS > 0 && VAL_HEADS.is_multiple_of(KEY_HEADS)
    }
}

/// A composition, not an op.
impl<
    X,
    const KEY_HEADS: usize,
    const VAL_HEADS: usize,
    const HEAD_DIM: usize,
    const TAPS: usize,
    Front,
    Recurrence,
    Out,
> !crate::Op<X> for GatedDelta<KEY_HEADS, VAL_HEADS, HEAD_DIM, TAPS, Front, Recurrence, Out>
{
}

impl<
    X,
    A,
    B,
    O,
    S,
    const KEY_HEADS: usize,
    const VAL_HEADS: usize,
    const HEAD_DIM: usize,
    const TAPS: usize,
    Front,
    Recurrence,
    Out,
    Env: Copy,
> Module<X, Env, S> for GatedDelta<KEY_HEADS, VAL_HEADS, HEAD_DIM, TAPS, Front, Recurrence, Out>
where
    Front: for<'d> Module<X, Env, &'d mut (), Output = A>,
    Recurrence: Module<A, Env, S, Output = B>,
    Out: for<'d> Module<B, Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: Env, state: S, input: X) -> O {
        const {
            assert!(KEY_HEADS > 0 && VAL_HEADS > 0 && HEAD_DIM > 0 && TAPS > 0);
            assert!(VAL_HEADS.is_multiple_of(KEY_HEADS));
        }
        let prepared = self.front.forward(&mut *device, env, &mut (), input);
        let scanned = self.recurrence.forward(&mut *device, env, state, prepared);
        self.out.forward(device, env, &mut (), scanned)
    }
}

/// Returns the chunkwise DM hardware mapping for `live_rows` across `chips`.
pub const fn mapping(live_rows: u16, chips: u8) -> Mapping {
    let tile_rows = if live_rows == 0 {
        1
    } else if live_rows <= CHUNK_SIZE {
        live_rows
    } else {
        CHUNK_SIZE
    };
    Mapping {
        memory: MemoryLevel::Dm,
        chip: chips,
        cluster: Mapping::MAX_CLUSTER,
        pe: Mapping::MAX_PE,
        slice_factor: Mapping::MAX_SLICE_FACTOR,
        sequence: SequenceMapping {
            tile_rows,
            depth: 2,
        },
        sram_pages: 8,
    }
}

/// Returns the execution method for `engine` and `quantization`.
pub const fn method(engine: Engine, quantization: Quantization) -> Method {
    Method {
        engine,
        quantization,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::bridge::Scheduled;
    use crate::schedule::tagless::{Eval, Schedule, Trace, TraceStmt};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    struct Stage(&'static str, i32);

    impl Module<i32, &RefCell<Vec<&'static str>>, &mut ()> for Stage {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<&'static str>>,
            _: &mut (),
            input: i32,
        ) -> i32 {
            trace.borrow_mut().push(self.0);
            input + self.1
        }
    }

    struct StatefulScan;

    impl Module<i32, &RefCell<Vec<&'static str>>, &mut i32> for StatefulScan {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<&'static str>>,
            state: &mut i32,
            input: i32,
        ) -> i32 {
            trace.borrow_mut().push("recurrence");
            *state += input;
            *state
        }
    }

    struct Add(i32);

    impl Module<i32, (), &mut ()> for Add {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: (), _: &mut (), input: i32) -> i32 {
            input + self.0
        }
    }

    /// Head padding and fast 32-tile geometry predicates reflect value/key head divisibility.
    #[test]
    fn head_pad_and_fast_tiles32_geometry_rules() {
        assert_eq!(CHUNK_SIZE, 32);
        assert_eq!(GatedDelta::<4, 8, 128, 4, (), (), ()>::head_pad(), 16);
        assert_eq!(GatedDelta::<4, 16, 128, 4, (), (), ()>::head_pad(), 16);
        assert_eq!(GatedDelta::<4, 17, 128, 4, (), (), ()>::head_pad(), 32);
        assert_eq!(GatedDelta::<8, 32, 128, 4, (), (), ()>::head_pad(), 32);

        assert!(GatedDelta::<4, 16, 128, 4, (), (), ()>::fast_tiles32());
        assert!(GatedDelta::<8, 32, 128, 4, (), (), ()>::fast_tiles32());
        assert!(!GatedDelta::<0, 16, 128, 4, (), (), ()>::fast_tiles32());
        assert!(!GatedDelta::<3, 16, 128, 4, (), (), ()>::fast_tiles32());
        assert!(!GatedDelta::<2, 6, 128, 4, (), (), ()>::fast_tiles32());
    }

    /// Chunkwise mapping clamps `tile_rows` to `1..=CHUNK_SIZE` on DM with depth 2 and 8 SRAM pages.
    #[test]
    fn mapping_and_method_enforce_chunkwise_dm_bounds() {
        let zero = mapping(0, 1);
        assert!(zero.is_legal());
        assert_eq!(
            zero.sequence,
            SequenceMapping {
                tile_rows: 1,
                depth: 2
            }
        );

        let small = mapping(12, 1);
        assert!(small.is_legal());
        assert_eq!(small.memory, MemoryLevel::Dm);
        assert_eq!(small.chip, 1);
        assert_eq!(small.cluster, 2);
        assert_eq!(small.pe, 4);
        assert_eq!(small.slice_factor, 64);
        assert_eq!(
            small.sequence,
            SequenceMapping {
                tile_rows: 12,
                depth: 2
            }
        );
        assert_eq!(small.sram_pages, 8);

        let exact = mapping(32, 2);
        assert!(exact.is_legal());
        assert_eq!(
            exact.sequence,
            SequenceMapping {
                tile_rows: 32,
                depth: 2
            }
        );

        let large = mapping(256, 4);
        assert!(large.is_legal());
        assert_eq!(large.chip, 4);
        assert_eq!(
            large.sequence,
            SequenceMapping {
                tile_rows: CHUNK_SIZE,
                depth: 2,
            }
        );
        assert_eq!(large.sram_pages, 8);

        assert!(!mapping(32, 0).is_legal());

        for engine in Engine::ALL {
            for quantization in Quantization::ALL {
                assert_eq!(
                    method(engine, quantization),
                    Method {
                        engine,
                        quantization,
                    }
                );
            }
        }
    }

    /// `GatedDelta` executes `front -> recurrence -> out` and threads caller-owned recurrent state.
    #[test]
    fn module_runs_front_recurrence_out_with_persistent_state() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let mixer = GatedDelta::<4, 16, 128, 4, _, _, _>::new(
            Stage("front", 2),
            StatefulScan,
            Stage("out", 10),
        );

        let mut state = 3;
        let first = mixer.forward(device, trace, &mut state, 5);
        assert_eq!(first, 20);
        assert_eq!(state, 10);
        assert_eq!(*trace.borrow(), ["front", "recurrence", "out"]);

        trace.borrow_mut().clear();
        let second = mixer.forward(device, trace, &mut state, 1);
        assert_eq!(second, 23);
        assert_eq!(state, 13);
        assert_eq!(*trace.borrow(), ["front", "recurrence", "out"]);
    }

    /// `GatedDelta` integrates with `Scheduled` for both `Eval` and `Trace`.
    #[test]
    fn gated_delta_works_with_scheduled_bridge() {
        const DELTA_MAPPING: Mapping = mapping(64, 2);
        const EXEC: Method = method(Engine::Main, Quantization::Bf16);

        let step =
            Scheduled::<_, "gated_delta", DELTA_MAPPING, EXEC>::new(GatedDelta::<
                4,
                16,
                128,
                4,
                _,
                _,
                _,
            >::new(
                Add(1), Add(2), Add(3)
            ));

        let mut trace = Trace::new("delta_step");
        let x = trace.param::<i32>("x", DELTA_MAPPING);
        let y = trace.run(&step, x);
        trace.finish(y);
        assert_eq!(
            trace.block().stmts,
            vec![TraceStmt::Run {
                bind: "v0".into(),
                op: "gated_delta".into(),
                args: vec!["x".into()],
                mapping: DELTA_MAPPING,
                method: EXEC,
            }]
        );

        let _lease = DEVICE.blocking_lock();
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let mut eval = Eval::new(&mut device);
        assert_eq!(eval.run(&step, 4), 10);
    }
}
