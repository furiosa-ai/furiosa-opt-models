//! Multi-stream hyper-connection residual combinator with single-wave and chunked DM mappings.

use crate::Module;
use crate::load::Load;
use crate::schedule::algebra::{
    Engine, Mapping, MemoryLevel, Method, Quantization, SequenceMapping,
};
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Maximum live rows mapped at one row per slice across a single chip's 512 slices.
pub const SINGLE_WAVE_MAX_ROWS: u16 = Mapping::MAX_SLICES;

/// Tile row height used when live rows exceed one single-wave pass.
pub const CHUNK_ROWS: u16 = 64;

/// Multi-stream hyper-connection composing `expand`, `mix`, and residual `collapse`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(Expand, Mix, Collapse))]
pub struct HyperMix<const STREAMS: usize, const LOW: usize, Expand, Mix, Collapse> {
    pub expand: Expand,
    pub mix: Mix,
    pub collapse: Collapse,
}

impl<const STREAMS: usize, const LOW: usize, Expand, Mix, Collapse>
    HyperMix<STREAMS, LOW, Expand, Mix, Collapse>
{
    /// Creates a multi-stream hyper-connection combinator.
    pub const fn new(expand: Expand, mix: Mix, collapse: Collapse) -> Self {
        assert!(
            Self::is_valid_geometry(),
            "hyper-connection requires 1..=8 streams and positive low-rank width"
        );
        Self {
            expand,
            mix,
            collapse,
        }
    }

    /// Returns whether stream count and low-rank projection width are within hardware limits.
    pub const fn is_valid_geometry() -> bool {
        matches!(STREAMS, 1..=8) && LOW > 0
    }
}

/// A composition, not an op.
impl<const STREAMS: usize, const LOW: usize, X, Expand, Mix, Collapse> !crate::Op<X>
    for HyperMix<STREAMS, LOW, Expand, Mix, Collapse>
{
}

impl<const STREAMS: usize, const LOW: usize, X, A, B, O, S, Expand, Mix, Collapse, Env: Copy>
    Module<X, Env, S> for HyperMix<STREAMS, LOW, Expand, Mix, Collapse>
where
    Expand: for<'d, 'x> Module<&'x X, Env, &'d mut (), Output = A>,
    Mix: for<'a> Module<&'a A, Env, S, Output = B>,
    Collapse: for<'d, 'x, 'b> Module<(&'x X, &'b B), Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: Env, state: S, input: X) -> O {
        let expanded = self.expand.forward(&mut *device, env, &mut (), &input);
        let mixed = self.mix.forward(&mut *device, env, state, &expanded);
        self.collapse
            .forward(device, env, &mut (), (&input, &mixed))
    }
}

const _: () = {
    assert!(HyperMix::<4, 1, (), (), ()>::is_valid_geometry());
    assert!(!HyperMix::<0, 1, (), (), ()>::is_valid_geometry());
    assert!(!HyperMix::<9, 1, (), (), ()>::is_valid_geometry());
    assert!(!HyperMix::<4, 0, (), (), ()>::is_valid_geometry());
    assert!(uses_single_wave(1));
    assert!(uses_single_wave(SINGLE_WAVE_MAX_ROWS));
    assert!(!uses_single_wave(0));
    assert!(!uses_single_wave(SINGLE_WAVE_MAX_ROWS + 1));
    assert!(mapping(SINGLE_WAVE_MAX_ROWS, 1).is_legal());
    assert!(mapping(SINGLE_WAVE_MAX_ROWS, 1).sequence.tile_rows == SINGLE_WAVE_MAX_ROWS);
    assert!(mapping(SINGLE_WAVE_MAX_ROWS, 1).sequence.depth == 1);
    assert!(mapping(SINGLE_WAVE_MAX_ROWS, 1).sram_pages == 4);
    assert!(mapping(SINGLE_WAVE_MAX_ROWS + 1, 4).is_legal());
    assert!(mapping(SINGLE_WAVE_MAX_ROWS + 1, 4).sequence.tile_rows == CHUNK_ROWS);
    assert!(mapping(SINGLE_WAVE_MAX_ROWS + 1, 4).sequence.depth == 2);
    assert!(mapping(SINGLE_WAVE_MAX_ROWS + 1, 4).sram_pages == 6);
    assert!(!mapping(0, 1).is_legal());
    assert!(!mapping(64, 0).is_legal());
    assert!(matches!(
        method(Engine::Main, Quantization::Bf16).engine,
        Engine::Main
    ));
    assert!(matches!(
        method(Engine::Sub, Quantization::Fp8).engine,
        Engine::Sub
    ));
};

/// Returns whether `live_rows` fits in a single 1-row-per-slice wave across one chip's 512 slices.
pub const fn uses_single_wave(live_rows: u16) -> bool {
    matches!(live_rows, 1..=SINGLE_WAVE_MAX_ROWS)
}

/// Canonical hardware mapping selecting single-wave (`<= 512`) or chunked (`> 512`) DM residency.
pub const fn mapping(live_rows: u16, chip: u8) -> Mapping {
    let (tile_rows, depth, sram_pages) = if live_rows <= SINGLE_WAVE_MAX_ROWS {
        (live_rows, 1, 4)
    } else {
        (CHUNK_ROWS, 2, 6)
    };
    Mapping {
        memory: MemoryLevel::Dm,
        chip,
        cluster: Mapping::MAX_CLUSTER,
        pe: Mapping::MAX_PE,
        slice_factor: Mapping::MAX_SLICE_FACTOR,
        sequence: SequenceMapping { tile_rows, depth },
        sram_pages,
    }
}

/// Canonical execution method for hyper-connection mixing on `Main` or `Sub`.
pub const fn method(engine: Engine, quantization: Quantization) -> Method {
    assert!(
        matches!(engine, Engine::Main | Engine::Sub),
        "hyper-connection executes on Main or Sub"
    );
    Method {
        engine,
        quantization,
    }
}

#[cfg(test)]
mod tests {
    use super::{HyperMix, mapping, method, uses_single_wave};
    use crate::Module;
    use crate::schedule::algebra::{Engine, Mapping, MemoryLevel, Method, Quantization};
    use crate::schedule::tagless::{Eval, Schedule, Scheduled, Trace, TraceStmt};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::{Device, Topology};
    use std::cell::RefCell;

    const SINGLE_WAVE: Mapping = mapping(512, 1);
    const CHUNKED_WAVE: Mapping = mapping(1024, 4);
    const MIX_MAIN_BF16: Method = method(Engine::Main, Quantization::Bf16);

    struct Scale<'t>(i32, Option<&'t RefCell<Vec<i32>>>);

    impl<E> Module<&i32, E, &mut ()> for Scale<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: E, _: &mut (), input: &i32) -> i32 {
            if let Some(trace) = self.1 {
                trace.borrow_mut().push(self.0);
            }
            input * self.0
        }
    }

    struct MixBranch<'t>(i32, &'t RefCell<Vec<i32>>);

    impl<E> Module<&i32, E, &mut i32> for MixBranch<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: E, state: &mut i32, input: &i32) -> i32 {
            self.1.borrow_mut().push(self.0);
            *state += *input;
            input + self.0
        }
    }

    struct Fold<'t>(Option<&'t RefCell<Vec<i32>>>);

    impl<E> Module<(&i32, &i32), E, &mut ()> for Fold<'_> {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            _: E,
            _: &mut (),
            (residual, mixed): (&i32, &i32),
        ) -> i32 {
            if let Some(trace) = self.0 {
                trace.borrow_mut().push(0);
            }
            residual + mixed
        }
    }

    /// Single-wave (`R <= 512`) vs chunked (`R > 512`) boundary enforces hardware slice limits.
    #[test]
    fn mapping_switches_between_single_wave_and_chunked_at_512_slices() {
        assert!(!uses_single_wave(0));
        assert!(uses_single_wave(1));
        assert!(uses_single_wave(512));
        assert!(!uses_single_wave(513));

        assert!(!mapping(0, 1).is_legal());
        assert!(!mapping(64, 0).is_legal());

        let single = mapping(512, 1);
        assert!(single.is_legal());
        assert_eq!(single.memory, MemoryLevel::Dm);
        assert_eq!(single.chip, 1);
        assert_eq!(single.cluster, 2);
        assert_eq!(single.pe, 4);
        assert_eq!(single.slice_factor, 64);
        assert_eq!(single.sequence.tile_rows, 512);
        assert_eq!(single.sequence.depth, 1);
        assert_eq!(single.sram_pages, 4);

        let chunked = mapping(513, 4);
        assert!(chunked.is_legal());
        assert_eq!(chunked.memory, MemoryLevel::Dm);
        assert_eq!(chunked.chip, 4);
        assert_eq!(chunked.sequence.tile_rows, 64);
        assert_eq!(chunked.sequence.depth, 2);
        assert_eq!(chunked.sram_pages, 6);
    }

    /// Geometry validation enforces `1 <= STREAMS <= 8` and `LOW > 0`.
    #[test]
    fn geometry_checks_stream_and_low_rank_bounds() {
        assert!(HyperMix::<4, 1, (), (), ()>::is_valid_geometry());
        assert!(HyperMix::<1, 1, (), (), ()>::is_valid_geometry());
        assert!(HyperMix::<8, 32, (), (), ()>::is_valid_geometry());
        assert!(!HyperMix::<0, 1, (), (), ()>::is_valid_geometry());
        assert!(!HyperMix::<9, 1, (), (), ()>::is_valid_geometry());
        assert!(!HyperMix::<4, 0, (), (), ()>::is_valid_geometry());
    }

    /// Method preserves engine and quantization across Main and Sub engines.
    #[test]
    fn method_supports_main_and_sub_across_quantizations() {
        for engine in [Engine::Main, Engine::Sub] {
            for quantization in Quantization::ALL {
                let m = method(engine, quantization);
                assert_eq!(m.engine, engine);
                assert_eq!(m.quantization, quantization);
            }
        }
    }

    /// Method rejects DMA engines.
    #[test]
    #[should_panic(expected = "hyper-connection executes on Main or Sub")]
    fn method_rejects_dma_engine() {
        let _ = method(Engine::Tdma, Quantization::Bf16);
    }

    /// Evaluates `expand -> mix(state) -> collapse(input, mixed)` in exact order.
    #[test]
    fn forward_composes_expand_mix_collapse_and_threads_state() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let mut state = 3;
        let graph = HyperMix::<4, 1, _, _, _>::new(
            Scale(2, Some(trace)),
            MixBranch(5, trace),
            Fold(Some(trace)),
        );
        let output = graph.forward(device, (), &mut state, 7);
        assert_eq!(output, 26);
        assert_eq!(state, 17);
        assert_eq!(*trace.borrow(), [2, 5, 0]);
    }

    /// Scheduled `HyperMix` runs under `Eval` and reifies both single-wave and chunked under `Trace`.
    #[test]
    fn scheduled_hyper_mix_runs_under_eval_and_trace() {
        let build = || HyperMix::<4, 1, _, _, _>::new(Scale(2, None), Scale(3, None), Fold(None));
        let single_op =
            Scheduled::<_, "hyper_mix_single", SINGLE_WAVE, MIX_MAIN_BF16>::new(build());
        let chunked_op =
            Scheduled::<_, "hyper_mix_chunked", CHUNKED_WAVE, MIX_MAIN_BF16>::new(build());

        let out = {
            let _lease = DEVICE.blocking_lock();
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let mut eval = Eval::new(&mut device);
            eval.run(&single_op, 5)
        };
        assert_eq!(out, 35);

        let mut trace = Trace::new("hyper_mix_steps");
        let x = trace.param::<i32>("x", SINGLE_WAVE);
        let y = trace.run(&single_op, x);
        let z = trace.run(&chunked_op, y);
        trace.finish(z);
        assert_eq!(
            trace.block().stmts,
            vec![
                TraceStmt::Run {
                    bind: "v0".into(),
                    op: "hyper_mix_single".into(),
                    args: vec!["x".into()],
                    mapping: SINGLE_WAVE,
                    method: MIX_MAIN_BF16,
                },
                TraceStmt::Run {
                    bind: "v1".into(),
                    op: "hyper_mix_chunked".into(),
                    args: vec!["v0".into()],
                    mapping: CHUNKED_WAVE,
                    method: MIX_MAIN_BF16,
                },
            ]
        );
    }
}
