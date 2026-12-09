//! Multi-tap row-window convolution combinator parameterized by schedule algebra.

use crate::Module;
use crate::schedule::algebra::{
    Engine, Mapping, MemoryLevel, Method, Quantization, SequenceMapping,
};
use furiosa_opt_std::prelude::Device;

const _: () = {
    assert!(WindowedConv::<0, 1, 1, ()>::receptive_span() == 0);
    assert!(WindowedConv::<1, 4, 1, ()>::receptive_span() == 1);
    assert!(WindowedConv::<7, 2, 1, ()>::receptive_span() == 13);
    assert!(mapping(64, MemoryLevel::Dm).is_legal());
    assert!(mapping(64, MemoryLevel::Dm).sram_pages == 4);
    assert!(mapping(64, MemoryLevel::Hbm).is_legal());
    assert!(mapping(64, MemoryLevel::Hbm).sram_pages == 0);
    assert!(!mapping(0, MemoryLevel::Dm).is_legal());
    assert!(matches!(
        method(Engine::Main, Quantization::Bf16).engine,
        Engine::Main
    ));
    assert!(matches!(
        method(Engine::Sub, Quantization::Fp8).engine,
        Engine::Sub
    ));
};

/// Padding mode for a multi-tap row-window convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadMode {
    Causal,
    Reflect,
    Same,
    Transposed,
}

impl PadMode {
    /// Returns `(left, right)` input padding samples for a window of `receptive_span`.
    pub const fn padding(self, receptive_span: usize) -> (usize, usize) {
        let total = receptive_span.saturating_sub(1);
        match self {
            Self::Causal => (total, 0),
            Self::Reflect | Self::Same => (total / 2, total - total / 2),
            Self::Transposed => (0, 0),
        }
    }
}

/// Row-window convolution combinator lowered over `KERNEL` framed projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowedConv<const KERNEL: usize, const DILATION: usize, const STRIDE: usize, Proj> {
    pub proj: Proj,
    pub pad: PadMode,
}

impl<const KERNEL: usize, const DILATION: usize, const STRIDE: usize, Proj>
    WindowedConv<KERNEL, DILATION, STRIDE, Proj>
{
    /// Creates a windowed convolution combinator with padding mode `pad`.
    pub const fn new(proj: Proj, pad: PadMode) -> Self {
        Self { proj, pad }
    }

    /// Returns the dilated receptive field span in input rows.
    pub const fn receptive_span() -> usize {
        if KERNEL == 0 {
            0
        } else {
            (KERNEL - 1) * DILATION + 1
        }
    }

    /// Returns `(left, right)` input padding rows implied by `self.pad` and `receptive_span()`.
    pub const fn padding(&self) -> (usize, usize) {
        self.pad.padding(Self::receptive_span())
    }
}

/// A composition, not an op.
impl<X, const KERNEL: usize, const DILATION: usize, const STRIDE: usize, Proj> !crate::Op<X>
    for WindowedConv<KERNEL, DILATION, STRIDE, Proj>
{
}

impl<X, O, E, S, const KERNEL: usize, const DILATION: usize, const STRIDE: usize, Proj>
    Module<X, E, S> for WindowedConv<KERNEL, DILATION, STRIDE, Proj>
where
    Proj: Module<X, E, S, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: E, state: S, input: X) -> O {
        const {
            assert!(KERNEL > 0 && DILATION > 0 && STRIDE > 0);
        }
        self.proj.forward(device, env, state, input)
    }
}

/// Returns the hardware mapping for a row-window convolution with `tile_rows` in `memory`.
pub const fn mapping(tile_rows: u16, memory: MemoryLevel) -> Mapping {
    Mapping {
        memory,
        chip: 1,
        cluster: Mapping::MAX_CLUSTER,
        pe: Mapping::MAX_PE,
        slice_factor: Mapping::MAX_SLICE_FACTOR,
        sequence: SequenceMapping {
            tile_rows,
            depth: 2,
        },
        sram_pages: if matches!(memory, MemoryLevel::Dm) {
            4
        } else {
            0
        },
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

    struct FrameProj(i32);

    impl Module<i32, &RefCell<Vec<i32>>, &mut i32> for FrameProj {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<i32>>,
            state: &mut i32,
            input: i32,
        ) -> i32 {
            trace.borrow_mut().push(input);
            *state += 1;
            input * self.0
        }
    }

    struct Scale(i32);

    impl Module<i32, (), &mut ()> for Scale {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: (), _: &mut (), input: i32) -> i32 {
            input * self.0
        }
    }

    /// Receptive span and per-mode padding match causal, symmetric, and transposed definitions.
    #[test]
    fn receptive_span_and_pad_modes() {
        assert_eq!(WindowedConv::<0, 1, 1, ()>::receptive_span(), 0);
        assert_eq!(WindowedConv::<1, 3, 1, ()>::receptive_span(), 1);
        assert_eq!(WindowedConv::<3, 1, 1, ()>::receptive_span(), 3);
        assert_eq!(WindowedConv::<7, 2, 1, ()>::receptive_span(), 13);
        assert_eq!(WindowedConv::<4, 1, 1, ()>::receptive_span(), 4);

        let causal = WindowedConv::<4, 1, 1, ()>::new((), PadMode::Causal);
        assert_eq!(causal.padding(), (3, 0));

        let reflect = WindowedConv::<7, 2, 1, ()>::new((), PadMode::Reflect);
        assert_eq!(reflect.padding(), (6, 6));

        let same_even = WindowedConv::<4, 1, 1, ()>::new((), PadMode::Same);
        assert_eq!(same_even.padding(), (1, 2));

        let transposed = WindowedConv::<8, 1, 4, ()>::new((), PadMode::Transposed);
        assert_eq!(transposed.padding(), (0, 0));
    }

    /// Mapping assigns 4 DM SRAM pages, 0 outside DM, depth 2, and full chip slices.
    #[test]
    fn mapping_and_method_contract() {
        let dm = mapping(64, MemoryLevel::Dm);
        assert!(dm.is_legal());
        assert_eq!(dm.memory, MemoryLevel::Dm);
        assert_eq!(dm.chip, 1);
        assert_eq!(dm.cluster, 2);
        assert_eq!(dm.pe, 4);
        assert_eq!(dm.slice_factor, 64);
        assert_eq!(
            dm.sequence,
            SequenceMapping {
                tile_rows: 64,
                depth: 2
            }
        );
        assert_eq!(dm.sram_pages, 4);

        for memory in [MemoryLevel::Hbm, MemoryLevel::Trf, MemoryLevel::Vrf] {
            let map = mapping(32, memory);
            assert!(map.is_legal());
            assert_eq!(map.memory, memory);
            assert_eq!(
                map.sequence,
                SequenceMapping {
                    tile_rows: 32,
                    depth: 2
                }
            );
            assert_eq!(map.sram_pages, 0);
        }

        assert!(!mapping(0, MemoryLevel::Dm).is_legal());
        assert!(!mapping(0, MemoryLevel::Hbm).is_legal());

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

    /// `WindowedConv` delegates execution, env, and caller state cleanly to `proj`.
    #[test]
    fn module_delegates_to_framed_projection() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let mut calls = 0;

        let conv = WindowedConv::<3, 2, 1, _>::new(FrameProj(5), PadMode::Reflect);
        assert_eq!(conv.pad, PadMode::Reflect);
        assert_eq!(conv.forward(device, trace, &mut calls, 7), 35);
        assert_eq!(calls, 1);
        assert_eq!(*trace.borrow(), [7]);
    }

    /// `WindowedConv` integrates with `Scheduled` for both `Eval` and `Trace`.
    #[test]
    fn windowed_conv_works_with_scheduled_bridge() {
        const CONV_MAPPING: Mapping = mapping(64, MemoryLevel::Dm);
        const EXEC: Method = method(Engine::Main, Quantization::Bf16);

        let step =
            Scheduled::<_, "windowed_conv", CONV_MAPPING, EXEC>::new(
                WindowedConv::<3, 1, 1, _>::new(Scale(4), PadMode::Causal),
            );

        let mut trace = Trace::new("conv_step");
        let x = trace.param::<i32>("x", CONV_MAPPING);
        let y = trace.run(&step, x);
        trace.finish(y);
        assert_eq!(
            trace.block().stmts,
            vec![TraceStmt::Run {
                bind: "v0".into(),
                op: "windowed_conv".into(),
                args: vec!["x".into()],
                mapping: CONV_MAPPING,
                method: EXEC,
            }]
        );

        let _lease = DEVICE.blocking_lock();
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let mut eval = Eval::new(&mut device);
        assert_eq!(eval.run(&step, 6), 24);
    }
}
