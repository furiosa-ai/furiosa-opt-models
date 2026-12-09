//! Periodic elementwise activation `x + sin(alpha * x)^2 / beta`.

use crate::Op;
use crate::load::Load;
use crate::schedule::algebra::{
    Engine, Mapping, MemoryLevel, Method, Quantization, SequenceMapping,
};
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Periodic activation parameterized by frequency `alpha` and inverse scale `beta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(A, B))]
pub struct Snake<A, B> {
    pub alpha: A,
    pub beta: B,
}

impl<A, B> Snake<A, B> {
    /// Creates a periodic activation with frequency `alpha` and inverse scale `beta`.
    pub const fn new(alpha: A, beta: B) -> Self {
        Self { alpha, beta }
    }
}

impl Op<f32> for Snake<f32, f32> {
    type Output = f32;

    fn forward(&self, _: &mut Device, input: f32) -> f32 {
        assert!(self.beta != 0.0, "snake beta must be non-zero");
        let s = (self.alpha * input).sin();
        input + (s * s) / self.beta
    }
}

impl Op<&f32> for Snake<f32, f32> {
    type Output = f32;

    fn forward(&self, device: &mut Device, input: &f32) -> f32 {
        self.forward(device, *input)
    }
}

impl Op<Vec<f32>> for Snake<Vec<f32>, Vec<f32>> {
    type Output = Vec<f32>;

    fn forward(&self, _: &mut Device, input: Vec<f32>) -> Vec<f32> {
        assert_eq!(self.alpha.len(), input.len(), "snake alpha length mismatch");
        assert_eq!(self.beta.len(), input.len(), "snake beta length mismatch");
        input
            .into_iter()
            .zip(self.alpha.iter().copied().zip(self.beta.iter().copied()))
            .map(|(x, (alpha, beta))| {
                assert!(beta != 0.0, "snake beta must be non-zero");
                let s = (alpha * x).sin();
                x + (s * s) / beta
            })
            .collect()
    }
}

const _: () = {
    assert!(mapping(64, MemoryLevel::Dm).is_legal());
    assert!(mapping(64, MemoryLevel::Hbm).is_legal());
    assert!(mapping(64, MemoryLevel::Trf).is_legal());
    assert!(mapping(64, MemoryLevel::Vrf).is_legal());
    assert!(!mapping(0, MemoryLevel::Dm).is_legal());
    assert!(mapping(64, MemoryLevel::Dm).sram_pages == 2);
    assert!(mapping(64, MemoryLevel::Hbm).sram_pages == 0);
    assert!(matches!(method(Engine::Main).engine, Engine::Main));
    assert!(matches!(method(Engine::Sub).engine, Engine::Sub));
    assert!(matches!(
        method(Engine::Main).quantization,
        Quantization::Bf16
    ));
};

/// Canonical hardware mapping for periodic activation over `tile_rows` in `memory`.
pub const fn mapping(tile_rows: u16, memory: MemoryLevel) -> Mapping {
    Mapping {
        memory,
        chip: 1,
        cluster: Mapping::MAX_CLUSTER,
        pe: Mapping::MAX_PE,
        slice_factor: Mapping::MAX_SLICE_FACTOR,
        sequence: SequenceMapping {
            tile_rows,
            depth: 1,
        },
        sram_pages: if matches!(memory, MemoryLevel::Dm) {
            2
        } else {
            0
        },
    }
}

/// Canonical execution method for periodic activation on `Main` or `Sub`.
pub const fn method(engine: Engine) -> Method {
    assert!(
        matches!(engine, Engine::Main | Engine::Sub),
        "snake executes on Main or Sub"
    );
    Method {
        engine,
        quantization: Quantization::Bf16,
    }
}

#[cfg(test)]
mod tests {
    use super::{Snake, mapping, method};
    use crate::Op;
    use crate::schedule::algebra::{Engine, Mapping, MemoryLevel, Method, Quantization};
    use crate::schedule::tagless::{Eval, Schedule, Scheduled, Trace, TraceStmt};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;

    const SNAKE_DM: Mapping = mapping(64, MemoryLevel::Dm);
    const SNAKE_MAIN: Method = method(Engine::Main);

    /// Mapping enforces slice hierarchy, memory-tier SRAM pages, and positive tile rows.
    #[test]
    fn mapping_checks_memory_tier_and_tile_rows() {
        for memory in MemoryLevel::ALL {
            let valid = mapping(64, memory);
            assert!(valid.is_legal());
            assert_eq!(valid.memory, memory);
            assert_eq!(valid.chip, 1);
            assert_eq!(valid.cluster, 2);
            assert_eq!(valid.pe, 4);
            assert_eq!(valid.slice_factor, 64);
            assert_eq!(valid.sequence.tile_rows, 64);
            assert_eq!(valid.sequence.depth, 1);
            assert!(!mapping(0, memory).is_legal());
        }
        assert_eq!(mapping(64, MemoryLevel::Dm).sram_pages, 2);
        assert_eq!(mapping(64, MemoryLevel::Hbm).sram_pages, 0);
        assert_eq!(mapping(64, MemoryLevel::Trf).sram_pages, 0);
        assert_eq!(mapping(64, MemoryLevel::Vrf).sram_pages, 0);
    }

    /// Method supports Main and Sub engines with BF16 precision.
    #[test]
    fn method_supports_main_and_sub_engines() {
        assert_eq!(
            method(Engine::Main),
            Method {
                engine: Engine::Main,
                quantization: Quantization::Bf16,
            }
        );
        assert_eq!(
            method(Engine::Sub),
            Method {
                engine: Engine::Sub,
                quantization: Quantization::Bf16,
            }
        );
    }

    /// Method rejects TDMA engine.
    #[test]
    #[should_panic(expected = "snake executes on Main or Sub")]
    fn method_rejects_tdma_engine() {
        let _ = method(Engine::Tdma);
    }

    /// Method rejects PDMA engine.
    #[test]
    #[should_panic(expected = "snake executes on Main or Sub")]
    fn method_rejects_pdma_engine() {
        let _ = method(Engine::Pdma);
    }

    /// Scheduled `Snake` executes under `Eval` and reifies identically under `Trace`.
    #[test]
    fn scheduled_snake_runs_under_eval_and_trace() {
        let op = Scheduled::<_, "snake", SNAKE_DM, SNAKE_MAIN>::new(Snake::new(2.0_f32, 4.0_f32));
        let input = core::f32::consts::FRAC_PI_4;

        let out = {
            let _lease = DEVICE.blocking_lock();
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let mut eval = Eval::new(&mut device);
            eval.run(&op, input)
        };
        let expected = input + (2.0_f32 * input).sin().powi(2) / 4.0_f32;
        assert!((out - expected).abs() < 1e-6);

        let mut trace = Trace::new("snake_step");
        let x = trace.param::<f32>("x", mapping(64, MemoryLevel::Hbm));
        let y = trace.run(&op, x);
        trace.finish(y);
        assert_eq!(
            trace.block().stmts,
            vec![TraceStmt::Run {
                bind: "v0".into(),
                op: "snake".into(),
                args: vec!["x".into()],
                mapping: SNAKE_DM,
                method: SNAKE_MAIN,
            }]
        );
    }

    /// Per-channel vector carrier applies `x + sin(alpha * x)^2 / beta` elementwise.
    #[test]
    fn per_channel_vector_matches_formula() {
        let snake = Snake::new(vec![1.0_f32, 2.0], vec![2.0_f32, 4.0]);
        let input = vec![0.0_f32, core::f32::consts::FRAC_PI_4];
        let out = {
            let _lease = DEVICE.blocking_lock();
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            snake.forward(&mut device, input.clone())
        };
        assert!((out[0] - 0.0).abs() < 1e-6);
        let expected = input[1] + (2.0_f32 * input[1]).sin().powi(2) / 4.0_f32;
        assert!((out[1] - expected).abs() < 1e-6);
    }

    /// Zero inverse scale `beta` panics instead of dividing by zero.
    #[test]
    #[should_panic(expected = "snake beta must be non-zero")]
    fn rejects_zero_beta() {
        let _lease = DEVICE.blocking_lock();
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let _ = Snake::new(1.0_f32, 0.0_f32).forward(&mut device, 1.0_f32);
    }
}
