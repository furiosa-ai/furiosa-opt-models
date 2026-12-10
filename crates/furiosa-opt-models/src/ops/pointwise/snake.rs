//! Periodic elementwise activation `x + sin(alpha * x)^2 / beta`.

use crate::Op;
use crate::load::Load;
use crate::schedule::algebra::{Context, Mapping};
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Five-level DM hardware placement of periodic activation tiles.
pub struct SnakeMap<Rows, Width, Chips = m![1]>(PhantomData<(Rows, Width, Chips)>);

impl<Rows: AxisName, Width: AxisName, Chips: M> Mapping for SnakeMap<Rows, Width, Chips> {
    type Sequence = m![1];
    type Chip = Chips;
    type Cluster = m![2];
    type Slice = m![256];
    type InSlice = m![Rows, Width / 256];
}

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
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

/// Validates execution context for periodic activation on `Main` or `Sub`.
pub const fn context(context: Context) -> Context {
    assert!(
        matches!(context, Context::Main | Context::Sub),
        "snake executes on Main or Sub"
    );
    context
}

#[cfg(test)]
mod tests {
    use super::{Snake, SnakeMap, context};
    use crate::Module;
    use crate::schedule::algebra::{Context, Method, fits_sram, is_legal_mapping};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::{AxisName, Ident, Topology, axes, bf16};

    axes![Rows = 64, Width = 1024];

    /// `SnakeMap` satisfies five-level legality and `context` accepts Main and Sub only.
    #[test]
    fn mapping_and_context_bounds() {
        assert!(is_legal_mapping::<SnakeMap<Rows, Width>>());
        assert!(fits_sram::<bf16, SnakeMap<Rows, Width>>());
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);
    }

    /// Periodic activation rejects TDMA execution context.
    #[test]
    #[should_panic(expected = "snake executes on Main or Sub")]
    fn context_rejects_tdma() {
        let _ = context(Context::Tdma);
    }

    /// Periodic activation rejects PDMA execution context.
    #[test]
    #[should_panic(expected = "snake executes on Main or Sub")]
    fn context_rejects_pdma() {
        let _ = context(Context::Pdma);
    }

    /// `Snake` executes directly as a `Module` under `Method` env.
    #[test]
    fn snake_runs_directly_under_method_env() {
        let op = Snake::new(2.0_f32, 4.0_f32);
        let input = core::f32::consts::FRAC_PI_4;
        let out = {
            let _lease = DEVICE.blocking_lock();
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            op.forward(&mut device, Method::<{ Context::Sub }>, &mut (), input)
        };
        let expected = input + (2.0_f32 * input).sin().powi(2) / 4.0_f32;
        assert!((out - expected).abs() < 1e-6);
    }
}
