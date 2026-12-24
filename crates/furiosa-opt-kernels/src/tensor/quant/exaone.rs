//! Four-way sharding of K-EXAONE's routed experts. Each chip owns the same intermediate
//! coordinates of all three projections, for all 128 experts.

use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::{Parallel, Parallelism};
use furiosa_opt_std::prelude::*;

pub type Chips = <Parallel<4> as Parallelism>::Chip;
// Both projection layouts own 12,288 weights per slice, or 768 blocks.
axes![Count = 128, Local = 512, Stripe = 256, Groups = 768];

/// The gate and up outputs are local, as are the down inputs.
#[derive(DeviceSend)]
pub struct Experts<Hidden: AxisName, X: Memory = Hbm> {
    pub gate_proj: Projection<Hidden, Local, X>,
    pub up_proj: Projection<Hidden, Local, X>,
    pub down_proj: Projection<Local, Hidden, X>,
    /// Each 32-byte gather holds gate, up and down reciprocals in words
    /// 0, 2 and 4. Aligned pairs allow individual FP32 fetches in DM.
    pub reciprocal: X::Tensor<f32, Chips, m![Count, 8]>,
    /// The two-term decode factors for the same projections, with identical packet offsets.
    pub decode_factors: X::Tensor<f32, Chips, m![Count, 8]>,
}

/// One expert's coefficient restores as E2M1 code × E4M3 block scale / global scale.
#[derive(DeviceSend)]
pub struct Projection<I: AxisName, O: AxisName, X: Memory = Hbm> {
    /// Gate and up use checkpoint order. Down stores the same rows in
    /// four interleaved bands, reversed by the projection gather.
    pub codes: X::Tensor<f4e2m1, Chips, m![Count, O, I]>,
    /// One contiguous packet of block scales per slice. Gate and up contain
    /// eight 1,536-column segments there, down contains 24 rows of 512.
    pub scales: X::Tensor<f8e4m3, Chips, m![Count, Stripe, Groups]>,
}

/// Resolve halfway cases consistently in the VRU and in the host certificate.
pub const ROUND_UP: f32 = f32::from_bits(1.0_f32.to_bits() + 2);
