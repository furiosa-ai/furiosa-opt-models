//! Llama 3.1 with NVFP4 weights, BF16 activations and BF16 KV cache: the shared causal model over
//! [`Tiled`] projections, and what its launch adds to it.

use super::{DEPTH, Dimensions, LlamaForCausalLM};
use crate::models::decoder::Tiled;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Compile-time tiling policy for NVFP4 linear projections.
pub trait Mode: 'static {
    const INVARIANT: bool;
}

/// Select projection tiling by live row count.
pub struct Adaptive;

impl Mode for Adaptive {
    const INVARIANT: bool = false;
}

/// Fix projection tiling across batch sizes so each row keeps its bits.
pub struct Invariant;

impl Mode for Invariant {
    const INVARIANT: bool = true;
}

/// The served causal model and its validated, unused cache calibration.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct ForCausalLM<
    M: Mode = Adaptive,
    Model = LlamaForCausalLM<Dimensions, Tiled<Dimensions>, DEPTH>,
> {
    pub model: Model,
    pub calibration: Calibration,
    pub mode: PhantomData<fn() -> M>,
}

/// Marker for validated, unused cache calibration. BF16 KV uses neither scale.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct Calibration;
