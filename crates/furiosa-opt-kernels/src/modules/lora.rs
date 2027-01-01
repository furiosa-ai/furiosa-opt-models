//! Low-rank adaptation (LoRA): a projection's output plus the update `B (A x)` of the adapter a
//! row runs with, read from adapters the caller holds.
//!
//! - One adapter's update of one projection is a [`Term`]: PEFT's `lora_A`, `[rank, inputs]`, and
//!   `lora_B`, `[outputs, rank]`, each a linear. The host loader applies a PEFT checkpoint's
//!   configuration once, folds the scale into `lora_B`, zero-pads the rank, and uploads.
//! - In a call that runs adapters, their rank columns follow one another ([`Ranks`]), and each row
//!   keeps the columns of the adapter it runs with; the model's schedule multiplies by them.
//! - [`GateUp`] is the update of a feed-forward's packed gate and up projections.

use crate::modules::linear::Linear;
use crate::tensor::{memory::Transfer, prelude::*};

/// The rank a term holds for each module it adapts: an adapter of a lower rank is zero-padded, as a
/// contraction takes 32 inputs a packet.
pub const RANK: usize = 32;

/// The rank columns of a term adapting `N` modules at once: one, or the gate and up projections a
/// packed projection computes.
#[derive(Clone, Debug)]
pub struct Rank<const N: usize>;

impl<const N: usize> AxisName for Rank<N> {
    const NAME: Ident = Ident::new("Rank");
    const SIZE: usize = N * RANK;
}

/// One adapter's update of a projection, `lora_B (lora_A x)`: `A` holds `[Rank, In]` and `B`
/// `[Out, Rank]`, the adapter's scale folded in.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Term<A, B> {
    pub lora_a: Linear<A, ()>,
    pub lora_b: Linear<B, ()>,
}

/// The update of a feed-forward's projection computing its gate and up rows at once, packed as
/// the gate's rows then the up's: its rank holds the gate's, then the up's, and each output row
/// reads only its own part's.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct GateUp<T>(pub T);

impl<T> GateUp<T> {
    /// The term, in the packed projection's output order.
    pub fn term(&self) -> &T {
        &self.0
    }
}

/// The rank columns of a call's `N` adapters, each adapter's in turn.
#[derive(Clone, Debug)]
pub struct Ranks<const N: usize>;

impl<const N: usize> AxisName for Ranks<N> {
    const NAME: Ident = Ident::new("Ranks");
    const SIZE: usize = N * RANK;
}

/// One adapter's terms of a layer: its query, key, value and output projections' and its
/// feed-forward's packed gate/up and down projections'.
#[derive(Clone, Copy, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Layer<Q, K, V, O, G, D> {
    pub q_proj: Q,
    pub k_proj: K,
    pub v_proj: V,
    pub o_proj: O,
    pub gate_up: G,
    pub down_proj: D,
}
