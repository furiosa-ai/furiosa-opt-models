//! Lossless 8-bit 2xTP2 pair-local collectives over two independent chip pairs `(0,1)` and `(2,3)`.
//!
//! - [`Tp2PairDispatch`]: runtime-count `64`-row `f8e4m3` pair-local broadcast overlapped with `Main`.
//! - [`Tp2PairCombineReduce`]: 512-slice BF16 slot combine, per-256-elem `i8 + f32 scale`
//!   pair-local `AllToAll`, and single-pass FP32 owner dequant, peer sum, and shared add.

mod combine;
mod dispatch;
mod encode;
mod reduce;

pub use combine::Tp2PairCombineReduce;
pub use dispatch::{Tp2PairDispatch, exchange_pair_i8, quantize_scaled_fp8};

use furiosa_opt_std::prelude::*;

use super::ChipMap;
use crate::tensor::parallel::Shard;

axes![
    PairPeer = 2,
    Chunk64 = 64,
    Comb256 = 256,
    Comb128 = 128,
    O256 = 256,
    Sg8 = 8
];

pub(super) const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);
pub(super) const I8_FLOOR: f32 = 4.768_371_6e-7;

/// Chip placement broadcasting each chip's rows to both members of its 2-chip pair.
pub(super) type PairBroadcast = m![{ Symbol<Shard<4>> } / 2, 2];

/// Chip placement routing destination peer `PairPeer` within each 2-chip pair.
pub(super) type PairOwner = m![{ Symbol<Shard<4>> } / 2, PairPeer];

pub(super) type Cl256 = m![Comb256 / 128];
pub(super) type Sl256<H> = m![Comb256 % 128 / 4, H / (H / 8)];
pub(super) type Cl128 = m![Comb128 / 64];
pub(super) type Sl128<H> = m![Comb128 % 64 / 2, H / (H / 8)];

/// Pair-local `[PairPeer(2), MaxLocal, Hidden]` INT8 quantized partial buffer on `ChipMap<4>`.
pub type PairI8<MaxLocal, Hidden> = HbmTensor<i8, ChipMap<4>, m![PairPeer, MaxLocal, Hidden]>;

/// Pair-local `[PairPeer(2), MaxLocal, Hidden / 256]` FP32 per-256-elem scale buffer on `ChipMap<4>`.
pub type PairScale<MaxLocal, Hidden> =
    HbmTensor<f32, ChipMap<4>, m![PairPeer, MaxLocal, Hidden / 256]>;
