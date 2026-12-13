//! Lossless 8-bit 4-chip EP4 collectives: runtime-count FP8 `Broadcast<4>`,
//! double-buffered weighted `SlotCombine`, and `INT8 + per-32-ch FP32 scale` `AllToAll<4>`.

use furiosa_opt_std::prelude::*;

use super::{ChipMap, O, Pieces};
use crate::tensor::parallel::Shard;

mod combine;
mod dispatch;
mod exchange;
mod exchange_bridge;
mod exchange_write;

pub use combine::SlotCombine;
pub use dispatch::TokenDispatch;
pub use exchange::PeerExchange;

axes![
    CombBlk = 128,
    Chunk64 = 64,
    Blk32 = 32,
    Peers4 = 4,
    Pair2 = 2
];

pub(super) type Cl = m![CombBlk / 64];
pub(super) type FastSl<H> = m![CombBlk % 64 / 4, H / (H / 16)];

/// Alias for 4-chip owner axis used by `AllToAll<4>` buffers.
pub type O4 = O<4>;

/// Exchanged 4-chip FP8 rows `[Shard<4>, MaxLocal, Hidden]` owned by `O<4>`.
pub type ExchangedFp8<MaxLocal, Hidden> =
    HbmTensor<f8e4m3, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>;

/// Exchanged 4-chip INT8 codes `[Shard<4>, MaxLocal, Hidden]` owned by `O<4>`.
pub type ExchangedInt8<MaxLocal, Hidden> =
    HbmTensor<i8, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>;

/// Exchanged 4-chip per-32-channel FP32 scales `[Shard<4>, MaxLocal, Hidden / 32]` owned by `O<4>`.
pub type ExchangedScale<MaxLocal, Hidden> =
    HbmTensor<f32, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden / 32]>;

/// Global 4-chip row buffer `[4 * MaxLocal, Hidden]` replicated across `ChipMap<4>`.
pub type GlobalRows<D, MaxLocal, Hidden> =
    HbmTensor<D, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>;
